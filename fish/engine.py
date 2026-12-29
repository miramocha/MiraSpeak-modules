"""Fish Audio speech adapter: OpenAI-compatible `/audio/speech`, PCM, and Drama directions."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
from collections.abc import Iterator, Mapping
from typing import Any

import httpx
import numpy as np
from miraspeak.modules.engine_api import (
    PACE_SPEEDS,
    Adapter,
    AdapterError,
    AudioClip,
    Capabilities,
    LanguageInfo,
    SecretStore,
    SpeechRequest,
    StyleInfo,
    SynthesisResult,
    SynthesisStream,
    spans_from_texts,
    webhook_url_allowed,
)
from pedalboard.io import AudioFile

from .speech import (
    FISH_PCM_RATE,
    SPEECH_TIMEOUT,
    PcmDecoder,
    clip_from_pcm,
    headers,
    is_loopback_url,
    iter_pcm,
    log_generation_cost,
    payload,
    pcm_channels,
    pcm_rate,
    raise_for_status,
    speech_url,
)
from .styles import (
    DRAMA_MODEL,
    NORMAL,
    S3_MODEL,
    bill_bytes,
    chip_styles,
    default_style_table,
    drama_input,
    inline_markers,
    is_drama_model,
    plain_input,
    speaking_styles,
    voice_map,
)

log = logging.getLogger(__name__)

ENGINE_ID = "fish"
ENGINE_LABEL = "Fish Voice"
DEFAULT_URL = "https://openrouter.ai/api/v1"
API_KEY = "api_key"
DEFAULT_FORMAT = "pcm"
FORMATS = ("pcm", "mp3")
MODELS = (
    StyleInfo(S3_MODEL, "Fish S3 Pro"),
    StyleInfo(DRAMA_MODEL, "Fish Drama 3"),
)
CACHE_MB = 250
SPEED_MIN = 0.5
SPEED_MAX = 2.0
_SECONDS_PER_CHAR = 0.06


def _mp3_clip(data: bytes, label: str) -> AudioClip:
    """Decode a whole MP3 take. Streaming stays on PCM."""
    try:
        with AudioFile(io.BytesIO(data)) as audio:
            frames = audio.read(audio.frames)
            rate = int(audio.samplerate)
    except (OSError, ValueError) as e:
        raise AdapterError(f"{label}: audio could not be played.") from e
    samples = np.asarray(frames, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=0)
    samples = samples.reshape(-1)
    if samples.size == 0 or rate <= 0:
        raise AdapterError(f"{label}: empty audio response.")
    return AudioClip(samples, rate)


def _speed(pace: str) -> float:
    raw = float(PACE_SPEEDS.get(pace, 1.0))
    return max(SPEED_MIN, min(SPEED_MAX, raw))


def _format(config: Mapping[str, Any]) -> str:
    value = str(config.get("response_format") or DEFAULT_FORMAT).strip().lower()
    return value if value in FORMATS else DEFAULT_FORMAT


def model_choices(current: str) -> tuple[StyleInfo, ...]:
    """Known Fish models, plus *current* when it is a custom id."""
    chosen = current.strip()
    if chosen and chosen not in {S3_MODEL, DRAMA_MODEL}:
        return (*MODELS, StyleInfo(chosen, chosen))
    return MODELS


class FishAdapter(Adapter):
    """Fish Audio `/audio/speech` synth and PCM stream."""

    id = ENGINE_ID
    label = ENGINE_LABEL
    local = False
    usage_account = ENGINE_ID
    # Fish Audio bills the UTF-8 size of the text, directions included.
    usage_unit = "bytes"
    cache_version = "speech1"
    default_config = {
        "voices": {},
        "synth_ahead": 1,
        "cache": False,
        "cache_read": True,
        "cache_mb": CACHE_MB,
        "response_format": DEFAULT_FORMAT,
        "base_url": DEFAULT_URL,
        "model": DRAMA_MODEL,
        "styles": default_style_table(),
        "persona_directions": {},
        "log_cost": False,
    }

    def __init__(self, config: Mapping[str, Any], secrets: SecretStore | None = None) -> None:
        super().__init__(config, secrets)
        self._client: httpx.Client | None = None
        self._usage: Any = None
        self._lock = threading.Lock()

    def _http(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                self._client = httpx.Client(timeout=SPEECH_TIMEOUT)
            return self._client

    def close(self) -> None:
        with self._lock:
            client = self._client
            self._client = None
        if client is not None:
            client.close()

    def cache_token(self, *, persona_id: str = "") -> str:
        blob = json.dumps(
            {
                "styles": self.config.get("styles"),
                "persona_directions": self.config.get("persona_directions"),
                "persona_id": persona_id,
                "format": _format(self.config),
                "base_url": self.config.get("base_url"),
                "voices": voice_map(self.config.get("voices")),
            },
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
        return f"{self.cache_version}:{digest}"

    def _key(self) -> str | None:
        if self.secrets is None:
            return None
        return self.secrets.get(API_KEY)

    def _base_url(self) -> str:
        url = str(self.config.get("base_url") or DEFAULT_URL).strip() or DEFAULT_URL
        if not webhook_url_allowed(url):
            raise AdapterError(f"{self.label}: use an https URL, or http to localhost.")
        return url

    def _model(self, request: SpeechRequest) -> str:
        model = (request.model or str(self.config.get("model") or "")).strip()
        return model or DRAMA_MODEL

    def _input(self, request: SpeechRequest) -> str:
        if is_drama_model(self._model(request)):
            return drama_input(
                request, self.config.get("styles"), self.config.get("persona_directions")
            )
        return plain_input(request.text)

    def bill_chars(self, request: SpeechRequest) -> int:
        """Bytes sent. A server on this PC is free."""
        if is_loopback_url(str(self.config.get("base_url") or DEFAULT_URL)):
            return 0
        return bill_bytes(self._input(request))

    def attach_usage(self, usage: Any) -> None:
        self._usage = usage

    def _check_limit(self, request: SpeechRequest) -> None:
        if self._usage is not None:
            self._usage.ensure_allowed(self.bill_chars(request), engine_label=self.label)

    def _count(self, request: SpeechRequest) -> None:
        """Add a request the server accepted to the meter."""
        if self._usage is not None:
            self._usage.record(self.bill_chars(request))

    def _voice_id(self, request: SpeechRequest) -> str:
        native = self.resolve_voice(request.voice, model=request.model or None)
        return str(native)

    def resolve_voice(self, alias: str, *, model: str | None = None) -> Any:
        voices = voice_map(self.config.get("voices"))
        if alias not in voices:
            raise AdapterError(f"Voice '{alias}' is not set up for {self.label}.")
        return voices[alias]

    @classmethod
    def unavailable_reason(
        cls, config: Mapping[str, Any], secrets: SecretStore | None
    ) -> str | None:
        url = str(config.get("base_url") or DEFAULT_URL).strip() or DEFAULT_URL
        if not webhook_url_allowed(url):
            return "Set an https URL, or http to localhost"
        if not is_loopback_url(url) and (secrets is None or not secrets.get(API_KEY)):
            return "API key not set"
        if not voice_map(config.get("voices")):
            return "No Fish voice yet"
        return None

    def _require_ready(self) -> tuple[str, str | None]:
        url = self._base_url()
        key = self._key()
        if not is_loopback_url(url) and not key:
            raise AdapterError(f"{self.label}: API key not set.")
        return url, key

    def _body(self, request: SpeechRequest) -> dict[str, Any]:
        text = self._input(request)
        if not text:
            raise AdapterError(f"{self.label}: nothing to say.")
        return payload(
            model=self._model(request),
            text=text,
            voice=self._voice_id(request),
            response_format=_format(self.config),
            speed=_speed(request.pace),
        )

    def synthesize(self, request: SpeechRequest) -> SynthesisResult:
        url, key = self._require_ready()
        body = self._body(request)
        self._check_limit(request)
        _styles, dropped_style = self.resolve_styles(request.styles)
        _pace, dropped_pace = self.resolve_pace(request.pace)
        dropped = dropped_style | dropped_pace
        try:
            response = self._http().post(speech_url(url), json=body, headers=headers(key))
        except httpx.TimeoutException as e:
            raise AdapterError(f"{self.label}: request timed out.") from e
        except httpx.HTTPError as e:
            raise AdapterError(f"{self.label}: network error.") from e
        raise_for_status(self.label, response)
        self._count(request)
        clip = self._clip(response)
        self._after_take(url, key, response)
        return SynthesisResult(clip, dropped, spans_from_texts([request.text]))

    def open_stream(self, request: SpeechRequest) -> SynthesisStream | None:
        if _format(self.config) != "pcm":
            return None
        url, key = self._require_ready()
        body = self._body(request)
        self._check_limit(request)
        _styles, dropped_style = self.resolve_styles(request.styles)
        _pace, dropped_pace = self.resolve_pace(request.pace)
        dropped = dropped_style | dropped_pace
        duration = max(0.2, _SECONDS_PER_CHAR * len(request.text))
        try:
            stream = self._http().stream("POST", speech_url(url), json=body, headers=headers(key))
            response = stream.__enter__()
        except httpx.TimeoutException as e:
            raise AdapterError(f"{self.label}: request timed out.") from e
        except httpx.HTTPError as e:
            raise AdapterError(f"{self.label}: network error.") from e
        try:
            raise_for_status(self.label, response)
            self._count(request)
            kind = (response.headers.get("content-type") or "").lower()
            if "mpeg" in kind:
                stream.__exit__(None, None, None)
                return None
            rate = pcm_rate(kind, fallback=FISH_PCM_RATE)
            decoder = PcmDecoder(rate, pcm_channels(kind))
            decoded = iter_pcm(response, decoder)
            first = next(decoded, None)
            if first is None:
                raise AdapterError(f"{self.label}: empty audio response.")
        except (AdapterError, httpx.HTTPError):
            stream.__exit__(None, None, None)
            raise

        def chunks() -> Iterator[np.ndarray]:
            try:
                yield first
                yield from decoded
                self._after_take(url, key, response)
            finally:
                stream.__exit__(None, None, None)

        return SynthesisStream(rate, duration, dropped, chunks())

    def _clip(self, response: httpx.Response) -> AudioClip:
        kind = (response.headers.get("content-type") or "").lower()
        data = response.content
        if not data:
            raise AdapterError(f"{self.label}: empty audio response.")
        if "mpeg" in kind or _format(self.config) == "mp3":
            return _mp3_clip(data, self.label)
        rate = pcm_rate(kind, fallback=FISH_PCM_RATE)
        return clip_from_pcm(data, rate, pcm_channels(kind))

    def _after_take(self, url: str, key: str | None, response: httpx.Response) -> None:
        if not self.config.get("log_cost") or not key:
            return
        generation_id = response.headers.get("x-generation-id") or ""
        threading.Thread(
            target=log_generation_cost,
            args=(self._http(), url, key, generation_id),
            name="fish-cost",
            daemon=True,
        ).start()

    @property
    def capabilities(self) -> Capabilities:
        return self.capabilities_for(str(self.config.get("model") or DRAMA_MODEL))

    def capabilities_for(self, model: str | None) -> Capabilities:
        chosen = (model or str(self.config.get("model") or DRAMA_MODEL)).strip() or DRAMA_MODEL
        paces = (
            StyleInfo("normal", "Normal"),
            StyleInfo("slow", "Slow"),
            StyleInfo("fast", "Fast"),
        )
        models = model_choices(chosen)
        languages = (LanguageInfo("en", "English"),)
        if is_drama_model(chosen):
            table = self.config.get("styles")
            return Capabilities(
                styles=chip_styles(table),
                speech_languages=languages,
                paces=paces,
                inline_markers=inline_markers(table),
                models=models,
                direction_brackets=True,
            )
        return Capabilities(
            styles=(StyleInfo(NORMAL, "Normal"),),
            speech_languages=languages,
            paces=paces,
            models=models,
        )

    def speaking_styles(self, *, model: str | None = None, voice: str = ""):
        chosen = (model or str(self.config.get("model") or DRAMA_MODEL)).strip() or DRAMA_MODEL
        if not is_drama_model(chosen):
            return ()
        return speaking_styles(self.config.get("styles"))
