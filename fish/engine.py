"""Fish Audio speech adapter: Fish's own API or an OpenAI-compatible one, and directions."""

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
)
from pedalboard.io import AudioFile

from .services import (
    DEFAULT_LATENCY,
    FISH_AUDIO,
    OPENROUTER,
    PCM_RATE,
    Service,
    Take,
    address,
    address_problem,
    check_response,
    latency_of,
    needs_key,
    offers,
    request_parts,
    service_of,
)
from .speech import (
    SPEECH_TIMEOUT,
    PcmDecoder,
    clip_from_pcm,
    iter_pcm,
    log_generation_cost,
    pcm_channels,
    pcm_rate,
)
from .styles import (
    DEFAULT_VOICES,
    DRAMA_MODEL,
    NORMAL,
    S3_FREE_MODEL,
    S3_MODEL,
    base_for,
    bill_bytes,
    chip_styles,
    default_style_table,
    directed_input,
    inline_markers,
    plain_input,
    speaking_styles,
    takes_directions,
    voice_map,
)

log = logging.getLogger(__name__)

ENGINE_ID = "fish"
ENGINE_LABEL = "Fish Audio"
DEFAULT_FORMAT = "pcm"
FORMATS = ("pcm", "mp3")
MODELS = (
    StyleInfo(S3_MODEL, "Fish S3 Pro"),
    StyleInfo(DRAMA_MODEL, "Fish Drama 3"),
    StyleInfo(S3_FREE_MODEL, "Fish S3 Pro (free)"),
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


def model_choices(service: Service, current: str) -> tuple[StyleInfo, ...]:
    """The models *service* offers, plus *current* when it is a custom id it can take."""
    listed = tuple(item for item in MODELS if item.id in service.models)
    chosen = current.strip()
    if chosen not in service.models and offers(service, chosen):
        return (*listed, StyleInfo(chosen, chosen))
    return listed


class FishAdapter(Adapter):
    """Fish Audio synth and PCM stream."""

    id = ENGINE_ID
    label = ENGINE_LABEL
    local = False
    usage_account = ENGINE_ID
    # Fish Audio bills the UTF-8 size of the text, directions included.
    usage_unit = "bytes"
    cache_version = "speech1"
    default_config = {
        "voices": dict(DEFAULT_VOICES),
        "synth_ahead": 1,
        "cache": False,
        "cache_read": True,
        "cache_mb": CACHE_MB,
        "response_format": DEFAULT_FORMAT,
        "service": FISH_AUDIO,
        "base_url": "",
        "latency": DEFAULT_LATENCY,
        "model": DRAMA_MODEL,
        "styles": default_style_table(),
        "persona_directions": {},
        "base_directions": {},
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
        parts = {
            "styles": self.config.get("styles"),
            "persona_directions": self.config.get("persona_directions"),
            "persona_id": persona_id,
            "format": _format(self.config),
            "base_url": address(self.config),
            "voices": voice_map(self.config.get("voices")),
        }
        # Left out when unset, so takes from before a base was set still count.
        if base := base_for(self.config.get("base_directions"), persona_id):
            parts["base"] = base
        if self._service.id == FISH_AUDIO:
            parts["latency"] = latency_of(self.config)
        blob = json.dumps(parts, sort_keys=True, default=str)
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
        return f"{self.cache_version}:{digest}"

    def _key(self) -> str | None:
        if self.secrets is None:
            return None
        return self.secrets.get(self._service.secret)

    @property
    def _service(self) -> Service:
        return service_of(self.config)

    def _chosen(self, model: str | None) -> str:
        return (model or str(self.config.get("model") or "")).strip() or DRAMA_MODEL

    def _model(self, request: SpeechRequest) -> str:
        return self._chosen(request.model)

    def _input(self, request: SpeechRequest) -> str:
        if takes_directions(self._model(request)):
            return directed_input(
                request,
                self.config.get("styles"),
                self.config.get("persona_directions"),
                base_for(self.config.get("base_directions"), request.persona_id),
            )
        return plain_input(request.text)

    def bill_chars(self, request: SpeechRequest) -> int:
        """Bytes sent. The free model and a server on this PC cost nothing."""
        if self._model(request) == S3_FREE_MODEL or not needs_key(self.config):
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
        if problem := address_problem(config):
            return problem
        service = service_of(config)
        if needs_key(config) and (secrets is None or not secrets.get(service.secret)):
            return f"{service.label} API key not set"
        if not voice_map(config.get("voices")):
            return "No Fish voice yet"
        return None

    def _prepare(self, request: SpeechRequest) -> dict[str, Any]:
        """The HTTP request for *request*, as httpx keywords. Raises when it can't be sent."""
        if problem := address_problem(self.config):
            raise AdapterError(f"{self.label}: {problem}.")
        key = self._key()
        if needs_key(self.config) and not key:
            raise AdapterError(f"{self.label}: {self._service.label} API key not set.")
        model = self._model(request)
        if not offers(self._service, model):
            raise AdapterError(f"{self.label}: {self._service.label} has no model '{model}'.")
        text = self._input(request)
        if not text:
            raise AdapterError(f"{self.label}: nothing to say.")
        take = Take(
            model=model,
            text=text,
            voice=self._voice_id(request),
            response_format=_format(self.config),
            speed=_speed(request.pace),
            latency=latency_of(self.config),
        )
        url, heads, body = request_parts(self.config, key, take)
        self._check_limit(request)
        return {"url": url, "headers": heads, "json": body}

    def synthesize(self, request: SpeechRequest) -> SynthesisResult:
        sent = self._prepare(request)
        _styles, dropped_style = self.resolve_styles(request.styles)
        _pace, dropped_pace = self.resolve_pace(request.pace)
        dropped = dropped_style | dropped_pace
        try:
            response = self._http().post(**sent)
        except httpx.TimeoutException as e:
            raise AdapterError(f"{self.label}: request timed out.") from e
        except httpx.HTTPError as e:
            raise AdapterError(f"{self.label}: network error.") from e
        check_response(self.label, self._service, response)
        self._count(request)
        clip = self._clip(response)
        self._after_take(response)
        return SynthesisResult(clip, dropped, spans_from_texts([request.text]))

    def open_stream(self, request: SpeechRequest) -> SynthesisStream | None:
        if _format(self.config) != "pcm":
            return None
        sent = self._prepare(request)
        _styles, dropped_style = self.resolve_styles(request.styles)
        _pace, dropped_pace = self.resolve_pace(request.pace)
        dropped = dropped_style | dropped_pace
        duration = max(0.2, _SECONDS_PER_CHAR * len(request.text))
        try:
            stream = self._http().stream("POST", **sent)
            response = stream.__enter__()
        except httpx.TimeoutException as e:
            raise AdapterError(f"{self.label}: request timed out.") from e
        except httpx.HTTPError as e:
            raise AdapterError(f"{self.label}: network error.") from e
        try:
            check_response(self.label, self._service, response)
            self._count(request)
            kind = (response.headers.get("content-type") or "").lower()
            if "mpeg" in kind:
                return self._mp3_stream(stream, response, duration, dropped)
            rate = pcm_rate(kind, fallback=PCM_RATE)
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
                self._after_take(response)
            finally:
                stream.__exit__(None, None, None)

        return SynthesisStream(rate, duration, dropped, chunks())

    def _mp3_stream(
        self,
        stream: Any,
        response: httpx.Response,
        duration: float,
        dropped: frozenset[str],
    ) -> SynthesisStream:
        """Play an MP3 reply on the stream path from the request already sent."""
        try:
            data = response.read()
        except httpx.HTTPError as e:
            raise AdapterError(f"{self.label}: network error.") from e
        finally:
            stream.__exit__(None, None, None)
        clip = _mp3_clip(data, self.label)

        def chunks() -> Iterator[np.ndarray]:
            yield clip.samples
            self._after_take(response)

        return SynthesisStream(clip.sample_rate, duration, dropped, chunks())

    def _clip(self, response: httpx.Response) -> AudioClip:
        kind = (response.headers.get("content-type") or "").lower()
        data = response.content
        if not data:
            raise AdapterError(f"{self.label}: empty audio response.")
        if "mpeg" in kind or _format(self.config) == "mp3":
            return _mp3_clip(data, self.label)
        rate = pcm_rate(kind, fallback=PCM_RATE)
        return clip_from_pcm(data, rate, pcm_channels(kind))

    def _after_take(self, response: httpx.Response) -> None:
        key = self._key()
        if self._service.id != OPENROUTER or not self.config.get("log_cost") or not key:
            return
        generation_id = response.headers.get("x-generation-id") or ""
        threading.Thread(
            target=log_generation_cost,
            args=(self._http(), self._service.url, key, generation_id),
            name="fish-cost",
            daemon=True,
        ).start()

    @property
    def capabilities(self) -> Capabilities:
        return self.capabilities_for(None)

    def capabilities_for(self, model: str | None) -> Capabilities:
        chosen = self._chosen(model)
        paces = (
            StyleInfo("normal", "Normal"),
            StyleInfo("slow", "Slow"),
            StyleInfo("fast", "Fast"),
        )
        if chosen == S3_FREE_MODEL:
            paces = paces[:1]
        models = model_choices(self._service, chosen)
        languages = (LanguageInfo("en", "English"),)
        if takes_directions(chosen):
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
        chosen = self._chosen(model)
        if not takes_directions(chosen):
            return ()
        return speaking_styles(self.config.get("styles"))
