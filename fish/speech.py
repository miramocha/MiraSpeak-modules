"""OpenAI-compatible `/audio/speech` client: PCM decode, stream leftovers, HTTP errors."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
from miraspeak.modules.engine_api import AdapterError, AudioClip, pcm16_to_float32

log = logging.getLogger(__name__)

SPEECH_TIMEOUT = httpx.Timeout(60.0, connect=5.0)
COST_TIMEOUT = httpx.Timeout(10.0, connect=5.0)
COST_LOOKUP_TRIES = 2
FISH_PCM_RATE = 44_100
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
_RATE = re.compile(r"(?:^|;)\s*rate\s*=\s*(\d+)", re.IGNORECASE)
_CHANNELS = re.compile(r"(?:^|;)\s*channels\s*=\s*(\d+)", re.IGNORECASE)


def speech_url(base_url: str) -> str:
    """`/audio/speech` under *base_url*, which may already end in `/v1`."""
    root = base_url.strip().rstrip("/")
    if root.endswith("/audio/speech"):
        return root
    return f"{root}/audio/speech"


def generation_url(base_url: str) -> str:
    """OpenRouter generation lookup next to the speech root."""
    root = base_url.strip().rstrip("/")
    if root.endswith("/audio/speech"):
        root = root[: -len("/audio/speech")]
    return f"{root}/generation"


def is_loopback_url(url: str) -> bool:
    """True when *url* points at localhost."""
    host = (urlsplit(url.strip()).hostname or "").lower()
    return host in _LOOPBACK


def pcm_rate(content_type: str, *, fallback: int) -> int:
    """Sample rate from `audio/pcm;rate=44100`, or *fallback*."""
    match = _RATE.search(content_type or "")
    if match is None:
        return fallback
    rate = int(match.group(1))
    return rate if rate > 0 else fallback


def pcm_channels(content_type: str) -> int:
    """Channel count from Content-Type, or 1."""
    match = _CHANNELS.search(content_type or "")
    if match is None:
        return 1
    count = int(match.group(1))
    return count if count > 0 else 1


def error_for(label: str, status: int) -> AdapterError:
    """A line error for an HTTP status from the speech endpoint."""
    if status == 401:
        return AdapterError(f"{label}: key was rejected.", status=status)
    if status == 402:
        return AdapterError(f"{label}: insufficient credits.", status=status)
    if status == 429:
        return AdapterError(f"{label}: rate limited, try again.", status=status)
    return AdapterError(f"{label}: request failed ({status}).", status=status)


def raise_for_status(label: str, response: httpx.Response) -> None:
    """Raise AdapterError when *response* is not a success."""
    if response.status_code >= 400:
        raise error_for(label, response.status_code)


def headers(key: str | None) -> dict[str, str]:
    """JSON speech headers. Authorization is omitted when *key* is empty."""
    out = {"Content-Type": "application/json"}
    if key:
        out["Authorization"] = f"Bearer {key}"
    return out


def payload(
    *,
    model: str,
    text: str,
    voice: str,
    response_format: str,
    speed: float,
) -> dict[str, Any]:
    """Speech body. Empty model or voice is left out."""
    body: dict[str, Any] = {
        "input": text,
        "response_format": response_format,
        "speed": speed,
    }
    if model:
        body["model"] = model
    if voice:
        body["voice"] = voice
    return body


def clip_from_pcm(data: bytes, sample_rate: int, channels: int = 1) -> AudioClip:
    """PCM16 little-endian bytes → mono float clip."""
    if len(data) < 2:
        raise AdapterError("Speech audio was too short.")
    samples = pcm16_to_float32(data[: len(data) - (len(data) % 2)])
    if channels > 1:
        usable = samples.size - (samples.size % channels)
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)
    if samples.size == 0 or sample_rate <= 0:
        raise AdapterError("Speech audio could not be played.")
    return AudioClip(samples.astype(np.float32), sample_rate)


class PcmDecoder:
    """Turns a PCM byte stream into float chunks, holding a leftover odd byte."""

    def __init__(self, sample_rate: int, channels: int = 1) -> None:
        self.sample_rate = sample_rate
        self.channels = max(1, channels)
        self._hold = b""

    def push(self, data: bytes) -> np.ndarray:
        """Float samples from *data*, keeping any incomplete frame for the next push."""
        buf = self._hold + data
        frame = 2 * self.channels
        usable = len(buf) - (len(buf) % frame)
        self._hold = buf[usable:]
        if usable <= 0:
            return np.zeros(0, dtype=np.float32)
        samples = pcm16_to_float32(buf[:usable])
        if self.channels > 1:
            samples = samples.reshape(-1, self.channels).mean(axis=1)
        return samples.astype(np.float32)

    def finish(self) -> None:
        """Drop a trailing incomplete frame at the end of the take."""
        self._hold = b""


def iter_pcm(response: httpx.Response, decoder: PcmDecoder) -> Iterator[np.ndarray]:
    """Yield decoded PCM chunks from a streaming response."""
    try:
        for chunk in response.iter_bytes():
            samples = decoder.push(chunk)
            if samples.size:
                yield samples
    except httpx.HTTPError as e:
        raise AdapterError("Speech stream broke off.") from e
    decoder.finish()


def log_generation_cost(client: httpx.Client, base_url: str, key: str, generation_id: str) -> None:
    """Log OpenRouter `total_cost` for *generation_id*. Failures stay in the log."""
    if not generation_id or not key:
        return
    try:
        for attempt in range(COST_LOOKUP_TRIES):
            response = client.get(
                generation_url(base_url),
                params={"id": generation_id},
                headers={"Authorization": f"Bearer {key}"},
                timeout=COST_TIMEOUT,
            )
            if response.status_code == 404 and attempt + 1 < COST_LOOKUP_TRIES:
                time.sleep(1.0)
                continue
            if response.status_code >= 400:
                log.info("OpenRouter cost lookup failed (%s)", response.status_code)
                return
            data = response.json()
            cost = data.get("data", {}).get("total_cost") if isinstance(data, dict) else None
            if cost is not None:
                log.info("OpenRouter generation %s cost %s", generation_id, cost)
            return
    except (httpx.HTTPError, ValueError, TypeError):
        log.info("OpenRouter cost lookup failed", exc_info=True)
