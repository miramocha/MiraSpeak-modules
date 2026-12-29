"""Fish Audio engine: an MP3 reply on the stream path is one request and one count."""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path
from types import ModuleType

import httpx
import numpy as np
from miraspeak.core.tags import SpeechRequest
from pedalboard.io import AudioFile

ROOT = Path(__file__).resolve().parents[1] / "fish"


def _load_engine() -> ModuleType:
    pkg_name = "fish_module_pkg"
    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(ROOT)]  # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg
    for part in ("styles", "speech", "services", "engine"):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{part}", ROOT / f"{part}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        setattr(pkg, part, module)
    return sys.modules[f"{pkg_name}.engine"]


engine = _load_engine()


class _Secrets:
    def get(self, name: str) -> str | None:
        return "secret" if name == "fish_audio_key" else None


class _Meter:
    def __init__(self) -> None:
        self.counted: list[int] = []

    def ensure_allowed(self, n: int, *, engine_label: str | None = None) -> None:
        return

    def record(self, n: int) -> None:
        self.counted.append(n)


def _mp3_bytes() -> bytes:
    samples = np.zeros((1, 4410), dtype=np.float32)
    buf = io.BytesIO()
    with AudioFile(buf, "w", 44_100, 1, format="mp3") as audio:
        audio.write(samples)
    data = buf.getvalue()
    assert data
    return data


def test_an_mp3_stream_reply_is_one_request_and_one_count():
    meter = _Meter()
    adapter = engine.FishAdapter(
        {"voices": {"natsuki": "voice-1"}, "model": engine.S3_MODEL, "response_format": "pcm"},
        _Secrets(),
    )
    adapter.attach_usage(meter)
    sent: list[httpx.Request] = []
    body = _mp3_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, content=body, headers={"content-type": "audio/mpeg"})

    adapter._client = httpx.Client(transport=httpx.MockTransport(handler))
    request = SpeechRequest(1, "Hello.", ("normal",), "natsuki", model=engine.S3_MODEL)
    stream = adapter.open_stream(request)
    assert stream is not None
    samples = sum(chunk.size for chunk in stream.chunks)
    assert samples > 0
    # A returned stream is the take MiraSpeak plays, so the line stays one request.
    assert len(sent) == 1
    assert meter.counted == [adapter.bill_chars(request)]
    adapter.close()


def test_pcm_format_mp3_setting_does_not_open_a_stream():
    adapter = engine.FishAdapter(
        {"voices": {"natsuki": "voice-1"}, "model": engine.S3_MODEL, "response_format": "mp3"},
        _Secrets(),
    )
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, content=_mp3_bytes(), headers={"content-type": "audio/mpeg"})

    adapter._client = httpx.Client(transport=httpx.MockTransport(handler))
    request = SpeechRequest(1, "Hello.", ("normal",), "natsuki", model=engine.S3_MODEL)
    assert adapter.open_stream(request) is None
    assert sent == []
    adapter.close()
