"""The services the Fish Audio engine can speak through, and the request each one takes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import httpx
from miraspeak.modules.engine_api import AdapterError, webhook_url_allowed

from .speech import headers, is_loopback_url, payload, raise_for_status, speech_url
from .styles import DRAMA_MODEL, S3_FREE_MODEL, S3_MODEL, is_drama_model

FISH_AUDIO = "fish_audio"
OPENROUTER = "openrouter"
OTHER = "other"

LATENCIES = ("normal", "balanced", "low")
DEFAULT_LATENCY = "balanced"
PCM_RATE = 44_100
_FISH_PREFIX = "fish-audio/"
_NO_VOICE = "reference not found"


@dataclass(frozen=True)
class Service:
    """Where speech requests go. Each service has its own saved key."""

    id: str
    label: str
    secret: str
    url: str
    models: tuple[str, ...]
    custom_models: bool


SERVICES = (
    # Fish Audio serves a model id it doesn't know as S3 Pro and bills it, so no custom ids.
    Service(
        FISH_AUDIO,
        "Fish Audio",
        "fish_audio_key",
        "https://api.fish.audio/v1/tts",
        (DRAMA_MODEL, S3_MODEL, S3_FREE_MODEL),
        custom_models=False,
    ),
    Service(
        OPENROUTER,
        "OpenRouter",
        "openrouter_key",
        "https://openrouter.ai/api/v1",
        (DRAMA_MODEL, S3_MODEL),
        custom_models=True,
    ),
    Service(OTHER, "Other server", "other_key", "", (DRAMA_MODEL, S3_MODEL), custom_models=True),
)
_BY_ID = {service.id: service for service in SERVICES}


@dataclass(frozen=True)
class Take:
    """One line, ready to send."""

    model: str
    text: str
    voice: str
    response_format: str
    speed: float
    latency: str


def service_of(config: Mapping[str, Any]) -> Service:
    """The picked service. Fish Audio when none is."""
    return _BY_ID.get(str(config.get("service") or ""), _BY_ID[FISH_AUDIO])


def address(config: Mapping[str, Any]) -> str:
    """The service's URL, or the typed address of another server."""
    service = service_of(config)
    return service.url or str(config.get("base_url") or "").strip()


def needs_key(config: Mapping[str, Any]) -> bool:
    """False for a server on this PC."""
    return not is_loopback_url(address(config))


def address_problem(config: Mapping[str, Any]) -> str:
    """Why the address can't be used, or an empty text."""
    url = address(config)
    if not url:
        return "Enter the server's address"
    return "" if webhook_url_allowed(url) else "Set an https URL, or http to localhost"


def latency_of(config: Mapping[str, Any]) -> str:
    value = str(config.get("latency") or "")
    return value if value in LATENCIES else DEFAULT_LATENCY


def offers(service: Service, model: str) -> bool:
    """True when *service* can speak with *model*."""
    if model in service.models:
        return True
    return service.custom_models and bool(model) and model != S3_FREE_MODEL


def fit_model(service: Service, model: str) -> str:
    """*model*, or the nearest one *service* offers."""
    if offers(service, model):
        return model
    return DRAMA_MODEL if not model or is_drama_model(model) else S3_MODEL


def request_parts(
    config: Mapping[str, Any], key: str | None, take: Take
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """URL, headers, and JSON body for *take*."""
    url = address(config)
    if service_of(config).id != FISH_AUDIO:
        body = payload(
            model=take.model,
            text=take.text,
            voice=take.voice,
            response_format=take.response_format,
            speed=take.speed,
        )
        return speech_url(url), headers(key), body
    body = {
        "text": take.text,
        "reference_id": take.voice,
        "format": take.response_format,
        "sample_rate": PCM_RATE,
        "latency": take.latency,
    }
    # The free model answers 400 to any other speed.
    if take.speed != 1.0 and take.model != S3_FREE_MODEL:
        body["prosody"] = {"speed": take.speed}
    return url, {**headers(key), "model": take.model.removeprefix(_FISH_PREFIX)}, body


def check_response(label: str, service: Service, response: httpx.Response) -> None:
    """Raise AdapterError when *response* is not a success. Reads the body of a refusal."""
    if response.status_code == 402 and service.id == FISH_AUDIO:
        raise AdapterError(
            f"{label}: no Fish Audio API credit left, or the key reached its spend limit.",
            status=402,
        )
    if response.status_code == 400 and service.id == FISH_AUDIO:
        response.read()
        if _NO_VOICE in response.text.lower():
            raise AdapterError(f"{label}: Fish Audio has no voice with that id.", status=400)
    raise_for_status(label, response)
