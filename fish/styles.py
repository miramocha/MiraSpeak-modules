"""Style ids, default directions, and the text sent to the speech endpoint."""

from __future__ import annotations

import re
from collections.abc import Mapping

from miraspeak.modules.engine_api import (
    MARKER_KIND_STYLE,
    MarkerInfo,
    SpeakingStyle,
    SpeechRequest,
    StyleInfo,
)

NORMAL = "normal"
DRAMA_MODEL = "fish-audio/drama-3"
S3_MODEL = "fish-audio/s3-pro"
S3_FREE_MODEL = "fish-audio/s3-pro-free"

# Fold ids CetiMind and the Emotion module already know, plus one manual extra.
STARTER_STYLES: tuple[tuple[str, str, str], ...] = (
    ("happy", "Happy", "cheerful"),
    ("sad", "Sad", "sad"),
    ("angry", "Angry", "angry"),
    ("excited", "Excited", "excited"),
    ("whispering", "Whispering", "whispering"),
    ("sympathetic", "Sympathetic", "sympathetic"),
    ("amused", "Amused", "amused"),
    ("teasing", "Teasing", "playful, teasing, cheeky"),
)

SPEAKING_STYLES: tuple[SpeakingStyle, ...] = (
    SpeakingStyle(NORMAL, "Ordinary talk, no special delivery."),
    SpeakingStyle("happy", "Pleased or cheerful."),
    SpeakingStyle("sad", "Down or grieving."),
    SpeakingStyle("angry", "Mad or sharp."),
    SpeakingStyle("excited", "Eager or worked up."),
    SpeakingStyle("whispering", "Quiet, close, or secretive."),
    SpeakingStyle("sympathetic", "Warm and caring."),
    SpeakingStyle("amused", "Finding something funny."),
)

_TOKEN = re.compile(r"\[([^\[\]]*)\]")
# A direction in a line. A link, [text](url), and a bracket without a letter are not directions.
_DIRECTION = re.compile(r"\[([^\[\]]*[^\W\d_][^\[\]]*)\](?!\()")
_STYLE_ID = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_SPACES = re.compile(r"\s+")
# A cue that is heard at one spot, such as [small laugh], and says nothing about the words after it.
_SOUND = re.compile(
    r"\b(?:laugh(?:s|ing|ter)?|chuckl(?:e|es|ing)|giggl(?:e|es|ing)|sigh(?:s|ing)?|breaths?|inhales?"
    r"|exhales?|gasp(?:s|ing)?|sob(?:s|bing)?|sniff(?:s|les?|ling)?|cough(?:s|ing)?|yawn(?:s|ing)?"
    r"|groan(?:s|ing)?|gulps?|hums?|clears? throat|clearing throat|pause|break)$"
    r"|^(?:pause|break)\b"
)
_SOUND_WORDS = 3


# The voices a new install starts with: name → Fish voice id.
DEFAULT_VOICES = {
    "Sultry Confidante": "93b713ce8b9c4509a11334da8a6b5d44",
    "Cute anime girl": "1df12c4bb692423283fde2bdc7f84093",
    "Anime": "ba0b46292c6243afb5c722b5e81fb752",
    "Anime Girl Voice": "7e63bf5f79cc40b58383a1eae28f71c4",
    "Confident Baddie": "e0c73858fa624dec8c2b84d4df6f126d",
    "Sarcastic Goth Girl": "c7f5d81e463a4e55b0d14511d224e346",
    "Confident AI Friend": "722bf9d27e6e472692ee07d5b884e976",
}


def is_drama_model(model: str) -> bool:
    """True for Drama 3, under any id."""
    return "drama" in model.strip().lower()


def takes_directions(model: str) -> bool:
    """True when *model* acts out `[…]` directions: Drama 3 and S3 Pro."""
    return is_drama_model(model) or "s3-pro" in model.strip().lower()


def default_style_table() -> dict[str, dict[str, str]]:
    """Starter style id → label and direction."""
    return {
        style_id: {"label": label, "direction": direction}
        for style_id, label, direction in STARTER_STYLES
    }


def style_id_ok(style_id: str) -> bool:
    """True when *style_id* can be a catalog id."""
    return bool(_STYLE_ID.fullmatch(style_id)) and style_id != NORMAL


def has_brackets(direction: str) -> bool:
    """True when *direction* holds a bracket, which would end the token it is sent in."""
    return "[" in direction or "]" in direction


def style_rows(table: object) -> dict[str, dict[str, str]]:
    """Valid style rows from settings. Bad rows are dropped."""
    if not isinstance(table, dict):
        return default_style_table()
    rows: dict[str, dict[str, str]] = {}
    for raw_id, raw in table.items():
        style_id = str(raw_id).strip().lower()
        if not style_id_ok(style_id) or not isinstance(raw, dict):
            continue
        label = str(raw.get("label") or style_id).strip() or style_id
        direction = str(raw.get("direction") or "").strip()
        if not direction or has_brackets(direction):
            continue
        rows[style_id] = {"label": label, "direction": direction}
    return rows


def chip_styles(table: object) -> tuple[StyleInfo, ...]:
    """Voice-bar chips: normal, then each catalog style."""
    rows = style_rows(table)
    chips = [StyleInfo(NORMAL, "Normal")]
    chips.extend(StyleInfo(style_id, row["label"]) for style_id, row in rows.items())
    return tuple(chips)


def inline_markers(table: object) -> tuple[MarkerInfo, ...]:
    """Composer `[id]` catalog for a model that takes directions."""
    rows = style_rows(table)
    return tuple(
        MarkerInfo(style_id, row["label"], MARKER_KIND_STYLE) for style_id, row in rows.items()
    )


def speaking_styles(table: object) -> tuple[SpeakingStyle, ...]:
    """Agent styles: the starter set, plus custom ids with their labels."""
    rows = style_rows(table)
    known = {item.id for item in SPEAKING_STYLES}
    extra = tuple(
        SpeakingStyle(style_id, row["label"])
        for style_id, row in rows.items()
        if style_id not in known
    )
    listed = tuple(item for item in SPEAKING_STYLES if item.id == NORMAL or item.id in rows)
    return listed + extra


def direction_for(
    style_id: str,
    table: object,
    overrides: object,
    persona_id: str,
) -> str:
    """Direction text for *style_id*. A persona override wins when it is set."""
    rows = style_rows(table)
    row = rows.get(style_id)
    text = row["direction"] if row is not None else ""
    if persona_id and isinstance(overrides, dict):
        persona = overrides.get(persona_id)
        if isinstance(persona, dict):
            custom = str(persona.get(style_id) or "").strip()
            if custom:
                return custom
    return text


def base_rows(raw: object) -> dict[str, str]:
    """persona id → base direction. The empty id is everyone's. Bad rows are dropped."""
    if not isinstance(raw, Mapping):
        return {}
    rows = {str(key).strip(): str(text).strip(" ,.") for key, text in raw.items()}
    return {key: text for key, text in rows.items() if text and not has_brackets(text)}


def base_for(raw: object, persona_id: str) -> str:
    """The direction that joins every line of *persona_id*. Its own wins over everyone's."""
    rows = base_rows(raw)
    return rows.get(persona_id) or rows.get("", "")


def directed_input(
    request: SpeechRequest,
    table: object,
    overrides: object,
    base: str = "",
) -> str:
    """Text for a model that takes directions: a typed direction, else the chosen style.

    A sound at the start is not a direction, so the style goes in front of it. *base* joins each
    direction, and leads a line that has none.
    """
    text = _styled(request, table, overrides)
    if not base or not text:
        return text
    lead = _leading_token(text)
    joined = _with_base(text, base)
    return joined if lead and not _is_sound(lead) else f"[{base}] {joined}"


def _with_base(text: str, base: str) -> str:
    """*base* in front of each direction that is not a sound. Directions in a row take it once."""

    def join(match: re.Match[str]) -> str:
        words = match.group(1).strip()
        if _is_sound(words.lower()) or text[: match.start()].rstrip().endswith("]"):
            return match.group(0)
        return f"[{base}, {words}]"

    return _DIRECTION.sub(join, text)


def _styled(request: SpeechRequest, table: object, overrides: object) -> str:
    text = request.text.strip()
    if not text:
        return ""
    rows = style_rows(table)
    text = _map_style_markers(text, rows, table, overrides, request.persona_id)
    if not text:
        return ""
    lead = _leading_token(text)
    if lead and not _is_sound(lead):
        return text
    style = request.primary_style
    if style and style != NORMAL:
        direction = direction_for(style, table, overrides, request.persona_id)
        if direction:
            return f"[{direction}] {text}"
    return text


def plain_input(text: str) -> str:
    """Text for any other model: drop every `[…]` token."""
    return _TOKEN.sub("", text).strip()


def bill_bytes(text: str) -> int:
    """UTF-8 size of the final speech `input`."""
    return len(text.encode("utf-8"))


def _map_style_markers(
    text: str,
    rows: dict[str, dict[str, str]],
    table: object,
    overrides: object,
    persona_id: str,
) -> str:
    """Rewrite catalog `[id]` tokens to direction text and drop `[normal]`."""

    def replace(match: re.Match[str]) -> str:
        token = match.group(1).strip().lower()
        if token == NORMAL:
            return ""
        if token not in rows:
            return match.group(0)
        direction = direction_for(token, table, overrides, persona_id)
        return f"[{direction}]" if direction else ""

    return _SPACES.sub(" ", _TOKEN.sub(replace, text)).strip()


def _is_sound(token: str) -> bool:
    return len(token.split()) <= _SOUND_WORDS and _SOUND.search(token) is not None


def _leading_token(text: str) -> str:
    match = _TOKEN.match(text)
    if match is None:
        return ""
    return match.group(1).strip().lower()


def override_rows(raw: object) -> dict[str, dict[str, str]]:
    """persona id → style id → direction. Bad rows are dropped."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, str]] = {}
    for persona_id, styles in raw.items():
        if not isinstance(styles, dict):
            continue
        kept = {
            str(style_id).strip().lower(): str(direction).strip()
            for style_id, direction in styles.items()
            if str(style_id).strip() and str(direction).strip() and not has_brackets(str(direction))
        }
        if kept:
            out[str(persona_id)] = kept
    return out


def voice_map(raw: object) -> dict[str, str]:
    """Speak alias → Fish voice id."""
    if not isinstance(raw, Mapping):
        return {}
    return {
        str(alias).strip(): str(voice).strip()
        for alias, voice in raw.items()
        if str(alias).strip() and str(voice).strip()
    }
