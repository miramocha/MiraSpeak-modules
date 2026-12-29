"""Fish Voice: one speech engine with an OpenAI-compatible endpoint and Drama directions."""

from __future__ import annotations

from miraspeak.modules.api import Module, ModuleContext, ModuleError, ui

from .engine import (
    API_KEY,
    DEFAULT_FORMAT,
    DEFAULT_URL,
    DRAMA_MODEL,
    ENGINE_ID,
    FORMATS,
    S3_MODEL,
    FishAdapter,
    model_choices,
)
from .styles import (
    default_style_table,
    override_rows,
    style_id_ok,
    style_rows,
    voice_map,
)

REMOVE_VOICE = "Remove voice"
REMOVE_STYLE = "Remove style"
REMOVE_OVERRIDE = "Remove override"
SAVE_STYLE = "Save style"
SAVE_OVERRIDE = "Save override"
ADD_VOICE = "Add voice"
TEST = "Test line"


class FishModule(Module):
    def __init__(self) -> None:
        self.ctx: ModuleContext | None = None
        self._style_id = ""
        self._voice_alias = ""

    def engines(self):
        return [FishAdapter]

    def page(self) -> ui.Page:
        return ui.Page(sections=(*_fish_sections(), _try_section()))

    def on_start(self, ctx: ModuleContext) -> None:
        self.ctx = ctx
        self._sync()

    def on_voices_changed(self) -> None:
        self._sync()

    def on_action(self, action: str, row: int | None = None) -> None:
        if action == ADD_VOICE:
            self._add_voice()
        elif action == SAVE_STYLE:
            self._save_style()
        elif action == SAVE_OVERRIDE:
            self._save_override()
        elif action == TEST:
            self._test()
        elif action == "pick_style" and row is not None:
            self._pick_style(row)
        elif action == "pick_voice" and row is not None:
            self._pick_voice(row)
        elif action == REMOVE_VOICE and row is not None:
            self._remove_voice(row)
        elif action == REMOVE_STYLE and row is not None:
            self._remove_style(row)
        elif action == REMOVE_OVERRIDE and row is not None:
            self._remove_override(row)

    def on_value(self, key: str, value: object) -> None:
        if key == "base_url":
            self._save(base_url=str(value).strip())
        elif key in {"model", "custom_model"}:
            model = str(value).strip()
            if model:
                self._save(model=model)
        elif key == "response_format" and str(value) in FORMATS:
            self._save(response_format=str(value))
        elif key == "log_cost":
            self._save(log_cost=bool(value))
        elif key in {"persona", "persona_style"}:
            self._show_override_fields()

    @property
    def _ctx(self) -> ModuleContext:
        assert self.ctx is not None
        return self.ctx

    def _table(self) -> dict[str, object] | None:
        try:
            return self._ctx.engine_config(ENGINE_ID)
        except ModuleError:
            return None

    def _save(self, **fields: object) -> None:
        try:
            self._ctx.set_engine_config(ENGINE_ID, **fields)
        except ModuleError as e:
            self._status(str(e), ui.TONE_WARNING)
            return
        self._sync()

    def _status(self, text: str, tone: str = ui.TONE_NEUTRAL) -> None:
        self._ctx.ui.set_status("status", text, tone)

    def _sync(self) -> None:
        if self.ctx is None:
            return
        table = self._table()
        if table is None:
            return
        model = str(table.get("model") or DRAMA_MODEL).strip() or DRAMA_MODEL
        self._ctx.ui.set("base_url", str(table.get("base_url") or DEFAULT_URL))
        self._ctx.ui.set_options("model", [(item.id, item.label) for item in model_choices(model)])
        self._ctx.ui.set("model", model)
        known = {item.id for item in model_choices("")}
        self._ctx.ui.set("custom_model", "" if model in known else model)
        self._ctx.ui.set("response_format", str(table.get("response_format") or DEFAULT_FORMAT))
        self._ctx.ui.set("log_cost", bool(table.get("log_cost")))
        voices = voice_map(table.get("voices"))
        self._ctx.ui.set_rows("voices", [f"{alias} · {voice}" for alias, voice in voices.items()])
        raw_styles = table.get("styles")
        styles = style_rows(default_style_table() if raw_styles is None else raw_styles)
        self._ctx.ui.set_rows(
            "styles",
            [
                f"{row['label']} · {style_id} · {row['direction']}"
                for style_id, row in styles.items()
            ],
        )
        self._fill_personas(styles)
        self._show_overrides(table)

    def _fill_personas(self, styles: dict[str, dict[str, str]]) -> None:
        try:
            people = self._ctx.engine_personas()
        except ModuleError:
            people = ()
        self._ctx.ui.set_options(
            "persona", [(person.id, person.name) for person in people if not person.vacant]
        )
        self._ctx.ui.set_options(
            "persona_style", [(style_id, row["label"]) for style_id, row in styles.items()]
        )

    def _show_overrides(self, table: dict[str, object]) -> None:
        rows = []
        for persona_id, styles in override_rows(table.get("persona_directions")).items():
            for style_id, direction in styles.items():
                rows.append(f"{persona_id} · {style_id} · {direction}")
        self._ctx.ui.set_rows("overrides", rows)
        self._show_override_fields()

    def _show_override_fields(self) -> None:
        table = self._table() or {}
        persona = str(self._ctx.values.get("persona") or "")
        style = str(self._ctx.values.get("persona_style") or "")
        current = override_rows(table.get("persona_directions")).get(persona, {}).get(style, "")
        self._ctx.ui.set("persona_direction", current)

    def _add_voice(self) -> None:
        alias = str(self._ctx.values.get("voice_alias") or "").strip()
        voice = str(self._ctx.values.get("voice_id") or "").strip()
        if not alias or not voice:
            self._status("Enter an alias and a voice id.", ui.TONE_WARNING)
            return
        table = self._table()
        if table is None:
            self._status("MiraSpeak has not added the engine yet.", ui.TONE_WARNING)
            return
        voices = voice_map(table.get("voices"))
        voices[alias] = voice
        try:
            self._ctx.set_engine_config(ENGINE_ID, voices=voices)
        except ModuleError as e:
            self._status(str(e), ui.TONE_WARNING)
            return
        self._status(f"Saved {alias}.")
        self._sync()

    def _save_style(self) -> None:
        style_id = str(self._ctx.values.get("style_id") or "").strip().lower()
        label = str(self._ctx.values.get("style_label") or "").strip() or style_id
        direction = str(self._ctx.values.get("style_direction") or "").strip()
        if not style_id_ok(style_id) or not direction:
            self._status("Enter a style id and a direction.", ui.TONE_WARNING)
            return
        if "[" in direction or "]" in direction:
            self._status("A direction cannot contain brackets.", ui.TONE_WARNING)
            return
        table = self._table()
        if table is None:
            return
        styles = style_rows(table.get("styles"))
        styles[style_id] = {"label": label, "direction": direction}
        self._save(styles=styles)
        self._status(f"Saved {label}.")

    def _save_override(self) -> None:
        persona = str(self._ctx.values.get("persona") or "").strip()
        style = str(self._ctx.values.get("persona_style") or "").strip()
        direction = str(self._ctx.values.get("persona_direction") or "").strip()
        if not persona or not style or not direction:
            self._status("Pick a persona and a style, then enter a direction.", ui.TONE_WARNING)
            return
        if "[" in direction or "]" in direction:
            self._status("A direction cannot contain brackets.", ui.TONE_WARNING)
            return
        table = self._table()
        if table is None:
            return
        overrides = override_rows(table.get("persona_directions"))
        overrides.setdefault(persona, {})[style] = direction
        self._save(persona_directions=overrides)
        self._status("Saved the persona direction.")

    def _pick_style(self, row: int) -> None:
        table = self._table() or {}
        styles = list(style_rows(table.get("styles")).items())
        if not 0 <= row < len(styles):
            return
        style_id, info = styles[row]
        self._style_id = style_id
        self._ctx.ui.set("style_id", style_id)
        self._ctx.ui.set("style_label", info["label"])
        self._ctx.ui.set("style_direction", info["direction"])

    def _pick_voice(self, row: int) -> None:
        table = self._table() or {}
        voices = list(voice_map(table.get("voices")).items())
        if not 0 <= row < len(voices):
            return
        alias, voice = voices[row]
        self._voice_alias = alias
        self._ctx.ui.set("voice_alias", alias)
        self._ctx.ui.set("voice_id", voice)

    def _remove_voice(self, row: int) -> None:
        table = self._table() or {}
        voices = list(voice_map(table.get("voices")).items())
        if 0 <= row < len(voices):
            self._drop_voice(voices, row)

    def _remove_style(self, row: int) -> None:
        table = self._table() or {}
        styles = list(style_rows(table.get("styles")).items())
        if 0 <= row < len(styles):
            self._drop_style(styles, row)

    def _remove_override(self, row: int) -> None:
        table = self._table() or {}
        overrides = [
            (persona_id, style_id)
            for persona_id, mapped in override_rows(table.get("persona_directions")).items()
            for style_id in mapped
        ]
        if 0 <= row < len(overrides):
            self._drop_override(overrides, row)

    def _drop_voice(self, voices: list[tuple[str, str]], row: int) -> None:
        alias = voices[row][0]
        kept = {name: voice for name, voice in voices if name != alias}
        try:
            self._ctx.set_engine_config(ENGINE_ID, voices=kept)
        except ModuleError as e:
            self._status(str(e), ui.TONE_WARNING)
            return
        self._voice_alias = ""
        self._status(f"Removed {alias}.")
        self._sync()

    def _drop_style(self, styles: list[tuple[str, dict[str, str]]], row: int) -> None:
        style_id = styles[row][0]
        kept = {key: value for key, value in styles if key != style_id}
        self._save(styles=kept)
        self._style_id = ""
        self._status(f"Removed {style_id}.")

    def _drop_override(self, overrides: list[tuple[str, str]], row: int) -> None:
        persona_id, style_id = overrides[row]
        table = self._table() or {}
        kept = override_rows(table.get("persona_directions"))
        kept.get(persona_id, {}).pop(style_id, None)
        if persona_id in kept and not kept[persona_id]:
            kept.pop(persona_id)
        self._save(persona_directions=kept)
        self._status("Removed the persona direction.")

    def _test(self) -> None:
        try:
            self._ctx.speak("This is a test of the Fish Voice.")
        except ModuleError as e:
            self._status(str(e), ui.TONE_WARNING)
            return
        self._status("Speaking a test line.")


def _fish_sections() -> tuple[ui.Section, ...]:
    return (
        ui.Section(
            "Endpoint",
            (
                ui.Text(
                    "base_url",
                    "Base URL",
                    default=DEFAULT_URL,
                    placeholder="https://openrouter.ai/api/v1",
                    mono=True,
                ),
                ui.Secret(API_KEY, "API key"),
                ui.Choice(
                    "model",
                    "Model",
                    options=(
                        (S3_MODEL, "Fish S3 Pro"),
                        (DRAMA_MODEL, "Fish Drama 3"),
                    ),
                    default=DRAMA_MODEL,
                ),
                ui.Text(
                    "custom_model",
                    "Custom model",
                    placeholder="Provider model id",
                    mono=True,
                ),
                ui.Choice(
                    "response_format",
                    "Audio format",
                    options=(("pcm", "PCM"), ("mp3", "MP3")),
                    default=DEFAULT_FORMAT,
                ),
                ui.Toggle("log_cost", "Log request cost"),
            ),
        ),
        ui.Section(
            "Voices",
            (
                ui.Text("voice_alias", "Alias", placeholder="natsuki"),
                ui.Text(
                    "voice_id",
                    "Voice id",
                    placeholder="Fish voice id",
                    mono=True,
                ),
                ui.Button(ADD_VOICE, "Add voice"),
                ui.Rows(
                    "voices",
                    "Voices",
                    row_actions=(REMOVE_VOICE,),
                    click="pick_voice",
                ),
            ),
        ),
        ui.Section(
            "Drama directions",
            (
                ui.Rows(
                    "styles",
                    "Styles",
                    row_actions=(REMOVE_STYLE,),
                    click="pick_style",
                ),
                ui.Text("style_id", "Style id", placeholder="teasing"),
                ui.Text("style_label", "Label", placeholder="Teasing"),
                ui.Text(
                    "style_direction",
                    "Direction",
                    placeholder="playful, teasing, cheeky",
                ),
                ui.Button(SAVE_STYLE, "Save style"),
            ),
        ),
        ui.Section(
            "Persona directions",
            (
                ui.Choice("persona", "Persona"),
                ui.Choice("persona_style", "Style"),
                ui.Text("persona_direction", "Direction"),
                ui.Button(SAVE_OVERRIDE, "Save override"),
                ui.Rows(
                    "overrides",
                    "Overrides",
                    row_actions=(REMOVE_OVERRIDE,),
                ),
            ),
        ),
    )


def _try_section() -> ui.Section:
    return ui.Section(
        "Try",
        (
            ui.Button(TEST, "Test line", speaks=True),
            ui.Status("status"),
        ),
    )
