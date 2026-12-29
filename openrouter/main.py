"""OpenRouter and OpenAI-compatible speech engines, with one settings page."""

from __future__ import annotations

from miraspeak.modules.api import Module, ModuleContext, ModuleError, ui

from .engine import (
    COMPAT_ID,
    COMPAT_KEY,
    DEFAULT_FORMAT,
    DRAMA_MODEL,
    FORMATS,
    OPENROUTER_ID,
    OPENROUTER_KEY,
    S3_MODEL,
    CompatAdapter,
    OpenRouterAdapter,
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
REMOVE_COMPAT = "Remove compatible voice"
SAVE_STYLE = "Save style"
SAVE_OVERRIDE = "Save override"
ADD_VOICE = "Add voice"
TEST = "Test line"


class OpenRouterModule(Module):
    def __init__(self) -> None:
        self.ctx: ModuleContext | None = None
        self._style_id = ""
        self._voice_alias = ""

    def engines(self):
        return [OpenRouterAdapter, CompatAdapter]

    def page(self) -> ui.Page:
        return ui.Page(
            sections=(
                ui.Section(
                    "OpenRouter",
                    (
                        ui.Secret(OPENROUTER_KEY, "OpenRouter key"),
                        ui.Choice(
                            "or_model",
                            "Model",
                            options=((S3_MODEL, "Fish S3 Pro"), (DRAMA_MODEL, "Fish Drama 3")),
                            default=DRAMA_MODEL,
                        ),
                        ui.Choice(
                            "or_format",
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
                ui.Section(
                    "OpenAI-compatible",
                    (
                        ui.Text(
                            "compat_url",
                            "Base URL",
                            default="http://127.0.0.1:8000/v1",
                            mono=True,
                        ),
                        ui.Secret(COMPAT_KEY, "API key"),
                        ui.Text("compat_model", "Model", mono=True),
                        ui.Choice(
                            "compat_format",
                            "Audio format",
                            options=(("pcm", "PCM"), ("mp3", "MP3")),
                            default=DEFAULT_FORMAT,
                        ),
                        ui.Text("compat_alias", "Alias", placeholder="local"),
                        ui.Text("compat_voice", "Voice id", mono=True),
                        ui.Button("add_compat_voice", "Add voice"),
                        ui.Rows(
                            "compat_voices",
                            "Compatible voices",
                            row_actions=(REMOVE_COMPAT,),
                        ),
                    ),
                ),
                ui.Section(
                    "Try",
                    (
                        ui.Button(TEST, "Test line", speaks=True),
                        ui.Status("status"),
                    ),
                ),
            )
        )

    def on_start(self, ctx: ModuleContext) -> None:
        self.ctx = ctx
        self._sync()

    def on_voices_changed(self) -> None:
        self._sync()

    def on_action(self, action: str, row: int | None = None) -> None:
        if action == ADD_VOICE:
            self._add_voice(OPENROUTER_ID, "voice_alias", "voice_id")
        elif action == "add_compat_voice":
            self._add_voice(COMPAT_ID, "compat_alias", "compat_voice")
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
            self._remove_listed(OPENROUTER_ID, "voices", row)
        elif action == REMOVE_STYLE and row is not None:
            self._remove_style(row)
        elif action == REMOVE_OVERRIDE and row is not None:
            self._remove_override(row)
        elif action == REMOVE_COMPAT and row is not None:
            self._remove_listed(COMPAT_ID, "compat", row)

    def on_value(self, key: str, value: object) -> None:
        if key == "or_model":
            self._save(OPENROUTER_ID, model=str(value))
        elif key == "or_format" and str(value) in FORMATS:
            self._save(OPENROUTER_ID, response_format=str(value))
        elif key == "log_cost":
            self._save(OPENROUTER_ID, log_cost=bool(value))
        elif key == "compat_url":
            self._save(COMPAT_ID, base_url=str(value).strip())
        elif key == "compat_model":
            self._save(COMPAT_ID, model=str(value).strip())
        elif key == "compat_format" and str(value) in FORMATS:
            self._save(COMPAT_ID, response_format=str(value))
        elif key in {"persona", "persona_style"}:
            self._show_override_fields()

    @property
    def _ctx(self) -> ModuleContext:
        assert self.ctx is not None
        return self.ctx

    def _table(self, engine_id: str) -> dict[str, object] | None:
        try:
            return self._ctx.engine_config(engine_id)
        except ModuleError:
            return None

    def _save(self, engine_id: str, **fields: object) -> None:
        try:
            self._ctx.set_engine_config(engine_id, **fields)
        except ModuleError as e:
            self._status(str(e), ui.TONE_WARNING)
            return
        self._sync()

    def _status(self, text: str, tone: str = ui.TONE_NEUTRAL) -> None:
        self._ctx.ui.set_status("status", text, tone)

    def _sync(self) -> None:
        if self.ctx is None:
            return
        opened = self._table(OPENROUTER_ID)
        compat = self._table(COMPAT_ID)
        if opened is None:
            return
        self._ctx.ui.set("or_model", str(opened.get("model") or DRAMA_MODEL))
        self._ctx.ui.set("or_format", str(opened.get("response_format") or DEFAULT_FORMAT))
        self._ctx.ui.set("log_cost", bool(opened.get("log_cost")))
        voices = voice_map(opened.get("voices"))
        self._ctx.ui.set_rows("voices", [f"{alias} · {voice}" for alias, voice in voices.items()])
        styles = style_rows(opened.get("styles") or default_style_table())
        self._ctx.ui.set_rows(
            "styles",
            [
                f"{row['label']} · {style_id} · {row['direction']}"
                for style_id, row in styles.items()
            ],
        )
        self._fill_personas(styles)
        self._show_overrides(opened)
        if compat is not None:
            self._ctx.ui.set("compat_url", str(compat.get("base_url") or ""))
            self._ctx.ui.set("compat_model", str(compat.get("model") or ""))
            self._ctx.ui.set("compat_format", str(compat.get("response_format") or DEFAULT_FORMAT))
            listed = voice_map(compat.get("voices"))
            self._ctx.ui.set_rows(
                "compat_voices",
                [f"{alias} · {voice}" for alias, voice in listed.items()],
            )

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
        table = self._table(OPENROUTER_ID) or {}
        persona = str(self._ctx.values.get("persona") or "")
        style = str(self._ctx.values.get("persona_style") or "")
        current = override_rows(table.get("persona_directions")).get(persona, {}).get(style, "")
        if current:
            self._ctx.ui.set("persona_direction", current)

    def _add_voice(self, engine_id: str, alias_key: str, id_key: str) -> None:
        alias = str(self._ctx.values.get(alias_key) or "").strip()
        voice = str(self._ctx.values.get(id_key) or "").strip()
        if not alias or not voice:
            self._status("Enter an alias and a voice id.", ui.TONE_WARNING)
            return
        table = self._table(engine_id)
        if table is None:
            self._status("MiraSpeak has not added the engine yet.", ui.TONE_WARNING)
            return
        voices = voice_map(table.get("voices"))
        voices[alias] = voice
        try:
            self._ctx.set_engine_config(engine_id, voices=voices)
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
        table = self._table(OPENROUTER_ID)
        if table is None:
            return
        styles = style_rows(table.get("styles"))
        styles[style_id] = {"label": label, "direction": direction}
        self._save(OPENROUTER_ID, styles=styles)
        self._status(f"Saved {label}.")

    def _save_override(self) -> None:
        persona = str(self._ctx.values.get("persona") or "").strip()
        style = str(self._ctx.values.get("persona_style") or "").strip()
        direction = str(self._ctx.values.get("persona_direction") or "").strip()
        if not persona or not style or not direction:
            self._status("Pick a persona and a style, then enter a direction.", ui.TONE_WARNING)
            return
        table = self._table(OPENROUTER_ID)
        if table is None:
            return
        overrides = override_rows(table.get("persona_directions"))
        overrides.setdefault(persona, {})[style] = direction
        self._save(OPENROUTER_ID, persona_directions=overrides)
        self._status("Saved the persona direction.")

    def _pick_style(self, row: int) -> None:
        table = self._table(OPENROUTER_ID) or {}
        styles = list(style_rows(table.get("styles")).items())
        if not 0 <= row < len(styles):
            return
        style_id, info = styles[row]
        self._style_id = style_id
        self._ctx.ui.set("style_id", style_id)
        self._ctx.ui.set("style_label", info["label"])
        self._ctx.ui.set("style_direction", info["direction"])

    def _pick_voice(self, row: int) -> None:
        table = self._table(OPENROUTER_ID) or {}
        voices = list(voice_map(table.get("voices")).items())
        if not 0 <= row < len(voices):
            return
        alias, voice = voices[row]
        self._voice_alias = alias
        self._ctx.ui.set("voice_alias", alias)
        self._ctx.ui.set("voice_id", voice)

    def _remove_listed(self, engine_id: str, _kind: str, row: int) -> None:
        table = self._table(engine_id) or {}
        voices = list(voice_map(table.get("voices")).items())
        if 0 <= row < len(voices):
            self._drop_voice(engine_id, voices, row)

    def _remove_style(self, row: int) -> None:
        table = self._table(OPENROUTER_ID) or {}
        styles = list(style_rows(table.get("styles")).items())
        if 0 <= row < len(styles):
            self._drop_style(styles, row)

    def _remove_override(self, row: int) -> None:
        table = self._table(OPENROUTER_ID) or {}
        overrides = [
            (persona_id, style_id)
            for persona_id, mapped in override_rows(table.get("persona_directions")).items()
            for style_id in mapped
        ]
        if 0 <= row < len(overrides):
            self._drop_override(overrides, row)

    def _drop_voice(self, engine_id: str, voices: list[tuple[str, str]], row: int) -> None:
        alias = voices[row][0]
        kept = {name: voice for name, voice in voices if name != alias}
        try:
            self._ctx.set_engine_config(engine_id, voices=kept)
        except ModuleError as e:
            self._status(str(e), ui.TONE_WARNING)
            return
        self._voice_alias = ""
        self._status(f"Removed {alias}.")
        self._sync()

    def _drop_style(self, styles: list[tuple[str, dict[str, str]]], row: int) -> None:
        style_id = styles[row][0]
        kept = {key: value for key, value in styles if key != style_id}
        self._save(OPENROUTER_ID, styles=kept or default_style_table())
        self._style_id = ""
        self._status(f"Removed {style_id}.")

    def _drop_override(self, overrides: list[tuple[str, str]], row: int) -> None:
        persona_id, style_id = overrides[row]
        table = self._table(OPENROUTER_ID) or {}
        kept = override_rows(table.get("persona_directions"))
        kept.get(persona_id, {}).pop(style_id, None)
        if persona_id in kept and not kept[persona_id]:
            kept.pop(persona_id)
        self._save(OPENROUTER_ID, persona_directions=kept)
        self._status("Removed the persona direction.")

    def _test(self) -> None:
        try:
            self._ctx.speak("This is a test of the OpenRouter voice.")
        except ModuleError as e:
            self._status(str(e), ui.TONE_WARNING)
            return
        self._status("Speaking a test line.")
