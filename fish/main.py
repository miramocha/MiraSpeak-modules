"""Fish Audio: one speech engine, with a choice of service and directions."""

from __future__ import annotations

import re
from collections.abc import Mapping

from miraspeak.modules.api import Module, ModuleContext, ModuleError, PersonaOption, ui

from .engine import (
    DEFAULT_FORMAT,
    ENGINE_ID,
    FORMATS,
    FishAdapter,
    model_choices,
)
from .services import (
    DEFAULT_LATENCY,
    FISH_AUDIO,
    LATENCIES,
    OPENROUTER,
    OTHER,
    SERVICES,
    Service,
    fit_model,
    latency_of,
    offers,
    service_of,
)
from .styles import (
    DRAMA_MODEL,
    base_rows,
    default_style_table,
    has_brackets,
    override_rows,
    style_id_ok,
    style_rows,
    takes_directions,
    voice_map,
)

TEST = "Test"
EDIT = "Edit"
REMOVE = "Remove"
SAVE_VOICE = "save_voice"
CANCEL_VOICE = "cancel_voice"
SAVE_STYLE = "Save"
REMOVE_STYLE = "Remove style"
ADD_STYLE = "add_style"
VOICE_STATUS = "voice_status"
STYLE_STATUS = "style_status"
CONNECTION_STATUS = "connection_status"

# The model choice that opens a field for any other id.
OTHER_MODEL = "other"
# The key of the direction every persona uses, beside the persona ids.
EVERYONE = ""
# The fold of the base direction. Not a style id, so no style can take its place.
BASE = "*"
NO_ENGINE = "MiraSpeak has not added the engine yet."
NO_BRACKETS = "Leave out the brackets."
_NOT_ID = re.compile(r"[^a-z0-9]+")


class FishModule(Module):
    def __init__(self) -> None:
        self.ctx: ModuleContext | None = None
        self._editing = ""  # the voice whose id is in the fields
        self._other_model = False  # Other model is picked, and its id is not typed yet

    def engines(self):
        return [FishAdapter]

    def page(self) -> ui.Page:
        return ui.Page(sections=(_voices(), _directions(), *_connection()))

    def on_start(self, ctx: ModuleContext) -> None:
        self.ctx = ctx
        self._sync()

    def on_voices_changed(self) -> None:
        self._sync()

    def on_action(self, action: str, row: int | None = None) -> None:
        if action == SAVE_VOICE:
            self._save_voice()
        elif action == CANCEL_VOICE:
            self._edit_voice("")
        elif action == ADD_STYLE:
            self._add_style()
        elif row is not None:
            self._voice_action(action, row)

    def on_fold(self, action: str, fold_id: str, texts: Mapping[str, str]) -> None:
        if fold_id == BASE:
            self._save_base(texts)
        elif action == SAVE_STYLE:
            self._save_style(fold_id, texts)
        elif action == REMOVE_STYLE:
            self._remove_style(fold_id)

    def on_value(self, key: str, value: object) -> None:
        text = str(value).strip()
        if key == "service":
            self._pick_service(text)
        elif key == "base_url":
            self._save(CONNECTION_STATUS, base_url=text)
        elif key == "model":
            self._other_model = text == OTHER_MODEL
            if self._other_model:
                self._show_model(self._model())
            elif offers(self._service(), text):
                self._save(CONNECTION_STATUS, model=text)
        elif key == "custom_model" and text:
            self._other_model = False
            self._save(CONNECTION_STATUS, model=text)
        elif key == "response_format" and text in FORMATS:
            self._save(CONNECTION_STATUS, response_format=text)
        elif key == "latency" and text in LATENCIES:
            self._save(CONNECTION_STATUS, latency=text)
        elif key == "log_cost":
            self._save(CONNECTION_STATUS, log_cost=bool(value))

    # settings

    @property
    def _ctx(self) -> ModuleContext:
        assert self.ctx is not None
        return self.ctx

    def _table(self) -> dict[str, object] | None:
        """The engine's settings, or None before MiraSpeak has added the engine."""
        try:
            return self._ctx.engine_config(ENGINE_ID)
        except ModuleError:
            return None

    def _save(self, status: str, **fields: object) -> bool:
        """Save engine settings. A refusal shows on *status*, and the answer is False."""
        try:
            self._ctx.set_engine_config(ENGINE_ID, **fields)
        except ModuleError as e:
            self._warn(status, str(e))
            return False
        self._say(status, "")
        self._sync()
        return True

    def _model(self) -> str:
        return str((self._table() or {}).get("model") or DRAMA_MODEL).strip() or DRAMA_MODEL

    def _service(self) -> Service:
        return service_of(self._table() or {})

    def _pick_service(self, service_id: str) -> None:
        """Speak through another service, with the nearest model it offers."""
        service = service_of({"service": service_id})
        self._other_model = False
        model = fit_model(service, self._model())
        self._save(CONNECTION_STATUS, service=service.id, model=model)

    def _voices(self) -> dict[str, str]:
        return voice_map((self._table() or {}).get("voices"))

    def _styles(self) -> dict[str, dict[str, str]]:
        table = self._table() or {}
        return style_rows(table.get("styles", default_style_table()))

    def _personas(self) -> list[PersonaOption]:
        try:
            return [person for person in self._ctx.engine_personas() if not person.vacant]
        except ModuleError:
            return []

    # page

    def _say(self, status: str, text: str) -> None:
        self._ctx.ui.set_status(status, text)

    def _warn(self, status: str, text: str) -> None:
        self._ctx.ui.set_status(status, text, ui.TONE_WARNING)

    def _text(self, key: str) -> str:
        return str(self._ctx.values.get(key) or "").strip()

    def _confirmed(self, text: str, *, accept: str, decline: str) -> bool:
        return self._ctx.confirm(text, accept=accept, decline=decline)

    def _sync(self) -> None:
        table = self._table() if self.ctx is not None else None
        if table is None:
            return
        page = self._ctx.ui
        service = service_of(table)
        page.set("service", service.id)
        page.set("base_url", str(table.get("base_url") or ""))
        page.set_visible("base_url", service.id == OTHER)
        for one in SERVICES:
            page.set_visible(one.secret, one is service)
        page.set("latency", latency_of(table))
        page.set_visible("latency", service.id == FISH_AUDIO)
        page.set_visible("log_cost", service.id == OPENROUTER)
        page.set("response_format", str(table.get("response_format") or DEFAULT_FORMAT))
        page.set("log_cost", bool(table.get("log_cost")))
        self._show_model(self._model())
        page.set_rows("voices", [f"{name} · {voice}" for name, voice in self._voices().items()])
        self._show_base(base_rows(table.get("base_directions")))
        self._show_styles(override_rows(table.get("persona_directions")))

    def _show_model(self, model: str) -> None:
        service = self._service()
        listed = model in service.models
        other = service.custom_models and (self._other_model or not listed)
        page = self._ctx.ui
        page.set_options("model", _model_options(service))
        page.set("model", OTHER_MODEL if other else model)
        page.set("custom_model", "" if listed else model)
        page.set_visible("custom_model", other)
        for key in ("base", "styles", "style_label", "style_direction", ADD_STYLE, STYLE_STATUS):
            page.set_visible(key, takes_directions(model))

    def _show_base(self, rows: dict[str, str]) -> None:
        people = self._personas()
        shared = rows.get(EVERYONE, "")
        texts = [ui.FoldText(EVERYONE, "Everyone", shared, "soft, warm, slightly breathy")]
        texts += [ui.FoldText(p.id, p.name, rows.get(p.id, ""), "Same as everyone") for p in people]
        names = [p.name for p in people if rows.get(p.id)]
        fold = ui.Fold(BASE, "Every line", shared or "None", _differs(names), tuple(texts))
        self._ctx.ui.set_folds("base", [fold])

    def _show_styles(self, overrides: dict[str, dict[str, str]]) -> None:
        people = self._personas()
        folds = []
        for style_id, row in self._styles().items():
            own = {p.id: overrides.get(p.id, {}).get(style_id, "") for p in people}
            names = [p.name for p in people if own[p.id]]
            texts = [ui.FoldText(EVERYONE, "Everyone", row["direction"])]
            texts += [ui.FoldText(p.id, p.name, own[p.id], "Same as everyone") for p in people]
            folds.append(
                ui.Fold(style_id, row["label"], row["direction"], _differs(names), tuple(texts))
            )
        self._ctx.ui.set_folds("styles", folds)

    # voices

    def _voice_action(self, action: str, row: int) -> None:
        names = list(self._voices())
        if not 0 <= row < len(names):
            return
        if action == TEST:
            self._test_voice(names[row])
        elif action == EDIT:
            self._edit_voice(names[row])
        elif action == REMOVE:
            self._remove_voice(names[row])

    def _test_voice(self, name: str) -> None:
        try:
            self._ctx.test_voice(ENGINE_ID, name)
        except ModuleError as e:
            self._warn(VOICE_STATUS, str(e))
            return
        self._say(VOICE_STATUS, f"Speaking a test line as {name}")

    def _edit_voice(self, name: str) -> None:
        """Put *name* in the fields, or empty them for a new voice.

        The name stays as it is: personas and presets find the voice by it.
        """
        self._editing = name
        page = self._ctx.ui
        page.set("voice_alias", name)
        page.set("voice_id", self._voices().get(name, ""))
        page.set_enabled("voice_alias", not name)
        page.set_label(SAVE_VOICE, "Save voice" if name else "Add voice")
        page.set_visible(CANCEL_VOICE, bool(name))
        self._say(VOICE_STATUS, "")

    def _save_voice(self) -> None:
        name = self._editing or self._text("voice_alias")
        voice = self._text("voice_id")
        if not name or not voice:
            self._warn(VOICE_STATUS, "Enter a name and a voice id.")
            return
        if self._table() is None:
            self._warn(VOICE_STATUS, NO_ENGINE)
            return
        voices = self._voices()
        if name in voices and not self._editing:
            self._warn(VOICE_STATUS, "Another voice has that name.")
            return
        if self._save(VOICE_STATUS, voices={**voices, name: voice}):
            self._edit_voice("")
            self._say(VOICE_STATUS, f"Saved {name}")

    def _remove_voice(self, name: str) -> None:
        if not self._confirmed(f"Remove {name}?", accept="Remove voice", decline="Keep voice"):
            return
        kept = {alias: voice for alias, voice in self._voices().items() if alias != name}
        if self._save(VOICE_STATUS, voices=kept):
            if self._editing == name:
                self._edit_voice("")
            self._say(VOICE_STATUS, f"Removed {name}")

    # directions

    def _add_style(self) -> None:
        label, direction = self._text("style_label"), self._text("style_direction")
        style_id = _NOT_ID.sub("_", label.lower()).strip("_")
        styles = self._styles()
        if not label or not direction:
            problem = "Enter a style and its direction."
        elif not style_id_ok(style_id):
            problem = "Start the style's name with a letter from a to z, and keep it short."
        elif style_id in styles:
            problem = "That style is already there."
        elif has_brackets(direction):
            problem = NO_BRACKETS
        elif self._table() is None:
            problem = NO_ENGINE
        else:
            problem = ""
        if problem:
            self._warn(STYLE_STATUS, problem)
            return
        styles[style_id] = {"label": label, "direction": direction}
        if self._save(STYLE_STATUS, styles=styles):
            self._ctx.ui.set("style_label", "")
            self._ctx.ui.set("style_direction", "")
            self._say(STYLE_STATUS, f"Added {label}")

    def _save_base(self, texts: Mapping[str, str]) -> None:
        """Save the direction that joins every line. An empty one for a persona uses everyone's."""
        if any(has_brackets(text) for text in texts.values()):
            self._warn(STYLE_STATUS, NO_BRACKETS)
            return
        # A persona that is not on the page now keeps its own.
        rows = {**base_rows((self._table() or {}).get("base_directions")), **texts}
        if self._save(STYLE_STATUS, base_directions=base_rows(rows)):
            self._say(STYLE_STATUS, "Saved the base direction")

    def _save_style(self, style_id: str, texts: Mapping[str, str]) -> None:
        """Save the shared direction and each persona's own. An empty one uses the shared one."""
        styles = self._styles()
        if style_id not in styles:
            return
        said = {key: text.strip() for key, text in texts.items()}
        shared = said.pop(EVERYONE, "")
        if not shared:
            self._warn(STYLE_STATUS, "Enter a direction for everyone.")
            return
        if has_brackets(shared) or any(has_brackets(text) for text in said.values()):
            self._warn(STYLE_STATUS, NO_BRACKETS)
            return
        label = styles[style_id]["label"]
        styles[style_id] = {"label": label, "direction": shared}
        overrides = override_rows((self._table() or {}).get("persona_directions"))
        for persona_id, text in said.items():
            overrides.setdefault(persona_id, {})[style_id] = text
        if self._save(STYLE_STATUS, styles=styles, persona_directions=override_rows(overrides)):
            self._say(STYLE_STATUS, f"Saved {label}")

    def _remove_style(self, style_id: str) -> None:
        styles = self._styles()
        if style_id not in styles:
            return
        label = styles[style_id]["label"]
        if not self._confirmed(
            f"Remove {label}, with each persona's direction for it?",
            accept="Remove style",
            decline="Keep style",
        ):
            return
        styles = self._styles()
        styles.pop(style_id, None)
        overrides = override_rows((self._table() or {}).get("persona_directions"))
        for own in overrides.values():
            own.pop(style_id, None)
        if self._save(STYLE_STATUS, styles=styles, persona_directions=override_rows(overrides)):
            self._say(STYLE_STATUS, f"Removed {label}")


def _differs(names: list[str]) -> str:
    """Who has a direction of their own, for the end of a style's row."""
    if not names:
        return ""
    return f"{names[0]} differs" if len(names) == 1 else f"{len(names)} personas differ"


def _voices() -> ui.Section:
    empty = ui.Empty("No voices yet", "Add one from its Fish Audio voice id.", art="list")
    return ui.Section(
        "",
        (
            ui.Rows("voices", row_actions=(TEST, EDIT, REMOVE), when_empty=empty),
            ui.Text("voice_alias", "Name", placeholder="Natsuki"),
            ui.Text("voice_id", "Voice id", placeholder="Fish voice id", mono=True, beside=True),
            ui.Button(SAVE_VOICE, "Add voice", beside=True),
            ui.Button(CANCEL_VOICE, "Cancel", beside=True, visible=False),
            ui.Status(VOICE_STATUS),
        ),
        tab="Voices",
    )


def _directions() -> ui.Section:
    return ui.Section(
        "",
        (
            ui.Folds("base", "Base direction, added to every line", (SAVE_STYLE,)),
            ui.Folds("styles", "How each style is acted", (SAVE_STYLE, REMOVE_STYLE)),
            ui.Text("style_label", "New style", placeholder="Sleepy"),
            ui.Text("style_direction", "Direction", placeholder="sleepy, mumbling", beside=True),
            ui.Button(ADD_STYLE, "Add style", beside=True),
            ui.Status(STYLE_STATUS),
        ),
        tab="Directions",
    )


def _model_options(service: Service) -> tuple[tuple[str, str], ...]:
    options = tuple((item.id, item.label) for item in model_choices(service, ""))
    return (*options, (OTHER_MODEL, "Other model…")) if service.custom_models else options


def _key_label(service: Service) -> str:
    if service.id == OTHER:
        return "API key (not needed for a server on this PC)"
    return f"{service.label} API key"


def _connection() -> tuple[ui.Section, ...]:
    first = SERVICES[0]
    formats = (("pcm", "PCM (starts sooner)"), ("mp3", "MP3 (waits for the whole line)"))
    latencies = (
        ("normal", "Best quality"),
        ("balanced", "Balanced"),
        ("low", "Starts soonest"),
    )
    return (
        ui.Section(
            "",
            (
                ui.Choice("service", "Service", tuple((s.id, s.label) for s in SERVICES), first.id),
                ui.Text(
                    "base_url",
                    "Address",
                    placeholder="http://127.0.0.1:8000/v1",
                    mono=True,
                    visible=False,
                ),
                *(ui.Secret(one.secret, _key_label(one), visible=one is first) for one in SERVICES),
                # No options here: MiraSpeak would refuse a pick that only a later list has.
                ui.Choice("model", "Model"),
                ui.Text(
                    "custom_model",
                    "Model id",
                    placeholder="Provider model id",
                    mono=True,
                    beside=True,
                    visible=False,
                ),
                ui.Status(CONNECTION_STATUS),
            ),
            tab="Connection",
        ),
        ui.Section(
            "Advanced",
            (
                ui.Choice("response_format", "Audio format", formats, DEFAULT_FORMAT),
                ui.Choice("latency", "Latency", latencies, DEFAULT_LATENCY),
                ui.Toggle("log_cost", "Write the cost of each request to the log", visible=False),
            ),
            tab="Connection",
            folded=True,
            line="Audio format and request options",
        ),
    )
