"""First-run onboarding and interactive theme/model selection for the DataMate CLI.

First interactive launch shows a Claude Code-style entrance: logo, a theme
picker, then a model picker (every model visible to your NVIDIA NIM key,
fetched live from /v1/models, with a bundled offline fallback). Choices are
persisted to ~/.datamate/onboarding.json. Re-run anytime with /setup.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from prompt_toolkit.styles import Style

DATAMATE_DIR = ".datamate"
ONBOARDING_FILE = "onboarding.json"

DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_THEME = "obsidian"

DATAMATE_LOGO = """[bold #FF5A5A]
██████╗   █████╗  ████████╗  █████╗  ███╗   ███╗  █████╗  ████████╗ ███████╗
██╔══██╗ ██╔══██╗ ╚══██╔══╝ ██╔══██╗ ████╗ ████║ ██╔══██╗ ╚══██╔══╝ ██╔════╝
██║  ██║ ███████║    ██║    ███████║ ██╔████╔██║ ███████║    ██║    █████╗
██║  ██║ ██╔══██║    ██║    ██╔══██║ ██║╚██╔╝██║ ██╔══██║    ██║    ██╔══╝
██║  ██║ ██║  ██║    ██║    ██║  ██║ ██║ ╚═╝ ██║ ██║  ██║    ██║    ███████╗
██████╔╝ ██║  ██║    ██║    ██║  ██║ ██║     ██║ ██║  ██║    ██║    ██╔════╝
╚═════╝ ╚═╝  ╚═╝    ╚═╝    ╚═╝  ╚═╝ ╚═╝     ╚═╝ ╚═╝  ╚═╝    ╚═╝    ╚══════╝[/bold #FF5A5A]"""

# ---------------- themes ----------------

THEMES: Dict[str, Dict[str, Any]] = {
    "obsidian": {
        "label": "Obsidian — dark #0B0B0F, red accent (recommended)",
        "style": {
            "prompt": "ansired bold",
            "completion-menu": "bg:#0B0B0F #C8C8D0",
            "completion-menu.completion": "bg:#0B0B0F #C8C8D0",
            "completion-menu.completion.current": "bg:#16161D bold ansired",
            "completion-menu.meta": "bg:#0B0B0F #8E8E99",
            "completion-menu.meta.current": "bg:#16161D #8E8E99",
            "scrollbar.background": "bg:#0B0B0F",
            "scrollbar.button": "bg:#23232C",
            "bottom-toolbar": "bg:#0B0B0F #8E8E99",
        },
        "bg": "#0B0B0F",
        "fg": "#8E8E99",
        "faint": "#55555F",
        "accent": "ansired",
    },
    "ansi": {
        "label": "ANSI 16-color — safest for basic terminals",
        "style": {
            "prompt": "ansired bold",
            "completion-menu": "ansiblack ansigray",
            "completion-menu.completion": "ansiblack ansigray",
            "completion-menu.completion.current": "ansiblack bold ansired",
            "completion-menu.meta": "ansiblack ansigray",
            "completion-menu.meta.current": "ansiblack ansigray",
            "scrollbar.background": "ansiblack",
            "scrollbar.button": "ansibrightblack",
            "bottom-toolbar": "ansiblack ansigray",
        },
        "bg": "ansiblack",
        "fg": "ansigray",
        "faint": "ansidarkgray",
        "accent": "ansired",
    },
}

THEME_NAMES = list(THEMES)


def theme_style(theme: str) -> Dict[str, str]:
    return dict(THEMES.get(theme, THEMES[DEFAULT_THEME])["style"])


def theme_palette(theme: str) -> Dict[str, str]:
    t = THEMES.get(theme, THEMES[DEFAULT_THEME])
    return {"bg": t["bg"], "fg": t["fg"], "faint": t["faint"], "accent": t["accent"]}


def theme_label(theme: str) -> str:
    return THEMES.get(theme, THEMES[DEFAULT_THEME])["label"]


def header_label(text: str) -> str:
    return f"── {text} ──"


# Fallback used only when the live NIM catalog cannot be reached (offline, no key).
# Snapshot of the NIM /v1/models response observed for this account (32 models).
FALLBACK_NIM_MODELS = [
    'bigcode/starcoder2-15b',
    'fastino/gliner2-pii',
    'google/gemma-3-12b-it',
    'google/gemma-3-4b-it',
    'minimaxai/minimax-m3.1-flash',
    'mistralai/mistral-large-4-1t-a52b',
    'moonshotai/kimi-k3.1-pro',
    'nvidia/ai-synthetic-video-detector',
    'nvidia/cosmos-reason2-8b',
    'nvidia/embed-qa-4',
    'nvidia/ising-calibration-1.5-31b',
    'nvidia/llama-3.1-nemoguard-8b-topic-control',
    'nvidia/llama-3.1-nemotron-safety-guard-8b-v3',
    'nvidia/llama-3.2-nemoretriever-1b-vlm-embed-v1',
    'nvidia/llama-3.2-nv-embedqa-1b-v1',
    'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning',
    'nvidia/nemotron-3-ultra-550b-a55b',
    'nvidia/nemotron-3.5-bolt-e4b',
    'nvidia/nemotron-3.5-content-safety',
    'nvidia/nemotron-3.5-embed-1b',
    'nvidia/nemotron-3.5-embed-8b',
    'nvidia/nemotron-3.5-lightning-30b-a3b',
    'nvidia/nemotron-3.5-super-vl-120b-a12b',
    'nvidia/nv-embedqa-mistral-7b-v2',
    'nvidia/nvclip',
    'nvidia/riva-translate-4b-instruct-v2',
    'perplexity-ai/pplx-decider-v1.3',
    'poolside/laguna-xs-2.1',
    'snowflake/arctic-embed-l',
    'stepfun-ai/step-5-preview',
    'thinkingmachines/inkling-2-small',
    'z-ai/glm-5.3-flash',
]


# ---------------- persisted state ----------------

def _state_path() -> Path:
    return Path.home() / DATAMATE_DIR / ONBOARDING_FILE


def load_state() -> Dict[str, Any]:
    defaults = {
        "theme": DEFAULT_THEME,
        "model": DEFAULT_MODEL,
        "recent_models": [],
        "onboarded": False,
    }
    try:
        path = _state_path()
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            for key in ("theme", "model", "onboarded", "recent_models"):
                if key in data:
                    defaults[key] = data[key]
            defaults["recent_models"] = [m for m in defaults.get("recent_models", []) if isinstance(m, str)]
    except Exception:
        pass
    if defaults["theme"] not in THEMES:
        defaults["theme"] = DEFAULT_THEME
    return defaults


def save_state(state: Dict[str, Any]) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "theme": state.get("theme") if state.get("theme") in THEMES else DEFAULT_THEME,
        "model": state.get("model") or DEFAULT_MODEL,
        "recent_models": [m for m in state.get("recent_models", []) if isinstance(m, str)][:5],
        "onboarded": bool(state.get("onboarded", True)),
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def reset_onboarding() -> None:
    try:
        _state_path().unlink()
    except OSError:
        pass


# ---------------- model catalog ----------------

def fetch_nim_models(timeout: float = 8.0) -> Optional[List[str]]:
    """Live NVIDIA NIM catalog. Returns None on any failure (offline, no key)."""
    try:
        from backend.core.env_sync import get_active_nvidia_key
        key = get_active_nvidia_key()
        if not key:
            return None
        req = urllib.request.Request(
            "https://integrate.api.nvidia.com/v1/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.load(resp)
        ids = sorted({m.get("id") for m in payload.get("data", []) if m.get("id")})
        return ids or None
    except Exception:
        return None


def available_models() -> List[str]:
    """All NIM models visible to the configured key, or the offline fallback list."""
    return fetch_nim_models() or list(FALLBACK_NIM_MODELS)


# NVIDIA is DataMate's own provider, so it leads every provider group; everything
# else follows alphabetically (OpenCode's popular-providers-first rule).
POPULAR_PROVIDERS = ["nvidia"]


def model_key(model: str) -> str:
    """NIM ids already carry provider/model, so the key is the id itself."""
    return model


def model_provider(model: str) -> str:
    """Provider part of a NIM model id (`nvidia/nemotron-...` -> `nvidia`)."""
    return model.split("/", 1)[0]


def recent_models(state: Optional[Dict[str, Any]] = None) -> List[str]:
    st = state if state is not None else load_state()
    return [m for m in st.get("recent_models", []) if isinstance(m, str)]


def note_model_used(model: str) -> Dict[str, Any]:
    st = load_state()
    recents = [model] + [m for m in st.get("recent_models", []) if m != model]
    st["model"] = model
    st["recent_models"] = recents[:5]
    st["onboarded"] = True
    save_state(st)
    return st


def model_groups(current: Optional[str] = None):
    """OpenCode-style sections: current model leads, then Recent, then provider
    groups led by NVIDIA. Each group's models are alphabetical.
    Returns [(header_or_None, [models]), ...]."""
    models = available_models()
    cur = current or load_state().get("model") or DEFAULT_MODEL
    recents = [m for m in recent_models() if m in models and m != cur]
    listed = set(recents) | ({cur} if cur in models else set())

    groups: Dict[str, List[str]] = {}
    for m in models:
        if m in listed:
            continue
        groups.setdefault(model_provider(m), []).append(m)

    provider_order = [p for p in POPULAR_PROVIDERS if p in groups] + sorted(
        p for p in groups if p not in POPULAR_PROVIDERS
    )

    sections: List[tuple] = []
    if cur in models:
        sections.append((None, [cur]))  # current model leads, no header
    if recents:
        sections.append(("recent", recents))
    for provider in provider_order:
        sections.append((provider, sorted(groups[provider])))
    return sections


def ordered_model_list(current: Optional[str] = None) -> List[str]:
    """Flattened model list in picker order: current, recents, then providers."""
    flat: List[str] = []
    for _header, items in model_groups(current):
        flat.extend(items)
    return flat


# ---------------- interactive picker ----------------

def _pick(title: str, text: str, values: List, default):
    """Arrow-key single-select picker.

    Rows may be tuples `(value, label, provider)` — the provider renders muted
    on the right, and a section row is `("__section__", header, None)`.
    Enter selects, Esc/Ctrl-C cancels. Implemented directly on a prompt_toolkit
    Application so behavior does not depend on dialog-widget internals — Enter
    always confirms the highlighted row. Returns the chosen value, or None.
    """
    try:
        from prompt_toolkit import Application
        from prompt_toolkit.layout import Layout, HSplit
        from prompt_toolkit.layout.containers import Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.widgets import Frame
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.styles import Style
        from prompt_toolkit.formatted_text import FormattedText
    except Exception as exc:
        from rich.console import Console
        Console().print(f"[dim]Picker unavailable (import error: {exc})[/dim]")
        return None

    # Build the flat display list with section headers.
    rows: List[tuple] = []
    selected_idx: Optional[int] = None
    for entry in values:
        if len(entry) == 3:
            value, label, provider = entry
        else:
            value, label = entry
            provider = None
        if value == "__section__":
            rows.append(("__section__", header_label(label), None))
            continue
        marker = "● " if value == default else "  "
        label = f"{marker}{label}   {provider}" if provider else label
        rows.append((value, label, provider))
        if value == default:
            selected_idx = len(rows) - 1

    if selected_idx is None:
        selected_idx = 0
    state = {"i": selected_idx}
    height = min(len(rows), 14)

    def visible_slice():
        start = max(0, min(state["i"] - height // 2, len(rows) - height))
        return start, rows[start:start + height]

    def render():
        start, window = visible_slice()
        out = []
        for offset, row in enumerate(window):
            value, label, provider = row
            if value == "__section__":
                out.append(("class:section", f"{label}\n"))
                continue
            style = "class:selected" if state["i"] == start + offset else "class:item"
            out.append((style, f"{label}\n"))
        if len(rows) > height:
            out.append(("class:hint", f"  — {state['i'] + 1}/{len(rows)}  (↑/↓, PgUp/PgDn, Home/End)\n"))
        return FormattedText(out)

    kb = KeyBindings()

    def move(delta):
        def handler(event):
            state["i"] = (state["i"] + delta) % len(rows)
        return handler

    kb.add("up")(move(-1))
    kb.add("down")(move(1))
    kb.add("pageup")(move(-height))
    kb.add("pagedown")(move(height))
    kb.add("home")(lambda event: state.update({"i": 0}))
    kb.add("end")(lambda event: state.update({"i": len(rows) - 1}))
    kb.add("enter")(lambda event: event.app.exit(result=rows[state["i"]][0]))
    kb.add("escape")(lambda event: event.app.exit(result=None))
    kb.add("c-c")(lambda event: event.app.exit(result=None))

    list_window = Window(content=FormattedTextControl(render, focusable=True),
                         height=min(len(rows), height) + (1 if len(rows) > height else 0))
    hint = Window(height=1, content=FormattedTextControl(text=f" {text}\n", style="class:hint"))
    root = Frame(body=HSplit([list_window, hint]), title=title)

    style = Style.from_dict({
        "frame.border": "#55555F",
        "frame.label": "bold ansired",
        "section": "bold #8E8E99",
        "selected": "bg:#16161D bold ansired",
        "item": "#C8C8D0",
        "hint": "#8E8E99",
    })
    try:
        app = Application(layout=Layout(root, focused_element=list_window),
                          key_bindings=kb, style=style, full_screen=False)
        return app.run()
    except Exception as exc:
        # No usable console (piped/headless) — report instead of dying silently
        try:
            from rich.console import Console
            Console().print(f"[dim]Picker failed: {exc}[/dim]")
        except Exception:
            pass
        return None


def select_model_interactive(current: Optional[str] = None) -> Optional[str]:
    """Arrow-key picker for the model. Returns the chosen model id, or None if cancelled.

    Styled to match the dark onboarding look; Enter selects, Esc cancels.
    Sections: Recent first, then provider groups led by NVIDIA. Current model
    shows ●, provider name renders muted on the right.
    """
    cur = current or load_state().get("model") or DEFAULT_MODEL
    sections = model_groups(cur)
    if not any(items for _h, items in sections):
        return None

    values: List[tuple] = []
    default = cur if cur in available_models() else None
    for header, items in sections:
        if header:
            values.append(("__section__", header_label(header), None))
        for m in items:
            values.append((m, m, model_provider(m)))

    try:
        return _pick("Select model", "↑/↓ to move · Enter to select · Esc to cancel",
                     values, default)
    except (KeyboardInterrupt, EOFError):
        return None


def select_theme_interactive(current: Optional[str] = None) -> Optional[str]:
    """Arrow-key picker for the theme. Returns the theme key, or None if cancelled."""
    cur = current or load_state().get("theme") or DEFAULT_THEME
    values = [(key, spec["label"]) for key, spec in THEMES.items()]
    try:
        return _pick("Choose a theme", "↑/↓ to move · Enter to select · Esc to cancel",
                     values, cur if cur in THEMES else DEFAULT_THEME)
    except (KeyboardInterrupt, EOFError):
        return None


# ---------------- onboarding flow ----------------

_DIVIDER = "─" * 60


def run_onboarding(console=None) -> Dict[str, Any]:
    """Interactive first-run flow. Falls back to defaults on any failure."""
    from rich.console import Console

    console = console or Console()
    state = load_state()

    try:
        console.print(_DIVIDER, style="red")
        console.print(DATAMATE_LOGO)
        console.print("[bold]Welcome to DataMate[/bold] — your local-first AI data team.")
        console.print("[dim]Your files and keys stay on this machine. NIM inference happens on NVIDIA's API with your key.[/dim]")
        console.print(_DIVIDER, style="red")

        # Step 1: theme
        theme = select_theme_interactive(state.get("theme"))
        if theme:
            state["theme"] = theme
            save_state(state)  # persist before the model step re-reads state

        # Step 2: model
        models = ordered_model_list(state.get("model"))
        if models:
            model = select_model_interactive(state.get("model"))
            if model:
                state = note_model_used(model)
    except Exception as exc:
        # Never let onboarding block the REPL (headless terminals, EOF, etc.)
        console.print(f"[dim]Setup skipped ({exc}); using defaults. Re-run with /setup.[/dim]")

    state["onboarded"] = True
    save_state(state)
    console.print("[bold green]✓ Setup complete.[/bold green] [dim]Re-run anytime with /setup — switch anytime with /model and /theme.[/dim]")
    return state
