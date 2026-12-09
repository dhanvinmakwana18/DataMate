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

from prompt_toolkit.shortcuts.dialogs import radiolist_dialog
from prompt_toolkit.styles import Style

DATAMATE_DIR = ".datamate"
ONBOARDING_FILE = "onboarding.json"

DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_THEME = "obsidian"

DATAMATE_LOGO = """[bold red]
  ██████╗  █████╗ ████████╗ █████╗ ███╗   ███╗ █████╗ ████████╗███████╗
  ██╔══██╗██╔══██╗╚══██╔══╝██╔══██╗████╗ ████║██╔══██╗╚══██╔══╝██╔════╝
  ██║  ██║███████║   ██║   ███████║██╔████╔██║███████║   ██║   █████╗
  ██║  ██║██╔══██║   ██║   ██╔══██║██║╚██╔╝██║██╔══██║   ██║   ██╔══╝
  ██████╔╝██║  ██║   ██║   ██║  ██║██║  ╚═╝ ██║██║  ██║   ██║   ███████╗
  ╚═════╝ ╚═╝  ╚═╝   ╚═╝   ╚═╝  ╚═╝╚═╝     ╚═╝╚═╝  ╚═╝   ╚═╝   ╚══════╝[/bold red]"""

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


def ordered_model_list(current: Optional[str] = None) -> List[str]:
    """Current model first, then recents, then the rest alphabetically."""
    models = available_models()
    cur = current or load_state().get("model") or DEFAULT_MODEL
    recents = [m for m in recent_models() if m in models and m != cur]
    pinned = [cur] if cur in models else []
    rest = sorted(m for m in models if m != cur and m not in recents)
    return pinned + recents + rest


# ---------------- interactive picker ----------------

def _dialog_style() -> Style:
    return Style.from_dict({
        "dialog": "bg:#0B0B0F",
        "dialog.body": "bg:#0B0B0F #C8C8D0",
        "dialog frame.label": "bold ansired",
        "button": "bg:#16161D #C8C8D0",
        "button.focused": "bg:#16161D bold ansired",
    })


def _pick(title: str, text: str, values: List, default):
    return radiolist_dialog(
        title=title,
        text=text,
        values=values,
        default=default,
        ok_text="Select",
        cancel_text="Cancel",
        style=_dialog_style(),
    ).run()


def select_model_interactive(current: Optional[str] = None) -> Optional[str]:
    """Arrow-key picker for the model. Returns the chosen model id, or None if cancelled.

    Styled to match the dark onboarding look; Enter selects, Esc cancels.
    """
    cur = current or load_state().get("model") or DEFAULT_MODEL
    models = ordered_model_list(cur)
    if not models:
        return None

    values = [(m, f"{m}{'   ● current' if m == cur else ''}") for m in models]
    try:
        return _pick("Select model", "↑/↓ to move · Enter to select · Esc to cancel",
                     values, cur if cur in models else models[0])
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
