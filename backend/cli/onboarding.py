"""First-run onboarding for the DataMate CLI.

Shows a one-time startup flow (logo, theme picker, NVIDIA NIM model picker)
on first launch, persists the choices to ~/.datamate/onboarding.json, and
re-applies them on every later run. Re-run anytime with the /setup command.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

DATAMATE_DIR = ".datamate"
ONBOARDING_FILE = "onboarding.json"

DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_THEME = "obsidian"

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

# Two honest themes only — everything we ship is actually wired:
#   obsidian: dark #0B0B0F background, muted grays, ansired accent (default)
#   ansi:     ANSI named colors only, for terminals without truecolor
OBSIDIAN_STYLE = {
    "prompt": "ansired bold",
    "completion-menu": "bg:#0B0B0F #C8C8D0",
    "completion-menu.completion": "bg:#0B0B0F #C8C8D0",
    "completion-menu.completion.current": "bg:#16161D bold ansired",
    "completion-menu.meta": "bg:#0B0B0F #8E8E99",
    "completion-menu.meta.current": "bg:#16161D #8E8E99",
    "scrollbar.background": "bg:#0B0B0F",
    "scrollbar.button": "bg:#23232C",
    "bottom-toolbar": "bg:#0B0B0F #8E8E99",
}
ANSI_STYLE = {
    "prompt": "ansired bold",
    "completion-menu": "ansiblack ansiwhite",
    "completion-menu.completion": "ansiblack ansiwhite",
    "completion-menu.completion.current": "ansiblack bold ansired",
    "completion-menu.meta": "ansiblack ansigray",
    "completion-menu.meta.current": "ansiblack ansigray",
    "scrollbar.background": "ansiblack",
    "scrollbar.button": "ansidarkgray",
    "bottom-toolbar": "ansiblack ansigray",
}
THEMES = {"obsidian": OBSIDIAN_STYLE, "ansi": ANSI_STYLE}
THEME_LABELS = {
    "obsidian": "Obsidian — dark #0B0B0F, red accent (recommended)",
    "ansi": "ANSI 16-color — for terminals without truecolor",
}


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
    return defaults


def save_state(state: Dict[str, Any]) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "theme": state.get("theme") or DEFAULT_THEME,
        "model": state.get("model") or DEFAULT_MODEL,
        "recent_models": [m for m in state.get("recent_models", []) if isinstance(m, str)][:5],
        "onboarded": bool(state.get("onboarded", True)),
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def reset_onboarding() -> None:
    """Forget persisted onboarding state (next launch re-runs the picker)."""
    try:
        _state_path().unlink()
    except OSError:
        pass


def theme_dict(theme: str) -> Dict[str, str]:
    return dict(THEMES.get(theme, OBSIDIAN_STYLE))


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


# ---------- interactive model picker (for /model) ----------

def recent_models(state: Optional[Dict[str, Any]] = None) -> List[str]:
    st = state if state is not None else load_state()
    return [m for m in st.get("recent_models", []) if isinstance(m, str)]


def note_model_used(model: str) -> Dict[str, Any]:
    """Persist the model choice and bump it to the front of the recents list."""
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


def select_model_interactive(current: Optional[str] = None) -> Optional[str]:
    """Arrow-key picker for the model. Returns the chosen model id, or None if cancelled.

    Styled to match the dark onboarding look; Enter selects, Esc cancels.
    """
    from prompt_toolkit.shortcuts import radiolist_dialog
    from prompt_toolkit.styles import Style

    cur = current or load_state().get("model") or DEFAULT_MODEL
    models = ordered_model_list(cur)
    if not models:
        return None

    labels = [
        (m, f"{m}{'   ● current' if m == cur else ''}")
        for m in models
    ]
    style = Style.from_dict({
        "dialog": "bg:#0B0B0F",
        "dialog.body": "bg:#0B0B0F #C8C8D0",
        "dialog frame.label": "bold ansired",
        "button": "bg:#16161D #C8C8D0",
        "button.focused": "bg:#16161D bold ansired",
    })
    try:
        return radiolist_dialog(
            title="Select model",
            text="↑/↓ to move · Enter to select · Esc to cancel",
            values=labels,
            default=cur if cur in models else models[0],
            ok_text="Select",
            cancel_text="Cancel",
            style=style,
        ).run()
    except (KeyboardInterrupt, EOFError):
        return None
