"""Tests for the first-run onboarding flow (dialogs mocked)."""

import io
import json

import pytest
from rich.console import Console

from backend.cli import onboarding


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setattr(onboarding.Path, "home", lambda: tmp_path)
    yield tmp_path


def test_first_run_completes_and_persists(monkeypatch, capsys):
    picks = iter(["ansi", "z-ai/glm-5.3-flash"])
    monkeypatch.setattr(onboarding, "_pick", lambda *a, **k: next(picks))
    monkeypatch.setattr(onboarding, "ordered_model_list",
                        lambda cur=None: ["z-ai/glm-5.3-flash", "nvidia/nemotron-3.5-super-vl-120b-a12b"])
    monkeypatch.setattr(onboarding, "available_models",
                        lambda: ["z-ai/glm-5.3-flash", "nvidia/nemotron-3.5-super-vl-120b-a12b"])

    out = io.StringIO()
    console = Console(file=out, force_terminal=False)
    state = onboarding.run_onboarding(console=console)

    assert state["onboarded"] is True
    assert state["theme"] == "ansi"
    assert state["model"] == "z-ai/glm-5.3-flash"

    saved = json.loads((isolated_home_path(out) / ".datamate" / "onboarding.json").read_text(encoding="utf-8"))
    assert saved["model"] == "z-ai/glm-5.3-flash"
    assert "Setup complete" in out.getvalue()


def isolated_home_path(out):
    # the monkeypatched Path.home points at tmp_path; recover it from the file location
    import backend.cli.onboarding as ob
    return ob.Path.home()


def test_cancel_keeps_defaults(monkeypatch):
    monkeypatch.setattr(onboarding, "_pick", lambda *a, **k: None)
    monkeypatch.setattr(onboarding, "ordered_model_list",
                        lambda cur=None: ["nvidia/nemotron-3.5-super-vl-120b-a12b"])
    monkeypatch.setattr(onboarding, "available_models",
                        lambda: ["nvidia/nemotron-3.5-super-vl-120b-a12b"])
    out = io.StringIO()
    state = onboarding.run_onboarding(console=Console(file=out, force_terminal=False))
    assert state["onboarded"] is True          # cancel still exits first-run mode
    assert state["theme"] == "obsidian"
    assert state["model"] == "nvidia/nemotron-3.5-super-vl-120b-a12b"


def test_theme_helpers():
    assert set(onboarding.theme_style("obsidian")) >= {"prompt", "bottom-toolbar"}
    assert set(onboarding.theme_style("ansi")) == set(onboarding.theme_style("obsidian"))
    # unknown theme falls back to obsidian
    assert onboarding.theme_style("nonsense") == onboarding.theme_style("obsidian")
    for theme in ("obsidian", "ansi"):
        pal = onboarding.theme_palette(theme)
        assert {"bg", "fg", "faint", "accent"} <= set(pal)
