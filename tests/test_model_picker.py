"""Tests for the interactive /model picker helpers (network is mocked)."""

import json

import pytest

from backend.cli import onboarding


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setattr(onboarding.Path, "home", lambda: tmp_path)
    yield tmp_path


def test_fallback_catalog_is_32_models_and_unique():
    assert len(onboarding.FALLBACK_NIM_MODELS) == 32
    assert len(set(onboarding.FALLBACK_NIM_MODELS)) == 32
    assert onboarding.DEFAULT_MODEL in onboarding.FALLBACK_NIM_MODELS


def test_available_models_uses_fallback_when_offline(monkeypatch):
    monkeypatch.setattr(onboarding, "fetch_nim_models", lambda timeout=8.0: None)
    models = onboarding.available_models()
    assert models == onboarding.FALLBACK_NIM_MODELS


def test_available_models_prefers_live_catalog(monkeypatch):
    monkeypatch.setattr(onboarding, "fetch_nim_models",
                        lambda timeout=8.0: ["b/model", "a/model"])
    assert onboarding.available_models() == ["b/model", "a/model"]


def test_ordering_current_first_then_recents_then_rest(monkeypatch):
    monkeypatch.setattr(onboarding, "available_models",
                        lambda: ["a", "b", "cur", "z", "y"])
    onboarding.save_state({"theme": "obsidian", "model": "cur", "recent_models": ["z", "b"], "onboarded": True})
    ordered = onboarding.ordered_model_list("cur")
    assert ordered[0] == "cur"
    assert ordered[1:3] == ["z", "b"]      # recents keep their order
    assert ordered[3:] == sorted(["a", "y"])  # remainder alphabetical


def test_note_model_used_persists_and_marks_recent(monkeypatch):
    monkeypatch.setattr(onboarding, "available_models", lambda: ["m1", "m2", "m3"])
    onboarding.note_model_used("m2")
    st = onboarding.load_state()
    assert st["model"] == "m2"
    assert st["recent_models"][0] == "m2"
    assert st["onboarded"] is True
    onboarding.note_model_used("m3")
    st = onboarding.load_state()
    assert st["recent_models"][:2] == ["m3", "m2"]


def test_state_roundtrip_and_missing_file(isolated_home):
    missing = isolated_home / ".datamate" / "onboarding.json"
    assert not missing.exists()
    st = onboarding.load_state()
    assert st["onboarded"] is False
    assert st["theme"] == "obsidian"
    onboarding.save_state({"theme": "ansi", "model": "x/y", "onboarded": True})
    st = onboarding.load_state()
    assert st["theme"] == "ansi" and st["model"] == "x/y" and st["onboarded"] is True


def test_picker_entrypoint_is_callable():
    # The interactive picker needs a live TTY; headless we only assert the
    # entrypoint exists and the fallback path returns None gracefully.
    assert callable(onboarding._pick)
    # No console attached -> _pick must swallow the failure and return None
    assert onboarding._pick("t", "t", [("a", "A"), ("b", "B")], "a") is None


def test_picker_key_handling_end_to_end(monkeypatch):
    """Drive the picker with a piped key stream (headless, no console needed)."""
    import prompt_toolkit
    from prompt_toolkit.application import Application
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    items = [("a/model", "a/model"), ("b/model", "b/model"), ("c/model", "c/model")]

    def run(keys, default="a/model"):
        with create_pipe_input() as pipe:
            pipe.send_text(keys)
            real_app = Application

            def factory(**kwargs):
                kwargs["input"] = pipe
                kwargs["output"] = DummyOutput()
                return real_app(**kwargs)

            monkeypatch.setattr(prompt_toolkit, "Application", factory)
            return onboarding._pick("t", "hint", items, default)

    DOWN = "\x1b[B"
    UP = "\x1b[A"
    END = "\x1b[F"
    CTLC = "\x03"
    assert run("\r") == "a/model"            # Enter selects highlighted
    assert run(DOWN + "\r") == "b/model"     # Down + Enter
    assert run(DOWN + DOWN + "\r") == "c/model"
    assert run(DOWN + UP + "\r") == "a/model"
    assert run(END + "\r") == "c/model"      # jump to last
    assert run(CTLC) is None                  # Ctrl-C cancels
