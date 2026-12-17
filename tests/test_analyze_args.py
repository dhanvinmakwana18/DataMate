"""Regression tests for /analyze argument parsing and safe CLI invocation."""

import subprocess

from backend.cli.repl import _parse_analyze_args, _run_datamate, _resolve_slash_prefix


USER_COMMAND = (
    r'"C:\Users\TONY\Downloads\owid_energy.csv" goal Inspect `owid_energy.csv` '
    r'(`country`, `year` 1700–2025, `iso_code`, `population`, `gdp`, and 125 '
    r'energy/electricity columns): separate `iso_code` countries from regional '
    r'aggregates, check missingness across key energy/carbon-intensity/GDP columns, '
    r'summarize major long-term energy mix and carbon-intensity trends with clean '
    r'stats and tables, and propose a leakage-free chronological validation & modeling plan.'
)


def test_exact_owid_command_parses_one_file_and_full_goal():
    files, flags, goal = _parse_analyze_args(USER_COMMAND)
    assert files == [r"C:\Users\TONY\Downloads\owid_energy.csv"]
    assert flags == []
    assert goal.startswith("Inspect `owid_energy.csv`")
    assert not goal.startswith("goal ")
    assert "chronological validation & modeling plan" in goal


def test_explicit_goal_option():
    files, flags, goal = _parse_analyze_args('data.csv --goal "What drives churn?"')
    assert files == ["data.csv"]
    assert flags == []
    assert goal == "What drives churn?"


def test_multiple_files_and_value_flag():
    files, flags, goal = _parse_analyze_args("a.csv b.csv --target churn_col Train a model please")
    assert files == ["a.csv", "b.csv"]
    assert flags == ["--target", "churn_col"]
    assert goal == "Train a model please"


def test_source_flags_are_preserved():
    files, flags, goal = _parse_analyze_args(
        "--source kaggle --dataset arashnic/hr-analytics-job-change-of-datamates"
    )
    assert files == []
    assert flags == [
        "--source", "kaggle",
        "--dataset", "arashnic/hr-analytics-job-change-of-datamates",
    ]
    assert goal == ""


def test_run_datamate_never_uses_a_shell(monkeypatch):
    calls = []

    def fake_which(name):
        return "datamate"

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr("shutil.which", fake_which)
    monkeypatch.setattr(subprocess, "run", fake_run)

    goal = "Inspect energy mix & carbon intensity"
    _run_datamate(["analyze", "data.csv", "--goal", goal])

    assert calls == [(["datamate", "analyze", "data.csv", "--goal", goal], {})]
    assert calls[0][1].get("shell") is not True


def test_slash_prefix_expands_unambiguously():
    """Typing /anal Enter should expand to /analyze; ambiguous prefixes stay as-is."""
    assert _resolve_slash_prefix("/anal") == "/analyze"
    assert _resolve_slash_prefix("/analyze") == "/analyze"
    assert _resolve_slash_prefix("/schema") == "/schema"
    assert _resolve_slash_prefix("/sc") == "/schema"
    assert _resolve_slash_prefix("/que") == "/query"
    # Ambiguous prefixes must NOT be guessed.
    assert _resolve_slash_prefix("/q") == "/q"      # quit + query
    assert _resolve_slash_prefix("/qu") == "/qu"    # quit + query
    assert _resolve_slash_prefix("/a") == "/a"      # analyze + approve + auto-approve + architect + agents
    assert _resolve_slash_prefix("/c") == "/c"      # clear + compact + context + cost
    # Non-commands pass through unchanged.
    assert _resolve_slash_prefix("/nothere") == "/nothere"
    assert _resolve_slash_prefix("analyze") == "analyze"


def _run_repl_with_inputs(monkeypatch, inputs):
    import backend.cli.repl as repl

    answers = iter(inputs)

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def prompt(self, *args, **kwargs):
            return next(answers)

    monkeypatch.setattr(repl, "PromptSession", FakeSession)
    monkeypatch.setattr(repl, "load_state", lambda: {
        "onboarded": True,
        "theme": "obsidian",
        "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    })
    monkeypatch.setattr(repl, "show_welcome", lambda: None)
    monkeypatch.setattr(repl, "_run_datamate", lambda args: None)
    repl.interactive_mode()


def test_expanded_analyze_without_args_reprompts_without_usage(monkeypatch, capsys):
    _run_repl_with_inputs(monkeypatch, ["/an", "/exit"])
    output = capsys.readouterr().out
    assert "Expanding /an → /analyze" in output
    assert "Usage: /analyze" not in output


def test_direct_analyze_without_args_still_shows_usage(monkeypatch, capsys):
    _run_repl_with_inputs(monkeypatch, ["/analyze", "/exit"])
    output = capsys.readouterr().out
    assert "Usage: /analyze" in output
