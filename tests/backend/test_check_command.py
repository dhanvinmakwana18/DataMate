"""Safety and normal-run tests for datamate check."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from backend.cli.file_safety import FileSafetyError, validate_workspace_file
from backend.cli.main import app
from backend.cli.repl import DataMateCompleter


def test_env_and_key_files_are_refused_before_any_read(tmp_path):
    for name in (".env", ".env.txt", "private.key", "credentials.json"):
        with pytest.raises(FileSafetyError, match="refused"):
            validate_workspace_file(tmp_path / name, workspace=tmp_path)


def test_outside_workspace_and_oversized_files_are_refused(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.csv"
    outside.write_text("a\n1\n", encoding="utf-8")
    with pytest.raises(FileSafetyError, match="inside the workspace"):
        validate_workspace_file(outside, workspace=workspace)

    large = workspace / "large.csv"
    large.write_text("12345", encoding="utf-8")
    with pytest.raises(FileSafetyError, match="size limit"):
        validate_workspace_file(large, workspace=workspace, max_bytes=4)


def test_symlinks_are_refused(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.csv"
    outside.write_text("a\n1\n", encoding="utf-8")
    link = workspace / "linked.csv"
    try:
        link.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable on this system: {exc}")
    with pytest.raises(FileSafetyError, match="Symbolic links"):
        validate_workspace_file(link, workspace=workspace)


def test_normal_cli_run_reports_and_declines_fixes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    source = Path("data.csv")
    source.write_text("name,city\nAlice,Mumbai\nAlice,Mumbai\n", encoding="utf-8")
    original = source.read_bytes()
    result = runner.invoke(app, ["check", "data.csv"], input="n\n")

    assert result.exit_code == 0, result.output
    assert "[1/4]" in result.output and "[4/4]" in result.output
    assert "Spreadsheet issues" in result.output
    assert "exact_duplicate_row" in result.output
    assert "Apply fixes to a copy?" in result.output
    assert "No fixes applied." in result.output
    assert source.read_bytes() == original
    reports = Path("datamate/reports")
    assert len(list(reports.glob("check_*.md"))) == 1
    assert len(list(reports.glob("check_*.json"))) == 1
    assert not list(reports.glob("fixed_*.csv"))


def test_confirmed_fix_writes_only_a_copy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    source = Path("data.csv")
    source.write_text("name\nAlice\nAlice\n", encoding="utf-8")
    original = source.read_bytes()
    result = runner.invoke(app, ["check", "data.csv"], input="y\n")

    assert result.exit_code == 0, result.output
    assert source.read_bytes() == original
    fixed = list(Path("datamate/reports").glob("fixed_*.csv"))
    assert len(fixed) == 1
    assert fixed[0].read_text(encoding="utf-8") == "name\nAlice\n"
    assert len(list(Path("datamate/reports").glob("fixed_*.changes.json"))) == 1


def test_check_is_registered_in_repl_and_cli():
    assert "/check" in DataMateCompleter.COMMANDS
    assert "check" in {command.name for command in app.registered_commands}
