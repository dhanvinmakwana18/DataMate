"""Workspace-safe spreadsheet quality checks for the DataMate CLI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import typer
from rich.table import Table

from backend.cli.file_safety import FileSafetyError, validate_workspace_file
from backend.core.spreadsheet_check import (
    generate_markdown_report,
    load_table,
    run_all_detectors,
    run_fixes,
)

from ..utils.console import console


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def _show_issues(issues) -> None:
    table = Table(title="Spreadsheet issues")
    table.add_column("Type")
    table.add_column("Severity")
    table.add_column("Column")
    table.add_column("Rows")
    table.add_column("Explanation")
    if not issues:
        table.add_row("None", "—", "—", "—", "No issues detected by the configured rules")
    for issue in issues:
        rows = ", ".join(str(row) for row in issue["rows"][:3])
        if len(issue["rows"]) > 3:
            rows += f" … (+{len(issue['rows']) - 3} more)"
        table.add_row(
            issue["type"],
            issue["severity"],
            issue["column"] or "Whole row",
            rows,
            issue["explanation"],
        )
    console.print(table)


def check(
    file_path: str = typer.Argument(..., help="CSV/XLSX/protein file inside the workspace"),
) -> None:
    """Check a spreadsheet and ask before applying fixes to a copy."""
    workspace = Path.cwd().resolve()
    try:
        console.print("[1/4] Validating workspace path and file safety...")
        source = validate_workspace_file(file_path, workspace=workspace)
        console.print("[2/4] Loading a read-only copy of the tabular data...")
        table = load_table(source)
        console.print("[3/4] Running deterministic issue detectors...")
        issues = run_all_detectors(table)
        _show_issues(issues)

        console.print("[4/4] Writing timestamped reports...")
        reports_dir = workspace / "datamate" / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        stamp = _timestamp()
        markdown_path = reports_dir / f"check_{stamp}.md"
        json_path = reports_dir / f"check_{stamp}.json"
        markdown_path.write_text(generate_markdown_report(issues), encoding="utf-8")
        json_path.write_text(
            json.dumps({"source": str(source), "issues": issues}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        console.print(f"Markdown report: {markdown_path}")
        console.print(f"JSON report: {json_path}")

        if not issues:
            console.print("No fixes are needed.")
            return
        if source.suffix.casefold() != ".csv":
            console.print("Automatic copy-only fixes currently support CSV files only.")
            return
        if typer.confirm("Apply fixes to a copy?", default=False):
            fixed_path = reports_dir / f"fixed_{stamp}_{source.name}"
            result = run_fixes(source, fixed_path)
            console.print(f"Fixed copy: {result.output_path}")
            console.print(f"Change log: {result.change_log_path}")
            console.print(f"Changes: {len(result.changes)} | Ambiguous skips: {len(result.skipped)}")
        else:
            console.print("No fixes applied.")
    except FileSafetyError as exc:
        console.print(f"[red]Refused: {exc}[/red]")
        raise typer.Exit(code=1)


__all__ = ["check"]
