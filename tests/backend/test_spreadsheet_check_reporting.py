"""Tests for heuristic quality scores and Markdown reporting."""

from backend.core.spreadsheet_check import (
    CSVTable,
    compute_quality_score,
    generate_markdown_report,
    run_all_detectors,
    write_markdown_report,
)


def _clean_table():
    return CSVTable(
        fieldnames=("name", "quantity", "unit_price", "total", "order_date"),
        rows=(
            ("A", "1", "10", "10", "25/12/2020"),
            ("B", "2", "10", "20", "26/12/2020"),
        ),
    )


def test_clean_file_scores_near_100():
    issues = run_all_detectors(_clean_table())
    assert issues == []
    assert compute_quality_score(issues) == 100.0


def test_score_drops_when_issues_are_added():
    clean_score = compute_quality_score(run_all_detectors(_clean_table()))
    dirty_table = CSVTable(
        fieldnames=("name", "quantity", "unit_price", "total", "order_date"),
        rows=(
            ("A", "1", "10", "10", "25/12/2020"),
            ("A", "1", "10", "10", "25/12/2020"),
            (" C ", "-1", "10", "0", "12/31/2020"),
        ),
    )
    dirty_score = compute_quality_score(run_all_detectors(dirty_table))
    assert dirty_score < clean_score


def test_markdown_contains_counts_examples_fixes_and_computation(tmp_path):
    issues = [
        {
            "type": "missing_value",
            "severity": "medium",
            "column": "age",
            "rows": [2, 4, 5, 7],
            "explanation": "Age is empty in four rows.",
        },
        {
            "type": "wrong_length_id",
            "severity": "high",
            "column": "gstin",
            "rows": [3],
            "explanation": "One ID has an unexpected length.",
        },
    ]
    markdown = generate_markdown_report(issues)
    assert "## Quality score: 90.0/100" in markdown
    assert "| missing_value | 1 | 4 |" in markdown
    assert "Example rows (up to 3):** 2, 4, 5" in markdown
    assert "Example rows (up to 3):** 2, 4, 5, 7" not in markdown
    assert "Suggested fix:" in markdown
    assert "## How this was computed" in markdown
    assert "heuristic, not validated" in markdown

    output = write_markdown_report(tmp_path / "quality.md", issues)
    assert output.read_text(encoding="utf-8") == markdown
