"""Markdown reporting for deterministic spreadsheet-quality results."""

from collections import Counter
from pathlib import Path
from typing import Iterable, List, Union

from .models import Issue
from .scoring import SEVERITY_WEIGHTS, compute_quality_score


_SUGGESTED_FIXES = {
    "exact_duplicate_row": "Review duplicates and remove only records confirmed as accidental copies.",
    "near_duplicate_text": "Standardize case, spaces, and confirmed spelling variants; do not merge distinct values automatically.",
    "missing_value": "Fill missing values with a justified rule or document why they are absent.",
    "blank_row": "Remove blank rows after confirming they are not meaningful separators.",
    "blank_column": "Remove empty columns or populate them if they are required.",
    "leading_or_trailing_whitespace": "Trim leading and trailing spaces from headers and cells.",
    "inconsistent_casing": "Choose one capitalization convention for each column.",
    "mixed_date_format": "Resolve ambiguous dates, then convert dates to one documented format such as ISO YYYY-MM-DD.",
    "number_stored_as_text": "Remove currency symbols and grouping commas, then convert the values to numbers.",
    "wrong_length_id": "Check IDs against their documented length; this does not prove identifier validity.",
    "negative_quantity": "Check whether the negative quantity is a valid return or correction; otherwise fix it.",
    "future_date": "Check whether this is a valid planned date; otherwise correct it.",
    "percentage_above_100": "Verify the value and units; a percentage bounded to 0–100 must not exceed 100.",
    "iqr_outlier": "Review outliers for entry errors, but keep valid extreme observations.",
    "arithmetic_mismatch": "Recalculate using quantity, price, and applicable discounts; repair only confirmed errors.",
}


def _top_issues(issues: List[Issue], top_n: int) -> List[Issue]:
    severity_rank = {"high": 0, "medium": 1, "low": 2}
    return sorted(
        issues,
        key=lambda issue: (
            -len(issue["rows"]),
            severity_rank[issue["severity"]],
            issue["type"],
            issue["column"] or "",
        ),
    )[:top_n]


def generate_markdown_report(
    issues: Iterable[Issue], title: str = "Spreadsheet Quality Report", top_n: int = 5
) -> str:
    """Return a self-contained Markdown report without changing source data."""
    issue_list = list(issues)
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    score = compute_quality_score(issue_list)
    type_counts = Counter(issue["type"] for issue in issue_list)
    lines = [
        f"# {title}",
        "",
        f"## Quality score: {score:.1f}/100",
        "",
        "This score is a deterministic cleaning-priority indicator, not a probability or validated measure of dataset accuracy.",
        "",
        "## Issue counts",
        "",
        "| Issue type | Issue objects | Example rows affected |",
        "|---|---:|---:|",
    ]
    if issue_list:
        for issue_type in sorted(type_counts):
            affected = sum(
                len(issue["rows"]) for issue in issue_list if issue["type"] == issue_type
            )
            lines.append(f"| {issue_type} | {type_counts[issue_type]} | {affected} |")
    else:
        lines.append("| No issues detected | 0 | 0 |")

    lines.extend(["", "## Top issues", ""])
    if not issue_list:
        lines.append("No issues were detected by the configured rules.")
    for rank, issue in enumerate(_top_issues(issue_list, top_n), start=1):
        examples = ", ".join(str(row) for row in issue["rows"][:3]) or "None"
        lines.extend(
            [
                f"### {rank}. {issue['type']} — {len(issue['rows'])} affected row(s)",
                "",
                f"- **Severity:** {issue['severity']}",
                f"- **Column:** {issue['column'] or 'Whole row'}",
                f"- **Example rows (up to 3):** {examples}",
                f"- **Explanation:** {issue['explanation']}",
                f"- **Suggested fix:** {_SUGGESTED_FIXES.get(issue['type'], 'Review the affected rows and apply a documented cleaning rule.')}",
                "",
            ]
        )

    lines.extend(
        [
            "## How this was computed",
            "",
            "1. Each detector returns issue objects with a severity and affected row numbers.",
            "2. Each issue object subtracts its severity weight exactly once, regardless of how many rows it contains.",
            "3. `score = max(0, 100 - sum(severity weights))`, rounded to one decimal place.",
            f"4. Weights: low={SEVERITY_WEIGHTS['low']:g}, medium={SEVERITY_WEIGHTS['medium']:g}, high={SEVERITY_WEIGHTS['high']:g}.",
            "5. Top issues are sorted by affected-row count, then severity, type, and column. At most three example rows are shown per issue.",
            "",
            "**The severity weights are heuristic, not validated.** A lower score means more reported cleaning work under this rubric; it does not establish that a dataset is inaccurate or unusable.",
            "",
        ]
    )
    return "\n".join(lines)


def write_markdown_report(
    path: Union[Path, str], issues: Iterable[Issue], title: str = "Spreadsheet Quality Report"
) -> Path:
    """Write a new Markdown report; source spreadsheet data is never edited."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(generate_markdown_report(issues, title=title), encoding="utf-8")
    return output
