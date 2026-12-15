"""Compare the eight generated CSVs with their planted ground-truth problems."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from backend.core.spreadsheet_check import load_csv, run_all_detectors


DETECTOR_GROUND_TRUTH_TYPES = {
    "exact_duplicate_row": {"duplicate_customer"},
    "near_duplicate_text": {"city_case_variant", "city_spelling_variant", "city_spacing_variant"},
    "missing_value": {"missing_value"},
    "blank_row": {"blank_row"},
    "blank_column": {"blank_column"},
    "leading_or_trailing_whitespace": {"trailing_whitespace", "leading_whitespace"},
    "inconsistent_casing": {"city_case_variant"},
    "mixed_date_format": {"mixed_date_format"},
    "number_stored_as_text": {"rupee_amount_text_indian_grouping"},
    "wrong_length_id": {"gstin_wrong_length"},
    "negative_quantity": {"negative_quantity"},
    "future_date": {"future_date"},
    "percentage_above_100": {"percentage_above_100"},
    "iqr_outlier": {"iqr_outlier"},
    "arithmetic_mismatch": {"total_mismatch"},
}
REFERENCE_DATE = date(2027, 1, 1)


def _metric(tp: int, fp: int, fn: int) -> Dict[str, object]:
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def _format(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def evaluate_ground_truth(directory: Path) -> Dict[str, object]:
    directory = Path(directory)
    manifest = json.loads((directory / "ground_truth.json").read_text(encoding="utf-8"))
    tables = {name: load_csv(directory / name) for name in manifest["csv_files"]}
    predicted = {
        name: run_all_detectors(table, reference_date=REFERENCE_DATE)
        for name, table in tables.items()
    }

    rows: List[Dict[str, object]] = []
    misses: List[Dict[str, object]] = []
    false_alarms: List[Dict[str, object]] = []
    for detector, ground_types in DETECTOR_GROUND_TRUTH_TYPES.items():
        expected_facts = set()
        expected_evidence: Dict[object, dict] = {}
        context_facts = set()
        for problem in manifest["problems"]:
            if problem["type"] not in ground_types:
                continue
            filename, column, row = problem["file"], problem["column"], problem["row"]
            if detector == "exact_duplicate_row":
                fact = (filename, frozenset({row, problem["duplicate_of_row"]}))
            elif detector == "blank_column":
                fact = (filename, column, None)
            else:
                fact = (filename, column, row)
            expected_facts.add(fact)
            expected_evidence[fact] = problem

            if detector in {"near_duplicate_text", "inconsistent_casing"}:
                expected_value = str(problem.get("expected", ""))
                table = tables[filename]
                index = table.fieldnames.index(column)
                for source_row, values in enumerate(table.rows, 1):
                    if index < len(values) and values[index] == expected_value:
                        context_facts.add((filename, column, source_row))
            if detector == "missing_value":
                for other in manifest["problems"]:
                    if other["file"] == filename and other["type"] == "blank_column":
                        blank_column = other["column"]
                        table = tables[filename]
                        index = table.fieldnames.index(blank_column)
                        for source_row, values in enumerate(table.rows, 1):
                            if values and any(value.strip() for value in values):
                                context_facts.add((filename, blank_column, source_row))

        predicted_facts = set()
        predicted_evidence: Dict[object, dict] = {}
        for filename, issues in predicted.items():
            for issue in issues:
                if issue["type"] != detector:
                    continue
                if detector == "exact_duplicate_row":
                    fact = (filename, frozenset(issue["rows"]))
                    predicted_facts.add(fact)
                    predicted_evidence[fact] = issue
                elif detector == "blank_column":
                    fact = (filename, issue["column"], None)
                    predicted_facts.add(fact)
                    predicted_evidence[fact] = issue
                else:
                    for row in issue["rows"]:
                        fact = (filename, issue["column"], row)
                        predicted_facts.add(fact)
                        predicted_evidence[fact] = issue

        true_positive = expected_facts & predicted_facts
        false_positive = predicted_facts - expected_facts - context_facts
        false_negative = expected_facts - predicted_facts
        rows.append({"type": detector, "support": len(expected_facts), **_metric(
            len(true_positive), len(false_positive), len(false_negative)
        )})
        for fact in sorted(false_negative, key=str):
            evidence = expected_evidence[fact]
            misses.append({
                "type": detector,
                "file": evidence["file"],
                "column": evidence["column"],
                "row": sorted(fact[1]) if detector == "exact_duplicate_row" else evidence["row"],
                "ground_truth_type": evidence["type"],
                "observed": evidence.get("observed"),
                "expected": evidence.get("expected"),
            })
        for fact in sorted(false_positive, key=str):
            evidence = predicted_evidence[fact]
            false_alarms.append({
                "type": detector,
                "file": fact[0],
                "column": evidence["column"],
                "row": sorted(fact[1]) if detector == "exact_duplicate_row" else fact[2],
                "explanation": evidence["explanation"],
            })
    return {"rows": rows, "misses": misses, "false_alarms": false_alarms}


def markdown_report(result: Dict[str, object]) -> str:
    lines = [
        "# Spreadsheet-check ground-truth evaluation",
        "",
        "Eight synthetic CSVs compared with every planted problem in `ground_truth.json`.",
        f"Reference date for future-date checks: `{REFERENCE_DATE.isoformat()}`.",
        "",
        "Row-level scoring is used except exact duplicates (duplicate groups) and blank columns (whole columns). Clean canonical variants and the original row of a duplicate are context, not false alarms.",
        "",
        "| Problem type | Ground truth | TP | FP | FN | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['type']} | {row['support']} | {row['tp']} | {row['fp']} | {row['fn']} | "
            f"{_format(row['precision'])} | {_format(row['recall'])} |"
        )
    lines.extend(["", "## Misses (false negatives)", ""])
    if not result["misses"]:
        lines.append("None.")
    for miss in result["misses"]:
        lines.append(
            f"- `{miss['type']}`: `{miss['file']}`, column `{miss['column']}`, row `{miss['row']}` "
            f"({miss['ground_truth_type']}; observed={miss['observed']!r}, expected={miss['expected']!r})"
        )
    lines.extend(["", "## False alarms (false positives)", ""])
    if not result["false_alarms"]:
        lines.append("None.")
    for alarm in result["false_alarms"]:
        lines.append(
            f"- `{alarm['type']}`: `{alarm['file']}`, column `{alarm['column']}`, "
            f"row `{alarm['row']}` — {alarm['explanation']}"
        )
    lines.extend([
        "",
        "## Meaning of the metrics",
        "",
        "Precision is the fraction of reported facts supported by ground truth. Recall is the fraction of ground-truth facts detected. N/A means the denominator is zero, not a perfect score.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_ground_truth(args.directory)
    report = markdown_report(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    for row in result["rows"]:
        print(
            f"{row['type']} | TP={row['tp']} FP={row['fp']} FN={row['fn']} "
            f"P={_format(row['precision'])} R={_format(row['recall'])}"
        )
    print(f"Misses: {len(result['misses'])}")
    print(f"False alarms: {len(result['false_alarms'])}")
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
