"""Pure deterministic detectors for common spreadsheet-quality problems."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .models import CSVTable, Issue


_CITY_ALIASES = {
    "bombay": "mumbai",
    "bangalore": "bengaluru",
}


def _cell(row: Sequence[str], column_index: int) -> str:
    return row[column_index] if column_index < len(row) else ""


def _is_blank_row(row: Sequence[str]) -> bool:
    return not row or all(value.strip() == "" for value in row)


def _nonblank_row_numbers(table: CSVTable) -> List[int]:
    return [
        row_number
        for row_number, row in enumerate(table.rows, start=1)
        if not _is_blank_row(row)
    ]


def _row_list(rows: Sequence[int]) -> str:
    return ", ".join(str(row) for row in rows)


def detect_exact_duplicate_rows(table: CSVTable) -> List[Issue]:
    """Find nonblank rows whose raw CSV cells are exactly identical."""
    groups: Dict[Tuple[str, ...], List[int]] = {}
    for row_number, row in enumerate(table.rows, start=1):
        if not _is_blank_row(row):
            groups.setdefault(tuple(row), []).append(row_number)

    issues: List[Issue] = []
    for rows in groups.values():
        if len(rows) > 1:
            issues.append(
                {
                    "type": "exact_duplicate_row",
                    "severity": "medium",
                    "column": None,
                    "rows": rows,
                    "explanation": f"Rows {_row_list(rows)} contain exactly identical values.",
                }
            )
    return issues


def _normalized_text(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def _canonical_text(value: str, column: str) -> str:
    normalized = _normalized_text(value)
    if "city" in column.casefold():
        return _CITY_ALIASES.get(normalized, normalized)
    return normalized


def _levenshtein_distance(left: str, right: str) -> int:
    """Compute edit distance using insertions, deletions, and substitutions."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def _eligible_for_spelling_check(
    value: str, column: str, column_keyword: Optional[str]
) -> bool:
    # Restrict fuzzy matching to single words in selected columns. Real-data
    # review showed that Iran/Iraq and similar launch-site names are distinct,
    # not typos. Callers can explicitly opt into other columns when justified.
    if column_keyword is not None and column_keyword.casefold() not in column.casefold():
        return False
    return len(value) >= 4 and value.isalpha()


def detect_near_duplicate_text(
    table: CSVTable, spelling_column_keyword: Optional[str] = "city"
) -> List[Issue]:
    """Find text variants differing by case, spacing, aliases, or one edit.

    One-edit matching is limited to city columns by default. Pass
    ``spelling_column_keyword=None`` to opt into fuzzy matching in every column.
    """
    issues: List[Issue] = []
    for column_index, column in enumerate(table.fieldnames):
        # canonical value -> raw variant -> row numbers
        groups: Dict[str, Dict[str, List[int]]] = {}
        for row_number, row in enumerate(table.rows, start=1):
            value = _cell(row, column_index)
            if _is_blank_row(row) or value.strip() == "":
                continue
            canonical = _canonical_text(value, column)
            groups.setdefault(canonical, {}).setdefault(value, []).append(row_number)

        keys = list(groups)
        parents = list(range(len(keys)))

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(left: int, right: int) -> None:
            left_root, right_root = find(left), find(right)
            if left_root != right_root:
                parents[right_root] = left_root

        for left_index, left in enumerate(keys):
            if not _eligible_for_spelling_check(left, column, spelling_column_keyword):
                continue
            for right_index in range(left_index):
                right = keys[right_index]
                if (
                    _eligible_for_spelling_check(right, column, spelling_column_keyword)
                    and _levenshtein_distance(left, right) == 1
                ):
                    union(left_index, right_index)

        clusters: Dict[int, List[str]] = {}
        for index, key in enumerate(keys):
            clusters.setdefault(find(index), []).append(key)

        for cluster_keys in clusters.values():
            variants: Dict[str, List[int]] = {}
            for key in cluster_keys:
                for value, rows in groups[key].items():
                    variants.setdefault(value, []).extend(rows)
            uses_known_alias = any(
                "city" in column.casefold()
                and _normalized_text(value) in _CITY_ALIASES
                and _canonical_text(value, column) != _normalized_text(value)
                for value in variants
            )
            if len(variants) < 2 and not uses_known_alias:
                continue
            ordered_variants = sorted(variants, key=lambda value: (min(variants[value]), value))
            rows = sorted(row for variant_rows in variants.values() for row in variant_rows)
            shown = ", ".join(repr(value) for value in ordered_variants)
            if len(variants) == 1:
                explanation = (
                    f"Column '{column}' contains known spelling alias {shown} in rows "
                    f"{_row_list(rows)}; normalize it to '{cluster_keys[0]}'."
                )
            else:
                explanation = (
                    f"Column '{column}' contains similar values {shown} in rows "
                    f"{_row_list(rows)}. Normalize case, spaces, and spelling before comparing."
                )
            issues.append(
                {
                    "type": "near_duplicate_text",
                    "severity": "low",
                    "column": column,
                    "rows": rows,
                    "explanation": explanation,
                }
            )
    return issues


def detect_missing_values(table: CSVTable) -> List[Issue]:
    """Report empty cells per column, excluding wholly blank rows."""
    issues: List[Issue] = []
    nonblank_rows = set(_nonblank_row_numbers(table))
    for column_index, column in enumerate(table.fieldnames):
        rows = [
            row_number
            for row_number in sorted(nonblank_rows)
            if _cell(table.rows[row_number - 1], column_index).strip() == ""
        ]
        if rows:
            issues.append(
                {
                    "type": "missing_value",
                    "severity": "medium",
                    "column": column,
                    "rows": rows,
                    "explanation": (
                        f"Column '{column}' has empty values in rows {_row_list(rows)}. "
                        "Completely blank rows are reported separately."
                    ),
                }
            )
    return issues


def detect_blank_rows(table: CSVTable) -> List[Issue]:
    rows = [
        row_number
        for row_number, row in enumerate(table.rows, start=1)
        if _is_blank_row(row)
    ]
    if not rows:
        return []
    return [
        {
            "type": "blank_row",
            "severity": "medium",
            "column": None,
            "rows": rows,
            "explanation": f"Rows {_row_list(rows)} are completely blank.",
        }
    ]


def detect_blank_columns(table: CSVTable) -> List[Issue]:
    issues: List[Issue] = []
    nonblank_rows = _nonblank_row_numbers(table)
    candidate_rows = nonblank_rows or list(range(1, len(table.rows) + 1))
    for column_index, column in enumerate(table.fieldnames):
        populated = any(
            _cell(table.rows[row_number - 1], column_index).strip() != ""
            for row_number in nonblank_rows
        )
        if not populated:
            issues.append(
                {
                    "type": "blank_column",
                    "severity": "high",
                    "column": column,
                    "rows": candidate_rows,
                    "explanation": f"Column '{column}' is empty in every data row.",
                }
            )
    return issues


def detect_leading_or_trailing_whitespace(table: CSVTable) -> List[Issue]:
    """Find cell/header whitespace; row 0 identifies the header."""
    issues: List[Issue] = []
    for column in table.fieldnames:
        if column.strip() and column != column.strip():
            issues.append(
                {
                    "type": "leading_or_trailing_whitespace",
                    "severity": "low",
                    "column": column,
                    "rows": [0],
                    "explanation": f"Header '{column}' has leading or trailing spaces.",
                }
            )
    for column_index, column in enumerate(table.fieldnames):
        rows = []
        for row_number, row in enumerate(table.rows, start=1):
            value = _cell(row, column_index)
            if not _is_blank_row(row) and value.strip() and value != value.strip():
                rows.append(row_number)
        if rows:
            issues.append(
                {
                    "type": "leading_or_trailing_whitespace",
                    "severity": "low",
                    "column": column,
                    "rows": rows,
                    "explanation": (
                        f"Column '{column}' has leading or trailing spaces in rows {_row_list(rows)}."
                    ),
                }
            )
    return issues


def detect_inconsistent_casing(table: CSVTable) -> List[Issue]:
    """Find values that differ only by capitalization within one column."""
    issues: List[Issue] = []
    for column_index, column in enumerate(table.fieldnames):
        groups: Dict[str, Dict[str, List[int]]] = {}
        for row_number, row in enumerate(table.rows, start=1):
            value = _cell(row, column_index)
            if _is_blank_row(row) or value.strip() == "":
                continue
            normalized = _normalized_text(value)
            groups.setdefault(normalized, {}).setdefault(value.strip(), []).append(row_number)

        for variants in groups.values():
            spacing_normalized = {" ".join(value.split()) for value in variants}
            if len(spacing_normalized) < 2:
                continue
            rows = sorted(row for variant_rows in variants.values() for row in variant_rows)
            shown = ", ".join(repr(value) for value in sorted(variants))
            issues.append(
                {
                    "type": "inconsistent_casing",
                    "severity": "low",
                    "column": column,
                    "rows": rows,
                    "explanation": (
                        f"Column '{column}' uses inconsistent capitalization: {shown} "
                        f"in rows {_row_list(rows)}."
                    ),
                }
            )
    return issues


DETECTORS = (
    detect_exact_duplicate_rows,
    detect_near_duplicate_text,
    detect_missing_values,
    detect_blank_rows,
    detect_blank_columns,
    detect_leading_or_trailing_whitespace,
    detect_inconsistent_casing,
)


def run_all_detectors(table: CSVTable) -> List[Issue]:
    """Run every detector in a stable order."""
    return [issue for detector in DETECTORS for issue in detector(table)]
