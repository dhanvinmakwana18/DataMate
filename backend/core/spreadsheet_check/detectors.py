"""Pure deterministic detectors for common spreadsheet-quality problems."""

from __future__ import annotations

import re
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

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


def _parse_date(value: str) -> List[Tuple[str, date]]:
    """Return only unambiguous date interpretations."""
    text = value.strip()
    if not text:
        return []
    try:
        if "T" in text:
            return [("ISO", datetime.fromisoformat(text).date())]
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return [("ISO", datetime.strptime(text, "%Y-%m-%d").date())]
    except ValueError:
        return []
    formats = (
        ("DD/MM/YYYY", "%d/%m/%Y"),
        ("MM/DD/YYYY", "%m/%d/%Y"),
        ("DD-MM-YYYY", "%d-%m-%Y"),
        ("MM-DD-YYYY", "%m-%d-%Y"),
    )
    parsed: List[Tuple[str, date]] = []
    for label, format_string in formats:
        try:
            parsed.append((label, datetime.strptime(text, format_string).date()))
        except ValueError:
            pass
    return parsed if len(parsed) == 1 else []


def detect_mixed_date_formats(table: CSVTable) -> List[Issue]:
    """Find columns mixing unambiguous date representations."""
    issues: List[Issue] = []
    for column_index, column in enumerate(table.fieldnames):
        parsed_by_row: Dict[int, Tuple[str, date]] = {}
        for row_number, row in enumerate(table.rows, start=1):
            parsed = _parse_date(_cell(row, column_index))
            if parsed:
                parsed_by_row[row_number] = parsed[0]
        counts = Counter(value[0] for value in parsed_by_row.values())
        if len(counts) < 2:
            continue
        dominant = min(counts, key=lambda name: (-counts[name], name))
        rows = sorted(
            row for row, value in parsed_by_row.items() if value[0] != dominant
        )
        issues.append(
            {
                "type": "mixed_date_format",
                "severity": "medium",
                "column": column,
                "rows": rows,
                "explanation": (
                    f"Column '{column}' mixes date formats {sorted(counts)}; "
                    f"rows {_row_list(rows)} differ from the dominant {dominant} format."
                ),
            }
        )
    return issues


def _parse_decimal(value: str) -> Optional[Decimal]:
    """Parse plain or currency/grouped numbers without accepting bad grouping."""
    text = value.strip()
    if not text:
        return None
    currency = re.match(r"^(₹|rs\.?|inr)\s*", text, flags=re.IGNORECASE)
    if currency:
        text = text[currency.end() :].strip()
    if "," in text:
        signless = text.lstrip("+-")
        integer_part = signless.split(".", 1)[0]
        western = r"\d{1,3}(?:,\d{3})+"
        indian = r"\d{1,2}(?:,\d{2})*,\d{3}"
        if not re.fullmatch(f"(?:{western}|{indian})", integer_part):
            return None
        text = text.replace(",", "")
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def detect_numbers_stored_as_text(table: CSVTable) -> List[Issue]:
    """Find numeric values carrying currency symbols or thousands grouping."""
    issues: List[Issue] = []
    for column_index, column in enumerate(table.fieldnames):
        rows = []
        for row_number, row in enumerate(table.rows, start=1):
            value = _cell(row, column_index)
            formatted = "," in value or bool(
                re.match(r"^\s*(₹|rs\.?|inr)\s*", value, flags=re.IGNORECASE)
            )
            if formatted and _parse_decimal(value) is not None:
                rows.append(row_number)
        if rows:
            issues.append(
                {
                    "type": "number_stored_as_text",
                    "severity": "low",
                    "column": column,
                    "rows": rows,
                    "explanation": (
                        f"Column '{column}' stores formatted numbers as text in rows "
                        f"{_row_list(rows)}; remove currency symbols/grouping before numeric analysis."
                    ),
                }
            )
    return issues


def detect_wrong_length_ids(
    table: CSVTable, expected_lengths: Optional[Mapping[str, int]] = None
) -> List[Issue]:
    """Check ID lengths only; no checksum or government validation is performed."""
    configured = {
        key.casefold().replace(" ", "_"): value
        for key, value in (expected_lengths or {}).items()
    }
    issues: List[Issue] = []
    for column_index, column in enumerate(table.fieldnames):
        normalized = column.casefold().replace(" ", "_")
        if normalized not in configured and normalized != "gstin":
            # Other identifiers require an explicit documented length. A modal
            # length is not a schema and would flag legitimate variable-length IDs.
            continue
        values = {
            row_number: _cell(row, column_index).strip()
            for row_number, row in enumerate(table.rows, start=1)
            if _cell(row, column_index).strip()
        }
        if not values:
            continue
        expected = configured.get(normalized)
        if expected is None:
            expected = 15
        rows = [row for row, value in values.items() if len(value) != expected]
        if rows:
            issues.append(
                {
                    "type": "wrong_length_id",
                    "severity": "high",
                    "column": column,
                    "rows": rows,
                    "explanation": (
                        f"Column '{column}' has IDs whose length differs from the expected "
                        f"{expected} characters in rows {_row_list(rows)}. This is a length check only."
                    ),
                }
            )
    return issues


def detect_impossible_values(
    table: CSVTable, reference_date: Optional[date] = None
) -> List[Issue]:
    """Find negative quantities, future dates, and percentages above 100."""
    today = reference_date or date.today()
    issues: List[Issue] = []
    for column_index, column in enumerate(table.fieldnames):
        normalized = column.casefold().replace(" ", "_")
        negative_rows: List[int] = []
        percentage_rows: List[int] = []
        future_rows: List[int] = []
        for row_number, row in enumerate(table.rows, start=1):
            value = _cell(row, column_index)
            number = _parse_decimal(value)
            if "quantity" in normalized and number is not None and number < 0:
                negative_rows.append(row_number)
            if ("percent" in normalized or "%" in column) and number is not None and number > 100:
                percentage_rows.append(row_number)
            parsed = _parse_date(value)
            if parsed and parsed[0][1] > today:
                future_rows.append(row_number)
        for issue_type, rows, explanation in (
            "negative_quantity",
            negative_rows,
            f"Column '{column}' contains negative quantities, which are impossible for this field.",
        ), (
            "percentage_above_100",
            percentage_rows,
            f"Column '{column}' contains percentages above 100.",
        ), (
            "future_date",
            future_rows,
            f"Column '{column}' contains dates after {today.isoformat()}.",
        ):
            if rows:
                issues.append(
                    {
                        "type": issue_type,
                        "severity": "high",
                        "column": column,
                        "rows": rows,
                        "explanation": f"{explanation} Rows: {_row_list(rows)}.",
                    }
                )
    return issues


def _quantile(values: Sequence[float], probability: float) -> float:
    position = (len(values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] + (values[upper] - values[lower]) * fraction


def _categorical_numeric_column(column: str) -> bool:
    normalized = column.casefold().replace(" ", "_")
    return (
        normalized == "id"
        or normalized.endswith("_id")
        or normalized.endswith("_code")
        or normalized in {"month_number", "month", "zip", "zipcode", "postal_code"}
        or bool(re.search(r"[a-z]ID$", column))
        or "date" in normalized
        or "year" in normalized
    )


def detect_iqr_outliers(table: CSVTable) -> List[Issue]:
    """Find numeric values outside Q1 - 1.5*IQR and Q3 + 1.5*IQR."""
    issues: List[Issue] = []
    for column_index, column in enumerate(table.fieldnames):
        if _categorical_numeric_column(column):
            continue
        values: Dict[int, float] = {}
        for row_number, row in enumerate(table.rows, start=1):
            number = _parse_decimal(_cell(row, column_index))
            if number is not None and number.is_finite():
                values[row_number] = float(number)
        if len(values) < 4 or len(values) != len(_nonblank_row_numbers(table)):
            continue
        ordered = sorted(values.values())
        q1, q3 = _quantile(ordered, 0.25), _quantile(ordered, 0.75)
        iqr = q3 - q1
        if iqr < 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows = [row for row, value in values.items() if value < lower or value > upper]
        if rows:
            issues.append(
                {
                    "type": "iqr_outlier",
                    "severity": "medium",
                    "column": column,
                    "rows": rows,
                    "explanation": (
                        f"Column '{column}' has IQR outliers in rows {_row_list(rows)} "
                        f"(bounds {lower:g} to {upper:g})."
                    ),
                }
            )
    return issues


def detect_arithmetic_mismatch(table: CSVTable) -> List[Issue]:
    """Check total = quantity * unit price when all three columns exist."""
    normalized = {
        re.sub(r"[^a-z0-9]", "", column.casefold()): column
        for column in table.fieldnames
    }
    quantity_name = next((name for name in ("quantity", "qty") if name in normalized), None)
    price_name = next(
        (name for name in ("unitprice", "unitpricerupee", "price") if name in normalized),
        None,
    )
    total_name = next(
        (name for name in ("total", "totalrupee", "totalprice") if name in normalized),
        None,
    )
    if not (quantity_name and price_name and total_name):
        return []
    quantity_index = table.fieldnames.index(normalized[quantity_name])
    price_index = table.fieldnames.index(normalized[price_name])
    total_index = table.fieldnames.index(normalized[total_name])
    discount_index = (
        table.fieldnames.index(normalized["discount"]) if "discount" in normalized else None
    )
    rows = []
    for row_number, row in enumerate(table.rows, start=1):
        quantity = _parse_decimal(_cell(row, quantity_index))
        price = _parse_decimal(_cell(row, price_index))
        total = _parse_decimal(_cell(row, total_index))
        if None in (quantity, price, total):
            continue
        expected = quantity * price
        discount = (
            _parse_decimal(_cell(row, discount_index))
            if discount_index is not None
            else None
        )
        if discount is not None and 0 <= discount <= 1:
            expected *= 1 - discount
        if abs(total - expected) > Decimal("0.000001"):
            rows.append(row_number)
    if not rows:
        return []
    return [
        {
            "type": "arithmetic_mismatch",
            "severity": "high",
            "column": normalized[total_name],
            "rows": rows,
            "explanation": (
                f"Rows {_row_list(rows)} have {normalized[total_name]} != "
                f"{normalized[quantity_name]} × {normalized[price_name]}"
                + (" after applying the fractional discount" if discount_index is not None else "")
                + "."
            ),
        }
    ]


DETECTORS = (
    detect_exact_duplicate_rows,
    detect_near_duplicate_text,
    detect_missing_values,
    detect_blank_rows,
    detect_blank_columns,
    detect_leading_or_trailing_whitespace,
    detect_inconsistent_casing,
    detect_mixed_date_formats,
    detect_numbers_stored_as_text,
    detect_wrong_length_ids,
    detect_iqr_outliers,
    detect_arithmetic_mismatch,
)


def run_all_detectors(table: CSVTable, reference_date: Optional[date] = None) -> List[Issue]:
    """Run every detector in a stable order."""
    issues = [issue for detector in DETECTORS for issue in detector(table)]
    issues.extend(detect_impossible_values(table, reference_date=reference_date))
    return issues
