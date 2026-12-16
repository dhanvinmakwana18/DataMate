"""Independent ground-truth labeling and set-based detector evaluation.

The oracle in this module is intentionally separate from detectors.py. It labels
objective patterns from raw CSVTable cells. Near-duplicate evaluation additionally
requires reviewed labels for every one-edit candidate returned by this module.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from itertools import combinations
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .models import CSVTable, Issue


_FACT_TYPES = (
    "exact_duplicate_row",
    "near_duplicate_text",
    "missing_value",
    "blank_row",
    "blank_column",
    "leading_or_trailing_whitespace",
    "inconsistent_casing",
    "mixed_date_format",
    "number_stored_as_text",
    "wrong_length_id",
    "negative_quantity",
    "future_date",
    "percentage_above_100",
    "iqr_outlier",
    "arithmetic_mismatch",
)
_CITY_ALIASES = {"bombay": "mumbai", "bangalore": "bengaluru"}


def _blank(row: Sequence[str]) -> bool:
    return not row or all(not value.strip() for value in row)


def _cell(row: Sequence[str], index: int) -> str:
    return row[index] if index < len(row) else ""


def _normalized(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def _canonical_city(value: str, column: str) -> str:
    normalized = _normalized(value)
    if "city" in column.casefold():
        return _CITY_ALIASES.get(normalized, normalized)
    return normalized


def _oracle_number(value: str) -> Optional[Decimal]:
    """Independently parse a plain or formatted numeric cell."""
    text = value.strip()
    text = re.sub(r"^(₹|rs\.?|inr)\s*", "", text, flags=re.IGNORECASE).strip()
    if "," in text:
        whole = text.lstrip("+-").split(".", 1)[0]
        if not (
            re.fullmatch(r"\d{1,3}(?:,\d{3})+", whole)
            or re.fullmatch(r"\d{1,2}(?:,\d{2})*,\d{3}", whole)
        ):
            return None
        text = text.replace(",", "")
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _oracle_date(value: str) -> Optional[Tuple[str, date]]:
    """Parse ISO and unambiguous slash/dash dates independently."""
    text = value.strip()
    try:
        if "T" in text:
            return "ISO", datetime.fromisoformat(text).date()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return "ISO", datetime.strptime(text, "%Y-%m-%d").date()
        match = re.fullmatch(r"(\d{1,2})([/\-])(\d{1,2})\2(\d{4})", text)
        if not match:
            return None
        first, separator, second, year = match.groups()
        first_number, second_number = int(first), int(second)
        if first_number > 12 and second_number <= 12:
            day, month, label = first_number, second_number, "DD" + separator + "MM" + separator + "YYYY"
        elif second_number > 12 and first_number <= 12:
            month, day, label = first_number, second_number, "MM" + separator + "DD" + separator + "YYYY"
        else:
            return None
        return label, date(int(year), month, day)
    except ValueError:
        return None


def _column_key(column: str) -> str:
    return column.casefold().replace(" ", "_")


def _oracle_categorical_numeric(column: str) -> bool:
    key = _column_key(column)
    return (
        key == "id"
        or key.endswith("_id")
        or key.endswith("_code")
        or key in {"month_number", "month", "zip", "zipcode", "postal_code"}
        or bool(re.search(r"[a-z]ID$", column))
        or "date" in key
        or "year" in key
    )


def objective_ground_truth(
    table: CSVTable,
    reference_date: Optional[date] = None,
    expected_lengths: Optional[Mapping[str, int]] = None,
) -> Dict[str, Set[object]]:
    """Exhaustively label all objective facts in one table."""
    truth: Dict[str, Set[object]] = {name: set() for name in _FACT_TYPES}
    today = reference_date or date.today()
    configured_lengths = {
        key.casefold().replace(" ", "_"): value
        for key, value in (expected_lengths or {}).items()
    }
    nonblank_rows = [
        number for number, row in enumerate(table.rows, 1) if not _blank(row)
    ]

    duplicate_groups: Dict[Tuple[str, ...], List[int]] = {}
    for number, row in enumerate(table.rows, 1):
        if _blank(row):
            truth["blank_row"].add(number)
        else:
            duplicate_groups.setdefault(tuple(row), []).append(number)
    for rows in duplicate_groups.values():
        if len(rows) > 1:
            truth["exact_duplicate_row"].add(frozenset(rows))

    for index, column in enumerate(table.fieldnames):
        column_has_value = False
        for number in nonblank_rows:
            value = _cell(table.rows[number - 1], index)
            if value.strip():
                column_has_value = True
            else:
                truth["missing_value"].add((column, number))
            if value.strip() and value != value.strip():
                truth["leading_or_trailing_whitespace"].add((column, number))
        if not column_has_value:
            truth["blank_column"].add(column)
        if column.strip() and column != column.strip():
            truth["leading_or_trailing_whitespace"].add((column, 0))

        casing_groups: Dict[str, Dict[str, List[int]]] = {}
        near_groups: Dict[str, Dict[str, List[int]]] = {}
        for number in nonblank_rows:
            value = _cell(table.rows[number - 1], index)
            if not value.strip():
                continue
            casing_groups.setdefault(_normalized(value), {}).setdefault(
                value.strip(), []
            ).append(number)
            near_groups.setdefault(_canonical_city(value, column), {}).setdefault(
                value, []
            ).append(number)

        for variants in casing_groups.values():
            case_preserving = {" ".join(value.split()) for value in variants}
            if len(case_preserving) > 1:
                rows = frozenset(
                    number for members in variants.values() for number in members
                )
                truth["inconsistent_casing"].add((column, rows))

        for canonical, variants in near_groups.items():
            uses_alias = any(
                "city" in column.casefold()
                and _normalized(value) in _CITY_ALIASES
                and _normalized(value) != canonical
                for value in variants
            )
            if len(variants) > 1 or uses_alias:
                rows = frozenset(
                    number for members in variants.values() for number in members
                )
                truth["near_duplicate_text"].add((column, rows))

    # Independent value/date/ID/or statistical labels. No detector function is called.
    for index, column in enumerate(table.fieldnames):
        key = _column_key(column)
        dates: Dict[int, Tuple[str, date]] = {}
        numeric: Dict[int, Decimal] = {}
        identifiers: Dict[int, str] = {}
        for number in nonblank_rows:
            value = _cell(table.rows[number - 1], index)
            parsed_date = _oracle_date(value)
            if parsed_date:
                dates[number] = parsed_date
                if parsed_date[1] > today:
                    truth["future_date"].add((column, number))
            parsed_number = _oracle_number(value)
            if parsed_number is not None:
                numeric[number] = parsed_number
                if "," in value or re.match(
                    r"^\s*(₹|rs\.?|inr)\s*", value, flags=re.IGNORECASE
                ):
                    truth["number_stored_as_text"].add((column, number))
                if "quantity" in key and parsed_number < 0:
                    truth["negative_quantity"].add((column, number))
                if ("percent" in key or "%" in column) and parsed_number > 100:
                    truth["percentage_above_100"].add((column, number))
            if value.strip():
                identifiers[number] = value.strip()

        date_counts = Counter(value[0] for value in dates.values())
        if len(date_counts) > 1:
            dominant = min(date_counts, key=lambda name: (-date_counts[name], name))
            for number, value in dates.items():
                if value[0] != dominant:
                    truth["mixed_date_format"].add((column, number))

        if identifiers and (key == "gstin" or key in configured_lengths):
            expected = configured_lengths.get(key, 15 if key == "gstin" else None)
            for number, value in identifiers.items():
                if len(value) != expected:
                    truth["wrong_length_id"].add((column, number))

        if (
            len(numeric) >= 4
            and len(numeric) == len(nonblank_rows)
            and not _oracle_categorical_numeric(column)
        ):
            import numpy as np

            ordered = sorted(float(value) for value in numeric.values())
            q1, q3 = np.percentile(ordered, [25, 75], method="linear")
            iqr = q3 - q1
            if iqr >= 0:
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                for number, value in numeric.items():
                    if float(value) < lower or float(value) > upper:
                        truth["iqr_outlier"].add((column, number))

    columns = {
        re.sub(r"[^a-z0-9]", "", column.casefold()): index
        for index, column in enumerate(table.fieldnames)
    }
    quantity = next((columns[name] for name in ("quantity", "qty") if name in columns), None)
    price = next(
        (columns[name] for name in ("unitprice", "unitpricerupee", "price") if name in columns),
        None,
    )
    total = next(
        (columns[name] for name in ("total", "totalrupee", "totalprice") if name in columns),
        None,
    )
    if quantity is not None and price is not None and total is not None:
        total_column = table.fieldnames[total]
        discount = columns.get("discount")
        for number in nonblank_rows:
            row = table.rows[number - 1]
            quantity_value = _oracle_number(_cell(row, quantity))
            price_value = _oracle_number(_cell(row, price))
            total_value = _oracle_number(_cell(row, total))
            if (
                quantity_value is None
                or price_value is None
                or total_value is None
            ):
                continue
            expected = quantity_value * price_value
            discount_value = (
                _oracle_number(_cell(row, discount)) if discount is not None else None
            )
            if discount_value is not None and 0 <= discount_value <= 1:
                expected *= 1 - discount_value
            if abs(total_value - expected) > Decimal("0.000001"):
                truth["arithmetic_mismatch"].add((total_column, number))

    return truth


def predicted_facts(issues: Iterable[Issue]) -> Dict[str, Set[object]]:
    """Convert detector issue objects into the oracle's fact representation."""
    predicted: Dict[str, Set[object]] = {name: set() for name in _FACT_TYPES}
    for issue in issues:
        issue_type = issue["type"]
        if issue_type not in predicted:
            continue  # This evaluator is intentionally scoped to its original fact types.
        column = issue["column"]
        rows = issue["rows"]
        if issue_type in {"exact_duplicate_row"}:
            predicted[issue_type].add(frozenset(rows))
        elif issue_type in {"near_duplicate_text", "inconsistent_casing"}:
            predicted[issue_type].add((column, frozenset(rows)))
        elif issue_type == "blank_row":
            predicted[issue_type].update(rows)
        elif issue_type == "blank_column":
            predicted[issue_type].add(column)
        else:
            predicted[issue_type].update((column, number) for number in rows)
    return predicted


def score_facts(
    truth: Set[object], predicted: Set[object]
) -> Dict[str, object]:
    """Return TP/FP/FN and undefined-safe precision/recall."""
    true_positive = len(truth & predicted)
    false_positive = len(predicted - truth)
    false_negative = len(truth - predicted)
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": (
            true_positive / precision_denominator
            if precision_denominator
            else None
        ),
        "recall": true_positive / recall_denominator if recall_denominator else None,
    }


def _is_one_edit(left: str, right: str) -> bool:
    """Recognize one edit without using the detector's dynamic-programming code."""
    if left == right or abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right)) == 1
    if len(left) > len(right):
        left, right = right, left
    for skip in range(len(right)):
        if left == right[:skip] + right[skip + 1 :]:
            return True
    return False


def one_edit_candidates(table: CSVTable) -> Set[Tuple[str, str, str]]:
    """Enumerate every distinct normalized one-edit, single-word text pair."""
    candidates: Set[Tuple[str, str, str]] = set()
    for index, column in enumerate(table.fieldnames):
        values = {
            _normalized(_cell(row, index))
            for row in table.rows
            if _normalized(_cell(row, index)).isalpha()
            and len(_normalized(_cell(row, index))) >= 4
        }
        for left, right in combinations(sorted(values), 2):
            if _is_one_edit(left, right):
                candidates.add((column, left, right))
    return candidates


def fact_types() -> Tuple[str, ...]:
    return _FACT_TYPES
