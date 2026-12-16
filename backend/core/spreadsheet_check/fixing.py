"""Copy-only deterministic fixes with a complete change log and undo."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TypedDict, Union

from .detectors import _parse_date, _parse_decimal
from .models import CSVTable, load_csv


class Change(TypedDict):
    file: str
    row: int
    column: Optional[str]
    before: object
    after: object
    reason: str


@dataclass
class FixResult:
    original_table: CSVTable
    fixed_table: CSVTable
    changes: List[Change] = field(default_factory=list)
    skipped: List[Change] = field(default_factory=list)
    input_path: Optional[Path] = None
    output_path: Optional[Path] = None
    change_log_path: Optional[Path] = None
    original_bytes: Optional[bytes] = None


def _record(
    changes: List[Change],
    file: str,
    row: int,
    column: Optional[str],
    before: object,
    after: object,
    reason: str,
) -> None:
    changes.append(
        {
            "file": file,
            "row": row,
            "column": column,
            "before": before,
            "after": after,
            "reason": reason,
        }
    )


def _numeric_value(value: Decimal) -> Tuple[object, str]:
    if value == value.to_integral_value():
        integer = int(value)
        return integer, str(integer)
    return float(value), format(value.normalize(), "f")


def _is_ambiguous_date(value: str) -> bool:
    text = value.strip()
    if not re.fullmatch(r"\d{1,2}([/\-])\d{1,2}\1\d{4}", text):
        return False
    formats = (
        "%d/%m/%Y" if "/" in text else "%d-%m-%Y",
        "%m/%d/%Y" if "/" in text else "%m-%d-%Y",
    )
    valid = 0
    for format_string in formats:
        try:
            datetime.strptime(text, format_string)
            valid += 1
        except ValueError:
            pass
    return valid > 1


def _write_table(path: Path, table: CSVTable) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(table.fieldnames)
        writer.writerows(table.rows)


def apply_fixes(table: CSVTable, file_name: str = "<memory>") -> FixResult:
    """Return a fixed copy and leave the supplied CSVTable untouched."""
    changes: List[Change] = []
    skipped: List[Change] = []
    fieldnames = list(table.fieldnames)
    rows: List[List[str]] = [list(row) for row in table.rows]

    # 1. Trim headers and cells.
    for index, value in enumerate(fieldnames):
        trimmed = value.strip()
        if trimmed != value:
            _record(changes, file_name, 0, value, value, trimmed, "trim_whitespace")
            fieldnames[index] = trimmed
    for row_number, row in enumerate(rows, start=1):
        for index, value in enumerate(row):
            trimmed = value.strip()
            if trimmed != value:
                _record(
                    changes, file_name, row_number, fieldnames[index], value, trimmed,
                    "trim_whitespace",
                )
                row[index] = trimmed

    # 2. Convert only formatted numeric text to unformatted numeric literals.
    for row_number, row in enumerate(rows, start=1):
        for index, value in enumerate(row):
            formatted = "," in value or bool(
                re.match(r"^(₹|rs\.?|inr)\s*", value, flags=re.IGNORECASE)
            )
            number = _parse_decimal(value) if formatted else None
            if number is not None:
                typed, literal = _numeric_value(number)
                _record(
                    changes, file_name, row_number, fieldnames[index], value, typed,
                    "convert_number_as_text",
                )
                row[index] = literal

    # 3. Convert only unambiguous dates to ISO; explicitly report ambiguous skips.
    for row_number, row in enumerate(rows, start=1):
        for index, value in enumerate(row):
            parsed = _parse_date(value)
            if parsed:
                iso_value = parsed[0][1].isoformat()
                if iso_value != value:
                    _record(
                        changes, file_name, row_number, fieldnames[index], value, iso_value,
                        "parse_unambiguous_date",
                    )
                    row[index] = iso_value
            elif _is_ambiguous_date(value):
                _record(
                    skipped, file_name, row_number, fieldnames[index], value, value,
                    "ambiguous_date_skipped",
                )

    # 4. Standardize case within each normalized text group.
    for index, column in enumerate(fieldnames):
        groups: Dict[str, Dict[str, List[int]]] = {}
        for row_number, row in enumerate(rows, start=1):
            value = row[index] if index < len(row) else ""
            if value and any(character.isalpha() for character in value):
                normalized = " ".join(value.split()).casefold()
                groups.setdefault(normalized, {}).setdefault(value, []).append(row_number)
        for variants in groups.values():
            case_forms = {" ".join(value.split()) for value in variants}
            if len(case_forms) < 2:
                continue
            canonical = min(
                variants,
                key=lambda value: (-len(variants[value]), min(variants[value]), value),
            )
            for variant, row_numbers in variants.items():
                if variant == canonical:
                    continue
                for row_number in row_numbers:
                    _record(
                        changes, file_name, row_number, column, variant, canonical,
                        "standardize_casing",
                    )
                    rows[row_number - 1][index] = canonical

    # 5. Remove subsequent exact duplicates, preserving original row numbers in the log.
    seen = set()
    retained: List[Tuple[str, ...]] = []
    retained_source_rows: List[int] = []
    for row_number, row in enumerate(rows, start=1):
        key = tuple(row)
        blank = not row or all(not value for value in row)
        if not blank and key in seen:
            _record(
                changes, file_name, row_number, None, list(row), None,
                "remove_exact_duplicate",
            )
            continue
        if not blank:
            seen.add(key)
        retained.append(tuple(row))
        if table.source_rows is not None:
            retained_source_rows.append(table.source_rows[row_number - 1])

    fixed = CSVTable(
        fieldnames=tuple(fieldnames),
        rows=tuple(retained),
        source_rows=tuple(retained_source_rows) if table.source_rows is not None else None,
    )
    original = CSVTable(
        fieldnames=tuple(table.fieldnames),
        rows=tuple(tuple(row) for row in table.rows),
        source_rows=table.source_rows,
    )
    return FixResult(
        original_table=original,
        fixed_table=fixed,
        changes=changes,
        skipped=skipped,
    )


def run_fixes(
    input_path: Union[Path, str],
    output_path: Union[Path, str],
    change_log_path: Optional[Union[Path, str]] = None,
) -> FixResult:
    """Fix a CSV copy and prove that the original bytes were not changed."""
    source = Path(input_path)
    output = Path(output_path)
    if source.resolve() == output.resolve():
        raise ValueError("Output must differ from the original input path")
    log_path = Path(change_log_path) if change_log_path else output.with_suffix(".changes.json")
    if source.resolve() == log_path.resolve():
        raise ValueError("Change log must not overwrite the original input")

    original_bytes = source.read_bytes()
    result = apply_fixes(load_csv(source), file_name=source.name)
    result.input_path = source
    result.output_path = output
    result.change_log_path = log_path
    result.original_bytes = original_bytes
    _write_table(output, result.fixed_table)
    if source.read_bytes() != original_bytes:
        raise RuntimeError("Original input changed during the fix run")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps(
            {
                "input": str(source),
                "output": str(output),
                "changes": result.changes,
                "skipped": result.skipped,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return result


def undo_fixes(result: FixResult, undo_path: Union[Path, str]) -> Path:
    """Restore the original bytes/data to a new path, never to the source file."""
    output = Path(undo_path)
    if result.input_path and output.resolve() == result.input_path.resolve():
        raise ValueError("Undo must not overwrite the original input")
    output.parent.mkdir(parents=True, exist_ok=True)
    if result.original_bytes is not None:
        output.write_bytes(result.original_bytes)
    else:
        _write_table(output, result.original_table)
    return output
