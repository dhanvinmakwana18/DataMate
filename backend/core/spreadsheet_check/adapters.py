"""Deterministic adapters that present other tabular formats as CSVTable."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import List, Optional, Tuple, Union

from .models import CSVTable


def _stringify(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def load_xlsx(
    path: Union[Path, str], sheet_name: Optional[str] = None
) -> CSVTable:
    """Read one XLSX sheet without altering cell text or writing a CSV copy."""
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ImportError("XLSX support requires the optional openpyxl package.") from exc

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        worksheet = workbook[sheet_name] if sheet_name else workbook.active
        rows = worksheet.iter_rows(values_only=True)
        try:
            header = next(rows)
        except StopIteration:
            return CSVTable(fieldnames=(), rows=(), source_rows=())

        fieldnames = tuple(_stringify(value) for value in header)
        data_rows: List[Tuple[str, ...]] = []
        source_rows: List[int] = []
        for source_row, values in enumerate(rows, start=2):
            data_rows.append(tuple(_stringify(value) for value in values))
            source_rows.append(source_row)
        return CSVTable(
            fieldnames=fieldnames,
            rows=tuple(data_rows),
            source_rows=tuple(source_rows),
        )
    finally:
        workbook.close()


def load_protein(path: Union[Path, str]) -> CSVTable:
    """Read the two-column Qian/Sejnowski protein sequence format.

    Comments, ``end``/``<end>`` markers, and ``<>`` sequence boundaries are
    structural syntax, not data or blank rows. Real blank lines after data
    starts are preserved for checking.
    ``source_rows`` retains physical file line numbers for raw-data review.
    """
    data_rows: List[Tuple[str, ...]] = []
    source_rows: List[int] = []
    data_started = False

    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for source_row, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if stripped.startswith("#"):
                continue
            if not stripped:
                if data_started:
                    data_rows.append(("", ""))
                    source_rows.append(source_row)
                continue
            if stripped in {"<>", "end", "<end>"}:
                data_started = True
                continue

            parts = stripped.split()
            if len(parts) != 2:
                raise ValueError(
                    f"{path}: expected two fields at line {source_row}, found {len(parts)}"
                )
            data_started = True
            data_rows.append((parts[0], parts[1]))
            source_rows.append(source_row)

    return CSVTable(
        fieldnames=("amino_acid", "secondary_structure"),
        rows=tuple(data_rows),
        source_rows=tuple(source_rows),
    )


def load_table(path: Union[Path, str]) -> CSVTable:
    """Dispatch to the appropriate read-only adapter by file suffix."""
    from .models import load_csv

    source = Path(path)
    suffix = source.suffix.casefold()
    if suffix == ".csv":
        return load_csv(source)
    if suffix == ".xlsx":
        return load_xlsx(source)
    if suffix in {".train", ".test"}:
        return load_protein(source)
    raise ValueError(f"Unsupported spreadsheet format: {source}")
