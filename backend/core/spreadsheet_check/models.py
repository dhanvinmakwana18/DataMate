"""Data structures for deterministic spreadsheet-quality checks."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, TypedDict, Union


class Issue(TypedDict):
    """One plain-English data-quality issue."""

    type: str
    severity: str
    column: Optional[str]
    rows: List[int]
    explanation: str


@dataclass(frozen=True)
class CSVTable:
    """CSV contents with 1-based data rows; row 0 denotes the header in issues."""

    fieldnames: Tuple[str, ...]
    rows: Tuple[Tuple[str, ...], ...]
    source_rows: Optional[Tuple[int, ...]] = None


def load_csv(path: Union[Path, str]) -> CSVTable:
    """Read a CSV without dropping blank rows or converting cell values."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            fieldnames = tuple(next(reader))
        except StopIteration:
            return CSVTable(fieldnames=(), rows=())
        return CSVTable(fieldnames=fieldnames, rows=tuple(tuple(row) for row in reader))
