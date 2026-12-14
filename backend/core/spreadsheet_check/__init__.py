"""Deterministic, model-free spreadsheet-quality checks."""

from .adapters import load_protein, load_table, load_xlsx
from .detectors import (
    DETECTORS,
    detect_blank_columns,
    detect_blank_rows,
    detect_exact_duplicate_rows,
    detect_inconsistent_casing,
    detect_leading_or_trailing_whitespace,
    detect_missing_values,
    detect_near_duplicate_text,
    run_all_detectors,
)
from .models import CSVTable, Issue, load_csv

__all__ = [
    "CSVTable",
    "Issue",
    "load_csv",
    "load_xlsx",
    "load_protein",
    "load_table",
    "DETECTORS",
    "detect_exact_duplicate_rows",
    "detect_near_duplicate_text",
    "detect_missing_values",
    "detect_blank_rows",
    "detect_blank_columns",
    "detect_leading_or_trailing_whitespace",
    "detect_inconsistent_casing",
    "run_all_detectors",
]
