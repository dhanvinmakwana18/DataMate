"""Deterministic, model-free spreadsheet-quality checks."""

from .adapters import load_protein, load_table, load_xlsx
from .detectors import (
    DETECTORS,
    detect_arithmetic_mismatch,
    detect_blank_columns,
    detect_blank_rows,
    detect_exact_duplicate_rows,
    detect_impossible_values,
    detect_inconsistent_casing,
    detect_iqr_outliers,
    detect_leading_or_trailing_whitespace,
    detect_mixed_date_formats,
    detect_missing_values,
    detect_near_duplicate_text,
    detect_numbers_stored_as_text,
    detect_wrong_length_ids,
    run_all_detectors,
)
from .fixing import Change, FixResult, apply_fixes, run_fixes, undo_fixes
from .models import CSVTable, Issue, load_csv
from .reporting import generate_markdown_report, write_markdown_report
from .scoring import SEVERITY_WEIGHTS, compute_quality_score
from .streaming import Chunk, ChunkedTable, ScanPlan, ScanResult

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
    "detect_mixed_date_formats",
    "detect_numbers_stored_as_text",
    "detect_wrong_length_ids",
    "detect_impossible_values",
    "detect_iqr_outliers",
    "detect_arithmetic_mismatch",
    "run_all_detectors",
    "SEVERITY_WEIGHTS",
    "compute_quality_score",
    "generate_markdown_report",
    "write_markdown_report",
    "Change",
    "FixResult",
    "apply_fixes",
    "run_fixes",
    "undo_fixes",
    "Chunk",
    "ChunkedTable",
    "ScanPlan",
    "ScanResult",
]
