"""Deterministic quality scoring from spreadsheet-check issue objects."""

from typing import Iterable

from .models import Issue


# Heuristic, not validated: each issue object subtracts this weight once.
SEVERITY_WEIGHTS = {"low": 1.0, "medium": 3.0, "high": 7.0}


def compute_quality_score(issues: Iterable[Issue]) -> float:
    """Return 100 minus capped severity penalties, rounded to one decimal."""
    penalty = 0.0
    for issue in issues:
        severity = issue["severity"]
        if severity not in SEVERITY_WEIGHTS:
            raise ValueError(f"Unknown issue severity: {severity}")
        penalty += SEVERITY_WEIGHTS[severity]
    return round(max(0.0, 100.0 - penalty), 1)
