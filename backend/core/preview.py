"""Preview sampling for large datasets.

Preview mode samples a bounded number of rows so large analyses stay fast.
Rules (approved spec):
- Off switch exists (--no-preview / preview=False); default ON.
- Prints and reports "PREVIEW: sampled N of M rows".
- Stratified (by the target column) when the target is known.
- Never random-sample time-ordered data: if a datetime-like column exists,
  rows are ordered by it and an evenly spaced stride sample is taken.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

PREVIEW_SAMPLE_SIZE = 10_000
RANDOM_STATE = 42


def find_time_column(df: pd.DataFrame) -> Optional[str]:
    """Return the name of a datetime-like or year column, preferring real datetimes."""
    from backend.agents.leakage_guard import find_time_column as _lg_find_time_column
    found = _lg_find_time_column(df)
    if found is not None:
        return found
    for col in df.columns:
        if df[col].dtype == object:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() >= 0.9:
                return col
    return None


def detect_target(df: pd.DataFrame) -> Optional[str]:
    """Return an explicit canonical target column if unambiguously named, else None."""
    if df is None or len(df.columns) < 2:
        return None
    canonical = {"target", "label", "y", "class", "outcome", "ground_truth"}
    matches = [col for col in df.columns if str(col).lower() in canonical]
    if len(matches) == 1:
        return matches[0]
    return None


def sample_for_preview(
    df: pd.DataFrame,
    sample_size: int = PREVIEW_SAMPLE_SIZE,
    target: Optional[str] = None,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Sample ``df`` down to ``sample_size`` rows if it is larger.

    Returns (sampled_df, info) where info is None when no sampling happened,
    otherwise a dict with keys: sampled, total, method, target.
    """
    total = len(df)
    if total <= sample_size:
        return df, None

    time_col = find_time_column(df)
    if time_col is not None:
        ordered = df.assign(_ts=pd.to_datetime(df[time_col], errors="coerce")).sort_values(
            "_ts", kind="stable", na_position="last"
        ).drop(columns="_ts")
        idx = np.linspace(0, total - 1, num=sample_size).astype(np.int64)
        sampled = ordered.iloc[idx].reset_index(drop=True)
        return sampled, {"sampled": sample_size, "total": total, "method": f"time-ordered stride on '{time_col}'", "target": None}

    tgt = target if target is not None else detect_target(df)
    if tgt is not None:
        counts = df[tgt].value_counts()
        if len(counts) >= 2 and counts.min() >= 2 and len(counts) <= sample_size:
            try:
                from sklearn.model_selection import train_test_split
                sampled, _ = train_test_split(
                    df, train_size=sample_size, stratify=df[tgt], random_state=random_state
                )
                sampled = sampled.reset_index(drop=True)
                return sampled, {"sampled": sample_size, "total": total, "method": f"stratified by '{tgt}'", "target": tgt}
            except Exception:
                pass

    sampled = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
    return sampled, {"sampled": sample_size, "total": total, "method": "random", "target": None}


def preview_message(info: Dict[str, Any]) -> str:
    return f"PREVIEW: sampled {info['sampled']} of {info['total']} rows ({info['method']})"
