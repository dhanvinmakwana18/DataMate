"""Deterministic data-quality diagnostics used before model fitting.

The analyzer reports issues only; it does not impute, encode, or remove rows.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from backend.agents.leakage_guard import find_time_column


class DataQualityEnhancer:
    """Detect mixed types, temporal gaps, distribution drift, and IQR outliers."""

    def __init__(self, iqr_multiplier: float = 1.5, drift_threshold: float = 0.5):
        self.iqr_multiplier = iqr_multiplier
        # Standardized mean difference; 0.5 is a conventional medium effect.
        self.drift_threshold = drift_threshold

    def analyze(
        self,
        df: pd.DataFrame,
        time_col: Optional[str] = None,
        source_col: Optional[str] = None,
    ) -> Dict[str, Any]:
        time_col = time_col or find_time_column(df)
        report = {
            "mixed_types": self.detect_mixed_types(df),
            "time_series_gaps": self.detect_time_series_gaps(df, time_col),
            "source_drift": self.detect_source_drift(df, source_col=source_col, time_col=time_col),
            "iqr_outliers": self.detect_iqr_outliers(df),
            "time_column": time_col,
        }
        alerts = []
        if report["mixed_types"]:
            alerts.append(f"Mixed value types detected in {len(report['mixed_types'])} column(s).")
        if report["time_series_gaps"].get("irregular_intervals"):
            alerts.append(f"Irregular time spacing detected at {report['time_series_gaps']['irregular_intervals']} interval(s).")
        if report["source_drift"]:
            alerts.append(f"Distribution drift detected in {len(report['source_drift'])} numeric column(s).")
        if report["iqr_outliers"]:
            alerts.append(f"Extreme IQR outliers detected in {len(report['iqr_outliers'])} numeric column(s).")
        report["alerts"] = alerts
        return report

    @staticmethod
    def detect_mixed_types(df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
        mixed = {}
        for column in df.select_dtypes(include=["object", "string"]).columns:
            values = df[column].dropna()
            if values.empty:
                continue
            text = values.astype(str).str.strip()
            text = text[text != ""]
            numeric = pd.to_numeric(text, errors="coerce")
            numeric_count = int(numeric.notna().sum())
            text_count = int(numeric.isna().sum())
            if numeric_count and text_count:
                mixed[str(column)] = {"numeric_count": numeric_count, "text_count": text_count}
        return mixed

    @staticmethod
    def detect_time_series_gaps(df: pd.DataFrame, time_col: Optional[str]) -> Dict[str, Any]:
        empty = {"time_column": time_col, "irregular_intervals": 0, "gaps": []}
        if not time_col or time_col not in df or len(df) < 3:
            return empty
        timestamps = pd.to_datetime(df[time_col], errors="coerce").dropna().sort_values()
        if len(timestamps) < 3:
            return empty
        deltas = timestamps.diff().dropna().dt.total_seconds().to_numpy(dtype=float)
        positive = deltas[deltas > 0]
        if not len(positive):
            return empty
        expected = float(np.median(positive))
        irregular = ~np.isclose(deltas, expected, rtol=1e-9, atol=1e-9)
        gaps = []
        for position in np.flatnonzero(irregular)[:20]:
            gaps.append({
                "previous": timestamps.iloc[int(position)].isoformat(),
                "current": timestamps.iloc[int(position) + 1].isoformat(),
                "observed_seconds": float(deltas[position]),
                "expected_seconds": expected,
            })
        return {
            "time_column": time_col,
            "expected_interval_seconds": expected,
            "irregular_intervals": int(irregular.sum()),
            "gaps": gaps,
        }

    def detect_source_drift(
        self,
        df: pd.DataFrame,
        source_col: Optional[str] = None,
        time_col: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Compare numeric distributions between sources or time halves."""
        groups = []
        if source_col and source_col in df.columns:
            groups = [(str(label), part) for label, part in df.groupby(source_col, sort=True)]
        elif time_col and time_col in df.columns and len(df) >= 4:
            ordered = df.assign(_time=pd.to_datetime(df[time_col], errors="coerce")).sort_values("_time")
            midpoint = len(ordered) // 2
            groups = [("early", ordered.iloc[:midpoint]), ("late", ordered.iloc[midpoint:])]
        if len(groups) < 2:
            return {}

        drift = {}
        for column in df.select_dtypes(include=[np.number]).columns:
            group_values = [pd.to_numeric(part[column], errors="coerce").dropna().to_numpy() for _, part in groups]
            if any(len(values) < 2 for values in group_values):
                continue
            means = np.array([values.mean() for values in group_values])
            pooled_variance = np.mean([values.var(ddof=1) for values in group_values])
            scale = float(np.sqrt(pooled_variance))
            if scale == 0:
                standardized_shift = 0.0 if np.ptp(means) == 0 else float("inf")
            else:
                standardized_shift = float(np.ptp(means) / scale)
            if standardized_shift > self.drift_threshold:
                drift[str(column)] = {
                    "standardized_mean_shift": standardized_shift,
                    "threshold": self.drift_threshold,
                    "group_means": [float(value) for value in means],
                }
        return drift

    def detect_iqr_outliers(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        outliers = {}
        for column in df.select_dtypes(include=[np.number]).columns:
            values = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(values) < 4:
                continue
            q1, q3 = float(values.quantile(0.25)), float(values.quantile(0.75))
            iqr = q3 - q1
            if iqr <= 0:
                continue
            lower = q1 - self.iqr_multiplier * iqr
            upper = q3 + self.iqr_multiplier * iqr
            mask = (values < lower) | (values > upper)
            if mask.any():
                outliers[str(column)] = {
                    "count": int(mask.sum()),
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "indices": values.index[mask].tolist()[:100],
                }
        return outliers
