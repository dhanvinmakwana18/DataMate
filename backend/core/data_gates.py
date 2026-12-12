"""Fail-closed data gates for Part 2 experimental model routing."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd


class GateStatus(str, Enum):
    ALLOWED = "ALLOWED"
    WARNING = "WARNING"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class GateReport:
    status: GateStatus
    reason_codes: Tuple[str, ...]
    dataset_profile: Dict[str, Any]
    baseline_route: str
    candidate_routes: Tuple[str, ...] = ()
    likelihood: Optional[str] = None

    @property
    def evaluation_allowed(self) -> bool:
        return self.status != GateStatus.BLOCKED and bool(self.candidate_routes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "reason_codes": list(self.reason_codes),
            "dataset_profile": self.dataset_profile,
            "baseline_route": self.baseline_route,
            "candidate_routes": list(self.candidate_routes),
            "likelihood": self.likelihood,
            "evaluation_allowed": self.evaluation_allowed,
        }


def _report(errors, warnings, profile, baseline, candidates=(), likelihood=None) -> GateReport:
    if errors:
        status = GateStatus.BLOCKED
        candidates = ()
    elif warnings:
        status = GateStatus.WARNING
    else:
        status = GateStatus.ALLOWED
    return GateReport(
        status=status,
        reason_codes=tuple(errors + warnings),
        dataset_profile=profile,
        baseline_route=baseline,
        candidate_routes=tuple(candidates) if not errors else (),
        likelihood=likelihood,
    )


def validate_deepar_panel(
    df: pd.DataFrame,
    series_col: str = "series_id",
    time_col: str = "timestamp",
    target_col: str = "target",
    context_length: int = 24,
    horizon: int = 4,
    n_splits: int = 3,
    future_covariates_known: bool = False,
    target_kind: str = "real",
) -> GateReport:
    """Validate panel data before allowing a global DeepAR experiment.

    The minimum history is derived from the configured context and evaluation
    windows; it is not presented as a universal DeepAR hyperparameter.
    """
    errors, warnings = [], []
    if context_length < 1 or horizon < 1 or n_splits < 1:
        raise ValueError("context_length, horizon, and n_splits must be positive.")
    if target_kind not in {"real", "count"}:
        raise ValueError("target_kind must be 'real' or 'count'.")
    minimum_rows = context_length + horizon * (n_splits + 2)
    profile: Dict[str, Any] = {
        "rows": int(len(df)),
        "minimum_rows_per_series": minimum_rows,
        "target_kind": target_kind,
    }
    required = {series_col, time_col, target_col}
    missing = sorted(required - set(df.columns))
    if missing or df.empty:
        errors.extend(["INVALID_PANEL_SCHEMA", "EMPTY_DATASET"] if df.empty else ["INVALID_PANEL_SCHEMA"])
        profile["missing_columns"] = missing
        return _report(errors, warnings, profile, "forecaster")
    if future_covariates_known is not True and set(df.columns) != required:
        errors.append("FUTURE_COVARIATES_UNAVAILABLE")
    if df[series_col].isna().any() or df[series_col].astype(str).str.strip().eq("").any():
        errors.append("INVALID_SERIES_ID")
    if df.duplicated(subset=[series_col, time_col]).any():
        errors.append("DUPLICATE_TIMESTAMPS")

    work = df.copy()
    work[time_col] = pd.to_datetime(work[time_col], errors="coerce")
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    if work[time_col].isna().any():
        errors.append("INVALID_TIMESTAMP")
    numeric_target = work[target_col].replace([np.inf, -np.inf], np.nan)
    if numeric_target.isna().any():
        errors.append("INVALID_TARGET")
    if target_kind == "count" and (
        numeric_target.dropna().lt(0).any()
        or not np.allclose(numeric_target.dropna(), np.round(numeric_target.dropna()))
    ):
        errors.append("INVALID_COUNT_TARGET")

    series_ids = work[series_col].dropna().astype(str).unique().tolist()
    profile["series_count"] = len(series_ids)
    if len(series_ids) < 2:
        errors.append("GLOBAL_LEARNING_NOT_TESTABLE")

    eligible_ids = []
    excluded = {}
    frequencies = set()
    for series_id, group in work.groupby(series_col, sort=True):
        key = str(series_id)
        if len(group) < minimum_rows:
            excluded[key] = int(len(group))
            continue
        ordered = group.sort_values(time_col, kind="stable")
        deltas = ordered[time_col].diff().dropna()
        if deltas.empty or (deltas <= pd.Timedelta(0)).any():
            errors.append("INVALID_TEMPORAL_ORDER")
            continue
        median = deltas.median()
        if not (deltas == median).all():
            errors.append("IRREGULAR_TIME_SERIES")
            continue
        eligible_ids.append(key)
        frequencies.add(median)

    if len(frequencies) > 1:
        errors.append("INCOMPATIBLE_FREQUENCIES")
    if excluded:
        profile["excluded_series"] = excluded
        warnings.append("SERIES_EXCLUDED_SHORT_HISTORY")
    if len(eligible_ids) < 2:
        errors.append("INSUFFICIENT_PANEL")
    if len(eligible_ids) < 3:
        warnings.append("COLD_START_NOT_EVALUABLE")

    profile.update({
        "eligible_series_ids": eligible_ids,
        "eligible_series_count": len(eligible_ids),
        "evaluation_modes": ["seen_series_future"] + (["unseen_series_cold_start"] if len(eligible_ids) >= 3 else []),
    })
    likelihood = "negative_binomial" if target_kind == "count" else "gaussian"
    return _report(
        errors,
        warnings,
        profile,
        baseline="rolling_origin_baselines" if not errors else "forecaster",
        candidates=("deepar_smoke",),
        likelihood=likelihood,
    )


def validate_anomaly_evaluation(
    df: pd.DataFrame,
    label_col: Optional[str] = None,
    label_provenance: Optional[str] = None,
    labels_are_model_generated: bool = False,
    allow_approved_benchmark: bool = False,
    benchmark_id: Optional[str] = None,
    benchmark_version: Optional[str] = None,
    benchmark_seed: Optional[int] = None,
    benchmark_label_provenance: Optional[str] = None,
) -> GateReport:
    """Require verified labels or an explicitly approved labeled benchmark."""
    errors, warnings = [], []
    profile: Dict[str, Any] = {"rows": int(len(df))}
    if df.empty:
        errors.append("EMPTY_DATASET")
    if labels_are_model_generated:
        errors.append("MODEL_GENERATED_LABELS")

    if label_col is not None:
        if label_col not in df.columns:
            errors.append("LABEL_COLUMN_MISSING")
        elif not label_provenance:
            errors.append("LABEL_PROVENANCE_REQUIRED")
        else:
            labels = df[label_col]
            if labels.isna().any() or not labels.isin([-1, 0, 1]).all():
                errors.append("INVALID_ANOMALY_LABELS")
            else:
                unique_labels = sorted(set(labels.unique()))
                if set(unique_labels) == {-1, 1}:
                    labels_for_count = labels.replace(-1, 0)
                else:
                    labels_for_count = labels
                counts = labels_for_count.value_counts()
                minority_count = int(counts.min()) if not counts.empty else 0
                profile["class_counts"] = {str(int(key)): int(value) for key, value in counts.items()}
                if len(counts) < 2:
                    errors.append("LABEL_CLASSES_INSUFFICIENT")
                elif minority_count < 3:
                    warnings.append("LIMITED_LABEL_SUPPORT")
            profile["labels_source"] = label_provenance
    else:
        if not allow_approved_benchmark:
            errors.append("LABELS_REQUIRED")
        else:
            if not benchmark_id:
                errors.append("BENCHMARK_ID_REQUIRED")
            if not benchmark_version:
                errors.append("BENCHMARK_VERSION_REQUIRED")
            if benchmark_seed is None:
                errors.append("BENCHMARK_SEED_REQUIRED")
            if not benchmark_label_provenance:
                errors.append("BENCHMARK_LABEL_PROVENANCE_REQUIRED")
            warnings.append("APPROVED_SYNTHETIC_OR_PUBLIC_BENCHMARK")
            profile.update({
                "labels_source": benchmark_label_provenance,
                "benchmark_id": benchmark_id,
                "benchmark_version": benchmark_version,
                "benchmark_seed": benchmark_seed,
            })

    return _report(
        errors,
        warnings,
        profile,
        baseline="isolation_forest" if not errors else "isolation_forest_scores_only",
        candidates=("isolation_forest", "autoencoder_experiment"),
    )


def validate_tabular_task(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
    enable_deep: bool = False,
    baseline_results: Optional[Dict[str, Any]] = None,
) -> GateReport:
    """Route tabular experiments through classical baselines before deep models."""
    errors, warnings = [], []
    if task_type not in {"classification", "regression"}:
        raise ValueError("task_type must be 'classification' or 'regression'.")
    profile: Dict[str, Any] = {"rows": int(len(df)), "task_type": task_type}
    if df.empty or target_col not in df.columns:
        errors.append("INVALID_TABULAR_SCHEMA")
    elif df[target_col].isna().any():
        errors.append("INVALID_TARGET")
    elif task_type == "classification" and df[target_col].nunique() < 2:
        errors.append("LABEL_CLASSES_INSUFFICIENT")

    baseline_models = [
        "logistic_regression" if task_type == "classification" else "linear_regression",
        "random_forest",
        "xgboost",
    ]
    profile["baseline_models"] = baseline_models
    candidates = []
    if enable_deep:
        score = (baseline_results or {}).get("score")
        if score is None or not np.isfinite(score):
            errors.append("BASELINE_RESULTS_REQUIRED")
        else:
            candidates = ["resnet", "ft_transformer"]
            warnings.append("DEEP_EXPERIMENT_REQUIRES_COMPARISON")
    return _report(
        errors,
        warnings,
        profile,
        baseline="sklearn_baselines",
        candidates=candidates,
    )
