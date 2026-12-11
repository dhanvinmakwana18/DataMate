"""Rolling-origin forecast evaluation with strict past-to-future boundaries."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import numpy as np


@dataclass(frozen=True)
class RollingOriginSplit:
    """Integer positions for one expanding-window forecast evaluation."""

    train_indices: np.ndarray
    test_indices: np.ndarray
    gap: int

    @property
    def test_start(self) -> int:
        return int(self.test_indices[0])

    @property
    def train_end(self) -> int:
        return int(self.train_indices[-1]) + 1


def rolling_origin_splits(
    n_samples: int,
    horizon: int,
    n_splits: int = 3,
    min_train_size: int = 5,
    gap: int = 0,
) -> List[RollingOriginSplit]:
    """Return up to ``n_splits`` contiguous, expanding-window splits.

    Every fold forecasts exactly ``horizon`` rows. Earlier folds are dropped
    when history is insufficient; no fold is synthesized with a shorter horizon.
    """
    for name, value in {
        "n_samples": n_samples,
        "horizon": horizon,
        "n_splits": n_splits,
        "min_train_size": min_train_size,
        "gap": gap,
    }.items():
        if not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer.")
    if n_samples < 0 or horizon < 1 or n_splits < 1 or min_train_size < 1 or gap < 0:
        raise ValueError("Require n_samples >= 0, horizon/n_splits/min_train_size >= 1, and gap >= 0.")

    latest_test_start = n_samples - horizon
    max_folds = 1 + (latest_test_start - min_train_size - gap) // horizon
    if latest_test_start < min_train_size + gap or max_folds < 1:
        return []
    fold_count = min(n_splits, int(max_folds))
    first_test_start = latest_test_start - (fold_count - 1) * horizon

    splits = []
    for test_start in range(first_test_start, latest_test_start + 1, horizon):
        train_end = test_start - gap
        splits.append(RollingOriginSplit(
            train_indices=np.arange(0, train_end, dtype=int),
            test_indices=np.arange(test_start, test_start + horizon, dtype=int),
            gap=gap,
        ))
    return splits


def forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    naive_scale: float = 0.0,
) -> Dict[str, Any]:
    """Compute MAE, RMSE, and optionally MASE for one forecast vector."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("Forecast and actual arrays must have identical shapes.")
    if actual.ndim != 1 or len(actual) == 0:
        raise ValueError("Forecast evaluation requires non-empty one-dimensional arrays.")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Forecast and actual arrays must contain only finite values.")

    errors = actual - predicted
    absolute = np.abs(errors)
    mae = float(np.mean(absolute))
    result = {"mae": mae, "rmse": float(np.sqrt(np.mean(errors ** 2))), "mase": None}
    if naive_scale > 0:
        result["mase"] = float(mae / naive_scale)
        result["mase_status"] = "computed"
    else:
        # MASE is undefined for a zero naive denominator, including 0/0.
        result["mase_status"] = "undefined_zero_naive_scale"
    return result


def evaluate_rolling_forecaster(
    values: np.ndarray,
    splits: List[RollingOriginSplit],
    forecast_fn: Callable[[np.ndarray, int], np.ndarray],
) -> Dict[str, Any]:
    """Evaluate a callable independently at every forecast origin.

    ``forecast_fn(train_history, horizon)`` receives only past observations.
    """
    if not splits:
        return {"status": "insufficient_data", "folds": []}

    series = np.asarray(values, dtype=float)
    fold_results = []
    absolute_numerator = 0.0
    squared_numerator = 0.0
    scaled_absolute_errors: List[float] = []
    mase_status = "computed"
    horizon_errors: Dict[int, List[float]] = {}
    horizon_scales: Dict[int, List[float]] = {}

    for fold_number, split in enumerate(splits, start=1):
        train = series[split.train_indices]
        actual = series[split.test_indices]
        # Generate through the gap so trend/seasonal positions align with the
        # first test target, then discard the unavailable gap targets.
        predicted_with_gap = np.asarray(
            forecast_fn(train.copy(), split.gap + len(actual)), dtype=float
        )
        if predicted_with_gap.shape != (split.gap + len(actual),):
            raise ValueError("Forecast callable returned an incorrect horizon shape.")
        predicted = predicted_with_gap[split.gap:]
        differences = np.diff(train)
        naive_scale = float(np.mean(np.abs(differences))) if len(differences) else 0.0
        metrics = forecast_metrics(actual, predicted, naive_scale=naive_scale)
        errors = actual - predicted
        absolute_numerator += float(np.abs(errors).sum())
        squared_numerator += float((errors ** 2).sum())
        if naive_scale > 0:
            scaled_absolute_errors.extend((np.abs(errors) / naive_scale).tolist())
        else:
            mase_status = "undefined_zero_naive_scale"
        for position, error in enumerate(errors, start=1):
            horizon_errors.setdefault(position, []).append(float(error))
            horizon_scales.setdefault(position, []).append(naive_scale)
        fold_results.append({
            "fold": fold_number,
            "train_rows": int(len(train)),
            "test_rows": int(len(actual)),
            "train_end": split.train_end,
            "test_start": split.test_start,
            "gap": split.gap,
            **metrics,
        })

    count = int(sum(fold["test_rows"] for fold in fold_results))
    overall_mae = absolute_numerator / count
    overall_mase = (
        float(np.mean(scaled_absolute_errors))
        if mase_status == "computed" and scaled_absolute_errors
        else None
    )

    per_horizon = []
    for horizon, errors in sorted(horizon_errors.items()):
        errors_array = np.asarray(errors)
        scales = np.asarray(horizon_scales[horizon])
        horizon_mase = None
        if np.all(scales > 0):
            horizon_mase = float(np.mean(np.abs(errors_array) / scales))
        per_horizon.append({
            "horizon": horizon,
            "mae": float(np.mean(np.abs(errors_array))),
            "rmse": float(np.sqrt(np.mean(errors_array ** 2))),
            "mase": horizon_mase,
            "mase_status": "computed" if horizon_mase is not None else "undefined_zero_naive_scale",
        })

    return {
        "status": "evaluated",
        "fold_count": len(fold_results),
        "mae": float(overall_mae),
        "rmse": float(np.sqrt(squared_numerator / count)),
        "mase": overall_mase,
        "mase_status": mase_status,
        "folds": fold_results,
        "per_horizon": per_horizon,
    }
