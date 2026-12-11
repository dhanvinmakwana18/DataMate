"""Split-conformal and conformalized quantile prediction intervals."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from backend.agents.preprocessing import make_tabular_preprocessor


@dataclass
class PredictionIntervals:
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Return the finite-sample split-conformal quantile.

    An infinite result means the calibration set is too small for a finite
    interval at the requested miscoverage level.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Conformity scores must be a non-empty finite vector.")
    n = len(values)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        return float("inf")
    return float(np.quantile(values, level, method="higher"))


def _finite_quantile_or_raise(scores: np.ndarray, alpha: float) -> float:
    quantile = conformal_quantile(scores, alpha)
    if not np.isfinite(quantile):
        required = max(1, int(np.ceil(1 / alpha - 1)))
        raise ValueError(f"Insufficient calibration rows for a finite {1 - alpha:.0%} interval; at least {required} are required.")
    return quantile


def prediction_interval_metrics(
    y_true: np.ndarray,
    intervals: PredictionIntervals,
    alpha: float,
) -> Dict[str, Any]:
    """Measure coverage, width, and Winkler interval score on held-out rows."""
    actual = np.asarray(y_true, dtype=float)
    lower = np.asarray(intervals.lower, dtype=float)
    upper = np.asarray(intervals.upper, dtype=float)
    if actual.ndim != 1 or actual.shape != lower.shape or actual.shape != upper.shape or len(actual) == 0:
        raise ValueError("Interval bounds and targets must be non-empty vectors of equal shape.")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("Interval evaluation requires finite targets and bounds.")
    if np.any(lower > upper):
        raise ValueError("Every lower interval bound must be <= its upper bound.")
    widths = upper - lower
    covered = (actual >= lower) & (actual <= upper)
    below = actual < lower
    above = actual > upper
    interval_score = widths + (2 / alpha) * (lower - actual) * below + (2 / alpha) * (actual - upper) * above
    coverage = float(np.mean(covered))
    return {
        "rows": int(len(actual)),
        "nominal_coverage": float(1 - alpha),
        "empirical_coverage": coverage,
        "coverage_gap": float(coverage - (1 - alpha)),
        "average_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
        "interval_score": float(np.mean(interval_score)),
    }


class SplitConformalRegressor:
    """Absolute-residual split-conformal wrapper around a fitted regressor."""

    def __init__(self, model, alpha: float = 0.1):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1.")
        self.model = model
        self.alpha = alpha
        self.quantile_: Optional[float] = None

    def fit(self, X_calibration, y_calibration):
        predictions = np.asarray(self.model.predict(X_calibration), dtype=float)
        actual = np.asarray(y_calibration, dtype=float)
        self.quantile_ = _finite_quantile_or_raise(np.abs(actual - predictions), self.alpha)
        return self

    def predict_intervals(self, X) -> PredictionIntervals:
        if self.quantile_ is None:
            raise RuntimeError("SplitConformalRegressor is not fitted.")
        point = np.asarray(self.model.predict(X), dtype=float)
        return PredictionIntervals(point=point, lower=point - self.quantile_, upper=point + self.quantile_)


class ConformalizedQuantileRegressor:
    """CQR using train-fitted conditional quantiles and held-out conformity."""

    def __init__(self, alpha: float = 0.1, quantile_estimator=None, random_state: int = 42):
        if not 0 < alpha < 0.5:
            raise ValueError("CQR requires 0 < alpha < 0.5.")
        self.alpha = alpha
        self.quantile_estimator = quantile_estimator
        self.random_state = random_state
        self.models_: Dict[str, Any] = {}
        self.quantile_: Optional[float] = None

    def _new_model(self, quantile: float, X_train):
        if self.quantile_estimator is None:
            estimator = GradientBoostingRegressor(
                loss="quantile",
                alpha=quantile,
                n_estimators=100,
                random_state=self.random_state,
            )
        else:
            estimator = clone(self.quantile_estimator)
            if "alpha" not in estimator.get_params():
                raise ValueError("The quantile estimator must expose an 'alpha' parameter.")
            estimator.set_params(alpha=quantile)
        return Pipeline([
            ("preprocessor", make_tabular_preprocessor(X_train)),
            ("model", estimator),
        ])

    def fit(self, X_train, y_train, X_calibration, y_calibration):
        targets = {
            "lower": self.alpha / 2,
            "median": 0.5,
            "upper": 1 - self.alpha / 2,
        }
        for name, quantile in targets.items():
            model = self._new_model(quantile, X_train)
            model.fit(X_train, y_train)
            self.models_[name] = model
        lower = np.asarray(self.models_["lower"].predict(X_calibration), dtype=float)
        upper = np.asarray(self.models_["upper"].predict(X_calibration), dtype=float)
        actual = np.asarray(y_calibration, dtype=float)
        scores = np.maximum(lower - actual, actual - upper)
        self.quantile_ = _finite_quantile_or_raise(scores, self.alpha)
        return self

    def predict_intervals(self, X) -> PredictionIntervals:
        if self.quantile_ is None or set(self.models_) != {"lower", "median", "upper"}:
            raise RuntimeError("ConformalizedQuantileRegressor is not fitted.")
        lower = np.asarray(self.models_["lower"].predict(X), dtype=float) - self.quantile_
        upper = np.asarray(self.models_["upper"].predict(X), dtype=float) + self.quantile_
        point = np.asarray(self.models_["median"].predict(X), dtype=float)
        # Extreme negative corrections can collapse an interval. Represent that
        # honestly as a zero-width interval rather than reversing its bounds.
        collapsed = lower > upper
        if np.any(collapsed):
            midpoint = (lower[collapsed] + upper[collapsed]) / 2
            lower[collapsed] = midpoint
            upper[collapsed] = midpoint
        return PredictionIntervals(point=point, lower=lower, upper=upper)
