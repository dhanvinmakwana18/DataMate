"""Baseline-first time-series forecasting with rolling-origin validation.

Legacy interval bounds remain available for schema compatibility, but are
explicitly marked uncalibrated until the separate conformal-interval phase.
"""

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.core.prediction_intervals import (
    PredictionIntervals,
    conformal_quantile,
    prediction_interval_metrics,
)
from backend.core.temporal_validation import (
    evaluate_rolling_forecaster,
    forecast_metrics,
    rolling_origin_splits,
)

logger = logging.getLogger(__name__)


def _naive_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    return np.repeat(float(history[-1]), horizon)


def _moving_average_forecast(history: np.ndarray, horizon: int, window: int) -> np.ndarray:
    value = float(np.mean(history[-min(window, len(history)):]))
    return np.repeat(value, horizon)


def _seasonal_naive_forecast(history: np.ndarray, horizon: int, period: int) -> np.ndarray:
    if len(history) < period:
        raise ValueError(f"Seasonal-naive forecasting requires at least {period} historical rows.")
    cycle = history[-period:]
    return np.asarray([cycle[index % period] for index in range(horizon)], dtype=float)


def _linear_trend_forecast(history: np.ndarray, horizon: int) -> np.ndarray:
    if len(history) < 2:
        return _naive_forecast(history, horizon)
    x = np.arange(len(history), dtype=float)
    slope, intercept = np.polyfit(x, history, 1)
    future = np.arange(len(history), len(history) + horizon, dtype=float)
    return slope * future + intercept


class ForecasterAgent(DataMateAgent):
    """Compare simple forecasters without using the final holdout for selection."""

    def __init__(
        self,
        name: str = "ForecasterAgent",
        role: str = "Time-Series Forecaster",
        room: str = "Room 3 (Analysis)",
        default_horizon: int = 7,
    ):
        super().__init__(name=name, role=role, room=room)
        self.default_horizon = default_horizon

    @staticmethod
    def _forecast(
        model: str,
        history: np.ndarray,
        horizon: int,
        moving_average_window: int,
        seasonal_period: Optional[int],
    ) -> np.ndarray:
        if model == "naive":
            return _naive_forecast(history, horizon)
        if model == "moving_average":
            return _moving_average_forecast(history, horizon, moving_average_window)
        if model == "seasonal_naive":
            return _seasonal_naive_forecast(history, horizon, int(seasonal_period))
        if model == "linear_trend":
            return _linear_trend_forecast(history, horizon)
        raise ValueError(f"Unknown forecast model: {model}")

    @staticmethod
    def _legacy_residual_std(
        values: np.ndarray,
        model: str,
        moving_average_window: int,
        seasonal_period: Optional[int],
    ) -> float:
        """Retain the old approximation, explicitly labeled uncalibrated."""
        if model == "naive":
            residuals = np.diff(values)
        elif model == "moving_average":
            fitted = np.asarray([
                np.mean(values[max(0, index - moving_average_window):index])
                for index in range(1, len(values))
            ])
            residuals = values[1:] - fitted
        elif model == "seasonal_naive" and seasonal_period and len(values) > seasonal_period:
            residuals = values[seasonal_period:] - values[:-seasonal_period]
        else:
            x = np.arange(len(values), dtype=float)
            slope, intercept = np.polyfit(x, values, 1)
            residuals = values - (slope * x + intercept)
        return float(np.std(residuals)) if len(residuals) else 0.0

    def forecast_series(
        self,
        df: pd.DataFrame,
        date_col: str,
        value_col: str,
        horizon: Optional[int] = None,
        seasonal_period: Optional[int] = None,
        n_splits: int = 3,
        gap: int = 0,
        min_train_size: int = 5,
        moving_average_window: int = 3,
        interval_method: str = "legacy",
        alpha: float = 0.1,
    ) -> Dict[str, Any]:
        """Select a forecast on rolling validation, then evaluate one final holdout.

        The final future forecast is refitted on all history after evaluation.
        ``seasonal_period`` is opt-in; no seasonality is guessed from timestamps.
        """
        h = self.default_horizon if horizon is None else int(horizon)
        if h < 1:
            raise ValueError("Forecast horizon must be at least 1.")
        if moving_average_window < 1:
            raise ValueError("moving_average_window must be at least 1.")
        if seasonal_period is not None and seasonal_period < 1:
            raise ValueError("seasonal_period must be at least 1 when supplied.")
        if interval_method not in {"legacy", "split_conformal"}:
            raise ValueError("interval_method must be 'legacy' or 'split_conformal'.")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1.")
        if date_col not in df.columns or value_col not in df.columns:
            raise ValueError(f"Required columns '{date_col}' or '{value_col}' not present in DataFrame.")

        ts_df = df[[date_col, value_col]].copy()
        ts_df[date_col] = pd.to_datetime(ts_df[date_col], errors="coerce")
        ts_df[value_col] = pd.to_numeric(ts_df[value_col], errors="coerce")
        ts_df = ts_df.replace([np.inf, -np.inf], np.nan).dropna()
        ts_df = ts_df.sort_values(by=date_col, kind="stable").reset_index(drop=True)
        if len(ts_df) < 5:
            raise ValueError("Time-series forecasting requires at least 5 historical points.")

        values = ts_df[value_col].to_numpy(dtype=float)
        n = len(values)
        naive_val = float(values[-1])
        ma_val = float(np.mean(values[-min(moving_average_window, n):]))
        full_x = np.arange(n, dtype=float)
        trend_slope, trend_intercept = np.polyfit(full_x, values, 1)

        # The last h rows (plus an optional gap) are untouched by model selection.
        evaluation_end = max(0, n - h - gap)
        evaluation_values = values[:evaluation_end]
        final_test = values[n - h:] if evaluation_end else np.asarray([])
        splits = rolling_origin_splits(
            n_samples=len(evaluation_values),
            horizon=h,
            n_splits=n_splits,
            min_train_size=min_train_size,
            gap=gap,
        )
        if seasonal_period is not None:
            # Use common eligible origins for every candidate; a short early
            # fold must not disable seasonal-naive when later folds are valid.
            splits = [split for split in splits if len(split.train_indices) >= seasonal_period]

        candidates = ["naive", "moving_average"]
        if seasonal_period is not None:
            candidates.append("seasonal_naive")
        candidates.append("linear_trend")
        candidate_metrics: Dict[str, Dict[str, Any]] = {}
        for model in candidates:
            try:
                candidate_metrics[model] = evaluate_rolling_forecaster(
                    evaluation_values,
                    splits,
                    lambda history, steps, name=model: self._forecast(
                        name, history, steps, moving_average_window, seasonal_period
                    ),
                )
            except Exception as exc:
                candidate_metrics[model] = {"status": "unavailable", "error": str(exc)}

        eligible = [
            (order, model) for order, model in enumerate(candidates)
            if candidate_metrics[model].get("status") == "evaluated"
            and np.isfinite(candidate_metrics[model]["rmse"])
        ]
        if eligible:
            selected_model = min(
                eligible,
                key=lambda item: (
                    candidate_metrics[item[1]]["rmse"],
                    candidate_metrics[item[1]]["mae"],
                    item[0],  # simpler candidate wins an exact tie
                ),
            )[1]
            validation_status = "evaluated"
        else:
            selected_model = "naive"
            validation_status = "insufficient_data"

        holdout: Dict[str, Any] = {"status": "not_evaluated"}
        if eligible:
            holdout_with_gap = self._forecast(
                selected_model, evaluation_values, h + gap, moving_average_window, seasonal_period
            )
            holdout_prediction = holdout_with_gap[gap:]
            differences = np.diff(evaluation_values)
            naive_scale = float(np.mean(np.abs(differences))) if len(differences) else 0.0
            holdout = {
                "status": "evaluated",
                "train_rows": int(len(evaluation_values)),
                "test_rows": h,
                "test_start": int(n - h),
                "gap": gap,
                **forecast_metrics(final_test, holdout_prediction, naive_scale=naive_scale),
            }

        horizon_quantiles: Dict[int, float] = {}
        if interval_method == "split_conformal":
            if not eligible:
                raise ValueError("Split-conformal intervals require rolling-origin validation history.")
            horizon_errors: Dict[int, List[float]] = {}
            for split in splits:
                history = evaluation_values[split.train_indices]
                actual = evaluation_values[split.test_indices]
                predicted = self._forecast(
                    selected_model, history, split.gap + h, moving_average_window, seasonal_period
                )[split.gap:]
                for position, error in enumerate(np.abs(actual - predicted), start=1):
                    horizon_errors.setdefault(position, []).append(float(error))
            for position, errors in horizon_errors.items():
                quantile = conformal_quantile(np.asarray(errors), alpha)
                if not np.isfinite(quantile):
                    raise ValueError(
                        "Insufficient rolling-origin residuals for a finite interval; "
                        "increase n_splits or alpha."
                    )
                horizon_quantiles[position] = quantile
            lower = np.asarray([
                holdout_prediction[position - 1] - horizon_quantiles[position]
                for position in range(1, h + 1)
            ])
            upper = np.asarray([
                holdout_prediction[position - 1] + horizon_quantiles[position]
                for position in range(1, h + 1)
            ])
            holdout["interval_metrics"] = prediction_interval_metrics(
                final_test,
                PredictionIntervals(point=holdout_prediction, lower=lower, upper=upper),
                alpha,
            )

        # Fit the already-selected model on all observations for deployment.
        future_values = self._forecast(
            selected_model, values, h, moving_average_window, seasonal_period
        )
        residual_std = self._legacy_residual_std(
            values, selected_model, moving_average_window, seasonal_period
        )

        date_diffs = ts_df[date_col].diff().dropna()
        median_diff = date_diffs.median() if not date_diffs.empty else pd.Timedelta(days=1)
        regular_spacing = bool((date_diffs == median_diff).all()) if not date_diffs.empty else False
        last_date = ts_df[date_col].iloc[-1]
        future_dates = [last_date + ((index + 1) * median_diff) for index in range(h)]

        forecast_points: List[Dict[str, Any]] = []
        for index, (date, value) in enumerate(zip(future_dates, future_values), start=1):
            margin = (
                horizon_quantiles[index]
                if interval_method == "split_conformal"
                else 1.96 * residual_std * np.sqrt(index)
            )
            forecast_points.append({
                "date": date.isoformat(),
                "predicted_value": round(float(value), 4),
                "lower_bound": round(float(value - margin), 4),
                "upper_bound": round(float(value + margin), 4),
            })

        required_rows = 2 * h + 2 * gap + max(min_train_size, seasonal_period or 0)
        return {
            "horizon": h,
            "forecast": forecast_points,
            "selected_model": selected_model,
            "baseline_naive": round(naive_val, 4),
            "baseline_moving_avg": round(ma_val, 4),
            "trend_slope": round(float(trend_slope), 4),
            "direction": "upward" if trend_slope > 0 else ("downward" if trend_slope < 0 else "flat"),
            "residual_std": round(residual_std, 4),
            "historical_points": n,
            "validation": {
                "status": validation_status,
                "method": "expanding_window_rolling_origin",
                "requested_folds": n_splits,
                "fold_count": len(splits),
                "horizon": h,
                "gap": gap,
                "selection_metric": "rmse",
                "selected_model": selected_model,
                "candidate_metrics": candidate_metrics,
                "minimum_rows_required": required_rows,
            },
            "holdout": holdout,
            "interval_method": (
                "split_conformal_absolute_residual"
                if interval_method == "split_conformal"
                else "legacy_residual_normal_approximation"
            ),
            "interval_alpha": alpha if interval_method == "split_conformal" else None,
            "interval_nominal_coverage": (1 - alpha) if interval_method == "split_conformal" else 0.95,
            "interval_calibrated": interval_method == "split_conformal",
            "interval_warning": (
                "Temporal split-conformal bounds are calibrated on rolling residuals; "
                "exchangeability and drift-free coverage are not guaranteed."
                if interval_method == "split_conformal"
                else "Legacy bounds are uncalibrated approximations; empirical coverage has not been measured."
            ),
            "date_alignment": "regular_inferred" if regular_spacing else "median_interval_irregular_or_unknown",
        }

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        date_col: Optional[str] = None,
        value_col: Optional[str] = None,
        horizon: Optional[int] = None,
        task: str = "Forecast time series",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute forecasting with measured validation metadata."""
        target_df = df if df is not None else kwargs.get("data")
        d_col = date_col or kwargs.get("date_column")
        v_col = value_col or kwargs.get("value_column")
        supplied_horizon = horizon if horizon is not None else kwargs.get("horizon")
        h = self.default_horizon if supplied_horizon is None else supplied_horizon
        if target_df is None or not d_col or not v_col:
            raise ValueError("ForecasterAgent requires df, date_col, and value_col.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"
        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Forecast series '{v_col}' across {h} intervals using '{d_col}'",
        )
        forecast_result = self.forecast_series(
            df=target_df,
            date_col=d_col,
            value_col=v_col,
            horizon=h,
            seasonal_period=kwargs.get("seasonal_period"),
            n_splits=kwargs.get("n_splits", 3),
            gap=kwargs.get("gap", 0),
            min_train_size=kwargs.get("min_train_size", 5),
            moving_average_window=kwargs.get("moving_average_window", 3),
            interval_method=kwargs.get("interval_method", "legacy"),
            alpha=kwargs.get("alpha", 0.1),
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = (
            f"Selected {forecast_result['selected_model']} using rolling-origin validation; "
            f"holdout status={forecast_result['holdout']['status']}."
        )
        log.latency_ms = latency_ms
        log.evaluation_score = None  # no arbitrary 0-1 quality score is fabricated
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": forecast_result,
            "forecast": forecast_result["forecast"],
            "direction": forecast_result["direction"],
            "horizon": forecast_result["horizon"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": ["RollingOriginValidator", "NaiveBaselineModel", "LinearTrendExtrapolator"],
            "evaluation_score": None,
        }
