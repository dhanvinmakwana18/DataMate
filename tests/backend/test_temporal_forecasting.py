"""Deterministic tests for rolling-origin validation and baseline forecasting."""

import numpy as np
import pandas as pd
import pytest

from backend.agents.room3_analysis.forecaster_agent import ForecasterAgent
from backend.core.temporal_validation import (
    evaluate_rolling_forecaster,
    forecast_metrics,
    rolling_origin_splits,
)


def time_series_frame(values, start="2024-01-01"):
    return pd.DataFrame({
        "date": pd.date_range(start, periods=len(values), freq="D"),
        "value": np.asarray(values, dtype=float),
    })


def test_rolling_origin_splits_respect_order_horizon_and_gap():
    splits = rolling_origin_splits(20, horizon=3, n_splits=2, min_train_size=5, gap=1)
    assert len(splits) == 2
    assert splits[0].train_indices.tolist() == list(range(13))
    assert splits[0].test_indices.tolist() == [14, 15, 16]
    assert splits[1].train_indices.tolist() == list(range(16))
    assert splits[1].test_indices.tolist() == [17, 18, 19]
    for split in splits:
        assert split.train_indices[-1] + split.gap < split.test_indices[0]
        assert len(split.test_indices) == 3


def test_rolling_origin_never_shortens_horizon_for_small_history():
    assert rolling_origin_splits(8, horizon=4, min_train_size=5) == []
    splits = rolling_origin_splits(13, horizon=4, n_splits=3, min_train_size=5)
    assert len(splits) == 2
    assert splits[0].test_indices.tolist() == [5, 6, 7, 8]
    assert splits[1].test_indices.tolist() == [9, 10, 11, 12]
    assert all(len(split.test_indices) == 4 for split in splits)


def test_forecast_metrics_exact_values():
    metrics = forecast_metrics(
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 0.0, 4.0]),
        naive_scale=0.5,
    )
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert metrics["mase"] == pytest.approx(2.0)


def test_rolling_evaluator_calls_model_with_past_history_only():
    values = np.arange(14, dtype=float)
    splits = rolling_origin_splits(len(values), horizon=2, n_splits=2, min_train_size=5)
    observed_train_lengths = []

    def naive(history, horizon):
        observed_train_lengths.append(len(history))
        assert np.array_equal(history, values[:len(history)])
        return np.repeat(history[-1], horizon)

    result = evaluate_rolling_forecaster(values, splits, naive)
    assert result["status"] == "evaluated"
    assert observed_train_lengths == [split.train_end for split in splits]
    assert result["fold_count"] == 2
    assert len(result["per_horizon"]) == 2


def test_linear_trend_must_win_and_holdout_is_not_used_for_selection():
    values = 5.0 + 2.0 * np.arange(60)
    result = ForecasterAgent().forecast_series(
        time_series_frame(values), "date", "value", horizon=5, n_splits=3
    )
    assert result["selected_model"] == "linear_trend"
    assert result["validation"]["candidate_metrics"]["linear_trend"]["rmse"] == pytest.approx(0.0)
    assert result["holdout"]["status"] == "evaluated"
    assert result["holdout"]["train_rows"] == 55
    assert result["holdout"]["rmse"] == pytest.approx(0.0)
    assert result["forecast"][0]["predicted_value"] == pytest.approx(125.0)
    assert result["forecast"][-1]["predicted_value"] == pytest.approx(133.0)
    assert result["interval_calibrated"] is False


def test_seasonal_naive_wins_when_period_is_explicitly_supplied():
    values = np.tile([10.0, 20.0, 30.0], 16)
    result = ForecasterAgent().forecast_series(
        time_series_frame(values), "date", "value", horizon=6, seasonal_period=3
    )
    assert result["selected_model"] == "seasonal_naive"
    assert result["holdout"]["rmse"] == pytest.approx(0.0)
    assert [point["predicted_value"] for point in result["forecast"]] == [10.0, 20.0, 30.0] * 2


def test_exact_tie_preserves_simplest_naive_baseline():
    result = ForecasterAgent().forecast_series(
        time_series_frame(np.repeat(7.0, 30)), "date", "value", horizon=4
    )
    assert result["selected_model"] == "naive"
    assert result["holdout"]["mae"] == 0.0
    assert result["holdout"]["mase"] is None
    assert result["holdout"]["mase_status"] == "undefined_zero_naive_scale"
    assert all(point["predicted_value"] == 7.0 for point in result["forecast"])


def test_insufficient_history_falls_back_without_fabricated_evaluation_score():
    frame = time_series_frame([1.0, 2.0, 3.0, 4.0, 5.0])
    result = ForecasterAgent().execute(frame, "date", "value", horizon=7)
    output = result["output"]
    assert output["selected_model"] == "naive"
    assert output["validation"]["status"] == "insufficient_data"
    assert output["holdout"]["status"] == "not_evaluated"
    assert [point["predicted_value"] for point in output["forecast"]] == [5.0] * 7
    assert result["evaluation_score"] is None
    assert result["evaluation_score"] != 1.0


def test_invalid_horizon_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        ForecasterAgent().forecast_series(
            time_series_frame(np.arange(10)), "date", "value", horizon=0
        )


def test_gap_is_included_in_forecast_origin_alignment():
    values = 3.0 + 4.0 * np.arange(40)
    result = ForecasterAgent().forecast_series(
        time_series_frame(values), "date", "value", horizon=3, gap=2
    )
    assert result["selected_model"] == "linear_trend"
    assert result["holdout"]["rmse"] == pytest.approx(0.0)
    assert result["holdout"]["train_rows"] == 35
    assert result["validation"]["minimum_rows_required"] == 15


def test_seasonal_candidate_uses_common_eligible_origins():
    season = np.array([2.0, 5.0, 9.0, 4.0, 1.0, 6.0, 8.0, 3.0, 7.0, 0.0, 11.0, 12.0, 13.0, 10.0])
    values = np.concatenate([season, season[:6]])
    result = ForecasterAgent().forecast_series(
        time_series_frame(values), "date", "value", horizon=2,
        seasonal_period=14, n_splits=3,
    )
    assert result["selected_model"] == "seasonal_naive"
    assert result["validation"]["fold_count"] == 2
    assert result["validation"]["candidate_metrics"]["seasonal_naive"]["status"] == "evaluated"
    assert result["holdout"]["rmse"] == pytest.approx(0.0)


def test_split_conformal_forecast_intervals_have_measured_holdout_metrics():
    x = np.arange(120, dtype=float)
    values = 10 + 0.5 * x + np.sin(x) + np.where(x % 7 == 0, 2.0, 0.0)
    result = ForecasterAgent().forecast_series(
        time_series_frame(values), "date", "value", horizon=2,
        n_splits=10, interval_method="split_conformal", alpha=0.1,
    )
    assert result["interval_method"] == "split_conformal_absolute_residual"
    assert result["interval_calibrated"] is True
    assert result["interval_nominal_coverage"] == 0.9
    metrics = result["holdout"]["interval_metrics"]
    assert 0 <= metrics["empirical_coverage"] <= 1
    assert metrics["average_width"] >= 0
    for point in result["forecast"]:
        assert point["lower_bound"] <= point["predicted_value"] <= point["upper_bound"]


def test_split_conformal_rejects_insufficient_rolling_residuals():
    result = ForecasterAgent()
    with pytest.raises(ValueError, match="Insufficient rolling-origin residuals"):
        result.forecast_series(
            time_series_frame(np.arange(60, dtype=float)), "date", "value",
            horizon=5, n_splits=3, interval_method="split_conformal", alpha=0.1,
        )
