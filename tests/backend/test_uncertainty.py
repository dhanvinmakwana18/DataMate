"""Tests for held-out calibration and conformal prediction intervals."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

from backend.agents.model_evaluator import ModelEvaluationAgent
from backend.core.calibration import (
    TemperatureScaler,
    classification_calibration_metrics,
    select_calibrator_on_validation,
)
from backend.core.prediction_intervals import (
    PredictionIntervals,
    SplitConformalRegressor,
    conformal_quantile,
    prediction_interval_metrics,
)
from backend.agents.visualization import VisualizationSpecialist


def test_calibration_metrics_reliability_and_brier():
    metrics = classification_calibration_metrics(
        np.array([0, 1]), np.array([[0.9, 0.1], [0.1, 0.9]]), n_bins=10
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["ece"] == pytest.approx(0.1)
    assert metrics["mce"] == pytest.approx(0.1)
    assert metrics["brier_score"] == pytest.approx(0.01)
    assert metrics["reliability_bins"][0]["count"] == 2


def test_temperature_one_is_identity_and_fitted_temperature_is_positive():
    scaler = TemperatureScaler()
    scaler.temperature = 1.0
    scaler.n_classes_ = 2
    scores = np.array([-2.0, 0.0, 2.0])
    probabilities = scaler.predict_proba(scores)
    assert np.allclose(probabilities[:, 1], expit(scores))
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    fitted = TemperatureScaler().fit(scores, np.array([0, 0, 1]))
    assert fitted.temperature > 0
    assert fitted.predict_proba(scores).shape == (3, 2)


def test_calibrator_selection_uses_validation_and_keeps_uncalibrated_baseline():
    x = np.random.default_rng(42).normal(size=60)
    y = (x > 0).astype(int)
    model = LogisticRegression().fit(x[:30, None], y[:30])
    selection = select_calibrator_on_validation(
        model,
        x[30:45, None], y[30:45],
        x[45:, None], y[45:],
        methods=("sigmoid", "temperature"),
    )
    assert selection["selected_method"] in {"uncalibrated", "sigmoid", "temperature"}
    assert selection["selection_metric"] == "log_loss"
    assert "uncalibrated" in selection["validation_metrics"]


def test_conformal_quantile_exact_and_insufficient_calibration():
    scores = np.arange(9, dtype=float)
    assert conformal_quantile(scores, alpha=0.1) == 8.0
    assert np.isinf(conformal_quantile(np.arange(8, dtype=float), alpha=0.1))
    with pytest.raises(ValueError, match="Insufficient calibration rows"):
        SplitConformalRegressor(ZeroRegressor(), alpha=0.1).fit(
            np.zeros((8, 1)), np.arange(8, dtype=float)
        )


class ZeroRegressor:
    def predict(self, X):
        return np.zeros(len(X))


def test_split_conformal_interval_uses_calibration_residuals_only():
    model = SplitConformalRegressor(ZeroRegressor(), alpha=0.1)
    model.fit(np.zeros((9, 1)), np.arange(9, dtype=float))
    intervals = model.predict_intervals(np.zeros((2, 1)))
    assert model.quantile_ == 8.0
    assert np.allclose(intervals.lower, -8.0)
    assert np.allclose(intervals.upper, 8.0)


def test_interval_metrics_exact_coverage_width_and_score():
    metrics = prediction_interval_metrics(
        np.array([0.0, 2.0]),
        PredictionIntervals(
            point=np.array([0.0, 2.0]),
            lower=np.array([-1.0, 1.0]),
            upper=np.array([1.0, 3.0]),
        ),
        alpha=0.1,
    )
    assert metrics["empirical_coverage"] == 1.0
    assert metrics["average_width"] == 2.0
    assert metrics["interval_score"] == 2.0


def classification_data(n=240):
    rng = np.random.default_rng(42)
    x = rng.normal(size=n)
    y = np.where(x + rng.normal(scale=0.3, size=n) > 0, "yes", "no")
    X = pd.DataFrame({"x": x, "noise": rng.normal(size=n)})
    return X.iloc[:200], X.iloc[200:], pd.Series(y[:200]), pd.Series(y[200:])


def regression_data(n=180):
    rng = np.random.default_rng(7)
    x = rng.normal(size=n)
    y = 3 * x + np.sin(x) + rng.normal(scale=0.2, size=n)
    X = pd.DataFrame({"x": x, "noise": rng.normal(size=n), "category": np.where(x > 0, "A", "B")})
    return X.iloc[:150], X.iloc[150:], pd.Series(y[:150]), pd.Series(y[150:])


def test_opt_in_classification_uncertainty_and_artifact_roundtrip(monkeypatch, tmp_path):
    X_train, X_test, y_train, y_test = classification_data()
    agent = ModelEvaluationAgent()
    monkeypatch.setattr(agent, "_get_classification_models", lambda: {
        "LogisticRegression": {"model": LogisticRegression(max_iter=1000), "params": {"C": [1.0]}}
    })
    result = agent.execute_with_uncertainty(
        X_train, X_test, y_train, y_test, is_classification=True
    )
    assert result["uncertainty_partitions"] == {
        "proper_training_rows": 160,
        "calibration_rows": 40,
        "final_test_rows": 40,
        "time_ordered": False,
    }
    assert result["calibration"]["status"] == "evaluated"
    assert result["calibration"]["selected_method"] in {
        "uncalibrated", "sigmoid", "isotonic", "temperature"
    }
    assert "uncalibrated" in result["calibration"]["test_metrics"]
    assert result["uncertainty_artifact"] is not None

    path = tmp_path / "uncertainty.joblib"
    joblib.dump(result["uncertainty_artifact"], path)
    artifact = joblib.load(path)
    assert set(artifact.predict(X_test.head())).issubset({"yes", "no"})


def test_baseline_execute_does_not_run_uncertainty(monkeypatch):
    X_train, X_test, y_train, y_test = classification_data()
    agent = ModelEvaluationAgent()
    monkeypatch.setattr(agent, "_get_classification_models", lambda: {
        "LogisticRegression": {"model": LogisticRegression(max_iter=1000), "params": {"C": [1.0]}}
    })
    result = agent.execute(X_train, X_test, y_train, y_test, is_classification=True)
    assert "calibration" not in result
    assert "prediction_intervals" not in result


def test_opt_in_regression_split_conformal(monkeypatch, tmp_path):
    X_train, X_test, y_train, y_test = regression_data()
    agent = ModelEvaluationAgent()
    monkeypatch.setattr(agent, "_get_regression_models", lambda: {
        "LinearRegression": {"model": LinearRegression(), "params": {}}
    })
    result = agent.execute_with_uncertainty(
        X_train, X_test, y_train, y_test,
        is_classification=False,
        interval_method="split_conformal",
    )
    report = result["prediction_intervals"]["methods"]["split_conformal"]
    assert report["status"] == "evaluated"
    assert 0 <= report["test_metrics"]["empirical_coverage"] <= 1
    assert report["test_metrics"]["average_width"] >= 0
    assert result["uncertainty_artifact"] is not None
    path = tmp_path / "interval.joblib"
    joblib.dump(result["uncertainty_artifact"], path)
    artifact = joblib.load(path)
    intervals = artifact.predict_intervals(X_test.head())
    assert intervals.lower.shape == (5,)
    assert np.all(intervals.lower <= intervals.upper)


def test_cqr_comparison_and_temporal_limitation_are_explicit(monkeypatch):
    X_train, X_test, y_train, y_test = regression_data()
    agent = ModelEvaluationAgent()
    monkeypatch.setattr(agent, "_get_regression_models", lambda: {
        "LinearRegression": {"model": LinearRegression(), "params": {}}
    })
    result = agent.execute_with_uncertainty(
        X_train, X_test, y_train, y_test,
        is_classification=False,
        interval_method="compare",
        time_ordered=True,
    )
    methods = result["prediction_intervals"]["methods"]
    assert methods["split_conformal"]["status"] == "evaluated"
    assert methods["cqr"]["status"] == "evaluated"
    assert methods["cqr"]["coverage_assumption"] == "experimental_temporal_no_exchangeability_guarantee"
    assert result["prediction_intervals"]["selection"] == "not_selected_comparison_only"


def test_calibration_and_forecast_plot_helpers(tmp_path):
    visualizer = VisualizationSpecialist()
    visualizer.output_dir = tmp_path
    report = classification_calibration_metrics(
        np.array([0, 1]), np.array([[0.8, 0.2], [0.1, 0.9]])
    )
    calibration_path = visualizer.create_calibration_chart(report)
    forecast_path = visualizer.create_forecast_chart(
        pd.date_range("2024-01-01", periods=3, freq="D"),
        [1.0, 2.0, 3.0],
        pd.date_range("2024-01-04", periods=2, freq="D"),
        [4.0, 5.0],
        [3.5, 4.5],
        [4.5, 5.5],
    )
    assert Path(calibration_path).is_file()
    assert Path(forecast_path).is_file()
