"""
Unit tests for Room 3 (Analysis) Agents:
- StatisticalAnalystAgent (Agent 11 / Plan ref 3.1)
- MLTrainerAgent (Agent 12 / Plan ref 3.2)
- AnomalyDetectorAgent (Agent 13 / Plan ref 3.3)
- BusinessInsightAgent (Agent 14 / Plan ref 3.4)
- OptimizerAgent (Agent 15 / Plan ref 3.5)
- ForecasterAgent (Agent 16 / Plan ref 3.6)
"""

import pytest
import pandas as pd
import numpy as np

from backend.agents.room3_analysis import (
    StatisticalAnalystAgent,
    MLTrainerAgent,
    AnomalyDetectorAgent,
    BusinessInsightAgent,
    OptimizerAgent,
    ForecasterAgent,
)


@pytest.fixture
def sample_numeric_df():
    np.random.seed(42)
    n = 100
    x1 = np.random.normal(50, 10, n)
    x2 = x1 * 2.5 + np.random.normal(0, 5, n)  # Strongly correlated
    target_reg = x1 * 1.5 + x2 * 0.8 + np.random.normal(0, 2, n)
    target_cls = (target_reg > np.median(target_reg)).astype(int)

    df = pd.DataFrame({
        "feature_1": x1,
        "feature_2": x2,
        "target_reg": target_reg,
        "target_cls": target_cls,
    })
    # Add a couple of extreme outliers
    df.loc[98, "feature_1"] = 500.0
    df.loc[99, "feature_2"] = -300.0
    return df


@pytest.fixture
def sample_timeseries_df():
    dates = pd.date_range(start="2026-01-01", periods=30, freq="D")
    values = [100.0 + (i * 2.5) + np.sin(i) * 5.0 for i in range(30)]
    return pd.DataFrame({"timestamp": dates, "revenue": values})


def test_statistical_analyst_agent(sample_numeric_df):
    agent = StatisticalAnalystAgent()
    res = agent.execute(df=sample_numeric_df, target_col="target_reg")
    assert res["status"] == "SUCCESS"
    assert "descriptive_statistics" in res["output"]
    desc = res["output"]["descriptive_statistics"]

    assert "feature_1" in desc
    assert desc["feature_1"]["count"] == 100
    assert "mean" in desc["feature_1"]
    assert "median" in desc["feature_1"]

    hyp = res["output"]["hypothesis_tests"]
    assert "feature_2" in hyp
    assert hyp["feature_2"]["test"] == "pearson_correlation"
    assert hyp["feature_2"]["statistically_significant"] is True


def test_ml_trainer_agent_classification(sample_numeric_df):
    trainer = MLTrainerAgent(random_state=42)
    res = trainer.execute(df=sample_numeric_df, target_col="target_cls", task_type="classification")
    assert res["status"] == "SUCCESS"
    metrics = res["metrics"]
    assert metrics["task_type"] == "classification"
    assert 0.5 <= metrics["accuracy"] <= 1.0
    assert "f1_score" in metrics
    assert len(res["feature_importances"]) > 0


def test_ml_trainer_agent_regression(sample_numeric_df):
    trainer = MLTrainerAgent(random_state=42)
    res = trainer.execute(df=sample_numeric_df, target_col="target_reg", task_type="regression")
    assert res["status"] == "SUCCESS"
    metrics = res["metrics"]
    assert metrics["task_type"] == "regression"
    assert "r2_score" in metrics
    assert "mae" in metrics
    assert "rmse" in metrics


def test_anomaly_detector_agent(sample_numeric_df):
    detector = AnomalyDetectorAgent()
    res = detector.execute(df=sample_numeric_df)
    assert res["status"] == "SUCCESS"
    assert res["total_anomalies"] > 0
    # Should catch the extreme outliers at indices 98 and 99
    assert 98 in res["anomaly_indices"] or 99 in res["anomaly_indices"]
    assert len(res["explanations"]) > 0


def test_business_insight_agent(sample_numeric_df):
    stats_agent = StatisticalAnalystAgent()
    stats_res = stats_agent.execute(df=sample_numeric_df, target_col="target_reg")

    anomaly_agent = AnomalyDetectorAgent()
    anomaly_res = anomaly_agent.execute(df=sample_numeric_df)

    insight_agent = BusinessInsightAgent()
    res = insight_agent.execute(
        stats_report=stats_res["output"],
        anomaly_report=anomaly_res["output"],
    )
    assert res["status"] == "SUCCESS"
    findings = res["findings"]
    assert len(findings) > 0
    for f in findings:
        assert "title" in f
        assert "statement" in f
        assert "evidence" in f
        assert f["impact_level"] in ["High", "Medium", "Low"]


def test_optimizer_agent():
    optimizer = OptimizerAgent()
    mock_metrics = {
        "task_type": "classification",
        "accuracy": 0.65,
        "precision": 0.55,
        "recall": 0.85,
        "f1_score": 0.67,
    }
    res = optimizer.execute(metrics=mock_metrics)
    assert res["status"] == "SUCCESS"
    recs = res["recommendations"]
    assert len(recs) >= 2
    assert "search_space" in res
    assert "n_estimators" in res["search_space"]


def test_forecaster_agent(sample_timeseries_df):
    forecaster = ForecasterAgent(default_horizon=7)
    res = forecaster.execute(
        df=sample_timeseries_df,
        date_col="timestamp",
        value_col="revenue",
        horizon=7,
    )
    assert res["status"] == "SUCCESS"
    assert res["horizon"] == 7
    forecast_points = res["forecast"]
    assert len(forecast_points) == 7

    for pt in forecast_points:
        assert "date" in pt
        assert "predicted_value" in pt
        assert pt["upper_bound"] >= pt["predicted_value"]
        assert pt["predicted_value"] >= pt["lower_bound"]

    assert res["direction"] == "upward"
