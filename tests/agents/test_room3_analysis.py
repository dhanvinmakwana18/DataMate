"""
Production Unit Tests for Room 3 (Analysis) Agents 11 to 16 & DataAnalysisRoom Orchestrator.
Tests:
- Agent 11: StatisticalAnalystAgent (descriptive statistics & Pearson/t-test hypothesis tests)
- Agent 12: MLTrainerAgent (classification and regression baseline training & metrics)
- Agent 13: AnomalyDetectorAgent (univariate IQR + multivariate IsolationForest anomaly detection)
- Agent 14: BusinessInsightAgent (grounded numerical business findings & impact ranking)
- Agent 15: OptimizerAgent (hyperparameter & threshold tuning recommendations)
- Agent 16: ForecasterAgent (time-series forecasting with 95% confidence intervals)
- Room 3 Orchestrator: DataAnalysisRoom (end-to-end coordinated analytical run)
"""

import numpy as np
import pandas as pd
import pytest

from backend.agents.room3_analysis.statistical_analyst_agent import StatisticalAnalystAgent
from backend.agents.room3_analysis.ml_trainer_agent import MLTrainerAgent
from backend.agents.room3_analysis.anomaly_detector_agent import AnomalyDetectorAgent
from backend.agents.room3_analysis.business_insight_agent import BusinessInsightAgent
from backend.agents.room3_analysis.optimizer_agent import OptimizerAgent
from backend.agents.room3_analysis.forecaster_agent import ForecasterAgent
from backend.agents.room3_analysis.room_orchestrator import DataAnalysisRoom


def test_statistical_analyst_agent():
    """Agent 11: Computes descriptive stats and statistically significant Pearson correlations."""
    x = np.linspace(1, 50, 30)
    y = 3.5 * x + 10.0
    df = pd.DataFrame({"ad_spend": x, "sales": y})

    agent = StatisticalAnalystAgent()
    res = agent.execute(df=df, target_col="sales")

    assert res["status"] == "SUCCESS"
    assert "ad_spend" in res["descriptive_statistics"]
    assert "ad_spend" in res["hypothesis_tests"]
    assert res["hypothesis_tests"]["ad_spend"]["statistically_significant"] is True
    assert res["significant_features_count"] == 1


def test_ml_trainer_agent_classification_and_regression():
    """Agent 12: Trains both classification and regression baseline models reproducibly."""
    rng = np.random.default_rng(42)
    df_reg = pd.DataFrame({
        "f1": rng.normal(10, 2, 40),
        "f2": rng.normal(20, 5, 40),
    })
    df_reg["price"] = 2.0 * df_reg["f1"] + 0.5 * df_reg["f2"] + rng.normal(0, 0.5, 40)

    trainer = MLTrainerAgent()
    reg_res = trainer.execute(df=df_reg, target_col="price", task_type="regression")
    assert reg_res["status"] == "SUCCESS"
    assert reg_res["metrics"]["task_type"] == "regression"
    assert "r2_score" in reg_res["metrics"]

    df_clf = df_reg.copy()
    df_clf["label"] = (df_clf["price"] > df_clf["price"].median()).astype(int)
    clf_res = trainer.execute(df=df_clf, target_col="label", task_type="classification")
    assert clf_res["status"] == "SUCCESS"
    assert clf_res["metrics"]["task_type"] == "classification"
    assert 0.0 <= clf_res["metrics"]["accuracy"] <= 1.0


def test_anomaly_detector_agent():
    """Agent 13: Flags extreme outliers via IQR and IsolationForest."""
    rng = np.random.default_rng(42)
    vals = list(rng.normal(100, 2, 25)) + [5000.0]
    df = pd.DataFrame({"latency": vals, "load": list(rng.normal(50, 1, 25)) + [999.0]})

    detector = AnomalyDetectorAgent()
    res = detector.execute(df=df)

    assert res["status"] == "SUCCESS"
    assert res["total_anomalies"] >= 1
    assert 25 in res["anomaly_indices"]
    assert len(res["explanations"]) >= 1


def test_business_insight_and_optimizer_agents():
    """Agents 14 & 15: Generate evidence-grounded findings and tuning recommendations."""
    stats_mock = {
        "hypothesis_tests": {
            "marketing": {"correlation": 0.85, "p_value": 0.0001, "statistically_significant": True}
        },
        "descriptive_statistics": {
            "marketing": {"skewness": 2.1, "mean": 500.0, "median": 320.0}
        },
    }
    anomaly_mock = {"total_anomalies": 25, "explanations": ["Outliers in marketing"]}
    model_mock = {"metrics": {"task_type": "classification", "accuracy": 0.65, "precision": 0.55, "recall": 0.85, "f1_score": 0.66}}

    insight_agent = BusinessInsightAgent()
    in_res = insight_agent.execute(
        stats_report=stats_mock,
        anomaly_report=anomaly_mock,
        model_metrics=model_mock,
    )
    assert in_res["status"] == "SUCCESS"
    assert in_res["total_findings"] >= 3
    assert in_res["high_impact_count"] >= 1

    opt_agent = OptimizerAgent()
    opt_res = opt_agent.execute(metrics=model_mock["metrics"], task_type="classification")
    assert opt_res["status"] == "SUCCESS"
    assert len(opt_res["recommendations"]) >= 2


def test_forecaster_agent():
    """Agent 16: Produces 7-step horizon forecast with 95% confidence bounds."""
    dates = pd.date_range("2026-01-01", periods=15, freq="D")
    revenue = [100.0 + 10.0 * i for i in range(15)]
    df = pd.DataFrame({"date": dates, "revenue": revenue})

    forecaster = ForecasterAgent()
    res = forecaster.execute(df=df, date_col="date", value_col="revenue", horizon=5)

    assert res["status"] == "SUCCESS"
    assert res["direction"] == "upward"
    assert len(res["forecast"]) == 5
    first_pt = res["forecast"][0]
    assert first_pt["lower_bound"] <= first_pt["predicted_value"] <= first_pt["upper_bound"]


def test_room3_orchestrator_end_to_end():
    """Room 3 Orchestrator: Coordinates Agents 11 through 16 seamlessly."""
    dates = pd.date_range("2026-01-01", periods=25, freq="D")
    x = np.linspace(10, 100, 25)
    y = 2.5 * x + 15.0
    df = pd.DataFrame({"date": dates, "feature_a": x, "revenue": y})

    room = DataAnalysisRoom()
    res = room.execute(
        df=df,
        target_col="revenue",
        task_type="regression",
        date_col="date",
        value_col="revenue",
        forecast_horizon=4,
    )

    assert res["status"] == "SUCCESS"
    assert res["statistics"] is not None
    assert res["anomalies"] is not None
    assert res["ml_model"] is not None
    assert res["optimization"] is not None
    assert res["forecast"] is not None
    assert res["business_insights"]["total_findings"] >= 1
    assert len(res["agents_executed"]) == 6
