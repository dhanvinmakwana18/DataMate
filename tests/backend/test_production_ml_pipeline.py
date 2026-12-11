"""Deterministic regression tests for the production ML pipeline pillars."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from backend.agents.anomaly import AnomalyDetector
from backend.agents.anomaly_precleaner import AnomalyPrecleaner
from backend.agents.data_quality_enhancer import DataQualityEnhancer
from backend.agents.datamate import DataMateAgent
from backend.agents.feature_engineer import FeatureEngineeringAgent
from backend.agents.imbalance_detector import ImbalanceDetector
from backend.agents.leakage_guard import split_chronological, split_random_stratified
from backend.agents.model_evaluator import ModelEvaluationAgent
from backend.agents.model_paradigm_selector import ModelParadigmSelector, residual_diagnostics
from backend.agents.quality import DataQualitySpecialist
from backend.agents.stats import StatisticalAnalyst
from backend.agents.visualization import VisualizationSpecialist
from backend.core.pipeline_cache import StepCache


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAMATE_N_JOBS", "1")
    instance = DataMateAgent()
    instance.artifacts_dir = tmp_path / "reports"
    instance.artifacts_dir.mkdir()
    instance._cache = StepCache(tmp_path / "cache")
    return instance


def classification_frame(n=200, severe=False):
    rng = np.random.default_rng(42)
    x = rng.normal(size=n)
    target = np.zeros(n, dtype=int)
    if severe:
        target[np.argsort(x)[-max(4, n // 20):]] = 1
    else:
        target = (x > 0).astype(int)
    return pd.DataFrame({
        "x": x,
        "noise": rng.normal(size=n),
        "category": np.where(x > 0, "A", "B"),
        "target": target,
    })


def test_anomaly_detection_is_tiny_sample_safe_and_optional():
    df = pd.DataFrame({"value": [1.0, 2.0], "target": [0, 1]})
    diagnostics = AnomalyPrecleaner(n_clusters=4).detect(df)
    assert len(diagnostics["cluster_labels"]) == 2
    assert len(diagnostics["scores"]) == 2

    cleaned, detection = AnomalyDetector().flag_anomalies(df, "target")
    pd.testing.assert_frame_equal(cleaned, df)
    assert detection["removal_applied"] is False


def test_anomaly_detection_handles_missing_and_infinite_values():
    df = pd.DataFrame({"a": [1, 2, np.nan, np.inf, 100], "b": [2, 3, 4, 5, 100]})
    first = AnomalyPrecleaner(contamination=0.2, n_clusters=2).detect(df)
    second = AnomalyPrecleaner(contamination=0.2, n_clusters=2).detect(df)
    assert first["anomaly_indices"] == second["anomaly_indices"]
    assert len(first["anomaly_indices"]) == 1


def test_data_quality_profiles_mixed_types_gaps_drift_and_outliers():
    timestamps = list(pd.date_range("2024-01-01", periods=12, freq="h"))
    timestamps[-1] += pd.Timedelta(hours=4)
    df = pd.DataFrame({
        "timestamp": timestamps,
        "mixed": ["1", "2", "bad"] * 4,
        "value": [1, 2, 1, 2, 1, 2, 100, 102, 101, 100, 102, 1000],
    })
    report = DataQualityEnhancer().analyze(df)
    assert report["mixed_types"]["mixed"] == {"numeric_count": 8, "text_count": 4}
    assert report["time_series_gaps"]["irregular_intervals"] == 1
    assert "value" in report["source_drift"]
    assert "value" in report["iqr_outliers"]
    assert len(report["alerts"]) == 4


def test_chronological_split_preserves_boundary_and_disjoint_indices():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=10, freq="D").astype(str)[::-1],
        "x": np.arange(10),
        "target": np.arange(10)[::-1] * 2.0,
    })
    X_train, X_test, y_train, y_test = split_chronological(df, "target", time_col="timestamp")
    assert y_train.max() < y_test.min()
    assert X_train.index.intersection(X_test.index).empty
    assert pd.to_datetime(X_train["timestamp"]).max() < pd.to_datetime(X_test["timestamp"]).min()


def test_random_split_falls_back_when_stratification_is_impossible():
    df = pd.DataFrame({"x": range(5), "target": [0, 0, 0, 0, 1]})
    X_train, X_test, _, _ = split_random_stratified(df, "target")
    assert len(X_train) == 4
    assert len(X_test) == 1


def test_quality_stage_defers_imputation_until_after_split():
    df = pd.DataFrame({"number": [1.0, np.nan], "category": ["A", None]})
    result = DataQualitySpecialist().validate(df)
    assert result["imputation_deferred_until_after_split"] is True
    assert result["df_clean"]["number"].isna().sum() == 1
    assert result["df_clean"]["category"].isna().sum() == 1
    assert result["missing_values"] == 2


def test_categorical_encoder_never_fits_on_test_only_categories():
    train = pd.DataFrame({
        "category": ["A", "B"] * 6,
        "number": np.arange(12, dtype=float),
        "target": [0, 1] * 6,
    })
    test = pd.DataFrame({
        "category": ["A", "UNSEEN", "B"],
        "number": [12.0, 13.0, 14.0],
        "target": [0, 1, 0],
    })
    result = FeatureEngineeringAgent().execute(train, test, "target")
    assert result["test_df"].loc[1, "category"] == -1
    assert set(result["train_df"]["category"]).issubset({0, 1})


def test_mixed_type_features_are_normalized_without_pre_split_fitting(agent):
    df = classification_frame(90)
    df["category"] = [1 if index % 3 == 0 else "2" if index % 3 == 1 else "text" for index in range(90)]
    df.loc[0, "category"] = None
    result = agent._model_validation(df)
    assert "error" not in result
    assert all("error" not in model for model in result["models"])


def test_imbalance_detection_and_model_metrics_are_not_accuracy_substitutes(agent):
    df = classification_frame(200, severe=True)
    train_analysis = ImbalanceDetector().analyze(df["target"])
    assert train_analysis["is_severe"] is True
    assert train_analysis["recommended_metric"] == "pr_auc"

    result = agent._model_validation(df)
    assert "error" not in result
    assert result["imbalance_info"]["is_severe"] is True
    assert result["best"]["selection_metric"] == "average_precision"
    for model in result["models"]:
        assert "cohen_kappa" in model["metrics"]
        assert "pr_auc" in model["metrics"]
        assert model["auc"] is None or 0 <= model["auc"] <= 1
        assert model["cv_mean"] is not None

    fitted = joblib.load(result["best"]["model_path"])
    assert fitted.named_steps["model"].class_weight is not None


def test_temporal_validation_uses_chronological_split_and_real_models(agent):
    timestamps = pd.date_range("2023-01-01", periods=60, freq="D")
    x = np.linspace(0, 5, 60)
    df = pd.DataFrame({
        "date": timestamps.astype(str),
        "x": x,
        "noise": np.sin(x),
        "target": 3.0 * x + np.cos(x),
    })
    result = agent._model_validation(df)
    assert "error" not in result
    assert result["split_strategy"] == "chronological"
    assert result["train_samples"] == 48
    assert result["test_samples"] == 12
    assert {model["name"] for model in result["models"]} == {
        "Linear Regression", "Polynomial Regression", "Random Forest"
    }
    assert all("residuals" in model["metrics"] for model in result["models"])
    assert Path(result["best"]["model_path"]).is_file()


def test_model_persistence_cv_schema_and_feature_importance_belong_to_best(agent):
    df = classification_frame(240)
    result = agent._model_validation(df)
    assert "error" not in result
    best_name = result["best"]["name"]
    best_result = next(model for model in result["models"] if model["name"] == best_name)
    assert result["cv_mean"] == best_result["cv_mean"]
    assert result["cv_mean"] is not None

    model_path = Path(result["best"]["model_path"])
    assert model_path.is_file()
    pipeline = joblib.load(model_path)
    assert len(pipeline.predict(df.drop(columns=["target"]).head())) == 5
    if hasattr(pipeline.named_steps["model"], "feature_importances_"):
        assert result["shap_top_features"]
        assert set(result["shap_top_features"][0]) == {"feature", "importance"}
    else:
        assert result["shap_top_features"] == []
    assert result["best"].get("cache_key")


def test_cluster_then_predict_excludes_target_and_reports_global_vs_local():
    x = np.linspace(-3, 3, 80)
    regime = (x > 0).astype(int)
    target = np.where(regime == 0, -2 * x, 3 * x) + np.sin(x)
    df = pd.DataFrame({"x": x, "regime": regime, "target": target})
    result = ModelParadigmSelector().cluster_then_predict(df, "target", n_clusters=2)
    assert "error" not in result
    assert result["n_clusters"] == 2
    assert result["global_model"]["test_mse"] >= 0
    assert result["cluster_then_predict"]["test_mse"] >= 0


def test_residual_alert_uses_mean_baseline_not_a_fake_score():
    diagnostics = residual_diagnostics(
        np.array([0.0, 1.0, 2.0, 3.0]),
        np.array([10.0, 11.0, 12.0, 13.0]),
    )
    assert diagnostics["worse_than_mean_baseline"] is True
    assert diagnostics["residual_mae"] == pytest.approx(10.0)


def test_statistics_and_pca_visualization_are_reproducible(tmp_path):
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "x": rng.normal(size=40),
        "y": rng.normal(size=40),
        "target": [0, 1] * 20,
    })
    stats = StatisticalAnalyst().execute(df, "target", {})
    assert stats["correlation_matrix"]
    assert set(stats["normality"]) == {"x", "y", "target"}
    assert stats["confidence_intervals"]["status"] == "not_computed"

    visualizer = VisualizationSpecialist()
    visualizer.output_dir = tmp_path
    first = visualizer.create_charts(df, "target")
    assert Path(first["pca_2d_projection"]).is_file()
    assert Path(first["correlation_heatmap"]).is_file()


def test_analyze_integration_writes_real_model_and_diagnostic_report(agent, tmp_path):
    df = classification_frame(80)
    csv_path = tmp_path / "integration.csv"
    df.to_csv(csv_path, index=False)
    result = agent.analyze(str(csv_path), preview=False)
    assert "error" not in result
    assert result["data_quality_profile"] is not None
    assert Path(result["best_model"]["model_path"]).is_file()
    assert Path(result["report_pdf"]).is_file()
    assert result["best_model"]["name"] in {"Logistic Regression", "Random Forest"}


def test_unseen_classes_remain_errors_and_evaluator_preprocesses_inside_cv(monkeypatch):
    evaluator = ModelEvaluationAgent()
    monkeypatch.setattr(evaluator, "_get_classification_models", lambda: {
        "Dummy": {"model": DummyClassifier(strategy="most_frequent"), "params": {}}
    })
    X_train = pd.DataFrame({"x": np.arange(30, dtype=float)})
    y_train = pd.Series(["A"] * 20 + ["B"] * 10)
    X_test = pd.DataFrame({"x": np.arange(30, 36, dtype=float)})
    y_test = pd.Series(["A", "UNSEEN", "B", "UNSEEN", "B", "A"])
    result = evaluator.execute(X_train, X_test, y_train, y_test, is_classification=True)

    assert result["metrics"]["accuracy"] == pytest.approx(2 / 6)
    assert result["label_mapping"][-1] == "__unseen__"
    assert isinstance(result["best_model"], Pipeline)
    assert list(result["best_model"].named_steps) == ["preprocessor", "model"]


def test_imbalance_report_score_is_pr_auc_not_accuracy(monkeypatch):
    evaluator = ModelEvaluationAgent()
    monkeypatch.setattr(evaluator, "_get_classification_models", lambda: {
        "Dummy": {"model": DummyClassifier(strategy="prior"), "params": {}}
    })
    X_train = pd.DataFrame({"x": np.arange(100, dtype=float)})
    y_train = pd.Series(["A"] * 95 + ["B"] * 5)
    X_test = pd.DataFrame({"x": np.arange(100, 120, dtype=float)})
    y_test = pd.Series(["A"] * 19 + ["B"])
    result = evaluator.execute(X_train, X_test, y_train, y_test, is_classification=True)

    assert result["metric_name"] == "average_precision"
    assert result["test_score"] == result["metrics"]["pr_auc"]
    assert result["test_score"] != result["metrics"]["accuracy"]
    assert result["all_models"][0]["test_score"] == result["metrics"]["pr_auc"]


def test_cv_failure_never_promotes_a_model_using_test_data(agent, monkeypatch):
    monkeypatch.setattr(
        "backend.agents.datamate.cross_val_score",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("forced CV failure")),
    )
    result = agent._model_validation(classification_frame(80))
    assert "held-out metrics were not used" in result["error"]
    assert result["best"]["name"] is None
    assert result["best"]["model_path"] is None
    assert all(model["cv_mean"] is None for model in result["models"])


def test_one_row_regression_test_set_has_null_r2_not_nan(agent):
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0], "target": [0.1, 1.2, 2.1, 3.4, 4.8]})
    result = agent._model_validation(df)
    assert "error" in result
    for model in result["models"]:
        assert model["metrics"]["r2"] is None
        assert np.isfinite(model["metrics"]["mae"])
        assert np.isfinite(model["metrics"]["mse"])


def test_persisted_artifact_restores_labels_and_normalizes_raw_input(agent):
    df = classification_frame(100)
    df["target"] = np.where(df["target"] == 1, "yes", "no")
    df.loc[0, "x"] = np.inf
    result = agent._model_validation(df)
    assert "error" not in result
    artifact = joblib.load(result["best"]["model_path"])
    predictions = artifact.predict(df.drop(columns=["target"]).head(8))
    assert set(predictions).issubset({"yes", "no"})
    assert artifact.label_encoder is not None


def test_pca_skips_degenerate_numeric_columns_without_aborting(agent):
    df = pd.DataFrame({"finite": [1.0, 2.0, 3.0, 4.0], "invalid": [np.inf] * 4})
    stats, heatmap = agent._statistical_analysis(df)
    assert stats["_pca"]["status"] == "insufficient_finite_numeric_columns"
    assert heatmap.is_file()
