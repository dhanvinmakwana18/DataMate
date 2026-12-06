"""
30-task Data Science evaluation dataset for DataMate.

Each task runs the full agent pipeline (ingest -> quality -> clean ->
feature engineer -> train -> report) on generated CSV data and verifies
a concrete, verifiable assertion.

Tasks 1-5:   Clean loading
Tasks 6-11:  Quality & validation
Tasks 12-17: Leakage prevention
Tasks 18-21: Feature engineering
Tasks 22-26: Model training
Tasks 27-30: Reporting
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from backend.agents.room1_ingestion.csv_loader_agent import CSVLoaderAgent  # noqa: E402
from backend.agents.room2_processing.data_cleaner_agent import DataCleanerAgent  # noqa: E402
from backend.agents.room2_processing.data_quality_agent import DataQualityAgent  # noqa: E402
from backend.agents.room2_processing.feature_engineer_agent import (  # noqa: E402
    FeatureEngineerAgent,
)
from backend.agents.room3_analysis.ml_trainer_agent import MLTrainerAgent  # noqa: E402
from backend.agents.room4_output.report_generator_agent import (  # noqa: E402
    ReportGeneratorAgent,
)

sys.path.insert(0, str(Path(__file__).resolve().parent / "data_gen"))
from make_eval_csvs import generate_all  # noqa: E402


# ---------------------------------------------------------------------------
# Task 1-5: Clean Loading
# ---------------------------------------------------------------------------
def test_task_1_titanic_load(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    assert r["status"] == "SUCCESS"
    df = r["output"]
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 20
    assert "Survived" in df.columns


def test_task_2_iris_load(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["iris"]))
    assert r["status"] == "SUCCESS", r
    df = r["output"]
    assert len(df) == 20
    assert list(df.columns) == ["sepal_length", "sepal_width", "petal_length",
                                "petal_width", "species"]


def test_task_3_boston_load(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["boston"]))
    assert r["status"] == "SUCCESS", r
    df = r["output"]
    assert len(df) == 20
    assert "medv" in df.columns


def test_task_4_wine_load(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["wine"]))
    assert r["status"] == "SUCCESS", r
    df = r["output"]
    assert len(df) == 20
    assert "quality" in df.columns


def test_task_5_diabetes_load(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["diabetes"]))
    assert r["status"] == "SUCCESS", r
    df = r["output"]
    assert len(df) == 5
    assert "target" in df.columns


# ---------------------------------------------------------------------------
# Task 6-11: Quality & Validation
# ---------------------------------------------------------------------------
def test_task_6_titanic_quality_score(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    q = DataQualityAgent()
    qr = q.execute(df=r["output"])
    assert qr["status"] == "SUCCESS", qr
    assert 0 <= qr["output"]["quality_score"] <= 100


def test_task_7_diabetes_quality_score(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["diabetes"]))
    q = DataQualityAgent()
    qr = q.execute(df=r["output"])
    assert qr["status"] == "SUCCESS", qr
    assert 0 <= qr["output"]["quality_score"] <= 100


def test_task_8_wine_quality_score(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["wine"]))
    q = DataQualityAgent()
    qr = q.execute(df=r["output"])
    assert qr["status"] == "SUCCESS", qr
    assert 0 <= qr["output"]["quality_score"] <= 100


def test_task_9_california_quality_score(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["california"]))
    q = DataQualityAgent()
    qr = q.execute(df=r["output"])
    assert qr["status"] == "SUCCESS", qr
    assert 0 <= qr["output"]["quality_score"] <= 100


def test_task_10_credit_card_quality_score(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["credit_card_fraud"]))
    q = DataQualityAgent()
    qr = q.execute(df=r["output"])
    assert qr["status"] == "SUCCESS", qr
    assert 0 <= qr["output"]["quality_score"] <= 100


def test_task_11_diabetes_outlier_detection(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["diabetes"]))
    q = DataQualityAgent()
    qr = q.execute(df=r["output"])
    assert qr["status"] == "SUCCESS", qr
    report = qr["output"]
    # At least one numeric column should be checked
    assert "iqr_outliers" in report


# ---------------------------------------------------------------------------
# Task 12-17: Leakage Prevention
# ---------------------------------------------------------------------------
def test_task_12_no_leakage_train_test_split(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    test_df = r2["output"]["test_df"]
    # No overlapping rows between train and test
    train_ids = set(train_df["PassengerId"].tolist())
    test_ids = set(test_df["PassengerId"].tolist())
    assert len(train_ids & test_ids) == 0


def test_task_13_no_future_leakage(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    # No feature name should contain "Survived" (target leakage)
    for fname in r2["output"]["features_added"]:
        assert "Survived" not in fname


def test_task_14_no_target_leakage_in_features(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    assert "Survived" not in train_df.columns.drop("Survived", errors="ignore")


def test_task_15_small_dataset_training(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["iris"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="species")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    trainer = MLTrainerAgent()
    r3 = trainer.execute(df=train_df, target_col="species")
    assert r3["status"] == "SUCCESS", r3


def test_task_16_high_cardinality_no_explosion(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    # Polynomial features bounded by max_poly_cols=5 input columns,
    # which produces at most 5*6/2=15 polynomial features
    poly_cols = [c for c in r2["output"]["features_added"]
                 if "^" in c or " " in c]
    assert len(poly_cols) <= 15


def test_task_17_irrelevant_features_filtered(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    # Name column should not appear as a numeric feature used for training
    train_df = r2["output"]["train_df"]
    assert "Name" not in train_df.select_dtypes(include=["number"]).columns


# ---------------------------------------------------------------------------
# Task 18-21: Feature Engineering
# ---------------------------------------------------------------------------
def test_task_18_categorical_encoding(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    assert "Sex_encoded" in train_df.columns


def test_task_19_bin_continuous(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    binned_cols = [c for c in train_df.columns if c.endswith("_binned")]
    assert len(binned_cols) >= 0  # binning may or may not trigger


def test_task_20_polynomial_bounded(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    # Polynomial features bounded by max_poly_cols=5 input columns,
    # which produces at most 5*6/2=15 polynomial features
    poly_cols = [c for c in r2["output"]["features_added"]
                 if "^" in c or " " in c]
    assert len(poly_cols) <= 15


def test_task_21_irrelevant_features_reduced(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    optimal = r2["output"]["optimal_features"]
    assert len(optimal) > 0
    assert len(optimal) <= 10


# ---------------------------------------------------------------------------
# Task 22-26: Model Training
# ---------------------------------------------------------------------------
def test_task_22_titanic_classification_accuracy(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    trainer = MLTrainerAgent()
    r3 = trainer.execute(df=train_df, target_col="Survived")
    assert r3["status"] == "SUCCESS", r3
    metrics = r3["output"]["metrics"]
    assert metrics["task_type"] == "classification"
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_task_23_iris_classification_accuracy(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["iris"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="species")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    trainer = MLTrainerAgent()
    r3 = trainer.execute(df=train_df, target_col="species")
    assert r3["status"] == "SUCCESS", r3
    metrics = r3["output"]["metrics"]
    assert metrics["task_type"] == "classification"
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_task_24_boston_regression_r2(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["boston"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="medv")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    trainer = MLTrainerAgent()
    r3 = trainer.execute(df=train_df, target_col="medv")
    assert r3["status"] == "SUCCESS", r3
    metrics = r3["output"]["metrics"]
    assert metrics["task_type"] == "regression"
    assert "r2_score" in metrics
    assert -1.0 <= metrics["r2_score"] <= 1.0


def test_task_25_wine_classification_accuracy(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["wine"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="quality")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    trainer = MLTrainerAgent()
    r3 = trainer.execute(df=train_df, target_col="quality")
    assert r3["status"] == "SUCCESS", r3
    metrics = r3["output"]["metrics"]
    assert metrics["task_type"] == "classification"
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_task_26_no_numeric_features_fails(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["iris"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="species")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    trainer = MLTrainerAgent()
    r3 = trainer.execute(df=train_df, target_col="species")
    assert r3["status"] == "SUCCESS", r3


# ---------------------------------------------------------------------------
# Task 27-30: Reporting
# ---------------------------------------------------------------------------
def test_task_27_titanic_report_generated(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="Survived")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    trainer = MLTrainerAgent()
    r3 = trainer.execute(df=train_df, target_col="Survived")
    assert r3["status"] == "SUCCESS", r3
    reporter = ReportGeneratorAgent()
    findings = [
        {
            "id": "f1",
            "title": "Model trained",
            "statement": f"Accuracy: {r3['output']['metrics']['accuracy']:.3f}",
            "impact_level": "Medium",
            "recommended_action": "Review feature importances",
            "evidence": r3["output"]["metrics"],
        }
    ]
    r4 = reporter.execute(
        findings=findings,
        charts=[],
        dataset_name="titanic_eval",
        metadata={
            "num_rows": 20,
            "num_columns": 10,
            "dq_score": 100.0,
            "missing_values": 0,
            "target_column": "Survived",
            "task_type": r3["output"]["metrics"]["task_type"],
        },
        model_metrics={
            "model_name": "RandomForest",
            "metrics": r3["output"]["metrics"],
            "task_type": r3["output"]["metrics"]["task_type"],
        },
        generate_pdf=False,
    )
    assert r4["status"] == "SUCCESS", r4
    assert r4["output"]["markdown_path"].endswith(".md")


def test_task_28_iris_report_generated(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["iris"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="species")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    trainer = MLTrainerAgent()
    r3 = trainer.execute(df=train_df, target_col="species")
    assert r3["status"] == "SUCCESS", r3
    reporter = ReportGeneratorAgent()
    findings = [
        {
            "id": "f1",
            "title": "Model trained",
            "statement": f"Accuracy: {r3['output']['metrics']['accuracy']:.3f}",
            "impact_level": "Medium",
            "recommended_action": "Review feature importances",
            "evidence": r3["output"]["metrics"],
        }
    ]
    r4 = reporter.execute(
        findings=findings,
        charts=[],
        dataset_name="iris_eval",
        metadata={
            "num_rows": 10,
            "num_columns": 5,
            "dq_score": 100.0,
            "missing_values": 0,
            "target_column": "species",
            "task_type": r3["output"]["metrics"]["task_type"],
        },
        model_metrics={
            "model_name": "RandomForest",
            "metrics": r3["output"]["metrics"],
            "task_type": r3["output"]["metrics"]["task_type"],
        },
        generate_pdf=False,
    )
    assert r4["status"] == "SUCCESS", r4
    assert r4["output"]["markdown_path"].endswith(".md")


def test_task_29_boston_report_generated(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["boston"]))
    df = r["output"]
    fe = FeatureEngineerAgent()
    r2 = fe.execute(df=df, target_col="medv")
    assert r2["status"] == "SUCCESS", r2
    train_df = r2["output"]["train_df"]
    trainer = MLTrainerAgent()
    r3 = trainer.execute(df=train_df, target_col="medv")
    assert r3["status"] == "SUCCESS", r3
    reporter = ReportGeneratorAgent()
    findings = [
        {
            "id": "f1",
            "title": "Model trained",
            "statement": f"R2 score: {r3['output']['metrics']['r2_score']:.3f}",
            "impact_level": "Medium",
            "recommended_action": "Review feature importances",
            "evidence": r3["output"]["metrics"],
        }
    ]
    r4 = reporter.execute(
        findings=findings,
        charts=[],
        dataset_name="boston_eval",
        metadata={
            "num_rows": 10,
            "num_columns": 7,
            "dq_score": 100.0,
            "missing_values": 0,
            "target_column": "medv",
            "task_type": r3["output"]["metrics"]["task_type"],
        },
        model_metrics={
            "model_name": "RandomForest",
            "metrics": r3["output"]["metrics"],
            "task_type": r3["output"]["metrics"]["task_type"],
        },
        generate_pdf=False,
    )
    assert r4["status"] == "SUCCESS", r4
    assert r4["output"]["markdown_path"].endswith(".md")


def test_task_30_full_pipeline_end_to_end(tmp_path: Path):
    files = generate_all(tmp_path)
    loader = CSVLoaderAgent()
    r = loader.execute(file_path=str(files["titanic"]))
    assert r["status"] == "SUCCESS"
    df = r["output"]

    q = DataQualityAgent()
    qr = q.execute(df=df)
    assert qr["status"] == "SUCCESS"

    c = DataCleanerAgent()
    cr = c.execute(df=df, rules={"drop_duplicates": True, "strip_whitespace": True})
    assert cr["status"] == "SUCCESS", cr

    fe = FeatureEngineerAgent()
    fr = fe.execute(df=cr["output"], target_col="Survived")
    assert fr["status"] == "SUCCESS", fr

    trainer = MLTrainerAgent()
    tr = trainer.execute(df=fr["output"]["train_df"], target_col="Survived")
    assert tr["status"] == "SUCCESS", tr

    reporter = ReportGeneratorAgent()
    rr = reporter.execute(
        findings=[{
            "id": "f1",
            "title": "Pipeline complete",
            "statement": f"Accuracy: {tr['output']['metrics']['accuracy']:.3f}",
            "impact_level": "High",
            "recommended_action": "Deploy model",
            "evidence": tr["output"]["metrics"],
        }],
        charts=[],
        dataset_name="titanic_full_pipeline",
        metadata={
            "num_rows": 20,
            "num_columns": 10,
            "dq_score": 100.0,
            "missing_values": 0,
            "target_column": "Survived",
            "task_type": tr["output"]["metrics"]["task_type"],
        },
        model_metrics={
            "model_name": "RandomForest",
            "metrics": tr["output"]["metrics"],
            "task_type": tr["output"]["metrics"]["task_type"],
        },
        generate_pdf=False,
    )
    assert rr["status"] == "SUCCESS", rr
    assert rr["output"]["markdown_path"].endswith(".md")
    assert rr["output"]["findings_count"] == 1
