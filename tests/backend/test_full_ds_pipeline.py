"""
End-to-end data science pipeline test.

Runs the full DataMate data science pipeline on a generated Titanic-style CSV:
    CSV Loader -> Data Quality -> Data Cleaner -> Feature Engineer -> ML Trainer -> Report Generator

No external network calls. All data is generated in the test itself.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

# Ensure repo root is importable so `backend.agents.*` resolves when running from root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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


def _write_titanic_csv(path: Path) -> Path:
    """Generate a small Titanic-style CSV in the given path."""
    data = (
        "PassengerId,Survived,Pclass,Name,Sex,Age,SibSp,Parch,Fare,Embarked\n"
        "1,0,3,\"Allen, Mr. William Henry\",male,22,1,0,7.25,S\n"
        "2,1,1,\"Allen, Miss. Elisabeth Walton\",female,38,1,0,71.2833,C\n"
        "3,1,3,\"Anderson, Mr. Harry\",male,26,0,0,7.925,S\n"
        "4,1,1,\"Anderson, Mr. Harry\",male,26,0,0,7.925,S\n"
        "5,0,3,\"Andrews, Mr. Thomas Jr.\",male,39,0,0,0.0,S\n"
        "6,1,1,\"Andrews, Miss. Kornelia Theodosia\",female,63,1,0,7.925,C\n"
        "7,0,1,\"Appleton, Mrs. Edward Dale (Mrs. Frank)\",female,58,0,0,50.4958,S\n"
        "8,0,3,\"Artagaveytia, Mr. Ramon\",male,71,0,0,49.5042,S\n"
        "9,1,2,\"Astor, Mrs. John Jacob (Ava)\",female,18,0,0,12.0,C\n"
        "10,0,1,\"Astor, Mr. John Jacob\",male,35,1,0,151.0,C\n"
        "11,1,3,\"Aubert, Mrs. Leontine\",female,24,0,0,0.0,S\n"
        "12,1,1,\"Avery, Mrs. John\",female,39,1,0,27.0,C\n"
        "13,0,1,\"Avery, Mr. John\",male,39,1,0,27.0,C\n"
        "14,1,3,\"Baccarat, Miss. Annie\",female,39,0,0,7.225,S\n"
        "15,0,1,\"Bacon, Mr. George Quigg\",male,29,0,0,0.0,S\n"
        "16,1,3,\"Bakken, Mr. Johan\",male,27,0,0,0.0,S\n"
        "17,0,3,\"Balko, Mr. Hans\",male,24,0,0,0.0,S\n"
        "18,0,3,\"Balster, Mr. Henry\",male,29,0,0,0.0,S\n"
        "19,1,3,\"Banfield, Miss. Catherine\",female,17,0,0,0.0,S\n"
        "20,1,1,\"Barrett, Mrs. Arthur (Adelaide)\",female,22,1,0,7.0,C\n"
    )
    path.write_text(data, encoding="utf-8")
    return path


def test_full_ds_pipeline_on_titanic_csv(tmp_path: Path) -> None:
    """Run the complete agentic data science pipeline on a generated Titanic-style CSV."""

    csv_path = _write_titanic_csv(tmp_path / "titanic.csv")

    # ------------------------------------------------------------------
    # Step 1: Ingest — CSV Loader
    # ------------------------------------------------------------------
    loader = CSVLoaderAgent()
    loader_result = loader.execute(file_path=str(csv_path))
    assert loader_result["status"] == "SUCCESS", loader_result
    df_raw = loader_result["output"]
    assert isinstance(df_raw, pd.DataFrame)
    assert len(df_raw) == 20
    assert "Survived" in df_raw.columns

    # ------------------------------------------------------------------
    # Step 2: Validate — Data Quality
    # ------------------------------------------------------------------
    quality_agent = DataQualityAgent()
    quality_result = quality_agent.execute(df=df_raw)
    assert quality_result["status"] == "SUCCESS", quality_result
    quality_report = quality_result["output"]
    assert "quality_score" in quality_report
    assert 0 <= quality_report["quality_score"] <= 100

    # ------------------------------------------------------------------
    # Step 3: Clean — Data Cleaner
    # ------------------------------------------------------------------
    cleaner = DataCleanerAgent()
    clean_result = cleaner.execute(
        df=df_raw,
        rules={"drop_duplicates": True, "strip_whitespace": True},
    )
    assert clean_result["status"] == "SUCCESS", clean_result
    df_clean = clean_result["output"]
    assert isinstance(df_clean, pd.DataFrame)
    assert len(df_clean) <= len(df_raw)
    assert "Survived" in df_clean.columns

    # ------------------------------------------------------------------
    # Step 4: Feature Engineering
    # ------------------------------------------------------------------
    fe_agent = FeatureEngineerAgent()
    fe_result = fe_agent.execute(
        df=df_clean,
        target_col="Survived",
    )
    assert fe_result["status"] == "SUCCESS", fe_result
    fe_output = fe_result["output"]
    train_df_fe = fe_output["train_df"]
    test_df_fe = fe_output["test_df"]
    assert len(train_df_fe) > 0
    assert len(test_df_fe) > 0
    assert "Survived" in train_df_fe.columns
    assert "Survived" in test_df_fe.columns
    assert len(fe_output["features_added"]) >= 0

    # ------------------------------------------------------------------
    # Step 5: Train — ML Trainer
    # ------------------------------------------------------------------
    trainer = MLTrainerAgent()
    train_result = trainer.execute(
        df=train_df_fe,
        target_col="Survived",
    )
    assert train_result["status"] == "SUCCESS", train_result
    metrics = train_result["output"]["metrics"]
    assert metrics["task_type"] == "classification"
    assert 0.0 <= metrics["accuracy"] <= 1.0

    # ------------------------------------------------------------------
    # Step 6: Report — Report Generator
    # ------------------------------------------------------------------
    reporter = ReportGeneratorAgent()
    findings = [
        {
            "id": "finding_1",
            "title": "Dataset loaded successfully",
            "statement": (
                f"Loaded {quality_report['total_rows']} rows and "
                f"{quality_report['total_columns']} columns."
            ),
            "impact_level": "High",
            "recommended_action": "Proceed with model training.",
            "evidence": {
                "rows": quality_report["total_rows"],
                "columns": quality_report["total_columns"],
            },
        },
        {
            "id": "finding_2",
            "title": "Model trained",
            "statement": (
                f"Model achieved {metrics.get('accuracy', 0.0):.3f} accuracy on test set."
            ),
            "impact_level": "Medium",
            "recommended_action": "Review feature importances.",
            "evidence": metrics,
        },
    ]
    metadata = {
        "num_rows": quality_report["total_rows"],
        "num_columns": quality_report["total_columns"],
        "dq_score": quality_report["quality_score"],
        "missing_values": sum(
            item["count"] for item in quality_report.get("missing_values", {}).values()
        ),
        "target_column": "Survived",
        "task_type": metrics["task_type"],
    }
    report_result = reporter.execute(
        findings=findings,
        charts=[],
        dataset_name="titanic_test",
        metadata=metadata,
        model_metrics={
            "model_name": "RandomForest",
            "metrics": metrics,
            "task_type": metrics["task_type"],
        },
        generate_pdf=False,
    )
    assert report_result["status"] == "SUCCESS", report_result
    assert report_result["output"]["markdown_path"].endswith(".md")
    assert report_result["output"]["findings_count"] == 2