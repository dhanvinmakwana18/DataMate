"""
Production Unit Tests for Room 2 (Data Processing) Agents 6 to 10 & DataProcessingRoom Orchestrator.
Tests:
- Agent 6: DataQualityAgent (missing values, duplicates, IQR outliers, low cardinality, quality score)
- Agent 7: DataCleanerAgent (deduplication, numeric/text imputation, whitespace stripping, change log)
- Agent 8: FeatureEngineerAgent (leakage-free encoding, polynomial features, binning, RF importance)
- Agent 9: DataValidatorAgent (required columns, dtypes, not-null, ranges, allowed values, min/max rows)
- Agent 10: ChunkingAgent (optimal batch sizing, chunk slicing, generator iteration, chunk merging)
- Room 2 Orchestrator: DataProcessingRoom (end-to-end processing, chunked mode, contract gate failure)
"""

import numpy as np
import pandas as pd
import pytest

from backend.agents.room2_processing.data_quality_agent import DataQualityAgent
from backend.agents.room2_processing.data_cleaner_agent import DataCleanerAgent
from backend.agents.room2_processing.feature_engineer_agent import FeatureEngineerAgent
from backend.agents.room2_processing.data_validator_agent import DataValidatorAgent
from backend.agents.room2_processing.chunking_agent import ChunkingAgent
from backend.agents.room2_processing.room_orchestrator import DataProcessingRoom


def test_data_quality_agent_comprehensive():
    """Agent 6: Detects missing values, duplicate rows, IQR outliers, and constant/low-cardinality columns."""
    df = pd.DataFrame({
        "revenue": [100.0, 105.0, 98.0, 102.0, 101.0, 99.0, 103.0, 5000.0, 100.0],
        "region": ["NA", "EU", None, "NA", "EU", "NA", "EU", "NA", "NA"],
        "constant_col": ["fixed"] * 9,
    })
    # Make last row an exact duplicate of row 0
    df.iloc[-1] = df.iloc[0]

    agent = DataQualityAgent()
    res = agent.execute(df=df)

    assert res["status"] == "SUCCESS"
    assert 0.0 <= res["quality_score"] <= 100.0
    report = res["output"]
    assert report["duplicate_rows"] >= 1
    assert "region" in report["missing_values"]
    assert "revenue" in report["iqr_outliers"]
    assert report["iqr_outliers"]["revenue"]["count"] >= 1
    assert "constant_col" in report["cardinality_issues"]
    assert report["cardinality_issues"]["constant_col"]["issue"] == "constant_single_value"


def test_data_cleaner_agent_deterministic_cleaning():
    """Agent 7: Strips whitespace, removes duplicates, imputes nulls, and logs every action."""
    df = pd.DataFrame({
        "id": [1, 2, 2, 3, 4],
        "amount": [10.0, 20.0, 20.0, np.nan, 40.0],
        "category": ["  books ", "tech", "tech", None, "books"],
    })

    agent = DataCleanerAgent()
    res = agent.execute(df=df)

    assert res["status"] == "SUCCESS"
    cleaned = res["output"]
    assert res["rows_before"] == 5
    assert res["rows_after"] == 4
    assert cleaned["amount"].isnull().sum() == 0
    assert cleaned["category"].isnull().sum() == 0
    assert "books" in cleaned["category"].values
    assert len(res["change_log"]) >= 3


def test_feature_engineer_agent_leakage_free():
    """Agent 8: Generates encoded, polynomial, and binned features without train/test leakage."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "x1": rng.normal(50, 10, 40),
        "x2": rng.normal(10, 2, 40),
        "segment": ["A", "B"] * 20,
        "target": rng.integers(0, 2, 40),
    })

    agent = FeatureEngineerAgent()
    res = agent.execute(df=df, target_col="target")

    assert res["status"] == "SUCCESS"
    assert len(res["features_added"]) > 0
    assert "segment_encoded" in res["features_added"]
    assert len(res["optimal_features"]) > 0
    assert isinstance(res["output"]["train_df"], pd.DataFrame)
    assert isinstance(res["output"]["test_df"], pd.DataFrame)


def test_data_validator_agent_schema_contract():
    """Agent 9: Passes valid DataFrames and flags schema violations accurately."""
    df = pd.DataFrame({
        "user_id": [1, 2, 3],
        "price": [15.5, 25.0, 40.0],
        "status": ["active", "inactive", "active"],
    })
    schema = {
        "required_columns": ["user_id", "price", "status"],
        "dtypes": {"user_id": "int", "price": "float", "status": "string"},
        "not_null": ["user_id", "price"],
        "ranges": {"price": {"min": 0.0, "max": 100.0}},
        "allowed_values": {"status": ["active", "inactive"]},
        "min_rows": 2,
    }

    validator = DataValidatorAgent()
    valid_res = validator.execute(df=df, schema=schema)
    assert valid_res["status"] == "SUCCESS"
    assert valid_res["valid"] is True
    assert valid_res["errors"] == []

    # Introduce violations: negative price and disallowed status
    bad_df = df.copy()
    bad_df.loc[0, "price"] = -10.0
    bad_df.loc[1, "status"] = "banned"
    invalid_res = validator.execute(df=bad_df, schema=schema)
    assert invalid_res["status"] == "FAILED"
    assert invalid_res["valid"] is False
    assert len(invalid_res["errors"]) == 2


def test_chunking_agent_partition_and_merge():
    """Agent 10: Slices DataFrame into bounded batches and merges back without row loss."""
    df = pd.DataFrame({"a": range(25), "b": range(100, 125)})
    chunker = ChunkingAgent()

    res = chunker.execute(df=df, batch_size=10)
    assert res["status"] == "SUCCESS"
    assert res["batch_count"] == 3
    chunks = res["output"]["chunks"]
    assert [len(c) for c in chunks] == [10, 10, 5]

    merged = chunker.merge_chunks(chunks)
    assert len(merged) == 25
    assert list(merged.columns) == ["a", "b"]


def test_room2_orchestrator_end_to_end_and_gate():
    """Room 2 Orchestrator: Runs quality -> chunking -> cleaning -> validation -> feature engineering."""
    df = pd.DataFrame({
        "f1": [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, None, 8.0, 9.0, 10.0, 11.0],
        "f2": [10.0, 20.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0],
        "target": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0],
    })

    room = DataProcessingRoom(chunking_threshold=5)
    res = room.execute(
        df=df,
        schema_contract={"required_columns": ["f1", "f2", "target"], "not_null": ["f1", "f2"]},
        target_col="target",
        run_feature_engineering=True,
        batch_size=4,
    )

    assert res["status"] == "SUCCESS"
    assert res["chunked_mode"] is True
    assert res["data"]["f1"].isnull().sum() == 0
    assert res["feature_engineering"] is not None
    assert "DataQualityAgent" in res["agents_executed"]
    assert "ChunkingAgent" in res["agents_executed"]
    assert "DataCleanerAgent" in res["agents_executed"]
    assert "DataValidatorAgent" in res["agents_executed"]
    assert "FeatureEngineerAgent" in res["agents_executed"]

    # Verify contract gate blocks bad schema
    bad_res = room.execute(
        df=df,
        schema_contract={"required_columns": ["non_existent_column"]},
    )
    assert bad_res["status"] == "FAILED"
    assert bad_res["data"] is None
    assert "Schema contract validation failed" in bad_res["error"]
