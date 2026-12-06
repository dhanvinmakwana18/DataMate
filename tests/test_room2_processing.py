"""
Unit tests for Room 2 (Data Processing) Agents:
- DataQualityAgent (Agent 6 / Plan ref 2.1)
- DataCleanerAgent (Agent 7 / Plan ref 2.2)
- FeatureEngineerAgent (Agent 8 / Plan ref 2.3)
- DataValidatorAgent (Agent 9 / Plan ref 2.4)
- ChunkingAgent (Agent 10 / Plan ref 2.5)
"""

import pytest
import pandas as pd
import numpy as np

from backend.agents.room2_processing.data_validator_agent import DataValidatorAgent
from backend.agents.room2_processing.data_quality_agent import DataQualityAgent
from backend.agents.room2_processing.data_cleaner_agent import DataCleanerAgent
from backend.agents.room2_processing.feature_engineer_agent import FeatureEngineerAgent
from backend.agents.room2_processing.chunking_agent import ChunkingAgent


@pytest.fixture
def sample_raw_df():
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 4],  # duplicate row 4
        "name": [" Alice ", "Bob", " Charlie ", "David", "David"],
        "age": [25, np.nan, 30, 200, 200],  # missing value + outlier 200
        "score": [85.5, 92.0, np.nan, 78.0, 78.0],
        "category": ["A", "B", "A", "C", "C"],
        "constant_col": ["Fixed", "Fixed", "Fixed", "Fixed", "Fixed"]
    })


@pytest.fixture
def sample_fe_df():
    np.random.seed(42)
    n = 60
    return pd.DataFrame({
        "feature_a": np.random.uniform(10, 100, n),
        "feature_b": np.random.uniform(1, 10, n),
        "category": np.random.choice(["X", "Y", "Z"], n),
        "target": np.random.uniform(50, 150, n)
    })


def test_data_validator_valid():
    validator = DataValidatorAgent()
    valid_df = pd.DataFrame({
        "id": [1, 2, 3],
        "score": [10.5, 20.0, 30.2],
        "status": ["active", "pending", "active"]
    })
    schema = {
        "required_columns": ["id", "score", "status"],
        "dtypes": {"id": "int", "score": "float", "status": "string"},
        "not_null": ["id", "score"],
        "ranges": {"score": {"min": 0, "max": 100}},
        "allowed_values": {"status": ["active", "pending", "inactive"]},
        "min_rows": 1
    }
    res = validator.execute(df=valid_df, schema=schema)
    assert res["status"] == "SUCCESS"
    assert res["valid"] is True
    assert len(res["errors"]) == 0


def test_data_validator_violations():
    validator = DataValidatorAgent()
    invalid_df = pd.DataFrame({
        "id": [1, None, 3],
        "score": [-5.0, 150.0, 30.0],
        "status": ["active", "invalid_status", "pending"]
    })
    schema = {
        "required_columns": ["id", "score", "status", "missing_col"],
        "not_null": ["id"],
        "ranges": {"score": {"min": 0, "max": 100}},
        "allowed_values": {"status": ["active", "pending", "inactive"]}
    }
    res = validator.execute(df=invalid_df, schema=schema)
    assert res["valid"] is False
    assert len(res["errors"]) >= 4


def test_data_quality_agent(sample_raw_df):
    agent = DataQualityAgent()
    res = agent.execute(df=sample_raw_df)
    assert res["status"] == "SUCCESS"
    output = res["output"]
    assert output["total_rows"] == 5
    assert output["duplicate_rows"] == 1
    assert "age" in output["missing_values"]
    assert "score" in output["missing_values"]
    assert "constant_col" in output["cardinality_issues"]
    assert 0 <= output["quality_score"] <= 100


def test_data_cleaner_agent(sample_raw_df):
    cleaner = DataCleanerAgent()
    res = cleaner.execute(df=sample_raw_df)
    assert res["status"] == "SUCCESS"
    df_clean = res["output"]

    # 1. Duplicates dropped (5 rows -> 4 unique)
    assert len(df_clean) == 4
    # 2. Nulls imputed
    assert df_clean["age"].isnull().sum() == 0
    assert df_clean["score"].isnull().sum() == 0
    # 3. Whitespace stripped
    assert df_clean["name"].iloc[0] == "Alice"
    assert df_clean["name"].iloc[2] == "Charlie"
    # 4. Change log present
    assert len(res["change_log"]) >= 3


def test_feature_engineer_agent(sample_fe_df):
    fe_agent = FeatureEngineerAgent()
    # Test execution with single df and target
    res = fe_agent.execute(df=sample_fe_df, target_col="target")
    assert res["status"] == "SUCCESS"
    assert "output" in res
    output = res["output"]

    # Check transformed train and test splits
    assert "train_df" in output
    assert "test_df" in output
    assert len(output["train_df"]) > 0
    assert len(output["test_df"]) > 0

    # Check engineered features
    assert len(res["features_added"]) > 0
    assert "category_encoded" in res["features_added"]
    assert len(res["optimal_features"]) > 0
    assert len(res["importance"]) > 0


def test_chunking_agent():
    chunker = ChunkingAgent(default_batch_size=20)
    df = pd.DataFrame({
        "a": range(100),
        "b": [f"val_{i}" for i in range(100)],
        "c": np.random.randn(100)
    })

    # Test chunk_dataframe with explicit batch_size
    chunks = chunker.chunk_dataframe(df, batch_size=25)
    assert len(chunks) == 4
    for c in chunks:
        assert len(c) == 25

    # Test iter_chunks
    gen_chunks = list(chunker.iter_chunks(df, batch_size=30))
    assert len(gen_chunks) == 4  # 30, 30, 30, 10
    assert len(gen_chunks[-1]) == 10

    # Test merge_chunks
    merged_df = chunker.merge_chunks(chunks)
    assert len(merged_df) == 100
    assert list(merged_df.columns) == ["a", "b", "c"]

    # Test agent execution envelope
    res = chunker.execute(df=df, batch_size=25)
    assert res["status"] == "SUCCESS"
    assert res["batch_count"] == 4
    assert res["total_rows"] == 100
