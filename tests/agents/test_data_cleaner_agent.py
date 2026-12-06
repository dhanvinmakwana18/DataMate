"""
Dedicated Unit Tests for Room 2 Agent 7: DataCleanerAgent.
Covers:
- Deterministic cleaning (whitespace stripping, deduplication, median/mode imputation, audit change log)
- Custom cleaning rules (drop_columns, mean imputation, constant text imputation)
- Invalid input handling (missing DataFrame raises ValueError)
"""

import numpy as np
import pandas as pd
import pytest

from backend.agents.room2_processing import AGENTS
from backend.agents.room2_processing.data_cleaner_agent import DataCleanerAgent


def test_data_cleaner_agent_deterministic_cleaning():
    """Agent 7: Strips whitespace, removes duplicates, imputes nulls, and logs every action."""
    df = pd.DataFrame({
        "id": [1, 2, 2, 3, 4],
        "amount": [10.0, 20.0, 20.0, np.nan, 40.0],
        "category": ["  books ", "tech", "tech", None, "books"],
    })

    agent = DataCleanerAgent()
    assert DataCleanerAgent in AGENTS
    res = agent.execute(df=df)

    assert res["status"] == "SUCCESS"
    cleaned = res["output"]
    assert res["rows_before"] == 5
    assert res["rows_after"] == 4
    assert cleaned["amount"].isnull().sum() == 0
    assert cleaned["category"].isnull().sum() == 0
    assert "books" in cleaned["category"].values
    assert len(res["change_log"]) >= 3


def test_data_cleaner_agent_custom_rules_and_invalid_input():
    """Agent 7: Respects custom cleaning rules and raises ValueError when df is None."""
    agent = DataCleanerAgent()

    with pytest.raises(ValueError, match="No DataFrame supplied"):
        agent.execute(df=None)

    df = pd.DataFrame({
        "score": [10.0, 20.0, np.nan],
        "tag": ["x", None, "y"],
        "temp_col": [1, 2, 3],
    })
    res = agent.execute(
        df=df,
        rules={
            "drop_columns": ["temp_col"],
            "numeric_strategy": "mean",
            "text_strategy": "constant",
            "constant_text": "Unknown",
        },
    )
    cleaned = res["output"]
    assert "temp_col" not in cleaned.columns
    assert float(cleaned.loc[2, "score"]) == 15.0
    assert cleaned.loc[1, "tag"] == "Unknown"
