"""
Dedicated Unit Tests for Room 2 Agent 6: DataQualityAgent.
Covers:
- Comprehensive happy-path quality diagnostics (missing values, duplicates, IQR outliers, low cardinality, quality score)
- Wrapping of existing Swarm module (DataQualitySpecialist from backend/agents/quality.py)
- Invalid input handling (missing DataFrame raises ValueError, empty DataFrame handled safely on CPU)
"""

import pandas as pd
import pytest

from backend.agents.quality import DataQualitySpecialist
from backend.agents.room2_processing import AGENTS
from backend.agents.room2_processing.data_quality_agent import DataQualityAgent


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
    assert DataQualityAgent in AGENTS
    assert isinstance(agent._specialist, DataQualitySpecialist)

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


def test_data_quality_agent_invalid_input_and_empty_df():
    """Agent 6: Raises ValueError when no DataFrame is provided and handles empty DataFrame on CPU."""
    agent = DataQualityAgent()

    with pytest.raises(ValueError, match="No DataFrame supplied"):
        agent.execute(df=None)

    empty_df = pd.DataFrame()
    res = agent.execute(df=empty_df)
    assert res["status"] == "SUCCESS"
    assert res["quality_score"] == 0.0
    assert res["output"]["total_rows"] == 0
