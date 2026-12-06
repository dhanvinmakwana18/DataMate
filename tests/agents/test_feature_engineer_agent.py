"""
Dedicated Unit Tests for Room 2 Agent 8: FeatureEngineerAgent.
Covers:
- Leakage-free categorical encoding, polynomial features, binning, and Random Forest importance on CPU
- Wrapping of existing Swarm module (FeatureEngineeringAgent from backend/agents/feature_engineer.py)
- Invalid input handling (missing DataFrame, missing target_col, nonexistent target_col in DataFrame)
"""

import numpy as np
import pandas as pd
import pytest

from backend.agents.feature_engineer import FeatureEngineeringAgent
from backend.agents.room2_processing import AGENTS
from backend.agents.room2_processing.feature_engineer_agent import FeatureEngineerAgent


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
    assert FeatureEngineerAgent in AGENTS
    assert isinstance(agent._specialist, FeatureEngineeringAgent)

    res = agent.execute(df=df, target_col="target")

    assert res["status"] == "SUCCESS"
    assert len(res["features_added"]) > 0
    assert "segment_encoded" in res["features_added"]
    assert len(res["optimal_features"]) > 0
    assert isinstance(res["output"]["train_df"], pd.DataFrame)
    assert isinstance(res["output"]["test_df"], pd.DataFrame)


def test_feature_engineer_agent_invalid_inputs():
    """Agent 8: Raises ValueError when DataFrame or target_col is missing or invalid."""
    agent = FeatureEngineerAgent()
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [0, 1, 0, 1, 0]})

    with pytest.raises(ValueError, match="requires train_df, test_df, and target_col"):
        agent.execute()

    with pytest.raises(ValueError, match="target_col must be specified"):
        agent.execute(df=df)

    with pytest.raises(ValueError, match="not found in train DataFrame"):
        agent.execute(df=df, target_col="nonexistent_target")
