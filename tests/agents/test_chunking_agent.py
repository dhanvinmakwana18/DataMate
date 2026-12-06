"""
Dedicated Unit Tests for Room 2 Agent 10: ChunkingAgent (and Room 2 Orchestrator integration).
Covers:
- DataFrame batch partitioning, streaming generator (iter_chunks), and lossless merge_chunks
- Optimal batch size calculation on CPU
- Invalid input handling (missing DataFrame raises ValueError, empty DataFrame handled safely)
- Room 2 Orchestrator end-to-end chunked execution and schema contract gate
"""

import pandas as pd
import pytest

from backend.agents.room2_processing import AGENTS
from backend.agents.room2_processing.chunking_agent import ChunkingAgent
from backend.agents.room2_processing.room_orchestrator import DataProcessingRoom


def test_chunking_agent_partition_and_merge():
    """Agent 10: Slices DataFrame into bounded batches and merges back without row loss."""
    df = pd.DataFrame({"a": range(25), "b": range(100, 125)})
    chunker = ChunkingAgent()
    assert ChunkingAgent in AGENTS

    res = chunker.execute(df=df, batch_size=10)
    assert res["status"] == "SUCCESS"
    assert res["batch_count"] == 3
    chunks = res["output"]["chunks"]
    assert [len(c) for c in chunks] == [10, 10, 5]

    streamed_chunks = list(chunker.iter_chunks(df, batch_size=10))
    assert [len(c) for c in streamed_chunks] == [10, 10, 5]

    merged = chunker.merge_chunks(chunks)
    assert len(merged) == 25
    assert list(merged.columns) == ["a", "b"]


def test_chunking_agent_invalid_input_and_empty_df():
    """Agent 10: Raises ValueError on None input and handles empty DataFrame cleanly on CPU."""
    chunker = ChunkingAgent()

    with pytest.raises(ValueError, match="No DataFrame supplied"):
        chunker.execute(df=None)

    empty_df = pd.DataFrame()
    assert chunker.chunk_dataframe(empty_df) == []
    assert list(chunker.iter_chunks(empty_df)) == []
    assert chunker.merge_chunks([]).empty

    res = chunker.execute(df=empty_df)
    assert res["status"] == "SUCCESS"
    assert res["batch_count"] == 0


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
