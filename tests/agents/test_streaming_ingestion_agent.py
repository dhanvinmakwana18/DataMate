from pathlib import Path

import pandas as pd
import pytest

from backend.agents.room1_ingestion.streaming_ingestion_agent import (
    StreamingIngestionAgent,
)


def test_streaming_ingestion_agent_happy_path_and_checkpoint(tmp_path: Path):
    """Happy path: 25 rows with chunk_size=10 yields 3 chunks, 25 rows, and checkpoint metadata."""
    csv_file = tmp_path / "stream_25.csv"
    data = {
        "record_id": list(range(1, 26)),
        "sensor_reading": [round(i * 2.34, 2) for i in range(1, 26)],
        "status_code": ["OK" if i % 2 == 0 else "WARN" for i in range(1, 26)],
    }
    pd.DataFrame(data).to_csv(csv_file, index=False)

    agent = StreamingIngestionAgent(
        name="TestStreamingAgent",
        role="Streaming Ingestion Specialist",
        room="Room 1 (Ingestion)",
    )

    result = agent.execute(file_path=str(csv_file), chunk_size=10)

    # Verify standard envelope structure
    assert result["agent"] == "TestStreamingAgent"
    assert result["role"] == "Streaming Ingestion Specialist"
    assert result["status"] == "SUCCESS"
    assert "task_id" in result
    assert "latency_ms" in result
    assert "evaluation_score" in result
    assert result["tools_used"] == 0

    # Verify chunking metrics
    assert result["chunks_processed"] == 3
    assert result["rows_processed"] == 25
    assert result["last_checkpoint_row"] == 25
    assert result["progress_pct"] == 100.0

    # Verify output DataFrame artifact
    df = result["output"]
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 25
    assert list(df.columns) == ["record_id", "sensor_reading", "status_code"]
    assert df["record_id"].iloc[-1] == 25


def test_streaming_ingestion_agent_bad_input_nonexistent(tmp_path: Path):
    """Bad input: nonexistent file raises ValueError."""
    agent = StreamingIngestionAgent()
    missing_path = tmp_path / "nonexistent.csv"

    with pytest.raises(ValueError, match="File not found"):
        agent.execute(file_path=str(missing_path))


def test_streaming_ingestion_agent_bad_input_chunk_size(tmp_path: Path):
    """Bad input: chunk_size <= 0 raises ValueError."""
    csv_file = tmp_path / "small.csv"
    pd.DataFrame({"x": [1, 2, 3]}).to_csv(csv_file, index=False)

    agent = StreamingIngestionAgent()

    with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
        agent.execute(file_path=str(csv_file), chunk_size=0)

    with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
        agent.execute(file_path=str(csv_file), chunk_size=-10)
