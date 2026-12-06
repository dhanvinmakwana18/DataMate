import pandas as pd
import pytest
from pathlib import Path

from backend.agents.room1_ingestion.csv_loader_agent import CSVLoaderAgent


def test_csv_loader_agent_happy_path(tmp_path: Path):
    """Happy path: successfully load a small local CSV fixture without network calls."""
    csv_file = tmp_path / "valid_sample.csv"
    data = {
        "user_id": [101, 102, 103],
        "category": ["electronics", "apparel", "home"],
        "revenue": [299.99, 49.50, 120.00],
    }
    pd.DataFrame(data).to_csv(csv_file, index=False)

    agent = CSVLoaderAgent(
        name="TestCSVLoader",
        role="Data Ingestion Specialist",
        room="Room 1 (Ingestion)",
    )

    result = agent.execute(file_path=str(csv_file))

    # Verify standard envelope structure
    assert result["agent"] == "TestCSVLoader"
    assert result["role"] == "Data Ingestion Specialist"
    assert result["status"] == "SUCCESS"
    assert "task_id" in result
    assert "latency_ms" in result
    assert "evaluation_score" in result
    assert result["tools_used"] == 0

    # Verify output payload
    df = result["output"]
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert list(df.columns) == ["user_id", "category", "revenue"]
    assert result["rows_loaded"] == 3


def test_csv_loader_agent_bad_input_nonexistent_file(tmp_path: Path):
    """Bad input: nonexistent file raises ValueError."""
    agent = CSVLoaderAgent()
    nonexistent = tmp_path / "missing_file.csv"

    with pytest.raises(ValueError, match="File not found"):
        agent.execute(file_path=str(nonexistent))
