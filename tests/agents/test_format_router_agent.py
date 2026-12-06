from pathlib import Path
import json
import pandas as pd
import pytest

from backend.agents.room1_ingestion.format_router_agent import FormatRouterAgent

# Check optional dependencies for skipif guards
try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

try:
    import pyarrow
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False


def test_format_router_agent_csv_by_extension(tmp_path: Path):
    """CSV by extension: small CSV in tmp_path, format 'csv', rows correct."""
    csv_file = tmp_path / "dataset.csv"
    data = {
        "user_id": [101, 102, 103, 104],
        "metric": [1.5, 2.7, 3.9, 4.1],
    }
    pd.DataFrame(data).to_csv(csv_file, index=False)

    agent = FormatRouterAgent(
        name="TestFormatRouter",
        role="Format Router Specialist",
        room="Room 1 (Ingestion)",
    )

    result = agent.execute(file_path=str(csv_file))

    # Envelope validation
    assert result["agent"] == "TestFormatRouter"
    assert result["role"] == "Format Router Specialist"
    assert result["status"] == "SUCCESS"
    assert "task_id" in result
    assert "latency_ms" in result
    assert "evaluation_score" in result
    assert result["tools_used"] == 0

    # Output validation
    out = result["output"]
    assert out["status"] == "success"
    assert out["format_detected"] == "csv"
    assert out["detection_method"] == "extension"
    assert out["rows_loaded"] == 4
    assert out["columns"] == ["user_id", "metric"]
    assert isinstance(out["dataframe"], pd.DataFrame)
    assert len(out["dataframe"]) == 4


def test_format_router_agent_tsv_by_extension(tmp_path: Path):
    """TSV by extension: small TSV, format 'tsv', columns correct."""
    tsv_file = tmp_path / "records.tsv"
    data = {
        "name": ["Alice", "Bob"],
        "department": ["Engineering", "Research"],
    }
    pd.DataFrame(data).to_csv(tsv_file, sep="\t", index=False)

    agent = FormatRouterAgent()
    result = agent.execute(file_path=str(tsv_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "success"
    assert out["format_detected"] == "tsv"
    assert out["detection_method"] == "extension"
    assert out["columns"] == ["name", "department"]
    assert out["rows_loaded"] == 2


def test_format_router_agent_json_by_extension(tmp_path: Path):
    """JSON by extension: small JSON list of records, format 'json'."""
    json_file = tmp_path / "payload.json"
    records = [
        {"id": 1, "value": 10.0},
        {"id": 2, "value": 20.0},
        {"id": 3, "value": 30.0},
    ]
    json_file.write_text(json.dumps(records), encoding="utf-8")

    agent = FormatRouterAgent()
    result = agent.execute(file_path=str(json_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "success"
    assert out["format_detected"] == "json"
    assert out["detection_method"] == "extension"
    assert out["rows_loaded"] == 3
    assert out["columns"] == ["id", "value"]


def test_format_router_agent_no_extension(tmp_path: Path):
    """No extension: a CSV saved as 'data' with no extension, detection_method 'content', format 'csv'."""
    no_ext_file = tmp_path / "data"
    data = {
        "sensor_id": ["s1", "s2", "s3"],
        "reading": [42.1, 42.2, 42.3],
    }
    pd.DataFrame(data).to_csv(no_ext_file, index=False)

    agent = FormatRouterAgent()
    result = agent.execute(file_path=str(no_ext_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "success"
    assert out["format_detected"] == "csv"
    assert out["detection_method"] == "content"
    assert out["rows_loaded"] == 3
    assert out["columns"] == ["sensor_id", "reading"]


def test_format_router_agent_mismatch(tmp_path: Path):
    """Mismatch: a JSON file named 'data.csv', output status 'error' with a message naming both formats."""
    mismatch_file = tmp_path / "data.csv"
    records = [{"item": "widget", "qty": 5}]
    mismatch_file.write_text(json.dumps(records), encoding="utf-8")

    agent = FormatRouterAgent()
    result = agent.execute(file_path=str(mismatch_file))

    # Envelope status
    assert result["status"] == "ERROR"

    # Output status & error naming both formats
    out = result["output"]
    assert out["status"] == "error"
    error_msg = out["error"].lower()
    assert "csv" in error_msg
    assert "json" in error_msg


def test_format_router_agent_nonexistent_file():
    """Nonexistent file raises ValueError."""
    agent = FormatRouterAgent()
    with pytest.raises(ValueError, match="File does not exist"):
        agent.execute(file_path="nonexistent_dataset_path_xyz.csv")


def test_format_router_agent_empty_file(tmp_path: Path):
    """Empty file raises ValueError."""
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("")

    agent = FormatRouterAgent()
    with pytest.raises(ValueError, match="File is empty"):
        agent.execute(file_path=str(empty_file))


@pytest.mark.skipif(not HAS_OPENPYXL, reason="openpyxl is not installed. It is optional. Install it only after approval.")
def test_format_router_agent_excel(tmp_path: Path):
    """Excel: create small .xlsx in tmp_path with openpyxl. Skipped if openpyxl is not installed."""
    excel_file = tmp_path / "sheet.xlsx"
    data = {
        "col_x": [1, 2],
        "col_y": ["A", "B"],
    }
    pd.DataFrame(data).to_excel(excel_file, index=False, engine="openpyxl")

    agent = FormatRouterAgent()
    result = agent.execute(file_path=str(excel_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "success"
    assert out["format_detected"] == "excel"
    assert out["rows_loaded"] == 2
    assert out["columns"] == ["col_x", "col_y"]


def test_format_router_agent_excel_missing_driver(tmp_path: Path):
    """When openpyxl is missing, reading an excel file returns status 'error' with driver message."""
    if HAS_OPENPYXL:
        pytest.skip("openpyxl is installed; skipping missing driver check.")

    excel_file = tmp_path / "test.xlsx"
    # Write PK zip header
    excel_file.write_bytes(b"PK\x03\x04dummy_zip_content")

    agent = FormatRouterAgent()
    # It might detect as excel or fail zip inspection
    # If detection fails because it's dummy zip:
    result = agent.execute(file_path=str(excel_file))
    assert result["status"] == "ERROR"
    assert result["output"]["status"] == "error"


@pytest.mark.skipif(not HAS_PYARROW, reason="pyarrow is not installed. It is optional. Install it only after approval.")
def test_format_router_agent_parquet(tmp_path: Path):
    """Parquet: create small .parquet in tmp_path with pyarrow. Skipped if pyarrow is not installed."""
    parquet_file = tmp_path / "data.parquet"
    data = {
        "timestamp": [1000, 2000, 3000],
        "velocity": [12.5, 14.8, 16.2],
    }
    pd.DataFrame(data).to_parquet(parquet_file, engine="pyarrow")

    agent = FormatRouterAgent()
    result = agent.execute(file_path=str(parquet_file))

    assert result["status"] == "SUCCESS"
    out = result["output"]
    assert out["status"] == "success"
    assert out["format_detected"] == "parquet"
    assert out["detection_method"] == "extension"
    assert out["rows_loaded"] == 3
    assert out["columns"] == ["timestamp", "velocity"]
