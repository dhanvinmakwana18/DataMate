import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backend.agents.room1_ingestion.room_orchestrator import (
    STREAMING_ROW_THRESHOLD,
    DataIngestionRoom,
)


def test_route_source_type():
    """Verify deterministic routing by prefix/extension without guessing row count."""
    room = DataIngestionRoom()

    assert room.route_source_type("http://example.com/data.json") == "url"
    assert room.route_source_type("https://example.com/data.csv") == "url"
    assert room.route_source_type("sqlite:///my_db.db") == "database"
    assert room.route_source_type("postgresql://user:pass@localhost:5432/db") == "database"
    assert room.route_source_type("mysql://user:pass@localhost:3306/db") == "database"
    assert room.route_source_type("bigquery://my-project/dataset") == "database"
    assert room.route_source_type("C:/datasets/metrics.csv") == "local_file"
    assert room.route_source_type("./data/raw.csv") == "local_file"


def test_execute_url_routing():
    """Verify routing to URLFetcherAgent when source is an HTTP/HTTPS URL."""
    room = DataIngestionRoom()

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"Content-Type": "text/csv"}
    csv_text = "id,name\n1,alpha\n2,beta"
    mock_resp.text = csv_text
    mock_resp.iter_content.return_value = [csv_text.encode("utf-8")]

    with patch("backend.agents.room1_ingestion.url_fetcher_agent.requests.get", return_value=mock_resp):
        res = room.execute("https://example.com/items.csv")

        assert res["status"] == "SUCCESS"
        assert res["source_type"] == "url"
        assert res["agent_used"] == "URLFetcherAgent"
        assert isinstance(res["data"], pd.DataFrame)
        assert res["row_count"] == 2
        assert list(res["columns"]) == ["id", "name"]


def test_execute_database_routing(tmp_path: Path):
    """Verify routing to DatabaseConnectorAgent when source is a database URI."""
    db_file = tmp_path / "orders.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE orders (order_id INT, amount REAL)")
    conn.execute("INSERT INTO orders VALUES (101, 45.5), (102, 99.0)")
    conn.commit()
    conn.close()

    room = DataIngestionRoom()
    res = room.execute(f"sqlite:///{db_file.as_posix()}", query="SELECT * FROM orders")

    assert res["status"] == "SUCCESS"
    assert res["source_type"] == "database"
    assert res["agent_used"] == "DatabaseConnectorAgent"
    assert isinstance(res["data"], pd.DataFrame)
    assert res["row_count"] == 2
    assert list(res["columns"]) == ["order_id", "amount"]


def test_execute_local_file_csv_loader(tmp_path: Path):
    """Verify local file below streaming threshold routes to CSVLoaderAgent."""
    csv_file = tmp_path / "small.csv"
    pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]}).to_csv(csv_file, index=False)

    room = DataIngestionRoom(streaming_threshold=100)
    res = room.execute(str(csv_file))

    assert res["status"] == "SUCCESS"
    assert res["source_type"] == "local_file"
    assert res["agent_used"] == "CSVLoaderAgent"
    assert isinstance(res["data"], pd.DataFrame)
    assert res["row_count"] == 3
    assert res["validation"]["status"] == "valid"


def test_execute_local_file_streaming(tmp_path: Path):
    """Verify local file above streaming threshold routes to StreamingIngestionAgent."""
    csv_file = tmp_path / "large.csv"
    pd.DataFrame({"x": list(range(20)), "y": list(range(20))}).to_csv(csv_file, index=False)

    # Set threshold to 10 so a 20-row file triggers streaming
    room = DataIngestionRoom(streaming_threshold=10)
    res = room.execute(str(csv_file), context={"chunk_size": 5})

    assert res["status"] == "SUCCESS"
    assert res["source_type"] == "local_file"
    assert res["agent_used"] == "StreamingIngestionAgent"
    assert isinstance(res["data"], pd.DataFrame)
    assert res["row_count"] == 20


def test_execute_local_file_invalid(tmp_path: Path):
    """Verify invalid file fails validation gate and stops before loader."""
    missing = tmp_path / "missing.csv"

    room = DataIngestionRoom()
    res = room.execute(str(missing))

    assert res["status"] == "FAILED"
    assert res["source_type"] == "local_file"
    assert res["agent_used"] == "FileValidatorAgent"
    assert res["data"] is None
    assert "File validation failed" in res["error"]
