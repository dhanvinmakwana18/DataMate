from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from backend.agents.room1_ingestion.url_fetcher_agent import URLFetcherAgent


def test_url_fetcher_agent_happy_path():
    """Happy path: mocked CSV response parses to a DataFrame in output."""
    agent = URLFetcherAgent(
        name="TestURLFetcher",
        role="Remote Ingestion Specialist",
        room="Room 1 (Ingestion)",
    )

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"Content-Type": "text/csv"}
    csv_text = "customer_id,region,sales\n101,North,450.5\n102,South,890.0\n103,West,120.0"
    mock_resp.text = csv_text
    mock_resp.iter_content.return_value = [csv_text.encode("utf-8")]

    with patch("backend.agents.room1_ingestion.url_fetcher_agent.requests.get", return_value=mock_resp) as mock_get:
        result = agent.execute(url="https://api.example.com/data/sales.csv")

        # Verify requests.get was invoked with stream=True and timeout
        mock_get.assert_called_once()
        assert mock_get.call_args[1]["stream"] is True
        assert mock_get.call_args[1]["timeout"] == 10

        # Verify standard envelope structure
        assert result["agent"] == "TestURLFetcher"
        assert result["role"] == "Remote Ingestion Specialist"
        assert result["status"] == "SUCCESS"
        assert result["format"] == "csv"
        assert "task_id" in result
        assert "latency_ms" in result
        assert "evaluation_score" in result
        assert result["tools_used"] == 0

        # Verify parsed DataFrame artifact
        df = result["output"]
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert list(df.columns) == ["customer_id", "region", "sales"]
        assert df["sales"].iloc[0] == 450.5


def test_url_fetcher_agent_bad_input_protocol():
    """Bad input: URL without http:// or https:// raises ValueError."""
    agent = URLFetcherAgent()

    with pytest.raises(ValueError, match="Invalid URL protocol"):
        agent.execute(url="ftp://ftp.example.com/dataset.csv")

    with pytest.raises(ValueError, match="Invalid URL protocol"):
        agent.execute(url="file:///local/dataset.csv")

    with pytest.raises(ValueError, match="Invalid URL protocol"):
        agent.execute(url="s3://my-bucket/dataset.csv")


def test_url_fetcher_agent_4xx_not_retried():
    """4xx client error is not retried: assert requests.get called exactly once."""
    agent = URLFetcherAgent(max_retries=3)

    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.headers = {}
    mock_resp.raise_for_status.side_effect = requests.exceptions.HTTPError("404 Client Error: Not Found")

    with patch("backend.agents.room1_ingestion.url_fetcher_agent.requests.get", return_value=mock_resp) as mock_get:
        with pytest.raises(requests.exceptions.HTTPError, match="404 Client Error"):
            agent.execute(url="https://api.example.com/missing_endpoint")

        # Assert requests.get was called exactly once (NOT retried)
        assert mock_get.call_count == 1
