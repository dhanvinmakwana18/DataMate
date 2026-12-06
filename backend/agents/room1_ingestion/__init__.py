"""
Room 1: Data Ingestion Agents
Provides autonomous intake of tabular datasets from files, databases, and streams.
"""

from backend.agents.room1_ingestion.csv_loader_agent import CSVLoaderAgent
from backend.agents.room1_ingestion.url_fetcher_agent import URLFetcherAgent
from backend.agents.room1_ingestion.database_connector_agent import DatabaseConnectorAgent
from backend.agents.room1_ingestion.streaming_ingestion_agent import StreamingIngestionAgent
from backend.agents.room1_ingestion.file_validator_agent import FileValidatorAgent
from backend.agents.room1_ingestion.format_router_agent import FormatRouterAgent
from backend.agents.room1_ingestion.room_orchestrator import (
    DataIngestionRoom,
    IngestionRoom,
    STREAMING_ROW_THRESHOLD,
)

AGENTS = [
    CSVLoaderAgent,
    URLFetcherAgent,
    DatabaseConnectorAgent,
    StreamingIngestionAgent,
    FileValidatorAgent,
    FormatRouterAgent,
]

__all__ = [
    "CSVLoaderAgent",
    "URLFetcherAgent",
    "DatabaseConnectorAgent",
    "StreamingIngestionAgent",
    "FileValidatorAgent",
    "FormatRouterAgent",
    "DataIngestionRoom",
    "IngestionRoom",
    "STREAMING_ROW_THRESHOLD",
    "AGENTS",
]

