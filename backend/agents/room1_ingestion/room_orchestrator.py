"""
Room 1 (Data Ingestion) - Room Orchestrator
Coordinates and routes ingestion tasks to the appropriate specialist agent
based on source prefix, file extension, validation gates, and size thresholds.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd

from backend.agents.room1_ingestion.csv_loader_agent import CSVLoaderAgent
from backend.agents.room1_ingestion.database_connector_agent import (
    DatabaseConnectorAgent,
)
from backend.agents.room1_ingestion.file_validator_agent import FileValidatorAgent
from backend.agents.room1_ingestion.format_router_agent import FormatRouterAgent
from backend.agents.room1_ingestion.streaming_ingestion_agent import (
    StreamingIngestionAgent,
)
from backend.agents.room1_ingestion.url_fetcher_agent import URLFetcherAgent

# Named threshold for switching from standard CSV loading to chunked streaming
STREAMING_ROW_THRESHOLD: int = 500_000


class DataIngestionRoom:
    """
    Room 1: Data Ingestion Department Orchestrator.
    Manages the lifecycle of incoming data from any source:
    - Web URLs (HTTP/HTTPS) -> URLFetcherAgent
    - Relational & Analytical DBs -> DatabaseConnectorAgent
    - Local Tabular Files -> FileValidatorAgent -> CSVLoaderAgent / StreamingIngestionAgent
    """

    def __init__(
        self,
        streaming_threshold: int = STREAMING_ROW_THRESHOLD,
    ):
        self.streaming_threshold = streaming_threshold
        self.csv_loader = CSVLoaderAgent()
        self.url_fetcher = URLFetcherAgent()
        self.db_connector = DatabaseConnectorAgent()
        self.streaming_ingestion = StreamingIngestionAgent()
        self.file_validator = FileValidatorAgent()
        self.format_router = FormatRouterAgent()

    def route_source_type(self, source: str) -> str:
        """
        Classify source type deterministically by prefix and extension.
        Does NOT rely on row count.
        Returns: 'url', 'database', or 'local_file'.
        """
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Source must be a non-empty string.")

        clean_src = source.strip().lower()

        # 1. URL prefix
        if clean_src.startswith("http://") or clean_src.startswith("https://"):
            return "url"

        # 2. Database connection prefixes
        db_prefixes = ("sqlite:///", "postgresql://", "mysql://", "bigquery://")
        if any(clean_src.startswith(prefix) for prefix in db_prefixes):
            return "database"

        # 3. Local file
        return "local_file"

    def execute(
        self,
        source: str,
        context: Optional[Dict[str, Any]] = None,
        query: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Main execution entry point for Room 1.

        Args:
            source: Source identifier (URL, DB connection string, or local file path).
            context: Optional contextual parameters (e.g., query, options, chunk_size).
            query: SQL query for database connections (if not in context).

        Returns:
            Dict[str, Any]: Unified ingestion payload containing data, metadata, and agent record.
        """
        ctx = context or {}
        source_type = self.route_source_type(source)

        if source_type == "url":
            fmt = ctx.get("format", "auto")
            result = self.url_fetcher.execute(url=source, format=fmt)
            output_data = result.get("output")
            return {
                "status": result.get("status", "SUCCESS"),
                "data": output_data,
                "source": source,
                "source_type": "url",
                "agent_used": self.url_fetcher.name,
                "row_count": len(output_data) if isinstance(output_data, pd.DataFrame) else None,
                "columns": list(output_data.columns) if isinstance(output_data, pd.DataFrame) else None,
                "validation": None,
                "agent_envelope": result,
            }

        if source_type == "database":
            db_query = query or ctx.get("query")
            if not db_query:
                raise ValueError("Database ingestion requires an explicit SQL query.")
            db_type = ctx.get("database_type", "auto")
            result = self.db_connector.execute(
                connection_string=source, query=db_query, database_type=db_type
            )
            df = result.get("output")
            return {
                "status": result.get("status", "SUCCESS"),
                "data": df,
                "source": source,
                "source_type": "database",
                "agent_used": self.db_connector.name,
                "row_count": len(df) if isinstance(df, pd.DataFrame) else 0,
                "columns": list(df.columns) if isinstance(df, pd.DataFrame) else [],
                "validation": None,
                "agent_envelope": result,
            }

        # Local file ingestion path
        # Step 1: Validate file integrity
        validation_res = self.file_validator.execute(file_path=source)
        val_output = validation_res.get("output", {})
        if val_output.get("status") != "valid":
            return {
                "status": "FAILED",
                "data": None,
                "source": source,
                "source_type": "local_file",
                "agent_used": self.file_validator.name,
                "row_count": 0,
                "columns": [],
                "validation": val_output,
                "agent_envelope": validation_res,
                "error": f"File validation failed: {', '.join(val_output.get('errors', []))}",
            }

        # Step 2: Use estimated row count ONLY to switch between standard CSV loading and streaming,
        # and route non-CSV extensions (.tsv, .xlsx, .xls, .json, .parquet) through FormatRouterAgent.
        ext = Path(source).suffix.lower()
        rows_estimated = val_output.get("rows_estimated", 0)
        if ext != ".csv":
            options = ctx.get("options")
            result = self.format_router.execute(file_path=source, options=options)
            agent_used = self.format_router.name
            out_payload = result.get("output", {})
            df = out_payload.get("dataframe") if isinstance(out_payload, dict) else out_payload
        elif rows_estimated > self.streaming_threshold:
            chunk_size = ctx.get("chunk_size", 10000)
            result = self.streaming_ingestion.execute(
                file_path=source, chunk_size=chunk_size
            )
            agent_used = self.streaming_ingestion.name
            df = result.get("output")
        else:
            options = ctx.get("options")
            result = self.csv_loader.execute(file_path=source, options=options)
            agent_used = self.csv_loader.name
            df = result.get("output")

        return {
            "status": result.get("status", "SUCCESS"),
            "data": df,
            "source": source,
            "source_type": "local_file",
            "agent_used": agent_used,
            "agents_executed": [self.file_validator.name, agent_used],
            "row_count": len(df) if isinstance(df, pd.DataFrame) else rows_estimated,
            "columns": list(df.columns) if isinstance(df, pd.DataFrame) else val_output.get("columns", []),
            "validation": val_output,
            "agent_envelope": result,
        }


# Alias for naming consistency
IngestionRoom = DataIngestionRoom
