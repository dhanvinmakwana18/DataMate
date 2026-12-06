"""
Room 1 (Data Ingestion) - Agent 1.3: Database Connector Agent
Specialist agent for extracting tabular data from relational and analytical databases
with strict read-only enforcement, auto database type detection, and safe connection lifecycle.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class DatabaseConnectorAgent(DataMateAgent):
    """
    Room 1: Database Ingestion Specialist.
    Executes validated read-only SQL queries against SQLite, PostgreSQL, MySQL, and BigQuery.
    Enforces read-only syntax, opens SQLite databases with mode=ro, and ensures connections
    are cleanly closed in finally blocks.
    """

    def __init__(
        self,
        name: str = "DatabaseConnectorAgent",
        role: str = "Database Ingestion Specialist",
        room: str = "Room 1 (Ingestion)",
    ):
        super().__init__(name=name, role=role, room=room)

    def detect_database_type(self, connection_string: str) -> str:
        """
        Auto-detect database engine from connection string prefix.
        Supported prefixes:
        - sqlite:/// -> sqlite
        - postgresql:// -> postgresql
        - mysql:// -> mysql
        - bigquery:// -> bigquery
        """
        cs = (connection_string or "").strip().lower()
        if cs.startswith("sqlite:///"):
            return "sqlite"
        if cs.startswith("postgresql://"):
            return "postgresql"
        if cs.startswith("mysql://"):
            return "mysql"
        if cs.startswith("bigquery://"):
            return "bigquery"

        raise ValueError(
            f"Unable to auto-detect database type from connection string: '{connection_string}'. "
            f"Expected prefix 'sqlite:///', 'postgresql://', 'mysql://', or 'bigquery://'."
        )

    def validate_query(self, query: str) -> str:
        """
        Enforce strict read-only query policy:
        1. Strip comments (-- and /* */) and leading whitespace.
        2. Must start with SELECT or WITH.
        3. Forbid INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, ATTACH, PRAGMA.
        4. Forbid semicolon followed by additional SQL statements.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        # Strip multi-line comments /* ... */
        q = re.sub(r"/\*.*?\*/", "", query, flags=re.DOTALL)
        # Strip single-line comments -- ...
        q = re.sub(r"--[^\n\r]*", "", q)
        cleaned = q.strip()

        if not cleaned:
            raise ValueError("Query contains only comments or whitespace.")

        # Must start with SELECT or WITH
        upper_start = cleaned.upper()
        if not (upper_start.startswith("SELECT") or upper_start.startswith("WITH")):
            raise ValueError(
                f"Read-only violation: Query must begin with SELECT or WITH. Found: '{cleaned[:25]}...'"
            )

        # Forbid mutation/DDL/administrative keywords
        forbidden_keywords = [
            "INSERT",
            "UPDATE",
            "DELETE",
            "DROP",
            "ALTER",
            "CREATE",
            "ATTACH",
            "PRAGMA",
        ]
        for kw in forbidden_keywords:
            if re.search(r"\b" + kw + r"\b", cleaned, flags=re.IGNORECASE):
                raise ValueError(
                    f"Read-only violation: Query contains forbidden keyword '{kw}'."
                )

        # Forbid multiple statements separated by semicolon
        statements = [part.strip() for part in cleaned.split(";") if part.strip()]
        if len(statements) > 1:
            raise ValueError(
                "Read-only violation: Semicolon followed by multiple SQL statements is forbidden."
            )

        return cleaned

    def _execute_sqlite(self, connection_string: str, query: str) -> pd.DataFrame:
        """
        Execute read-only query on SQLite database using URI mode=ro.
        """
        raw_path = connection_string[len("sqlite:///"):].strip()
        db_path = Path(raw_path).resolve()
        if not db_path.exists():
            raise ValueError(f"SQLite database file not found: {raw_path}")

        uri = f"file:{db_path.as_posix()}?mode=ro"
        conn = None
        try:
            conn = sqlite3.connect(uri, uri=True)
            df = pd.read_sql_query(query, conn)
            return df
        finally:
            if conn:
                conn.close()

    def _execute_postgresql(self, connection_string: str, query: str) -> pd.DataFrame:
        """
        Execute query on PostgreSQL using psycopg2 (imported inside branch).
        """
        try:
            import psycopg2
        except ImportError as exc:
            raise ImportError(
                "Driver 'psycopg2' is not installed. It is an optional dependency for PostgreSQL connectivity."
            ) from exc

        conn = None
        try:
            conn = psycopg2.connect(connection_string)
            df = pd.read_sql_query(query, conn)
            return df
        finally:
            if conn:
                conn.close()

    def _execute_mysql(self, connection_string: str, query: str) -> pd.DataFrame:
        """
        Execute query on MySQL using mysql.connector (imported inside branch).
        """
        try:
            import mysql.connector
        except ImportError as exc:
            raise ImportError(
                "Driver 'mysql-connector-python' (mysql.connector) is not installed. It is an optional dependency for MySQL connectivity."
            ) from exc

        conn = None
        try:
            conn = mysql.connector.connect(connection_string)
            df = pd.read_sql_query(query, conn)
            return df
        finally:
            if conn:
                conn.close()

    def _execute_bigquery(self, connection_string: str, query: str) -> pd.DataFrame:
        """
        Execute query on Google Cloud BigQuery (imported inside branch).
        """
        try:
            from google.cloud import bigquery
        except ImportError as exc:
            raise ImportError(
                "Driver 'google-cloud-bigquery' is not installed. It is an optional dependency for BigQuery connectivity."
            ) from exc

        client = bigquery.Client()
        query_job = client.query(query)
        return query_job.to_dataframe()

    def execute(
        self,
        connection_string: Optional[str] = None,
        query: Optional[str] = None,
        database_type: str = "auto",
        task: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Execute database query task with read-only validation.

        Args:
            connection_string: Database URI (sqlite:///, postgresql://, mysql://, bigquery://).
            query: SQL query to execute (must begin with SELECT or WITH).
            database_type: Engine type ('auto', 'sqlite', 'postgresql', 'mysql', 'bigquery').
            task: Task description or query string for dispatcher compatibility.

        Returns:
            Dict[str, Any]: Standard DataMateAgent execution envelope with DataFrame in `output`.
        """
        target_cs = connection_string or kwargs.get("connection_string")
        if not target_cs:
            raise ValueError("No connection string provided to DatabaseConnectorAgent.")

        target_query = query or task or kwargs.get("query")
        if not target_query:
            raise ValueError("No query provided to DatabaseConnectorAgent.")

        # Validate read-only query policy
        validated_query = self.validate_query(target_query)

        # Resolve database type
        engine_type = (database_type or "auto").strip().lower()
        if engine_type == "auto":
            resolved_db = self.detect_database_type(target_cs)
        else:
            if engine_type not in ("sqlite", "postgresql", "mysql", "bigquery"):
                raise ValueError(
                    f"Unsupported database type '{database_type}'. Supported: sqlite, postgresql, mysql, bigquery."
                )
            resolved_db = engine_type

        task_id = f"task_{int(time.time() * 1000)}"
        start_time = time.perf_counter()

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"DB: {resolved_db} | Query: {validated_query}",
        )

        try:
            if resolved_db == "sqlite":
                df = self._execute_sqlite(target_cs, validated_query)
            elif resolved_db == "postgresql":
                df = self._execute_postgresql(target_cs, validated_query)
            elif resolved_db == "mysql":
                df = self._execute_mysql(target_cs, validated_query)
            elif resolved_db == "bigquery":
                df = self._execute_bigquery(target_cs, validated_query)
            else:
                raise ValueError(f"Unhandled database engine '{resolved_db}'")

            rows_loaded = len(df)
            latency_ms = (time.perf_counter() - start_time) * 1000.0

            log.output = f"Successfully queried {resolved_db}: loaded {rows_loaded} rows"
            log.status = "SUCCESS"
            log.latency_ms = latency_ms
            log.evaluation_score = self.evaluate_execution(log)
            self.history.append(log)

            return {
                "task_id": task_id,
                "agent": self.name,
                "role": self.role,
                "status": log.status,
                "output": df,
                "rows_loaded": rows_loaded,
                "database_type": resolved_db,
                "latency_ms": round(latency_ms, 2),
                "tools_used": len(log.tool_calls),
                "evaluation_score": log.evaluation_score,
            }

        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            log.status = "FAILED"
            log.output = str(e)
            log.latency_ms = latency_ms
            log.evaluation_score = 0.0
            self.history.append(log)
            raise e
