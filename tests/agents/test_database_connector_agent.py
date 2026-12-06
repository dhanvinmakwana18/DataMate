import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from backend.agents.room1_ingestion.database_connector_agent import DatabaseConnectorAgent

# Detect presence of optional drivers
try:
    import psycopg2
    HAS_PSYCOPG2 = True
except ImportError:
    HAS_PSYCOPG2 = False

try:
    import mysql.connector
    HAS_MYSQL = True
except ImportError:
    HAS_MYSQL = False


def test_database_connector_agent_happy_path_sqlite(tmp_path: Path):
    """Happy path (sqlite): creates a local table, executes SELECT, returns DataFrame."""
    db_file = tmp_path / "sample.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE products (id INTEGER PRIMARY KEY, title TEXT, price REAL)")
    conn.execute("INSERT INTO products VALUES (1, 'Laptop', 1200.0)")
    conn.execute("INSERT INTO products VALUES (2, 'Mouse', 25.5)")
    conn.commit()
    conn.close()

    agent = DatabaseConnectorAgent(
        name="TestDBConnector",
        role="Database Ingestion Specialist",
        room="Room 1 (Ingestion)",
    )

    result = agent.execute(
        connection_string=f"sqlite:///{db_file.as_posix()}",
        query="SELECT * FROM products ORDER BY id",
    )

    # Verify standard envelope structure
    assert result["agent"] == "TestDBConnector"
    assert result["role"] == "Database Ingestion Specialist"
    assert result["status"] == "SUCCESS"
    assert result["database_type"] == "sqlite"
    assert "task_id" in result
    assert "latency_ms" in result
    assert "evaluation_score" in result
    assert result["tools_used"] == 0

    # Verify output DataFrame
    df = result["output"]
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert list(df.columns) == ["id", "title", "price"]
    assert result["rows_loaded"] == 2
    assert df["title"].iloc[0] == "Laptop"


def test_database_connector_agent_bad_input_unknown_prefix():
    """Bad input: connection string with unsupported prefix raises ValueError."""
    agent = DatabaseConnectorAgent()

    with pytest.raises(ValueError, match="Unable to auto-detect database type"):
        agent.execute(
            connection_string="redis://127.0.0.1:6379",
            query="SELECT * FROM my_table",
        )

    with pytest.raises(ValueError, match="Unable to auto-detect database type"):
        agent.execute(
            connection_string="mongodb://localhost:27017/analytics",
            query="SELECT * FROM my_table",
        )


def test_database_connector_agent_read_only_drop_table(tmp_path: Path):
    """Read-only: query 'DROP TABLE t' raises ValueError, and the table still exists."""
    db_file = tmp_path / "ro_drop_test.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE t (id INTEGER)")
    conn.execute("INSERT INTO t VALUES (42)")
    conn.commit()
    conn.close()

    agent = DatabaseConnectorAgent()

    with pytest.raises(ValueError, match="Read-only violation"):
        agent.execute(
            connection_string=f"sqlite:///{db_file.as_posix()}",
            query="DROP TABLE t",
        )

    # Verify the table still exists in SQLite
    verify_conn = sqlite3.connect(db_file)
    row_count = verify_conn.execute("SELECT count(*) FROM t").fetchone()[0]
    verify_conn.close()
    assert row_count == 1


def test_database_connector_agent_read_only_multi_statement(tmp_path: Path):
    """Read-only: multi-statement query 'SELECT 1; DELETE FROM t' raises ValueError."""
    db_file = tmp_path / "ro_multi_test.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE t (id INTEGER)")
    conn.execute("INSERT INTO t VALUES (99)")
    conn.commit()
    conn.close()

    agent = DatabaseConnectorAgent()

    with pytest.raises(ValueError, match="Read-only violation"):
        agent.execute(
            connection_string=f"sqlite:///{db_file.as_posix()}",
            query="SELECT 1; DELETE FROM t",
        )

    # Verify the table still exists and row was not deleted
    verify_conn = sqlite3.connect(db_file)
    row_count = verify_conn.execute("SELECT count(*) FROM t").fetchone()[0]
    verify_conn.close()
    assert row_count == 1


@pytest.mark.skipif(not HAS_PSYCOPG2, reason="psycopg2 driver not installed")
def test_database_connector_postgresql_driver():
    """Optional driver check for PostgreSQL (skipped when driver is absent)."""
    agent = DatabaseConnectorAgent()
    assert agent is not None


@pytest.mark.skipif(not HAS_MYSQL, reason="mysql-connector-python driver not installed")
def test_database_connector_mysql_driver():
    """Optional driver check for MySQL (skipped when driver is absent)."""
    agent = DatabaseConnectorAgent()
    assert agent is not None


def test_database_connector_missing_driver_raises_importerror():
    """Optional drivers raise ImportError with clear message if missing when invoked."""
    agent = DatabaseConnectorAgent()

    if not HAS_PSYCOPG2:
        with pytest.raises(ImportError, match="psycopg2"):
            agent.execute(
                connection_string="postgresql://user:pass@localhost:5432/testdb",
                query="SELECT 1",
            )

    if not HAS_MYSQL:
        with pytest.raises(ImportError, match="mysql-connector-python"):
            agent.execute(
                connection_string="mysql://user:pass@localhost:3306/testdb",
                query="SELECT 1",
            )
