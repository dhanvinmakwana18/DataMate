"""Tests for /schema and /query CLI tooling (backend/cli/sql_tools.py)."""

import sqlite3
from io import StringIO

import pandas as pd
import pytest
from rich.console import Console

from backend.cli import sql_tools
from backend.cli.repl import DataMateCompleter


@pytest.fixture
def cap():
    buf = StringIO()
    old = sql_tools.console
    sql_tools.console = Console(file=buf, force_terminal=False, width=100)
    yield buf
    sql_tools.console = old


@pytest.fixture
def csv_file(tmp_path):
    p = tmp_path / "events.csv"
    pd.DataFrame({
        "event_id": ["e1", "e2", "e3"],
        "event_type": ["click", "view", "purchase"],
        "revenue": [0.0, 0.0, 42.5],
    }).to_csv(p, index=False)
    return p


@pytest.fixture
def sqlite_db(tmp_path):
    p = tmp_path / "events.db"
    conn = sqlite3.connect(p)
    conn.executescript("""
    CREATE TABLE user_events (
        event_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        event_type TEXT NOT NULL,
        revenue_usd REAL
    );
    INSERT INTO user_events (event_id, user_id, event_type, revenue_usd) VALUES
        ('e1', 'u1', 'purchase', 100.0),
        ('e2', 'u2', 'view', 0.0),
        ('e3', 'u3', 'purchase', 50.0);
    """)
    conn.close()
    return p


def test_schema_csv_renders_table(csv_file, cap):
    sql_tools.show_schema(str(csv_file))
    out = cap.getvalue()
    assert "Schema Preview" in out
    assert "event_id" in out
    assert "event_type" in out
    assert "revenue" in out


def test_schema_sqlite_lists_columns(sqlite_db, cap):
    sql_tools.show_schema(str(sqlite_db))
    out = cap.getvalue()
    assert "user_events" in out
    assert "user_id" in out
    assert "PK" in out


def test_schema_missing_file(cap):
    sql_tools.show_schema("does_not_exist_12345.csv")
    assert "path not found" in cap.getvalue()


def test_query_read_only_enforced(sqlite_db, cap):
    sql_tools.run_query(f"sqlite:///{sqlite_db.as_posix()}", "DELETE FROM user_events")
    out = cap.getvalue()
    assert "Read-only" in out or "Query failed" in out


def test_query_select_returns_rows(sqlite_db, cap):
    sql_tools.run_query(
        f"sqlite:///{sqlite_db.as_posix()}",
        "SELECT event_type, COUNT(*) AS n FROM user_events GROUP BY event_type ORDER BY n DESC",
    )
    out = cap.getvalue()
    assert "purchase" in out
    assert "rows returned" in out


def test_query_without_connection_prints_usage(cap):
    sql_tools.run_query(None, "SELECT 1")
    assert "/query --db" in cap.getvalue()


def test_parse_query_args_variants():
    assert sql_tools.parse_query_args("--db sqlite:///x.db SELECT 1") == ("sqlite:///x.db", "SELECT 1")
    assert sql_tools.parse_query_args("sqlite:///x.db SELECT 1") == ("sqlite:///x.db", "SELECT 1")
    assert sql_tools.parse_query_args("SELECT 1")[1] == "SELECT 1"


def test_completer_registers_schema_and_query():
    assert "/schema" in DataMateCompleter.COMMANDS
    assert "/query" in DataMateCompleter.COMMANDS
