"""SQL helpers for the DataMate CLI: /schema preview and /query execution.

/schema  <path>                     Structure preview for CSV/Parquet/Excel/SQLite
/query   [--db <conn>] "SQL"        Read-only SQL via DatabaseConnectorAgent

Both commands render Rich tables and print honest result counts.
The /query path is read-only: DatabaseConnectorAgent validates SELECT/WITH-only
before touching the database.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich import box

console = Console()

_MAX_TABLES = 20
_MAX_COLS = 64
_MAX_SAMPLE = 40
_DISPLAY_ROWS = 25


# ---------------------------------------------------------------- /schema

def _load_frame(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported schema target '{suffix}'. Use .csv/.parquet/.xlsx/.jsonl/.json or a SQLite file.")


def _is_sqlite(path: Path) -> bool:
    if path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        return True
    try:
        with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as conn:
            conn.execute("SELECT name FROM sqlite_master LIMIT 1")
        return True
    except Exception:
        return False


def _truncate(value, width: int = _MAX_SAMPLE) -> str:
    text = str(value)
    return text if len(text) <= width else text[: width - 3] + "..."


def _frame_schema_table(df: pd.DataFrame, title: str) -> Table:
    table = Table(title=title, header_style="bold magenta", box=box.ROUNDED, title_justify="left")
    table.add_column("Column", style="cyan", no_wrap=True)
    table.add_column("Type", style="white")
    table.add_column("Non-Null", justify="center")
    table.add_column("Unique", justify="right")
    table.add_column("Sample", style="dim", max_width=_MAX_SAMPLE + 4)

    n = len(df)
    for col in list(df.columns)[:_MAX_COLS]:
        series = df[col]
        non_null = int(series.notna().sum())
        try:
            unique = int(series.nunique(dropna=True))
        except Exception:
            unique = 0
        sample_vals = [v for v in series.dropna().head(1).tolist()]
        sample = _truncate(sample_vals[0]) if sample_vals else "—"
        dtype = str(series.dtype)
        non_null_label = "NOT NULL" if non_null == n else f"{non_null}/{n}"
        table.add_row(_truncate(str(col), 40), dtype, non_null_label, str(unique), sample)

    if len(df.columns) > _MAX_COLS:
        table.caption = f"Showing first {_MAX_COLS} of {len(df.columns)} columns"
    return table


def _sqlite_tables(path: Path) -> List[str]:
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    return [r[0] for r in rows]


def _sqlite_schema_table(path: Path, table_name: str) -> Table:
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as conn:
        rows = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    table = Table(
        title=f"Schema Preview: {table_name}",
        header_style="bold magenta",
        box=box.ROUNDED,
        title_justify="left",
    )
    table.add_column("Column", style="cyan", no_wrap=True)
    table.add_column("Type", style="white")
    table.add_column("Nullable", justify="center")
    table.add_column("PK", justify="center")
    table.add_column("Default", style="dim")
    for _, name, col_type, notnull, default, pk in rows:
        table.add_row(
            str(name),
            str(col_type) or "—",
            "no" if notnull else "yes",
            "PK" if pk else "",
            "—" if default is None else str(default),
        )
    return table


def show_schema(target: str) -> None:
    """Render a Schema Preview for a data file or SQLite database."""
    path = Path(target).expanduser()
    if not path.exists():
        console.print(f"[red]schema: path not found: {target}[/red]")
        return

    if _is_sqlite(path):
        tables = _sqlite_tables(path)
        if not tables:
            console.print(f"[dim]schema: no tables found in {path.name}[/dim]")
            return
        shown = tables[:_MAX_TABLES]
        console.print(f"[dim]SQLite database: {path.name} — {len(tables)} table(s)[/dim]")
        for name in shown:
            console.print(_sqlite_schema_table(path, name))
        if len(tables) > _MAX_TABLES:
            console.print(f"[dim]… and {len(tables) - _MAX_TABLES} more table(s) (showing {_MAX_TABLES})[/dim]")
        return

    try:
        df = _load_frame(path)
    except Exception as exc:
        console.print(f"[red]schema: could not load {target}: {exc}[/red]")
        return

    console.print(f"[dim]{len(df)} rows × {len(df.columns)} columns[/dim]")
    console.print(_frame_schema_table(df, f"Schema Preview: {path.name}"))


# ---------------------------------------------------------------- /query

_DB_SCHEMES = ("sqlite:///", "postgresql://", "mysql://", "bigquery://")


def run_query(db_conn: Optional[str], sql: str, max_rows: int = _DISPLAY_ROWS) -> None:
    """Execute a read-only SQL query and render the result as a table."""
    if not db_conn:
        console.print(
            "[yellow]Usage:[/yellow] /query --db sqlite:///path/to/file.db \"SELECT ...\"\n"
            "       [dim]Other schemes: postgresql://, mysql://, bigquery:// (read-only; creds from the driver's env)[/dim]"
        )
        return
    sql = sql.strip()
    if not sql:
        console.print("[yellow]Usage: /query --db <connection> \"SELECT ...\"[/yellow]")
        return

    console.print(f"[dim]datamate > /query {sql}[/dim]")
    try:
        from backend.agents.room1_ingestion.database_connector_agent import DatabaseConnectorAgent

        agent = DatabaseConnectorAgent()
        result = agent.execute(connection_string=db_conn, query=sql)
    except Exception as exc:
        console.print(f"[red]Query failed:[/red] {exc}")
        return

    df = result.get("output")
    latency = result.get("latency_ms", 0.0)
    if not isinstance(df, pd.DataFrame):
        console.print(f"[red]Unexpected result type: {type(df).__name__}[/red]")
        return

    if df.empty:
        console.print(f"[dim](0 rows returned in {latency:.0f}ms)[/dim]")
        return

    view = df.head(max_rows)
    table = Table(header_style="bold magenta", box=box.SIMPLE_HEAD)
    for col in view.columns:
        col_str = str(col)
        align = "right" if pd.api.types.is_numeric_dtype(view[col]) else "left"
        table.add_column(col_str, justify=align, overflow="fold", max_width=40)
    for _, row in view.iterrows():
        table.add_row(*[_truncate(v) for v in row.tolist()])
    console.print(table)
    suffix = f" (first {max_rows} shown)" if len(df) > max_rows else ""
    console.print(f"[dim]({len(df)} rows returned in {latency:.0f}ms){suffix}[/dim]")


def parse_query_args(arg: str) -> tuple:
    """Parse '/query' arguments.

    Accepts:
      /query sqlite:///file.db SELECT * FROM t
      /query --db sqlite:///file.db SELECT * FROM t
      /query SELECT * FROM t            (requires --db or DATAMATE_QUERY_DB)
    Returns (conn_or_none, sql).
    """
    import shlex

    try:
        tokens = shlex.split(arg)
    except ValueError:
        tokens = arg.split()

    if not tokens:
        return None, ""

    if "--db" in tokens:
        idx = tokens.index("--db")
        if idx + 1 >= len(tokens):
            return None, ""
        conn = tokens[idx + 1]
        sql = " ".join(tokens[:idx] + tokens[idx + 2:])
        return conn, sql

    if tokens[0].startswith(_DB_SCHEMES):
        return tokens[0], " ".join(tokens[1:])

    import os

    return os.environ.get("DATAMATE_QUERY_DB"), " ".join(tokens)
