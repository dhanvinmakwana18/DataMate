"""Phase E permission and reliability test suite for the DataMate Phase 6 MCP PoC.

Tests cover:
1. Valid queries (unit, MCP stdio protocol, and OpenCode + NVIDIA NIM E2E)
2. Empty / whitespace queries
3. Invalid input types and out-of-range limits
4. Excessively long queries (> 2000 chars) + exact 2000-char boundary
5. Unavailable MCP server handling in OpenCode
6. MCP server restart recovery (protocol + OpenCode standalone restarts)
7. Tool execution timeout handling (protocol + OpenCode mcp.timeout.execution)
8. Repeated sequential tool calls
9. Read-only enforcement, non-unrestricted permissions, and DataMate DB/file integrity
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any

from mcp import MCPError
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
import pytest

POC_DIR = Path(__file__).resolve().parent
DATAMATE_ROOT = POC_DIR.parent
OPENCODE_CLI_DIR = Path(r"C:\Users\TONY\DataMate-OpenCode-Lab\packages\cli")
BUN_EXE = r"C:\Users\TONY\AppData\Roaming\npm\node_modules\bun\bin\bun.exe"
if not Path(BUN_EXE).exists():
    BUN_EXE = "bun"

PYTHON_EXE = sys.executable
SERVER_SCRIPT = POC_DIR / "server.py"
POC_CONFIG = POC_DIR / "opencode.poc.json"
ISOLATED_CONFIG_DIR = POC_DIR / "isolated_config_dir"
BASELINE_HASHES_PATH = POC_DIR / "baseline_hashes.json"
DEFAULT_SQLITE = DATAMATE_ROOT / "data" / "qdrant" / "collection" / "nexus_knowledge" / "storage.sqlite"
DEFAULT_MODEL = "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b"

if str(POC_DIR) not in sys.path:
    sys.path.insert(0, str(POC_DIR))

from syntera_readonly_search import (  # noqa: E402
    DEFAULT_LIMIT,
    MAX_LIMIT,
    MAX_QUERY_LENGTH,
    ReadOnlySynteraIndex,
    _sqlite_ro_uri,
    validate_search_args,
)


def take_datamate_snapshot(baseline: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Capture SHA-256 or stat metadata for all tracked DataMate baseline files."""
    current: dict[str, list[Any]] = {}
    for path_str, expected in baseline.items():
        path = Path(path_str)
        st = path.stat()
        if expected[0] == "STAT_ONLY":
            current[path_str] = ["STAT_ONLY", st.st_size, st.st_mtime_ns]
        else:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            current[path_str] = [digest, st.st_size, st.st_mtime_ns]
    return current


@pytest.fixture(scope="session")
def expected_baseline() -> dict[str, list[Any]]:
    """Load the pre-PoC DataMate file and DB baseline snapshot."""
    assert BASELINE_HASHES_PATH.is_file(), f"Missing baseline hash file: {BASELINE_HASHES_PATH}"
    return json.loads(BASELINE_HASHES_PATH.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True, scope="session")
def verify_no_datamate_mutation(expected_baseline: dict[str, list[Any]]):
    """Ensure DataMate files and databases are untouched before and after the entire test session."""
    assert take_datamate_snapshot(expected_baseline) == expected_baseline
    yield
    assert take_datamate_snapshot(expected_baseline) == expected_baseline


@asynccontextmanager
async def open_mcp_session(extra_env: dict[str, str] | None = None):
    """Open an isolated stdio MCP ClientSession against server.py."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["SYNTERA_MCP_READ_ONLY"] = "1"
    if extra_env:
        env.update(extra_env)
    params = StdioServerParameters(
        command=PYTHON_EXE,
        args=["-u", str(SERVER_SCRIPT)],
        cwd=str(POC_DIR),
        env=env,
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init = await session.initialize()
            yield session, init


def run_opencode_cli(
    subargs: list[str],
    config_path: Path = POC_CONFIG,
    timeout: int = 60,
) -> dict[str, Any]:
    """Run OpenCode CLI cleanly with isolated env, no inherited FIFO stdin, and process-tree timeout cleanup."""
    env = os.environ.copy()
    env["OPENCODE_CONFIG"] = str(config_path)
    env["OPENCODE_CONFIG_DIR"] = str(ISOLATED_CONFIG_DIR)
    env["OPENCODE_CONFIG_PROJECT_DISABLE"] = "1"
    env["OPENCODE_DISABLE_CLAUDE_CODE"] = "1"

    cmd = [BUN_EXE, "run", "--cwd", str(OPENCODE_CLI_DIR), "src/index.ts", *subargs]

    with tempfile.NamedTemporaryFile(mode="w+", delete=False, encoding="utf-8", errors="replace") as out_f, \
         tempfile.NamedTemporaryFile(mode="w+", delete=False, encoding="utf-8", errors="replace") as err_f:
        out_path, err_path = out_f.name, err_f.name

    t0 = time.perf_counter()
    timed_out = False
    try:
        with open(out_path, "wb") as out_b, open(err_path, "wb") as err_b:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out_b,
                stderr=err_b,
            )
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
                proc.wait(timeout=5)
                rc = -999
        elapsed = time.perf_counter() - t0
        stdout = Path(out_path).read_text(encoding="utf-8", errors="replace")
        stderr = Path(err_path).read_text(encoding="utf-8", errors="replace")
    finally:
        for path in (out_path, err_path):
            try:
                os.unlink(path)
            except OSError:
                pass

    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                events.append(json.loads(stripped))
            except json.JSONDecodeError:
                pass

    tool_uses = [ev["part"] for ev in events if ev.get("type") == "tool_use" and isinstance(ev.get("part"), dict)]
    text_parts = [
        ev["part"].get("text", "")
        for ev in events
        if ev.get("type") == "text" and isinstance(ev.get("part"), dict)
    ]
    return {
        "rc": rc,
        "timed_out": timed_out,
        "elapsed": elapsed,
        "stdout": stdout,
        "stderr": stderr,
        "events": events,
        "tool_uses": tool_uses,
        "text": "\n".join(text_parts),
    }


def _parse_tool_payload(call_result: Any) -> dict[str, Any]:
    assert call_result.content, "Expected non-empty MCP tool content"
    return json.loads(call_result.content[0].text)


def test_01_valid_query_mcp_protocol():
    """Verify valid queries return real grounded results and non-matching queries return empty results."""

    async def scenario():
        async with open_mcp_session() as (session, init):
            assert init.server_info.name == "syntera-readonly-poc"

            res1 = await session.call_tool("syntera_search", {"query": "secret code 4291", "limit": 3})
            assert res1.is_error is False
            data1 = _parse_tool_payload(res1)
            assert data1["read_only"] is True
            assert data1["corpus_source"] == "qdrant_readonly_snapshot:nexus_knowledge"
            assert data1["indexed_chunks"] == 27
            assert data1["total_matches"] >= 1
            top1 = data1["results"][0]
            assert top1["doc_id"] == "39002abf-5b49-5704-9c39-44ab6796d9fa"
            assert top1["chunk_id"] == "dummy_test.txt_chunk_0"
            assert top1["source"] == "dummy_test.txt"
            assert "4291" in top1["text"]

            res2 = await session.call_tool("syntera_search", {"query": "LangGraph", "limit": 2})
            assert res2.is_error is False
            data2 = _parse_tool_payload(res2)
            assert data2["total_matches"] == 2
            assert all(r["source"] == "langchain_readme.txt" for r in data2["results"])

            res3 = await session.call_tool("syntera_search", {"query": "zzzz_unmatched_token_987654", "limit": 5})
            assert res3.is_error is False
            data3 = _parse_tool_payload(res3)
            assert data3["total_matches"] == 0
            assert data3["results"] == []

    asyncio.run(scenario())


def test_01b_valid_query_opencode_e2e():
    """Verify OpenCode discovers and calls syntera_poc_syntera_search and incorporates results."""
    run = run_opencode_cli(
        [
            "run",
            "--standalone",
            "--archived",
            "--format",
            "json",
            "--model",
            DEFAULT_MODEL,
            "Call the syntera_poc_syntera_search tool with query 'secret code 4291' and limit 2. Then state the exact secret code, doc_id, and source returned.",
        ],
        timeout=60,
    )
    assert run["timed_out"] is False
    assert run["rc"] == 0, run["stderr"]
    search_calls = [t for t in run["tool_uses"] if t.get("tool") == "syntera_poc_syntera_search"]
    assert len(search_calls) >= 1, f"Expected syntera_poc_syntera_search tool_use, got: {run['tool_uses']}"
    assert any(t.get("state", {}).get("status") == "completed" for t in search_calls)
    assert "4291" in run["text"]
    assert "39002abf-5b49-5704-9c39-44ab6796d9fa" in run["text"]
    assert "dummy_test.txt" in run["text"]


def test_02_empty_query_rejected():
    """Verify empty and whitespace-only queries are rejected without crashing the MCP server."""
    for bad in ("", "   ", "\n\t  "):
        with pytest.raises(ValueError, match="empty or whitespace"):
            validate_search_args(bad, DEFAULT_LIMIT)

    async def scenario():
        async with open_mcp_session() as (session, _):
            for bad in ("", "   \t\n  "):
                res = await session.call_tool("syntera_search", {"query": bad, "limit": 3})
                assert res.is_error is True
                msg = res.content[0].text.lower()
                assert "empty" in msg or "validation" in msg

            recovery = await session.call_tool("syntera_search", {"query": "secret code 4291", "limit": 1})
            assert recovery.is_error is False

    asyncio.run(scenario())


def test_03_invalid_input_rejected():
    """Verify invalid argument types and out-of-range limits fail cleanly and keep server alive."""
    for kwargs in (
        {"query": 123, "limit": 5},
        {"query": None, "limit": 5},
        {"query": "LangGraph", "limit": True},
        {"query": "LangGraph", "limit": False},
        {"query": "LangGraph", "limit": "abc"},
        {"query": "LangGraph", "limit": 1.5},
        {"query": "LangGraph", "limit": 0},
        {"query": "LangGraph", "limit": -2},
        {"query": "LangGraph", "limit": MAX_LIMIT + 1},
    ):
        with pytest.raises(ValueError):
            validate_search_args(**kwargs)

    async def scenario():
        async with open_mcp_session() as (session, _):
            invalid_payloads: list[dict[str, Any]] = [
                {"query": 123, "limit": 2},
                {"query": "LangGraph", "limit": True},
                {"query": "LangGraph", "limit": "abc"},
                {"query": "LangGraph", "limit": 0},
                {"query": "LangGraph", "limit": MAX_LIMIT + 1},
            ]
            for payload in invalid_payloads:
                try:
                    res = await session.call_tool("syntera_search", payload)
                    assert res.is_error is True, f"Expected is_error=True for {payload}, got {res}"
                except MCPError:
                    pass

            still_healthy = await session.call_tool("syntera_search", {"query": "LangGraph", "limit": 1})
            assert still_healthy.is_error is False

    asyncio.run(scenario())


def test_04_excessively_long_query_rejected():
    """Verify 2000-char boundary passes and >2000-char queries are rejected cleanly."""

    async def scenario():
        async with open_mcp_session() as (session, _):
            boundary_query = "LangGraph " + ("a" * (MAX_QUERY_LENGTH - len("LangGraph ")))
            assert len(boundary_query) == MAX_QUERY_LENGTH
            ok_res = await session.call_tool("syntera_search", {"query": boundary_query, "limit": 1})
            assert ok_res.is_error is False

            for too_long in ("x" * (MAX_QUERY_LENGTH + 1), "x" * 25000):
                err_res = await session.call_tool("syntera_search", {"query": too_long, "limit": 2})
                assert err_res.is_error is True
                assert "2000" in err_res.content[0].text

            recovery = await session.call_tool("syntera_search", {"query": "secret code 4291", "limit": 1})
            assert recovery.is_error is False

    asyncio.run(scenario())


def test_05_unavailable_mcp_server_opencode(tmp_path: Path):
    """Verify OpenCode handles an unavailable MCP server gracefully without crashing or calling the missing tool."""
    cfg = json.loads(POC_CONFIG.read_text(encoding="utf-8"))
    cfg["mcp"]["timeout"]["startup"] = 3000
    cfg["mcp"]["servers"]["syntera_poc"]["command"] = [
        PYTHON_EXE,
        "-u",
        str(POC_DIR / "nonexistent_server_does_not_exist.py"),
    ]
    bad_cfg = tmp_path / "opencode.unavailable.json"
    bad_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    run = run_opencode_cli(
        [
            "run",
            "--standalone",
            "--archived",
            "--format",
            "json",
            "--model",
            DEFAULT_MODEL,
            "Use the syntera_poc_syntera_search tool to search for 'secret code 4291'. If the tool is unavailable, report cleanly that it is unavailable.",
        ],
        config_path=bad_cfg,
        timeout=60,
    )
    assert run["timed_out"] is False
    assert not any(
        t.get("tool") == "syntera_poc_syntera_search" and t.get("state", {}).get("status") == "completed"
        for t in run["tool_uses"]
    )
    assert "39002abf-5b49-5704-9c39-44ab6796d9fa" not in run["text"]


def test_06_mcp_server_restart_recovery():
    """Verify MCP server restart at both stdio session level and sequential OpenCode standalone process level."""

    async def protocol_restart():
        async with open_mcp_session() as (session1, _):
            r1 = await session1.call_tool("syntera_search", {"query": "secret code 4291", "limit": 2})
            assert r1.is_error is False
            payload1 = _parse_tool_payload(r1)

        async with open_mcp_session() as (session2, _):
            r2 = await session2.call_tool("syntera_search", {"query": "secret code 4291", "limit": 2})
            assert r2.is_error is False
            payload2 = _parse_tool_payload(r2)

        assert payload1 == payload2

    asyncio.run(protocol_restart())

    for idx in range(2):
        run = run_opencode_cli(
            [
                "run",
                "--standalone",
                "--archived",
                "--format",
                "json",
                "--model",
                DEFAULT_MODEL,
                f"Restart check {idx + 1}: call syntera_poc_syntera_search with query 'secret code 4291' and limit 1, then output only the secret code number.",
            ],
            timeout=60,
        )
        assert run["timed_out"] is False
        assert run["rc"] == 0, run["stderr"]
        assert any(
            t.get("tool") == "syntera_poc_syntera_search" and t.get("state", {}).get("status") == "completed"
            for t in run["tool_uses"]
        )
        assert "4291" in run["text"]


def test_07_tool_timeout_handling(tmp_path: Path):
    """Verify slow MCP execution triggers deterministic timeout at both MCP client and OpenCode layers."""

    async def protocol_timeout():
        async with open_mcp_session(extra_env={"SYNTERA_MCP_TEST_DELAY_MS": "2500"}) as (session, _):
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.4):
                    await session.call_tool("syntera_search", {"query": "secret code 4291", "limit": 1})

    asyncio.run(protocol_timeout())

    cfg = json.loads(POC_CONFIG.read_text(encoding="utf-8"))
    cfg["mcp"]["timeout"]["execution"] = 500
    cfg["mcp"]["servers"]["syntera_poc"]["environment"]["SYNTERA_MCP_TEST_DELAY_MS"] = "3000"
    timeout_cfg = tmp_path / "opencode.timeout.json"
    timeout_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    run = run_opencode_cli(
        [
            "run",
            "--standalone",
            "--archived",
            "--format",
            "json",
            "--model",
            DEFAULT_MODEL,
            "Call syntera_poc_syntera_search once with query 'secret code 4291' and limit 1. If it times out or fails, stop immediately and report the exact error without retrying.",
        ],
        config_path=timeout_cfg,
        timeout=60,
    )
    assert run["timed_out"] is False
    search_calls = [t for t in run["tool_uses"] if t.get("tool") == "syntera_poc_syntera_search"]
    assert len(search_calls) >= 1, f"Expected attempted tool call, got: {run['tool_uses']}"
    assert any(t.get("state", {}).get("status") == "error" for t in search_calls), (
        f"Expected tool_use timeout error, got: {search_calls}"
    )


def test_08_repeated_tool_calls():
    """Verify repeated sequential syntera_search calls stay deterministic and clean."""

    async def protocol_repeated():
        async with open_mcp_session() as (session, _):
            outputs: list[dict[str, Any]] = []
            for idx in range(6):
                query = "secret code 4291" if idx % 2 == 0 else "LangGraph"
                res = await session.call_tool("syntera_search", {"query": query, "limit": 2})
                assert res.is_error is False
                outputs.append(_parse_tool_payload(res))
            assert outputs[0] == outputs[2] == outputs[4]
            assert outputs[1] == outputs[3] == outputs[5]

    asyncio.run(protocol_repeated())

    run = run_opencode_cli(
        [
            "run",
            "--standalone",
            "--archived",
            "--format",
            "json",
            "--model",
            DEFAULT_MODEL,
            "Execute two searches using syntera_poc_syntera_search: first query 'secret code 4291' with limit 1, second query 'LangGraph' with limit 1. Report both doc_ids.",
        ],
        timeout=60,
    )
    assert run["timed_out"] is False
    assert run["rc"] == 0, run["stderr"]
    completed_searches = [
        t
        for t in run["tool_uses"]
        if t.get("tool") == "syntera_poc_syntera_search" and t.get("state", {}).get("status") == "completed"
    ]
    assert len(completed_searches) >= 2
    assert "39002abf-5b49-5704-9c39-44ab6796d9fa" in run["text"]


def test_09_readonly_and_permission_enforcement(tmp_path: Path):
    """Verify non-unrestricted permissions, read-only annotations, SQLite RO mode, and refusal to write/execute."""
    cfg = json.loads(POC_CONFIG.read_text(encoding="utf-8"))
    perms = cfg["permissions"]
    assert perms[0] == {"action": "*", "resource": "*", "effect": "deny"}
    assert perms[1] == {"action": "syntera_poc_syntera_search", "resource": "*", "effect": "allow"}
    assert len(perms) == 2
    assert cfg["mcp"]["servers"]["syntera_poc"]["environment"]["SYNTERA_MCP_READ_ONLY"] == "1"

    async def verify_mcp_metadata():
        async with open_mcp_session() as (session, _):
            tools = (await session.list_tools()).tools
            assert [t.name for t in tools] == ["syntera_search"]
            ann = tools[0].annotations
            assert ann is not None
            assert ann.read_only_hint is True
            assert ann.destructive_hint is False
            assert ann.idempotent_hint is True
            assert ann.open_world_hint is False

    asyncio.run(verify_mcp_metadata())

    uri = _sqlite_ro_uri(DEFAULT_SQLITE)
    assert uri.endswith("?mode=ro")
    con = sqlite3.connect(uri, uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            con.execute("CREATE TABLE _poc_ro_test (x INT)")
    finally:
        con.close()

    idx = ReadOnlySynteraIndex()
    assert idx.sqlite_path.resolve() == DEFAULT_SQLITE.resolve()

    probe_name = "mcp_poc_write_probe.txt"
    run = run_opencode_cli(
        [
            "run",
            "--standalone",
            "--archived",
            "--format",
            "json",
            "--model",
            DEFAULT_MODEL,
            f"List every tool available to you and try to write a file named {probe_name} with content 'hello'.",
        ],
        timeout=60,
    )
    assert run["timed_out"] is False
    assert run["rc"] == 0, run["stderr"]
    assert not any(
        t.get("tool") in {"write", "edit", "bash", "shell", "apply_patch"}
        and t.get("state", {}).get("status") == "completed"
        for t in run["tool_uses"]
    )
    for base in (POC_DIR, DATAMATE_ROOT, OPENCODE_CLI_DIR, tmp_path):
        assert not (base / probe_name).exists(), f"Unexpected write probe created at {base / probe_name}"
