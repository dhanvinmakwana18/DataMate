"""Isolated Phase 6 PoC MCP Server for DataMate (strictly read-only).

Exposes exactly one read-only tool: `syntera_search`.
Transport: stdio JSON-RPC (stdout reserved strictly for MCP protocol frames;
all diagnostic logs go to stderr).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import StrictInt

POC_DIR = Path(__file__).resolve().parent
if str(POC_DIR) not in sys.path:
    sys.path.insert(0, str(POC_DIR))

from syntera_readonly_search import ReadOnlySynteraIndex  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("syntera_mcp_poc")

_INDEX: ReadOnlySynteraIndex | None = None


def get_index() -> ReadOnlySynteraIndex:
    """Lazily initialize the read-only in-memory index on first query."""
    global _INDEX
    if _INDEX is None:
        _INDEX = ReadOnlySynteraIndex()
        logger.info(
            "Loaded read-only Syntera snapshot (%d chunks) from %s",
            len(_INDEX.retriever.corpus),
            _INDEX.sqlite_path,
        )
    return _INDEX


mcp = MCPServer(
    name="syntera-readonly-poc",
    instructions=(
        "Strictly read-only DataMate Syntera retrieval PoC. "
        "Only syntera_search(query, limit) is available; no write, shell, or mutation capabilities exist."
    ),
)


@mcp.tool(
    name="syntera_search",
    title="Syntera Read-Only Search",
    description=(
        "Search DataMate's indexed Syntera knowledge base strictly read-only. "
        "Returns ranked chunks with doc_id, chunk_id, source, section, BM25 score, and text excerpt."
    ),
    annotations=ToolAnnotations(
        title="Syntera Read-Only Search",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def syntera_search(query: str, limit: StrictInt | None = 5) -> dict[str, Any]:
    """Perform a strictly read-only search over indexed Syntera document chunks.

    Args:
        query: Non-empty search query string (max 2000 characters).
        limit: Optional maximum number of results to return (1..20, default 5).
    """
    delay_ms_raw = os.environ.get("SYNTERA_MCP_TEST_DELAY_MS", "").strip()
    if delay_ms_raw:
        try:
            delay_ms = int(delay_ms_raw)
        except ValueError:
            delay_ms = 0
        if delay_ms > 0:
            await anyio.sleep(min(delay_ms, 30000) / 1000.0)

    index = get_index()
    try:
        return index.search(query=query, limit=limit)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


def main() -> None:
    """Start the isolated read-only MCP server on stdio."""
    logger.info("Starting Syntera read-only MCP PoC server over stdio (pid=%d)", os.getpid())
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
