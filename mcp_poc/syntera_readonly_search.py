"""Strictly read-only Syntera search engine for the Phase 6 MCP PoC.

Loads indexed chunks directly from DataMate's Qdrant SQLite snapshot via a
read-only SQLite URI (?mode=ro) and indexes them in memory using DataMate's
existing BM25Retriever and Query domain types. Never imports backend.core.config
or instantiates QdrantClient(path=...), guaranteeing zero writes, zero lock
files, and zero environment-file synchronization side effects.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import pickle
import sqlite3
import sys
from typing import Any
from urllib.parse import quote

from rank_bm25 import BM25Okapi

POC_DIR = Path(__file__).resolve().parent
DATAMATE_ROOT = POC_DIR.parent
BACKEND_DIR = DATAMATE_ROOT / "backend"
DEFAULT_QDRANT_SQLITE = (
    DATAMATE_ROOT / "data" / "qdrant" / "collection" / "nexus_knowledge" / "storage.sqlite"
)

MAX_QUERY_LENGTH = 2000
DEFAULT_LIMIT = 5
MAX_LIMIT = 20

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.domain import Query  # noqa: E402
from vectorstore.bm25_store import BM25Retriever, tokenize  # noqa: E402


@dataclass(frozen=True)
class ValidatedSearchArgs:
    """Validated and normalized arguments for syntera_search."""

    query: str
    limit: int


def validate_search_args(query: Any, limit: Any = DEFAULT_LIMIT) -> ValidatedSearchArgs:
    """Validate query and limit parameters without coercing invalid types."""
    if not isinstance(query, str):
        raise ValueError("Invalid input: 'query' must be a string.")
    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("Invalid input: 'query' must not be empty or whitespace.")
    if len(normalized_query) > MAX_QUERY_LENGTH:
        raise ValueError(
            f"Invalid input: 'query' exceeds maximum length of {MAX_QUERY_LENGTH} characters "
            f"(got {len(normalized_query)})."
        )

    if limit is None:
        effective_limit = DEFAULT_LIMIT
    else:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("Invalid input: 'limit' must be an integer between 1 and 20.")
        if limit < 1 or limit > MAX_LIMIT:
            raise ValueError(
                f"Invalid input: 'limit' must be between 1 and {MAX_LIMIT} (got {limit})."
            )
        effective_limit = limit

    return ValidatedSearchArgs(query=normalized_query, limit=effective_limit)


def _sqlite_ro_uri(sqlite_path: Path) -> str:
    resolved = sqlite_path.resolve()
    posix_path = resolved.as_posix()
    return f"file:{quote(posix_path, safe='/:')}?mode=ro"


class ReadOnlySynteraIndex:
    """In-memory BM25 retriever loaded strictly read-only from Qdrant SQLite storage."""

    def __init__(self, sqlite_path: Path | None = None) -> None:
        env_path = os.environ.get("SYNTERA_MCP_QDRANT_SQLITE")
        self.sqlite_path = Path(env_path) if env_path else (sqlite_path or DEFAULT_QDRANT_SQLITE)
        if not self.sqlite_path.is_file():
            raise FileNotFoundError(
                f"Read-only Qdrant storage snapshot not found at: {self.sqlite_path}"
            )

        self.retriever = BM25Retriever()
        self.corpus_source = "qdrant_readonly_snapshot:nexus_knowledge"
        self._load_readonly_points()

    def _load_readonly_points(self) -> None:
        uri = _sqlite_ro_uri(self.sqlite_path)
        con = sqlite3.connect(uri, uri=True, check_same_thread=False)
        try:
            cur = con.cursor()
            rows = cur.execute("SELECT id, point FROM points ORDER BY id").fetchall()
        finally:
            con.close()

        corpus: list[str] = []
        doc_ids: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for _row_id, blob in rows:
            point = pickle.loads(blob)
            payload = dict(getattr(point, "payload", None) or {})
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            point_id = str(getattr(point, "id", ""))
            meta = {k: v for k, v in payload.items() if k != "text"}
            corpus.append(text)
            doc_ids.append(point_id)
            metadatas.append(meta)

        self.retriever.corpus = corpus
        self.retriever.doc_ids = doc_ids
        self.retriever.metadatas = metadatas
        self.retriever.bm25 = BM25Okapi([tokenize(doc) for doc in corpus]) if corpus else None
        self.retriever._is_synced = True

    def search(self, query: Any, limit: Any = DEFAULT_LIMIT) -> dict[str, Any]:
        """Validate inputs and perform a strictly read-only BM25 search."""
        args = validate_search_args(query=query, limit=limit)
        hits = self.retriever.retrieve(Query(text=args.query), limit=args.limit)

        results: list[dict[str, Any]] = []
        for rank, item in enumerate(hits, start=1):
            meta = item.node.metadata or {}
            results.append(
                {
                    "rank": rank,
                    "doc_id": item.node.id,
                    "chunk_id": meta.get("chunk_id"),
                    "source": meta.get("source"),
                    "page": meta.get("page"),
                    "section": meta.get("section_path") or meta.get("section"),
                    "score": round(float(item.score), 6),
                    "text": item.node.text,
                }
            )

        return {
            "read_only": True,
            "corpus_source": self.corpus_source,
            "indexed_chunks": len(self.retriever.corpus),
            "query": args.query,
            "limit": args.limit,
            "total_matches": len(results),
            "results": results,
        }
