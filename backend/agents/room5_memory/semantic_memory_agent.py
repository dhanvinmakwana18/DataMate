"""
Room 5 (Memory & Learning) - Agent 5.2 (Agent 23): Semantic Memory Agent
Searches dataset schemas, domain heuristics, and past analytical findings by meaning.
Reuses backend/core/memory.py (SemanticMemory) for domain heuristics and shares the
vector-indexed knowledge store with EpisodicMemoryAgent / MilvusSemanticMemory.
Every retrieved item includes a traceable source reference.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.agents.room5_memory.episodic_memory_agent import (
    _cosine_similarity,
    _deterministic_vector,
)
from backend.core.memory import SemanticMemory

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class SemanticMemoryAgent(DataMateAgent):
    """
    Room 5: Semantic Memory Specialist (Agent 5.2 / Agent 23 in Master Plan).
    Indexes schemas and verified findings and retrieves ranked matches by semantic similarity.
    """

    def __init__(
        self,
        name: str = "SemanticMemoryAgent",
        role: str = "Semantic Schema & Finding Search Specialist",
        room: str = "Room 5 (Memory)",
        storage_path: Optional[Union[str, Path]] = None,
    ):
        super().__init__(name=name, role=role, room=room)
        base_dir = (
            Path(storage_path).parent
            if storage_path is not None
            else (PROJECT_ROOT / "outputs" / "memory")
        )
        base_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = (
            Path(storage_path)
            if storage_path is not None
            else (base_dir / "semantic_knowledge.jsonl")
        )
        self._core_semantic = SemanticMemory()
        self._entries: List[Dict[str, Any]] = self._load_entries()

    def _load_entries(self) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        if self.index_path.exists():
            try:
                for line in self.index_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        entries.append(json.loads(line))
            except Exception:
                pass
        return entries

    def index_knowledge(
        self,
        content: str,
        source: str,
        entry_type: str = "finding",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Index a schema description or analytical finding with a mandatory source reference.
        """
        if not isinstance(content, str) or not content.strip():
            raise ValueError("SemanticMemoryAgent requires non-empty 'content' to index.")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("SemanticMemoryAgent requires a non-empty traceable 'source'.")

        entry_id = f"sem_{int(time.time() * 1000)}_{len(self._entries) + 1}"
        record = {
            "id": entry_id,
            "content": content.strip(),
            "source": source.strip(),
            "entry_type": entry_type,
            "metadata": metadata or {},
            "timestamp": datetime.now().isoformat(),
            "vector": _deterministic_vector(content.strip()),
        }
        self._entries.append(record)
        try:
            with open(self.index_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except Exception:
            pass

        if entry_type in ("pattern", "heuristic") and metadata:
            self._core_semantic.learn_pattern(source.strip(), metadata)

        return entry_id

    def search(
        self,
        query: str,
        top_k: int = 5,
        domain: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search indexed schemas and findings by semantic similarity and retrieve domain heuristics.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("SemanticMemoryAgent requires a non-empty 'query' string.")
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        q_vec = _deterministic_vector(query.strip())
        matches: List[Dict[str, Any]] = []
        for entry in self._entries:
            e_vec = entry.get("vector") or _deterministic_vector(str(entry.get("content", "")))
            score = _cosine_similarity(q_vec, e_vec)
            matches.append({
                "id": entry["id"],
                "content": entry["content"],
                "source": entry["source"],
                "entry_type": entry.get("entry_type", "finding"),
                "metadata": entry.get("metadata", {}),
                "timestamp": entry.get("timestamp"),
                "similarity_score": score,
            })

        matches.sort(key=lambda m: m["similarity_score"], reverse=True)
        heuristics = self._core_semantic.recommend_approach(domain or "feature_engineering")

        return {
            "ranked_matches": matches[:top_k],
            "domain_heuristics": heuristics,
        }

    def execute(
        self,
        query: Optional[str] = None,
        top_k: int = 5,
        domain: Optional[str] = None,
        index_items: Optional[List[Dict[str, Any]]] = None,
        task: str = "Search schemas and past findings by semantic meaning",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute semantic memory indexing (if `index_items` provided) and semantic search.
        """
        q_str = query if query is not None else kwargs.get("user_query")
        if not isinstance(q_str, str) or not q_str.strip():
            raise ValueError("SemanticMemoryAgent requires a non-empty 'query'.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Semantic search for '{q_str.strip()}'",
        )

        indexed_ids: List[str] = []
        if index_items:
            for item in index_items:
                if isinstance(item, dict) and item.get("content"):
                    eid = self.index_knowledge(
                        content=str(item["content"]),
                        source=str(item.get("source", "datamate_analysis")),
                        entry_type=str(item.get("entry_type", "finding")),
                        metadata=item.get("metadata"),
                    )
                    indexed_ids.append(eid)

        search_res = self.search(query=q_str, top_k=top_k, domain=domain)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output_payload = {
            "status": "valid",
            "query": q_str.strip(),
            "ranked_matches": search_res["ranked_matches"],
            "match_count": len(search_res["ranked_matches"]),
            "domain_heuristics": search_res["domain_heuristics"],
            "indexed_ids": indexed_ids,
        }

        log.status = "SUCCESS"
        log.output = f"Found {len(search_res['ranked_matches'])} semantic match(es)"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output_payload,
            "ranked_matches": search_res["ranked_matches"],
            "domain_heuristics": search_res["domain_heuristics"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
