"""
Room 5 (Memory & Learning) - Agent 5.1 (Agent 22): Episodic Memory Agent
Stores each analytical run (query, result, timestamp, source) and recalls similar past runs.
Reuses MilvusSemanticMemory (backend/room5_memory/milvus_integration.py) when provided/available,
with a deterministic 1024-d cosine-similarity local persistence store for offline/sandbox execution.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import hashlib
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.core.memory import EpisodicMemory

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _deterministic_vector(text: str, dim: int = 1024) -> List[float]:
    """Compute a deterministic L2-normalized embedding vector for offline similarity search."""
    normalized = (text or "").strip().lower()
    acc = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_]+", normalized)
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        for i in range(0, len(digest), 2):
            bucket = ((digest[i] << 8) | digest[i + 1]) % dim
            sign = 1.0 if (digest[i] & 1) == 0 else -1.0
            acc[bucket] += sign

    seed = hashlib.sha256(normalized.encode("utf-8")).digest()
    base = [((b / 255.0) - 0.5) * 0.1 for b in seed]
    full_base = (base * ((dim // len(base)) + 1))[:dim]
    combined = [a + b for a, b in zip(acc, full_base)]
    norm = math.sqrt(sum(x * x for x in combined)) or 1.0
    return [float(x / norm) for x in combined]


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two L2-normalized vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    return round(float(sum(a * b for a, b in zip(vec_a, vec_b))), 4)


class EpisodicMemoryAgent(DataMateAgent):
    """
    Room 5: Episodic Memory Specialist (Agent 5.1 / Agent 22 in Master Plan).
    Stores run episodes (query, result, timestamp, source) and recalls similar past runs
    with traceable source metadata.
    """

    def __init__(
        self,
        name: str = "EpisodicMemoryAgent",
        role: str = "Episodic Run Memory Specialist",
        room: str = "Room 5 (Memory)",
        storage_path: Optional[Union[str, Path]] = None,
        milvus_memory: Optional[Any] = None,
    ):
        super().__init__(name=name, role=role, room=room)
        default_path = PROJECT_ROOT / "outputs" / "memory" / "episodic_memory.jsonl"
        self.storage_path = Path(storage_path) if storage_path is not None else default_path
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._milvus = milvus_memory
        self._core_episodic = EpisodicMemory()
        self._episodes: List[Dict[str, Any]] = self._load_episodes()

    def _load_episodes(self) -> List[Dict[str, Any]]:
        episodes: List[Dict[str, Any]] = []
        if self.storage_path.exists():
            try:
                for line in self.storage_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        episodes.append(json.loads(line))
            except Exception:
                pass
        return episodes

    def _append_episode(self, record: Dict[str, Any]) -> None:
        self._episodes.append(record)
        try:
            with open(self.storage_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except Exception:
            pass

    def store_run(
        self,
        query: str,
        result: Dict[str, Any],
        source: str = "datamate_run",
        tags: Optional[List[str]] = None,
    ) -> str:
        """Store a completed run episode and return its unique episode ID."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("EpisodicMemoryAgent requires a non-empty 'query' string.")
        if not isinstance(result, dict):
            raise ValueError("EpisodicMemoryAgent requires 'result' to be a dictionary.")

        clean_query = query.strip()
        timestamp = datetime.now().isoformat()
        episode_id = f"ep_{int(time.time() * 1000)}_{len(self._episodes) + 1}"

        # Delegate to MilvusSemanticMemory if injected
        if self._milvus is not None and hasattr(self._milvus, "store_analysis"):
            try:
                milvus_id = self._milvus.store_analysis(
                    query=clean_query,
                    results=result,
                    tags=tags or ["episodic"],
                )
                episode_id = str(milvus_id)
            except Exception:
                pass

        record = {
            "id": episode_id,
            "query": clean_query,
            "result": result,
            "source": str(source),
            "tags": tags or ["episodic"],
            "timestamp": timestamp,
            "vector": _deterministic_vector(clean_query),
        }
        self._core_episodic.record_episode(
            workflow_id=episode_id,
            input_data={"query": clean_query, "source": str(source)},
            output=result,
            metrics={"tags": tags or ["episodic"]},
        )
        self._append_episode(record)
        return episode_id

    def recall_similar_runs(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Recall past episodes ranked by semantic similarity with traceable source metadata."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("EpisodicMemoryAgent requires a non-empty 'query' string for recall.")
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        clean_query = query.strip()

        if self._milvus is not None and hasattr(self._milvus, "search_similar_analyses"):
            try:
                milvus_hits = self._milvus.search_similar_analyses(clean_query, top_k=top_k)
                if milvus_hits:
                    return [
                        {
                            "id": str(h.get("id")),
                            "query": h.get("query"),
                            "results": h.get("results", {}),
                            "source": h.get("results", {}).get("source", "milvus_memory_vault"),
                            "timestamp": h.get("timestamp"),
                            "tags": h.get("tags", []),
                            "similarity_score": float(h.get("similarity_score", 0.0)),
                        }
                        for h in milvus_hits
                    ]
            except Exception:
                pass

        q_vec = _deterministic_vector(clean_query)
        scored: List[Dict[str, Any]] = []
        for ep in self._episodes:
            ep_vec = ep.get("vector") or _deterministic_vector(str(ep.get("query", "")))
            sim = _cosine_similarity(q_vec, ep_vec)
            scored.append({
                "id": ep["id"],
                "query": ep["query"],
                "results": ep["result"],
                "source": ep.get("source", "datamate_run"),
                "timestamp": ep["timestamp"],
                "tags": ep.get("tags", []),
                "similarity_score": sim,
            })

        scored.sort(key=lambda item: item["similarity_score"], reverse=True)
        return scored[:top_k]

    def execute(
        self,
        query: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
        source: str = "datamate_run",
        tags: Optional[List[str]] = None,
        top_k: int = 3,
        task: str = "Store and recall episodic run memory",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute episodic memory storage and/or recall.
        If `result` is provided, stores the run first, then recalls up to `top_k` similar episodes.
        """
        q_str = query if query is not None else kwargs.get("user_query")
        if not isinstance(q_str, str) or not q_str.strip():
            raise ValueError("EpisodicMemoryAgent requires a non-empty 'query'.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Episodic memory op for query: '{q_str.strip()}'",
        )

        stored_id: Optional[str] = None
        if result is not None:
            stored_id = self.store_run(query=q_str, result=result, source=source, tags=tags)

        recalled = self.recall_similar_runs(query=q_str, top_k=top_k)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output_payload = {
            "status": "valid",
            "stored_id": stored_id,
            "recalled_items": recalled,
            "recalled_count": len(recalled),
            "storage_path": str(self.storage_path),
        }

        log.status = "SUCCESS"
        log.output = f"Stored={stored_id}, Recalled={len(recalled)} episode(s)"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output_payload,
            "stored_id": stored_id,
            "recalled_items": recalled,
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
