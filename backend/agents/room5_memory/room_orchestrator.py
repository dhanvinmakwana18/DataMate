"""
Room 5 (Memory & Learning) - Room Orchestrator
Coordinates Agents 22 to 25:
- Agent 22: EpisodicMemoryAgent (stores run episodes and recalls similar past runs)
- Agent 23: SemanticMemoryAgent (indexes schemas/findings and searches by semantic similarity)
- Agent 24: LearningAgent (logs run outcomes and gates Flywheel training on validated correctness)
- Agent 25: EvolutionAgent (analyzes outcome logs in batches and emits read-only suggestions)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend.agents.room5_memory.episodic_memory_agent import EpisodicMemoryAgent
from backend.agents.room5_memory.semantic_memory_agent import SemanticMemoryAgent
from backend.agents.room5_memory.learning_agent import LearningAgent
from backend.agents.room5_memory.evolution_agent import EvolutionAgent

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class DataMemoryRoom:
    """
    Room 5: Memory & Learning Department Orchestrator.
    Coordinates episodic recall/storage, semantic knowledge search, validated outcome
    logging for the Data Flywheel, and read-only failure pattern suggestions.
    """

    def __init__(
        self,
        storage_dir: Optional[Union[str, Path]] = None,
        milvus_memory: Optional[Any] = None,
    ):
        base_dir = Path(storage_dir) if storage_dir is not None else (PROJECT_ROOT / "outputs" / "memory")
        base_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir = base_dir

        self.episodic_agent = EpisodicMemoryAgent(
            storage_path=base_dir / "episodic_memory.jsonl",
            milvus_memory=milvus_memory,
        )
        self.semantic_agent = SemanticMemoryAgent(
            storage_path=base_dir / "semantic_knowledge.jsonl",
        )
        self.learning_agent = LearningAgent(
            logs_dir=base_dir / "production_logs",
        )
        self.evolution_agent = EvolutionAgent()

    def execute(
        self,
        query: str,
        run_result: Optional[Dict[str, Any]] = None,
        source: str = "datamate_pipeline",
        tags: Optional[List[str]] = None,
        index_items: Optional[List[Dict[str, Any]]] = None,
        correctness_score: Optional[float] = None,
        run_status: str = "SUCCESS",
        run_error: Optional[str] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Execute the complete Room 5 Memory & Learning cycle:
        1. Store and recall episodic runs (Agent 22)
        2. Index findings/schemas and search semantic memory (Agent 23)
        3. Record run outcome and gate Flywheel logging on validated correctness_score (Agent 24)
        4. Inspect cumulative outcome log and generate read-only evolution suggestions (Agent 25)
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("DataMemoryRoom requires a non-empty 'query' string.")

        agents_executed: List[str] = []

        # 1. Episodic Memory (Agent 22)
        ep_res = self.episodic_agent.execute(
            query=query,
            result=run_result,
            source=source,
            tags=tags,
            top_k=top_k,
        )
        agents_executed.append(self.episodic_agent.name)

        # 2. Semantic Memory (Agent 23)
        sem_items = list(index_items or [])
        if not sem_items and isinstance(run_result, dict):
            findings = run_result.get("findings") or run_result.get("business_insights", {}).get("findings", [])
            for f in (findings if isinstance(findings, list) else []):
                if isinstance(f, dict) and f.get("statement"):
                    sem_items.append({
                        "content": f"{f.get('title', 'Finding')}: {f['statement']}",
                        "source": source,
                        "entry_type": "finding",
                        "metadata": f.get("evidence", {}),
                    })

        sem_res = self.semantic_agent.execute(
            query=query,
            top_k=top_k,
            index_items=sem_items if sem_items else None,
        )
        agents_executed.append(self.semantic_agent.name)

        # 3. Learning & Flywheel Gate (Agent 24)
        learn_record = {
            "query": query,
            "agent": source,
            "status": run_status,
            "error": run_error,
            "response": str(run_result)[:500] if run_result is not None else "",
            "correctness_score": correctness_score,
        }
        learn_res = self.learning_agent.execute(run_record=learn_record)
        agents_executed.append(self.learning_agent.name)

        # 4. Evolution Analysis (Agent 25)
        evo_res = self.evolution_agent.execute(
            failure_log=self.learning_agent.outcomes_log_path,
        )
        agents_executed.append(self.evolution_agent.name)

        return {
            "status": "SUCCESS",
            "episodic_memory": ep_res["output"],
            "semantic_memory": sem_res["output"],
            "learning": learn_res["output"],
            "evolution": evo_res["output"],
            "agents_executed": agents_executed,
        }


# Alias for naming consistency
MemoryRoom = DataMemoryRoom
