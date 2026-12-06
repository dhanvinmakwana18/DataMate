"""
Focused verification & integration test suite for Room 5 (Memory & Learning | Agents 22-25).
"""

import pytest
from pathlib import Path

from backend.agents.room5_memory import (
    AGENTS,
    EpisodicMemoryAgent,
    SemanticMemoryAgent,
    LearningAgent,
    EvolutionAgent,
    DataMemoryRoom,
)


def test_room5_agents_smoke_and_learning_gate(tmp_path: Path):
    """Verify AGENTS registry, individual agent execution envelopes, source traceability, and learning gate."""
    assert len(AGENTS) == 4
    assert AGENTS == [
        EpisodicMemoryAgent,
        SemanticMemoryAgent,
        LearningAgent,
        EvolutionAgent,
    ]

    # 1. Agent 22: EpisodicMemoryAgent
    ep_agent = EpisodicMemoryAgent(storage_path=tmp_path / "episodic_memory.jsonl")
    ep_res = ep_agent.execute(
        query="Analyze customer churn by region",
        result={"top_region": "North", "churn_rate": 0.18},
        source="churn_q1.csv",
        tags=["churn", "regional"],
        top_k=2,
    )
    assert ep_res["status"] == "SUCCESS"
    assert ep_res["output"]["stored_id"] is not None
    assert ep_res["output"]["recalled_count"] == 1
    assert ep_res["output"]["recalled_items"][0]["source"] == "churn_q1.csv"

    with pytest.raises(ValueError):
        ep_agent.execute(query="   ")

    # 2. Agent 23: SemanticMemoryAgent
    sem_agent = SemanticMemoryAgent(storage_path=tmp_path / "semantic_knowledge.jsonl")
    sem_res = sem_agent.execute(
        query="customer churn rate North region",
        top_k=3,
        index_items=[
            {
                "content": "North region exhibited 18% customer churn in Q1 due to pricing tier changes.",
                "source": "churn_q1.csv#section2",
                "entry_type": "finding",
                "metadata": {"region": "North"},
            }
        ],
    )
    assert sem_res["status"] == "SUCCESS"
    assert len(sem_res["output"]["indexed_ids"]) == 1
    assert sem_res["output"]["match_count"] >= 1
    assert sem_res["output"]["ranked_matches"][0]["source"] == "churn_q1.csv#section2"

    with pytest.raises(ValueError):
        sem_agent.index_knowledge(content="Finding without source", source="   ")

    # 3. Agent 24: LearningAgent — verify evaluation_score alone is rejected for Flywheel training
    learn_agent = LearningAgent(logs_dir=tmp_path / "production_logs")
    unvalidated_res = learn_agent.execute(
        run_record={
            "query": "Analyze customer churn by region",
            "agent": "InsightAgent",
            "status": "SUCCESS",
            "evaluation_score": 0.99,  # Unvalidated proxy score must NOT trigger training
        }
    )
    assert unvalidated_res["status"] == "SUCCESS"
    assert unvalidated_res["output"]["training_eligible"] is False
    assert unvalidated_res["output"]["flywheel_logged"] is False
    assert unvalidated_res["output"]["log_entry"]["validated_correctness_score"] is None

    # Verify explicit validated correctness_score enables Flywheel logging
    validated_res = learn_agent.execute(
        run_record={
            "query": "Analyze customer churn by region",
            "agent": "InsightAgent",
            "status": "SUCCESS",
            "response": "North region churn is 18.0%.",
            "correctness_score": 0.92,
        }
    )
    assert validated_res["status"] == "SUCCESS"
    assert validated_res["output"]["training_eligible"] is True
    assert validated_res["output"]["flywheel_logged"] is True
    assert validated_res["output"]["log_entry"]["validated_correctness_score"] == 0.92

    # 4. Agent 25: EvolutionAgent — verify read-only suggestion output
    learn_agent.execute(
        run_record={
            "query": "Join malformed parquet schema",
            "agent": "SchemaDetectorAgent",
            "status": "ERROR",
            "error": "Schema mismatch on column customer_id",
        }
    )
    evo_agent = EvolutionAgent()
    evo_res = evo_agent.execute(failure_log=learn_agent.outcomes_log_path)
    assert evo_res["status"] == "SUCCESS"
    assert evo_res["output"]["suggestion_count"] == 1
    assert evo_res["output"]["suggestion_only"] is True
    assert evo_res["output"]["suggestions"][0]["suggestion_only"] is True
    assert evo_res["output"]["suggestions"][0]["auto_apply"] is False


def test_data_memory_room_orchestrator_integration(tmp_path: Path):
    """Verify end-to-end DataMemoryRoom orchestration across Agents 22 to 25."""
    room = DataMemoryRoom(storage_dir=tmp_path / "room5_memory")
    result = room.execute(
        query="Revenue growth and margin trends Q2",
        run_result={
            "findings": [
                {
                    "title": "Margin Expansion",
                    "statement": "Operating margin improved by 3.2% in Q2.",
                    "evidence": {"q2_margin": 0.242},
                }
            ]
        },
        source="q2_financials.csv",
        tags=["finance", "q2"],
        correctness_score=0.95,
        top_k=3,
    )

    assert result["status"] == "SUCCESS"
    assert len(result["agents_executed"]) == 4
    assert result["episodic_memory"]["recalled_count"] == 1
    assert len(result["semantic_memory"]["indexed_ids"]) == 1
    assert result["semantic_memory"]["ranked_matches"][0]["source"] == "q2_financials.csv"
    assert result["learning"]["training_eligible"] is True
    assert result["learning"]["flywheel_logged"] is True
    assert result["evolution"]["suggestion_only"] is True
