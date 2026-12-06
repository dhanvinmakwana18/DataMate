"""
Focused Regression Tests for DataMate Blueprint Stabilization (Phases 1-6).
Covers:
1. Dynamic path resolution across all blueprint & core modules
2. Embedding batching (64 records/batch) & measured performance
3. Dataset preservation across multiple CSV ingestions (no drop_collection)
4. Deterministic 1024-d L2-normalized fallback vectors
5. Dataset-aware retrieval without requiring "revenue" or "customer" keywords
6. Actual evaluation score propagation into Data Flywheel (no fabricated 0.95 or +3.2%)
7. Existing NVIDIA Nemotron & NIM functionality
8. Existing 9-Agent SwarmOrchestrator functionality
"""

import inspect
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from backend.agents.base_agent import DataMateAgent, Tool
from backend.blueprints import DataMateBlueprintOrchestrator, PROJECT_ROOT as BP_ROOT
from backend.blueprints.deep_researcher_integration import (
    DataMateDeepAnalysisAgent,
    PROJECT_ROOT as DR_ROOT,
)
from backend.blueprints.flywheel_integration import (
    DataMateFlywheelPipeline,
    PROJECT_ROOT as FW_ROOT,
)
from backend.blueprints.rag_integration import (
    DataMateRAGIntegration,
    PROJECT_ROOT as RAG_ROOT,
)
from backend.mcp_brain.deep_researcher_routing import (
    DataMateMCPBrain,
    PROJECT_ROOT as MCP_ROOT,
)
from backend.models.nim_service import NIMMicroserviceClient, PROJECT_ROOT as NIM_ROOT
from backend.room5_memory.milvus_integration import (
    MilvusSemanticMemory,
    PROJECT_ROOT as MEM_ROOT,
)


# ============================================================================
# 1. DYNAMIC PATH RESOLUTION
# ============================================================================


def test_dynamic_path_resolution_consistent_and_no_stale_paths():
    """Verify all inspected modules resolve PROJECT_ROOT dynamically and contain zero stale Downloads paths."""
    expected_root = Path(__file__).resolve().parents[2]
    for resolved_root in (BP_ROOT, DR_ROOT, FW_ROOT, RAG_ROOT, MCP_ROOT, NIM_ROOT, MEM_ROOT):
        assert resolved_root == expected_root
        assert resolved_root.exists()

    target_files = [
        expected_root / "backend" / "blueprints" / "rag_integration.py",
        expected_root / "backend" / "blueprints" / "deep_researcher_integration.py",
        expected_root / "backend" / "blueprints" / "flywheel_integration.py",
        expected_root / "backend" / "blueprints" / "__init__.py",
        expected_root / "backend" / "room5_memory" / "milvus_integration.py",
        expected_root / "backend" / "models" / "nim_service.py",
        expected_root / "backend" / "mcp_brain" / "deep_researcher_routing.py",
        expected_root / "backend" / "agents" / "base_agent.py",
    ]
    for file_path in target_files:
        source_text = file_path.read_text(encoding="utf-8")
        assert "Downloads/DataMate" not in source_text, f"Stale path found in {file_path}"
        assert "Downloads\\DataMate" not in source_text, f"Stale path found in {file_path}"


# ============================================================================
# 2. EMBEDDING BATCHING (64 RECORDS PER BATCH)
# ============================================================================


def test_embedding_batching_64_records_per_request(tmp_path):
    """Verify 150 records are embedded in 3 batched requests (64, 64, 22) instead of 150 sequential requests."""
    db_file = tmp_path / "batch_test.db"
    csv_file = tmp_path / "records_150.csv"

    df = pd.DataFrame(
        {
            "record_id": list(range(150)),
            "region": [f"region_{i % 5}" for i in range(150)],
            "churn_rate": [round(0.05 + (i % 10) * 0.01, 3) for i in range(150)],
        }
    )
    df.to_csv(csv_file, index=False)

    rag = DataMateRAGIntegration(db_path=str(db_file))
    rag.api_key = "test-api-key"

    batch_sizes_received = []

    def fake_post(url, headers=None, json=None, timeout=None):
        inputs = json["input"]
        batch_sizes_received.append(len(inputs))
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "data": [
                {"index": idx, "embedding": rag._deterministic_embedding(text)}
                for idx, text in enumerate(inputs)
            ]
        }
        return resp

    with patch("backend.blueprints.rag_integration.requests.post", side_effect=fake_post):
        summary = rag.ingest_csv(str(csv_file), batch_size=64)

    assert batch_sizes_received == [64, 64, 22]
    assert summary["rows_loaded"] == 150
    assert summary["vectors_stored"] == 150
    assert summary["batches_processed"] == 3
    assert summary["batch_size"] == 64
    assert summary["embedding_time_ms"] >= 0.0


# ============================================================================
# 3. DATASET PRESERVATION (NO DESTRUCTIVE DROP_COLLECTION)
# ============================================================================


def test_dataset_preservation_across_multiple_csv_ingestions(tmp_path):
    """Verify ingesting a second CSV preserves the first CSV's records and never drops the collection."""
    db_file = tmp_path / "preserve_test.db"
    csv_a = tmp_path / "dataset_alpha.csv"
    csv_b = tmp_path / "dataset_beta.csv"

    pd.DataFrame(
        {"product": ["AlphaWidget", "AlphaGear"], "defect_rate": [0.01, 0.02]}
    ).to_csv(csv_a, index=False)
    pd.DataFrame(
        {"product": ["BetaSensor", "BetaValve", "BetaPump"], "defect_rate": [0.03, 0.04, 0.05]}
    ).to_csv(csv_b, index=False)

    rag = DataMateRAGIntegration(db_path=str(db_file))
    rag.api_key = ""  # Use deterministic local embeddings

    with patch.object(rag.milvus_client, "drop_collection", wraps=rag.milvus_client.drop_collection) as spy_drop:
        res_a = rag.ingest_csv(str(csv_a))
        res_b = rag.ingest_csv(str(csv_b))
        spy_drop.assert_not_called()

    assert res_a["rows_loaded"] == 2
    assert res_a["vectors_stored"] == 2
    assert res_b["rows_loaded"] == 3
    assert res_b["vectors_stored"] == 3

    hits_alpha = rag.search("AlphaWidget", top_k=5)
    hits_beta = rag.search("BetaSensor", top_k=5)
    sources_found = {h["metadata"] for h in hits_alpha + hits_beta}
    assert str(csv_a) in sources_found
    assert str(csv_b) in sources_found


# ============================================================================
# 4. DETERMINISTIC FALLBACK VECTORS & PARTIAL FAILURE HANDLING
# ============================================================================


def test_deterministic_fallback_vectors_and_partial_api_failure(tmp_path):
    """Verify fallback embeddings are deterministic, L2-normalized, 1024-dim, and survive API errors."""
    db_file = tmp_path / "fallback_test.db"
    rag = DataMateRAGIntegration(db_path=str(db_file))

    vec1 = rag._deterministic_embedding("sensor_id: S-100 | anomaly_score: 0.91")
    vec2 = rag._deterministic_embedding("sensor_id: S-100 | anomaly_score: 0.91")
    vec3 = rag._deterministic_embedding("completely different text payload")

    assert len(vec1) == 1024
    assert vec1 == vec2, "Fallback embedding must be strictly deterministic"
    assert vec1 != vec3, "Different texts must produce distinct deterministic embeddings"
    norm = math.sqrt(sum(v * v for v in vec1))
    assert abs(norm - 1.0) < 1e-4

    # Simulate partial batch failure: batch 1 HTTP 500, batch 2 HTTP 200
    rag.api_key = "test-api-key"
    call_count = {"n": 0}

    def flaky_post(url, headers=None, json=None, timeout=None):
        call_count["n"] += 1
        resp = MagicMock()
        if call_count["n"] == 1:
            resp.status_code = 500
            resp.text = "Internal Server Error"
            return resp
        resp.status_code = 200
        inputs = json["input"]
        resp.json.return_value = {
            "data": [
                {"index": i, "embedding": rag._deterministic_embedding(t)}
                for i, t in enumerate(inputs)
            ]
        }
        return resp

    texts = [f"row_{i}" for i in range(80)]
    with patch("backend.blueprints.rag_integration.requests.post", side_effect=flaky_post):
        vectors = rag._get_embeddings_batch(texts, batch_size=64)

    assert len(vectors) == 80
    assert all(len(v) == 1024 for v in vectors)
    assert vectors[0] == rag._deterministic_embedding("row_0")


# ============================================================================
# 5. DATASET-AWARE RETRIEVAL (WITHOUT "REVENUE" OR "CUSTOMER" KEYWORDS)
# ============================================================================


def test_dataset_aware_retrieval_triggers_without_revenue_or_customer_keywords(tmp_path):
    """Verify queries about churn, sensors, regions, or ingested columns retrieve data without 'revenue'/'customer'."""
    db_file = tmp_path / "retrieval_test.db"
    csv_file = tmp_path / "telemetry.csv"
    pd.DataFrame(
        {
            "device_id": ["DEV-01", "DEV-02", "DEV-03"],
            "region": ["APAC", "EMEA", "NA"],
            "failure_rate": [0.12, 0.03, 0.01],
        }
    ).to_csv(csv_file, index=False)

    rag = DataMateRAGIntegration(db_path=str(db_file))
    rag.api_key = ""
    rag.ingest_csv(str(csv_file))

    researcher = DataMateDeepAnalysisAgent(rag=rag)
    researcher.build_analysis_workflow()

    # Query does NOT contain 'revenue' or 'customer'
    state = {
        "user_query": "Which region has the highest device_id failure_rate?",
        "intent": "",
        "data": [],
        "analysis": "",
        "final_report": "",
    }
    routed_state = researcher.route_query(state)
    assert routed_state["intent"] in ("dataset_analysis", "financial_analysis")

    retrieved_state = researcher.retrieve_data(routed_state)
    assert len(retrieved_state["data"]) > 0
    assert any("DEV-" in row["text"] for row in retrieved_state["data"])

    # Pure smalltalk should route to general_query and skip RAG retrieval
    chitchat_state = {
        "user_query": "Tell me a funny joke",
        "intent": "",
        "data": [],
        "analysis": "",
        "final_report": "",
    }
    chitchat_routed = researcher.route_query(chitchat_state)
    assert chitchat_routed["intent"] == "general_query"
    chitchat_retrieved = researcher.retrieve_data(chitchat_routed)
    assert chitchat_retrieved["data"] == []


# ============================================================================
# 6. ACTUAL EVALUATION SCORE PROPAGATION INTO FLYWHEEL
# ============================================================================


def test_real_evaluation_scores_propagated_to_flywheel(tmp_path):
    """Verify DataMateAgent computes bounded [0.0, 1.0] scores and Flywheel logs real scores & computes real deltas."""
    agent = DataMateAgent(name="TestEvalAgent", role="Analyst", room="Room 3")
    agent.api_key = ""  # Offline mode

    agent.register_tool(
        Tool(
            name="dummy_lookup",
            description="Lookup test metric",
            func=lambda q: [{"metric": 42, "query": q}],
        )
    )

    exec_result = agent.execute("Analyze anomaly trend", tools=["dummy_lookup"])
    score = exec_result["evaluation_score"]
    assert 0.0 <= score <= 1.0
    assert score != 0.95  # Not the old hardcoded constant

    # Verify Flywheel rejects None/invalid evaluation_score and records real score
    flywheel = DataMateFlywheelPipeline(logs_dir=tmp_path / "fw_logs")
    with pytest.raises(ValueError):
        flywheel.record_interaction("q", "r", None)  # type: ignore[arg-type]

    rec1 = flywheel.record_interaction("query 1", "response 1", evaluation_score=0.72, interaction_id=101)
    rec2 = flywheel.record_interaction("query 2", "response 2", evaluation_score=0.86, interaction_id=102)
    assert rec1["quality_score"] == 0.72
    assert rec2["quality_score"] == 0.86

    eval_cmp = flywheel.evaluate_improvement("v1", "v2")
    assert eval_cmp["baseline_mean_score"] == 0.72
    assert eval_cmp["candidate_mean_score"] == 0.86
    assert eval_cmp["score_delta"] == 0.14
    assert eval_cmp["accuracy_improvement"] != "+3.2%"
    assert eval_cmp["status"] == "APPROVED"

    # Verify DataMateBlueprintOrchestrator end-to-end propagates agent's real evaluation_score
    orch = DataMateBlueprintOrchestrator(
        logs_dir=str(tmp_path / "orch_logs"),
        rag_db_path=str(tmp_path / "orch_rag.db"),
    )
    orch.rag.api_key = ""
    orch.agent.api_key = ""
    with patch.object(orch.researcher, "run", return_value="Detailed analytical report with verified findings."):
        pipeline_out = orch.run_end_to_end_pipeline("Compare regional churn rates")

    logged_df = pd.read_parquet(tmp_path / "orch_logs" / "traffic_logs.parquet")
    assert len(logged_df) == 1
    assert float(logged_df.iloc[0]["quality_score"]) == pipeline_out["evaluation_score"]
    assert 0.0 <= pipeline_out["evaluation_score"] <= 1.0


# ============================================================================
# 7 & 8. EXISTING NEMOTRON & 9-AGENT SWARM FUNCTIONALITY
# ============================================================================


def test_nim_microservice_client_and_swarm_preserved():
    """Verify NIMMicroserviceClient and SwarmOrchestrator remain intact and operational."""
    nim = NIMMicroserviceClient(endpoint_url="https://integrate.api.nvidia.com/v1")
    assert nim.endpoint_url == "https://integrate.api.nvidia.com/v1"
    assert not nim.is_local

    from backend.orchestration.swarm import SwarmOrchestrator

    swarm = SwarmOrchestrator()
    df = pd.DataFrame(
        {
            "revenue": [100.0, 250.0, 300.0, 450.0, 500.0],
            "cost": [20.0, 40.0, 60.0, 80.0, 100.0],
            "segment": ["A", "B", "A", "B", "A"],
        }
    )
    with patch.object(swarm.viz_specialist, "create_charts", return_value={}):
        res = swarm.run_full_stack(df_provided=df, goal="Which customers have the highest revenue?")
    assert res["is_descriptive"] is True
    assert "insights" in res
    assert "top_records" in res
