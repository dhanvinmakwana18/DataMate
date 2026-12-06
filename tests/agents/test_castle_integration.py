"""Integration tests for the complete DataMate Castle orchestration layer."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict

import pandas as pd

from backend.agents import (
    CANONICAL_ROOM_ORDER,
    CASTLE_AGENTS_BY_ROOM,
    CastleOrchestrator,
    DataMateAgent,
    DataMateCastle,
    MultiCastleOrchestrator,
)


def _create_sales_csv(path: Path) -> Path:
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:03d}" for i in range(1, 25)],
            "date": pd.date_range("2025-01-01", periods=24, freq="D").astype(str),
            "recency_days": [5, 12, 40, 3, 18, 60] * 4,
            "frequency": [10, 6, 1, 14, 4, 1] * 4,
            "revenue": [500.0, 240.0, 45.0, 720.0, 160.0, 30.0] * 4,
            "churned": [0, 0, 1, 0, 0, 1] * 4,
        }
    )
    df.to_csv(path, index=False)
    return path


def test_castle_architecture_map_and_registries(tmp_path: Path) -> None:
    castle = DataMateCastle(
        output_dir=str(tmp_path / "reports"),
        storage_dir=str(tmp_path / "memory"),
    )
    arch = castle.get_architecture_map()

    assert arch["room_order"] == CANONICAL_ROOM_ORDER
    assert set(arch["rooms"].keys()) == set(CANONICAL_ROOM_ORDER)
    # 38 canonical agents (Agents 1-38) + FormatRouterAgent in Room 1 = 39 classes
    assert arch["total_registered_agents"] == 39

    for room_key, agent_classes in CASTLE_AGENTS_BY_ROOM.items():
        assert len(agent_classes) >= 4, f"Room {room_key} has fewer than 4 agents"
        for cls in agent_classes:
            assert issubclass(cls, DataMateAgent)


def test_castle_end_to_end_pipeline(tmp_path: Path) -> None:
    csv_path = _create_sales_csv(tmp_path / "sales_data.csv")
    castle = CastleOrchestrator(
        domain="sales",
        output_dir=str(tmp_path / "reports"),
        storage_dir=str(tmp_path / "memory"),
        enable_communication=True,
    )

    candidate_code = (
        "def compute_margin(revenue: float, cost: float) -> float:\n"
        "    return round(revenue - cost, 2)\n"
    )

    result = castle.execute(
        source=str(csv_path),
        query="Segment customers, forecast revenue, and predict churn",
        target_col="churned",
        task_type="classification",
        date_col="date",
        value_col="revenue",
        forecast_horizon=5,
        dataset_name="Sales_Castle_E2E",
        export_formats=["json"],
        generate_pdf=False,
        candidate_code=candidate_code,
        webhook_event={
            "event_type": "pipeline.completed",
            "source": "castle_test",
            "payload": {"dataset": "Sales_Castle_E2E"},
        },
    )

    assert result["status"] == "SUCCESS"
    assert isinstance(result["data"], pd.DataFrame)
    assert len(result["data"]) == 24
    assert len(result["agents_executed"]) >= 15

    expected_rooms = [
        "ingestion",
        "processing",
        "analysis",
        "domain",
        "output",
        "memory",
        "evolution",
        "communication",
    ]
    assert result["room_order"] == expected_rooms
    for room_key in expected_rooms:
        env = result["rooms"][room_key]
        assert env["room"] == room_key
        assert env["status"] == "SUCCESS", f"Room {room_key} failed: {env['error']}"
        assert isinstance(env["output"], dict)
        assert env["latency_ms"] >= 0.0


def test_castle_selective_room_execution(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "feature_a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "feature_b": [10.0, 20.0, 15.0, 25.0, 30.0, 35.0, 40.0, 45.0],
            "target": [0, 0, 0, 1, 1, 1, 1, 1],
        }
    )
    castle = DataMateCastle(
        output_dir=str(tmp_path / "reports"),
        storage_dir=str(tmp_path / "memory"),
    )

    result = castle.execute(
        df=df,
        rooms=["room2", "room3"],
        target_col="target",
        task_type="classification",
    )

    assert result["status"] == "SUCCESS"
    assert result["room_order"] == ["processing", "analysis"]
    assert set(result["rooms"].keys()) == {"processing", "analysis"}
    assert result["rooms"]["processing"]["status"] == "SUCCESS"
    assert result["rooms"]["analysis"]["status"] == "SUCCESS"
    assert "statistics" in result["rooms"]["analysis"]["output"]


def test_castle_dependency_failure_and_recovery_logging(tmp_path: Path) -> None:
    csv_path = _create_sales_csv(tmp_path / "sales_fail.csv")
    castle = DataMateCastle(
        domain="sales",
        output_dir=str(tmp_path / "reports"),
        storage_dir=str(tmp_path / "memory"),
    )

    # Enforce a schema contract requiring a non-existent column so Room 2 fails
    result = castle.execute(
        source=str(csv_path),
        query="Validate strict schema and log failure",
        schema_contract={"required_columns": ["non_existent_mandatory_column"]},
        target_agent="ValidationAgent",
    )

    assert result["status"] == "PARTIAL"
    assert result["rooms"]["ingestion"]["status"] == "SUCCESS"
    assert result["rooms"]["processing"]["status"] == "FAILED"

    # Data-dependent downstream rooms must be SKIPPED
    assert result["rooms"]["analysis"]["status"] == "SKIPPED"
    assert result["rooms"]["domain"]["status"] == "SKIPPED"
    assert result["rooms"]["output"]["status"] == "SKIPPED"

    # Independent learning/evolution rooms still execute to record & diagnose failure
    assert result["rooms"]["memory"]["status"] == "SUCCESS"
    assert result["rooms"]["evolution"]["status"] == "SUCCESS"
    evo_out = result["rooms"]["memory"]["output"]["evolution"]
    assert isinstance(evo_out, dict)
    assert len(evo_out.get("suggestions", [])) >= 1


def test_castle_room_timeout_handling(tmp_path: Path) -> None:
    castle = DataMateCastle(
        output_dir=str(tmp_path / "reports"),
        storage_dir=str(tmp_path / "memory"),
    )

    def _slow_ingest(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        time.sleep(0.25)
        return {"status": "SUCCESS", "data": pd.DataFrame({"x": [1, 2]})}

    castle.ingestion_room.execute = _slow_ingest  # type: ignore[method-assign]

    result = castle.execute(
        source="slow_source.csv",
        rooms=["ingestion", "processing"],
        room_timeout_seconds=0.05,
    )

    assert result["status"] == "FAILED"
    assert result["rooms"]["ingestion"]["status"] == "TIMEOUT"
    assert result["rooms"]["processing"]["status"] == "SKIPPED"


def test_multi_castle_orchestrator_domain_routing(tmp_path: Path) -> None:
    multi = MultiCastleOrchestrator(
        output_dir=str(tmp_path / "reports"),
        storage_dir=str(tmp_path / "memory"),
    )

    healthcare_df = pd.DataFrame(
        {
            "patient_id": [f"P{i:02d}" for i in range(1, 13)],
            "age": [65, 70, 45, 50, 80, 35] * 2,
            "severity_score": [8.5, 7.2, 2.1, 3.0, 9.1, 1.5] * 2,
            "treatment": ["Protocol_A", "Protocol_B", "Protocol_A"] * 4,
            "recovery_score": [82.0, 74.0, 91.0, 88.0, 69.0, 95.0] * 2,
            "readmitted": [1, 1, 0, 0, 1, 0] * 2,
        }
    )

    detected = multi.detect_domain(
        query="Analyze patient readmission and treatment efficacy",
        df=healthcare_df,
    )
    assert detected == "healthcare"

    res = multi.route_and_execute(
        df=healthcare_df,
        query="Analyze patient readmission and treatment efficacy",
        rooms=["processing", "domain"],
        target_col="readmitted",
    )
    assert res["routed_castle"] == "healthcare"
    assert res["status"] == "SUCCESS"
    assert res["rooms"]["domain"]["status"] == "SUCCESS"
    assert res["rooms"]["domain"]["output"]["domain"] == "healthcare"
