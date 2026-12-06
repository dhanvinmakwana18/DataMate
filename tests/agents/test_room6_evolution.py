"""
Focused verification & integration test suite for Room 6 (Evolution & Creation | Agents 26-29).
"""

import pytest

from backend.agents.room6_evolution import (
    AGENTS,
    AgentCreatorAgent,
    TaskComplexityAgent,
    AgentOptimizerAgent,
    SafetyValidatorAgent,
    DataEvolutionRoom,
)


def test_agent_creator_agent_spec_only():
    """Verify Agent 26 produces a structured specification only, with no code generation or auto-deploy."""
    assert AGENTS == [
        AgentCreatorAgent,
        TaskComplexityAgent,
        AgentOptimizerAgent,
        SafetyValidatorAgent,
    ]

    creator = AgentCreatorAgent()
    res = creator.execute(
        request="Create a specialist agent that analyzes inventory turnover and stockout risk",
        domain="supply_chain",
    )
    assert res["status"] == "SUCCESS"
    assert res["output"]["status"] == "valid"
    assert res["output"]["spec_only"] is True
    assert res["output"]["auto_deploy"] is False
    assert res["output"]["human_review_required"] is True

    spec = res["output"]["agent_spec"]
    assert spec["proposed_agent_name"].endswith("Agent")
    assert spec["proposed_file_name"].endswith("_agent.py")
    assert spec["code_generated"] is False
    assert spec["review_status"] == "PENDING_HUMAN_REVIEW"

    with pytest.raises(ValueError):
        creator.execute(request="   ")


def test_task_complexity_agent_labels_and_reasons():
    """Verify Agent 27 classifies simple, medium, and complex tasks with reasons."""
    comp = TaskComplexityAgent()

    simple_res = comp.execute(task_description="Show row count and column names")
    assert simple_res["status"] == "SUCCESS"
    assert simple_res["output"]["label"] == "simple"
    assert simple_res["output"]["recommended_tier"] == "local_fast_model"
    assert len(simple_res["output"]["reason"]) > 0

    medium_res = comp.execute(
        task_description="Clean missing values and plot a correlation chart by category"
    )
    assert medium_res["output"]["label"] in ("medium", "complex")
    assert len(medium_res["output"]["reason"]) > 0

    complex_res = comp.execute(
        task_description=(
            "Run an end-to-end multi-step time-series forecast and isolation forest anomaly "
            "detection pipeline across joined customer churn tables and optimize hyperparameters"
        )
    )
    assert complex_res["output"]["label"] == "complex"
    assert complex_res["output"]["recommended_tier"] == "large_reasoning_model"

    with pytest.raises(ValueError):
        comp.execute(task_description="")


def test_agent_optimizer_agent_reviews_logs():
    """Verify Agent 28 reviews one agent's logs and Room 5 evidence without auto-applying changes."""
    optimizer = AgentOptimizerAgent()
    logs = [
        {
            "agent": "ForecasterAgent",
            "status": "ERROR",
            "error": "Missing timestamp column in input DataFrame",
            "latency_ms": 1820.0,
            "validated_correctness_score": 0.45,
        },
        {
            "agent": "ForecasterAgent",
            "status": "SUCCESS",
            "latency_ms": 1650.0,
            "validated_correctness_score": 0.62,
        },
    ]
    room5_suggestions = [
        {
            "target_agent": "ForecasterAgent",
            "failure_pattern": "Missing timestamp column",
            "occurrence_count": 2,
            "suggestion": "Validate datetime index before fitting time-series baseline.",
        }
    ]

    res = optimizer.execute(
        agent_logs=logs,
        target_agent="ForecasterAgent",
        evolution_suggestions=room5_suggestions,
    )
    assert res["status"] == "SUCCESS"
    assert res["output"]["target_agent"] == "ForecasterAgent"
    assert res["output"]["records_reviewed"] == 2
    assert res["output"]["auto_apply"] is False
    assert res["output"]["human_review_required"] is True
    assert res["output"]["suggestion_count"] >= 2
    assert all(s["auto_apply"] is False for s in res["output"]["suggestions"])

    with pytest.raises(ValueError):
        optimizer.execute(agent_logs=[])


def test_safety_validator_agent_ast_checks():
    """Verify Agent 29 blocks shell calls, unapproved network, and writes outside outputs/."""
    validator = SafetyValidatorAgent()

    # 1. Safe analytical code writing strictly inside outputs/
    safe_code = (
        "def compute_metrics(df):\n"
        "    summary = df.describe()\n"
        "    summary.to_csv('outputs/summary_metrics.csv')\n"
        "    return {'rows': len(df)}\n"
    )
    safe_res = validator.execute(code=safe_code)
    assert safe_res["status"] == "SUCCESS"
    assert safe_res["output"]["status"] == "valid"
    assert safe_res["output"]["passed"] is True

    # 2. Block shell/system calls
    shell_code = "import subprocess\nsubprocess.run(['dir'])\n"
    shell_res = validator.execute(code=shell_code)
    assert shell_res["output"]["status"] == "invalid"
    assert shell_res["output"]["passed"] is False
    assert any("subprocess" in r for r in shell_res["output"]["reasons"])

    # 3. Block unapproved network call, allow explicit allowlisted domain
    net_code = (
        "import urllib.request\n"
        "urllib.request.urlopen('https://api.trusted.example.org/data.csv')\n"
    )
    blocked_net = validator.execute(code=net_code)
    assert blocked_net["output"]["passed"] is False

    allowed_net = validator.execute(
        code=net_code,
        allowed_domains=["trusted.example.org"],
    )
    assert allowed_net["output"]["passed"] is True

    # 4. Block file writes outside outputs/
    outside_write_code = "with open('../outside.txt', 'w') as f:\n    f.write('bad')\n"
    write_res = validator.execute(code=outside_write_code)
    assert write_res["output"]["status"] == "invalid"
    assert write_res["output"]["passed"] is False
    assert any("outputs/" in r for r in write_res["output"]["reasons"])

    with pytest.raises(ValueError):
        validator.execute(code="   ")


def test_data_evolution_room_integration():
    """Verify end-to-end DataEvolutionRoom coordination across Agents 26 to 29."""
    room = DataEvolutionRoom()
    result = room.execute(
        request="Create a multi-step anomaly and churn risk scoring specialist agent",
        domain="sales",
        agent_logs=[
            {
                "agent": "AnomalyDetectorAgent",
                "status": "SUCCESS",
                "latency_ms": 240.0,
                "validated_correctness_score": 0.91,
            }
        ],
        target_agent="AnomalyDetectorAgent",
        candidate_code=(
            "def score_risk(df):\n"
            "    df.to_parquet('outputs/churn_scores.parquet')\n"
            "    return len(df)\n"
        ),
    )

    assert result["status"] == "SUCCESS"
    assert result["auto_deploy"] is False
    assert result["human_review_required"] is True
    assert len(result["agents_executed"]) == 4
    assert result["complexity"]["label"] == "complex"
    assert result["agent_spec"]["spec_only"] is True
    assert result["optimization"]["target_agent"] == "AnomalyDetectorAgent"
    assert result["safety_validation"]["passed"] is True
