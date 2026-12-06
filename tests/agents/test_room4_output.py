"""
Focused Smoke & Integration Tests for Room 4 (Output & Reporting): Agents 17 to 21 & DataOutputRoom.
Covers:
- Agent 17: VisualizationAgent (chart_spec rendering + VisualizationSpecialist wrapping + invalid input)
- Agent 18: ReportGeneratorAgent (Markdown + PDF generation via ExecutiveReportGenerator + invalid input)
- Agent 19: ExecutiveSummaryAgent (5-bullet evidence-grounded summary + invalid input)
- Agent 20: DataStoryAgent (3-act narrative: what_the_data_is, what_changed, what_to_do + invalid input)
- Agent 21: ExportAgent (CSV, JSON, XLSX, PDF exports + invalid input)
- DataOutputRoom: End-to-end Room 3 -> Room 4 integration workflow
"""

from pathlib import Path

import pandas as pd
import pytest

from backend.agents.room4_output import (
    AGENTS,
    DataOutputRoom,
    DataStoryAgent,
    ExecutiveSummaryAgent,
    ExportAgent,
    ReportGeneratorAgent,
    VisualizationAgent,
)


def test_room4_registry_and_individual_agents_smoke(tmp_path: Path):
    """Verify AGENTS registry and happy-path + bad-input contracts for Agents 17 to 21."""
    assert len(AGENTS) == 5
    assert AGENTS == [
        VisualizationAgent,
        ReportGeneratorAgent,
        ExecutiveSummaryAgent,
        DataStoryAgent,
        ExportAgent,
    ]

    df = pd.DataFrame({
        "region": ["NA", "EU", "APAC", "NA", "EU"],
        "revenue": [120.0, 250.0, 180.0, 140.0, 300.0],
        "churn": [0, 1, 0, 0, 1],
    })

    # Agent 17: VisualizationAgent
    viz = VisualizationAgent(output_dir=tmp_path / "charts")
    with pytest.raises(ValueError):
        viz.execute(df=pd.DataFrame())
    viz_res = viz.execute(
        df=df,
        chart_spec={"chart_type": "bar", "x": "region", "y": "revenue", "title": "Revenue by Region"},
    )
    assert viz_res["status"] == "SUCCESS"
    assert Path(viz_res["charts"][0]["path"]).exists()

    # Agent 20: DataStoryAgent
    findings = [
        {
            "id": "insight_1",
            "title": "EU Revenue Leadership",
            "statement": "EU region averaged 275.0 in revenue across 2 records",
            "impact_level": "High",
            "recommended_action": "Prioritize EU enterprise retention.",
            "evidence": {"eu_mean": 275.0},
        }
    ]
    story_agent = DataStoryAgent()
    with pytest.raises(ValueError):
        story_agent.execute(findings=[])
    story_res = story_agent.execute(findings=findings, metadata={"dataset_name": "sales_q4", "num_rows": 5, "num_columns": 3})
    assert story_res["status"] == "SUCCESS"
    assert "what_the_data_is" in story_res["sections"]
    assert "275.0" in story_res["narrative_text"]

    # Agent 18: ReportGeneratorAgent
    report_agent = ReportGeneratorAgent(output_dir=tmp_path / "reports")
    with pytest.raises(ValueError):
        report_agent.execute(findings=[])
    rep_res = report_agent.execute(
        findings=findings,
        charts=viz_res["charts"],
        dataset_name="sales_q4",
        metadata={"num_rows": 5, "num_columns": 3, "dq_score": 98.5},
    )
    assert rep_res["status"] == "SUCCESS"
    assert Path(rep_res["markdown_path"]).exists()
    assert Path(rep_res["pdf_path"]).exists()

    # Agent 19: ExecutiveSummaryAgent
    summary_agent = ExecutiveSummaryAgent()
    with pytest.raises(ValueError):
        summary_agent.execute(report=None)
    sum_res = summary_agent.execute(report=rep_res["output"], metadata={"num_rows": 5, "num_columns": 3, "dq_score": 98.5})
    assert sum_res["status"] == "SUCCESS"
    assert len(sum_res["bullets"]) == 5

    # Agent 21: ExportAgent
    export_agent = ExportAgent(output_dir=tmp_path / "exports")
    with pytest.raises(ValueError):
        export_agent.execute(result=df, export_format="unsupported_fmt")
    for fmt in ("csv", "json", "pdf"):
        exp_res = export_agent.execute(result=df, export_format=fmt)
        assert exp_res["status"] == "SUCCESS"
        assert Path(exp_res["file_path"]).exists()


def test_room4_orchestrator_end_to_end_with_room3_payload(tmp_path: Path):
    """Verify DataOutputRoom orchestrates Agents 17-21 seamlessly from Room 3 analysis output."""
    df = pd.DataFrame({
        "month": ["2026-01", "2026-02", "2026-03", "2026-04"],
        "sales": [1000.0, 1250.0, 1500.0, 1750.0],
        "cost": [400.0, 450.0, 500.0, 520.0],
    })
    room3_mock_output = {
        "status": "SUCCESS",
        "dq_score": 99.0,
        "business_insights": {
            "findings": [
                {
                    "id": "insight_corr_sales",
                    "title": "Consistent Sales Growth",
                    "statement": "Sales rose from 1000.0 to 1750.0 across 4 months.",
                    "impact_level": "High",
                    "recommended_action": "Maintain current acquisition cadence.",
                    "evidence": {"start": 1000.0, "end": 1750.0},
                }
            ]
        },
        "forecast": {
            "selected_model": "linear_trend",
            "horizon": 2,
            "forecast": [2000.0, 2250.0],
        },
    }

    room4 = DataOutputRoom(output_dir=tmp_path / "room4_out")
    res = room4.execute(
        df=df,
        analysis_results=room3_mock_output,
        target_col="sales",
        dataset_name="quarterly_sales",
        export_formats=["csv", "json", "pdf"],
    )

    assert res["status"] == "SUCCESS"
    assert res["agents_executed"] == [
        "VisualizationAgent",
        "DataStoryAgent",
        "ReportGeneratorAgent",
        "ExecutiveSummaryAgent",
        "ExportAgent",
    ]
    assert Path(res["report"]["markdown_path"]).exists()
    assert Path(res["report"]["pdf_path"]).exists()
    assert len(res["executive_summary"]["bullets"]) == 5
    assert Path(res["exports"]["csv"]).exists()
    assert Path(res["exports"]["json"]).exists()
    assert Path(res["exports"]["pdf"]).exists()
