"""
Room 4 (Output & Reporting) - Room Orchestrator
Coordinates Agents 17 to 21:
- Agent 17: VisualizationAgent (chart rendering via matplotlib / VisualizationSpecialist)
- Agent 18: ReportGeneratorAgent (Markdown and PDF report generation via ExecutiveReportGenerator)
- Agent 19: ExecutiveSummaryAgent (5-bullet non-technical summary grounded in findings)
- Agent 20: DataStoryAgent (3-part narrative: What the Data Is -> What Changed -> What To Do)
- Agent 21: ExportAgent (CSV, XLSX, JSON, PDF delivery)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from backend.agents.room4_output.visualization_agent import VisualizationAgent
from backend.agents.room4_output.report_generator_agent import ReportGeneratorAgent
from backend.agents.room4_output.executive_summary_agent import ExecutiveSummaryAgent
from backend.agents.room4_output.data_story_agent import DataStoryAgent
from backend.agents.room4_output.export_agent import ExportAgent

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class DataOutputRoom:
    """
    Room 4: Output & Reporting Department Orchestrator.
    Transforms Room 3 analytical outputs and validated DataFrames into charts,
    structured reports (Markdown + PDF), executive summaries, data narratives,
    and exported artifacts.
    """

    def __init__(self, output_dir: Optional[Union[str, Path]] = None):
        base_dir = Path(output_dir) if output_dir is not None else (PROJECT_ROOT / "outputs")
        base_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = base_dir

        self.visualization_agent = VisualizationAgent(output_dir=base_dir / "charts")
        self.report_generator = ReportGeneratorAgent(output_dir=base_dir / "reports")
        self.executive_summary = ExecutiveSummaryAgent()
        self.data_story = DataStoryAgent()
        self.export_agent = ExportAgent(output_dir=base_dir / "exports")

    def execute(
        self,
        df: Optional[pd.DataFrame] = None,
        analysis_results: Optional[Dict[str, Any]] = None,
        findings: Optional[List[Dict[str, Any]]] = None,
        chart_spec: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
        target_col: Optional[str] = None,
        dataset_name: str = "DataMate_Dataset",
        export_formats: Optional[List[str]] = None,
        generate_pdf: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute the complete Room 4 Output & Reporting workflow.
        Compatible with direct findings/DataFrame inputs or Room 3 `DataAnalysisRoom.execute()` output.
        """
        analysis = analysis_results or {}
        resolved_findings = (
            findings
            or analysis.get("business_insights", {}).get("findings")
            or analysis.get("findings")
        )

        if (df is None or df.empty) and not resolved_findings:
            raise ValueError(
                "DataOutputRoom requires a non-empty DataFrame or analytical findings."
            )

        agents_executed: List[str] = []

        # 1. Visualizations (Agent 17) if DataFrame is provided
        viz_output = None
        charts_list: List[Dict[str, Any]] = []
        if isinstance(df, pd.DataFrame) and not df.empty:
            viz_res = self.visualization_agent.execute(
                df=df,
                chart_spec=chart_spec,
                target_col=target_col,
                output_dir=self.output_dir / "charts",
            )
            agents_executed.append(self.visualization_agent.name)
            viz_output = viz_res["output"]
            charts_list = viz_output.get("charts", [])

        # Fallback deterministic finding from DataFrame if Room 3 findings were not supplied
        if not resolved_findings and isinstance(df, pd.DataFrame) and not df.empty:
            resolved_findings = [
                {
                    "id": "finding_dataset_profile",
                    "title": "Dataset Profile Summary",
                    "statement": f"Dataset '{dataset_name}' contains {len(df)} rows and {len(df.columns)} columns.",
                    "impact_level": "Medium",
                    "recommended_action": "Proceed with targeted statistical and domain analysis.",
                    "evidence": {"rows": len(df), "columns": list(df.columns)},
                }
            ]

        metadata = {
            "dataset_name": dataset_name,
            "num_rows": len(df) if isinstance(df, pd.DataFrame) else analysis.get("num_rows", 0),
            "num_columns": len(df.columns) if isinstance(df, pd.DataFrame) else analysis.get("num_columns", 0),
            "dq_score": analysis.get("dq_score", 100.0),
            "target_column": target_col or "Unknown Target",
        }
        forecast_data = analysis.get("forecast")
        model_data = analysis.get("ml_model")

        # 2. Data Narrative Story (Agent 20)
        story_res = self.data_story.execute(
            findings=resolved_findings,
            metadata=metadata,
            forecast=forecast_data,
        )
        agents_executed.append(self.data_story.name)

        # 3. Structured Report Generation — Markdown & PDF (Agent 18)
        report_res = self.report_generator.execute(
            findings=resolved_findings,
            charts=charts_list,
            dataset_name=dataset_name,
            metadata=metadata,
            model_metrics=model_data,
            forecast=forecast_data,
            output_dir=self.output_dir / "reports",
            generate_pdf=generate_pdf,
        )
        agents_executed.append(self.report_generator.name)

        # 4. Five-Bullet Executive Summary (Agent 19)
        summary_res = self.executive_summary.execute(
            report=report_res["output"],
            metadata=metadata,
            forecast=forecast_data,
        )
        agents_executed.append(self.executive_summary.name)

        # 5. Multi-Format Export Delivery (Agent 21)
        exports_completed: Dict[str, str] = {}
        formats_to_run = export_formats if export_formats is not None else ["json", "csv"]
        export_payload = df if (isinstance(df, pd.DataFrame) and not df.empty) else resolved_findings

        for fmt in formats_to_run:
            exp_res = self.export_agent.execute(
                result=export_payload,
                export_format=fmt,
                file_path=self.output_dir / "exports" / f"{dataset_name}_export.{fmt.lower().lstrip('.')}",
            )
            exports_completed[fmt.lower().lstrip(".")] = exp_res["file_path"]
        if formats_to_run:
            agents_executed.append(self.export_agent.name)

        return {
            "status": "SUCCESS",
            "visualizations": viz_output,
            "report": report_res["output"],
            "executive_summary": summary_res["output"],
            "data_story": story_res["output"],
            "exports": exports_completed,
            "agents_executed": agents_executed,
        }


# Alias for naming consistency across rooms
OutputRoom = DataOutputRoom
