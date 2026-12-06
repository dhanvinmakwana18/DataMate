"""
Room 4 (Output & Reporting) - Agent 4.2 (Agent 18): Report Generator Agent
Wraps backend/reporting/generator.py (ExecutiveReportGenerator) and builds structured
analytical reports in both Markdown (.md) and PDF (.pdf) formats from Room 3 findings,
statistics, model metrics, forecasts, and Room 4 charts.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.reporting.generator import ExecutiveReportGenerator
from backend.reporting.models import ChartData, ModelMetric, ReportContext

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ReportGeneratorAgent(DataMateAgent):
    """
    Room 4: Report Generator Specialist (Agent 4.2 / Agent 18 in Master Plan).
    Synthesizes verified analytical findings and charts into Markdown and PDF reports.
    """

    def __init__(
        self,
        name: str = "ReportGeneratorAgent",
        role: str = "Report Generation Specialist",
        room: str = "Room 4 (Output)",
        output_dir: Optional[Union[str, Path]] = None,
    ):
        super().__init__(name=name, role=role, room=room)
        default_dir = PROJECT_ROOT / "outputs" / "reports"
        self.output_dir = Path(output_dir) if output_dir is not None else default_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._generator = ExecutiveReportGenerator(output_dir=self.output_dir)

    def _normalize_findings(self, findings: Any) -> List[Dict[str, Any]]:
        """Normalize findings input from list of dicts, strings, or BusinessInsightAgent output."""
        if isinstance(findings, dict) and "findings" in findings:
            findings = findings["findings"]
        if not isinstance(findings, list):
            return []

        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(findings):
            if isinstance(item, dict):
                normalized.append({
                    "id": str(item.get("id", f"finding_{idx + 1}")),
                    "title": str(item.get("title", f"Finding {idx + 1}")),
                    "statement": str(item.get("statement", item.get("summary", ""))),
                    "impact_level": str(item.get("impact_level", "Medium")),
                    "recommended_action": str(item.get("recommended_action", "")),
                    "evidence": item.get("evidence", {}),
                })
            elif isinstance(item, str) and item.strip():
                normalized.append({
                    "id": f"finding_{idx + 1}",
                    "title": f"Finding {idx + 1}",
                    "statement": item.strip(),
                    "impact_level": "Medium",
                    "recommended_action": "",
                    "evidence": {},
                })
        return normalized

    def _normalize_charts(self, charts: Any) -> List[ChartData]:
        """Convert chart list or path mapping into ReportContext ChartData objects."""
        chart_objs: List[ChartData] = []
        if isinstance(charts, dict):
            if "charts" in charts and isinstance(charts["charts"], list):
                charts = charts["charts"]
            else:
                for title, path_val in charts.items():
                    chart_objs.append(
                        ChartData(
                            title=str(title).replace("_", " ").title(),
                            path=str(path_val),
                            what_it_means=f"Visual representation of {title}.",
                            why_it_matters="Supports evidence-grounded inspection of dataset patterns.",
                        )
                    )
                return chart_objs

        if isinstance(charts, list):
            for idx, ch in enumerate(charts):
                if isinstance(ch, ChartData):
                    chart_objs.append(ch)
                elif isinstance(ch, dict) and ch.get("path"):
                    chart_objs.append(
                        ChartData(
                            title=str(ch.get("title") or ch.get("chart_type") or f"Chart {idx + 1}"),
                            path=str(ch["path"]),
                            what_it_means=str(
                                ch.get("what_it_means")
                                or f"Displays {ch.get('chart_type', 'chart')} for column '{ch.get('x', 'dataset')}'."
                            ),
                            why_it_matters=str(
                                ch.get("why_it_matters")
                                or "Provides visual confirmation of analytical findings."
                            ),
                        )
                    )
                elif isinstance(ch, (str, Path)):
                    chart_objs.append(
                        ChartData(
                            title=f"Chart {idx + 1}",
                            path=str(ch),
                        )
                    )
        return chart_objs

    def build_markdown(
        self,
        dataset_name: str,
        findings: List[Dict[str, Any]],
        charts: List[ChartData],
        metadata: Optional[Dict[str, Any]] = None,
        forecast: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Construct a deterministic, evidence-grounded Markdown report."""
        meta = metadata or {}
        lines: List[str] = [
            f"# DataMate Analytical Report: {dataset_name}",
            "",
            "## 1. Dataset Overview",
            f"- **Dataset:** {dataset_name}",
            f"- **Rows Analyzed:** {meta.get('num_rows', 'N/A')}",
            f"- **Columns Analyzed:** {meta.get('num_columns', 'N/A')}",
            f"- **Data Quality Score:** {meta.get('dq_score', 'N/A')}",
            "",
            "## 2. Key Findings & Evidence",
        ]

        if findings:
            for idx, f in enumerate(findings, start=1):
                lines.append(f"### {idx}. {f['title']} (Impact: {f['impact_level']})")
                lines.append(f"- **Finding:** {f['statement']}")
                if f.get("evidence"):
                    lines.append(f"- **Evidence:** `{f['evidence']}`")
                if f.get("recommended_action"):
                    lines.append(f"- **Recommended Action:** {f['recommended_action']}")
                lines.append("")
        else:
            lines.append("No analytical findings provided.")
            lines.append("")

        if forecast and isinstance(forecast, dict) and forecast.get("forecast"):
            lines.extend([
                "## 3. Time-Series Forecast",
                f"- **Selected Model:** {forecast.get('selected_model', 'baseline')}",
                f"- **Horizon:** {forecast.get('horizon', len(forecast.get('forecast', [])))} periods",
                f"- **Forecast Values:** {forecast.get('forecast')}",
                "",
            ])

        lines.append("## 4. Visualizations")
        if charts:
            for ch in charts:
                lines.append(f"- **{ch.title}:** `{ch.path}` — {ch.what_it_means}")
        else:
            lines.append("No charts attached.")

        lines.append("")
        return "\n".join(lines)

    def execute(
        self,
        findings: Any = None,
        charts: Any = None,
        dataset_name: str = "DataMate_Dataset",
        metadata: Optional[Dict[str, Any]] = None,
        model_metrics: Optional[Dict[str, Any]] = None,
        forecast: Optional[Dict[str, Any]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        generate_pdf: bool = True,
        task: str = "Build structured Markdown and PDF analytical report",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute report generation from findings and charts.
        """
        raw_findings = findings if findings is not None else kwargs.get("business_insights")
        norm_findings = self._normalize_findings(raw_findings)
        if not norm_findings:
            raise ValueError("ReportGeneratorAgent requires at least one finding in 'findings'.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"
        target_dir = Path(output_dir) if output_dir is not None else self.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        self._generator.output_dir = target_dir

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Generate report for '{dataset_name}' ({len(norm_findings)} findings)",
        )

        norm_charts = self._normalize_charts(charts)
        meta = metadata or {}

        markdown_content = self.build_markdown(
            dataset_name=dataset_name,
            findings=norm_findings,
            charts=norm_charts,
            metadata=meta,
            forecast=forecast,
        )

        safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in dataset_name).strip("_") or "report"
        md_path = target_dir / f"{safe_name}_report.md"
        md_path.write_text(markdown_content, encoding="utf-8")

        pdf_path_str: Optional[str] = None
        if generate_pdf:
            insight_statements = [
                f"[{f['impact_level']}] {f['title']}: {f['statement']}" for f in norm_findings
            ]
            next_steps = [
                f["recommended_action"] for f in norm_findings if f.get("recommended_action")
            ]

            models_tested: List[ModelMetric] = []
            best_model = "None"
            best_score = 0.0
            best_metric_name = "Score"
            task_type = str(meta.get("task_type", "Descriptive"))

            if isinstance(model_metrics, dict):
                m_inner = model_metrics.get("metrics", model_metrics)
                task_type = str(model_metrics.get("task_type") or m_inner.get("task_type") or task_type)
                best_model = str(model_metrics.get("model_name") or m_inner.get("model_name") or "BaselineModel")
                if "accuracy" in m_inner:
                    best_score = float(m_inner["accuracy"])
                    best_metric_name = "Accuracy"
                elif "r2_score" in m_inner:
                    best_score = float(m_inner["r2_score"])
                    best_metric_name = "R2"
                models_tested.append(
                    ModelMetric(
                        name=best_model,
                        cv_score=best_score,
                        test_score=best_score,
                        primary_metric_name=best_metric_name,
                    )
                )

            context = ReportContext(
                dataset_name=safe_name,
                task_type=task_type,
                target_column=str(meta.get("target_column", "Unknown Target")),
                num_rows=int(meta.get("num_rows", 0)),
                num_columns=int(meta.get("num_columns", 0)),
                dq_score=float(meta.get("dq_score", 100.0)),
                missing_values=int(meta.get("missing_values", 0)),
                models_tested=models_tested,
                best_model=best_model,
                best_test_score=best_score,
                best_metric_name=best_metric_name,
                insights=insight_statements,
                next_steps=next_steps or ["Review findings with domain stakeholders."],
                final_recommendation=(
                    next_steps[0] if next_steps else "Proceed with evidence-backed operational monitoring."
                ),
                charts=norm_charts,
            )
            pdf_target = target_dir / f"{safe_name}_report.pdf"
            pdf_path_str = self._generator.generate_pdf(context, str(pdf_target))

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        output_payload = {
            "status": "valid",
            "dataset_name": dataset_name,
            "markdown_path": str(md_path),
            "pdf_path": pdf_path_str,
            "report_path": pdf_path_str or str(md_path),
            "markdown_content": markdown_content,
            "findings_count": len(norm_findings),
            "charts_count": len(norm_charts),
            "findings": norm_findings,
        }

        log.status = "SUCCESS"
        log.output = f"Generated report at {output_payload['report_path']}"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output_payload,
            "report_path": output_payload["report_path"],
            "markdown_path": str(md_path),
            "pdf_path": pdf_path_str,
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
