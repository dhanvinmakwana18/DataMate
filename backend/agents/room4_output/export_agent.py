"""
Room 4 (Output & Reporting) - Agent 4.5 (Agent 21): Export Agent
Single delivery point for exporting DataMate results (DataFrames or structured dictionaries)
to CSV, XLSX (guarded for openpyxl), JSON, or PDF (via ExecutiveReportGenerator).
Writes large tabular results in chunks to keep memory usage bounded.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.reporting.generator import ExecutiveReportGenerator
from backend.reporting.models import ReportContext

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ExportAgent(DataMateAgent):
    """
    Room 4: Export Specialist (Agent 4.5 / Agent 21 in Master Plan).
    Exports analytical results or DataFrames to CSV, XLSX, JSON, or PDF.
    """

    SUPPORTED_FORMATS = {"csv", "xlsx", "json", "pdf"}

    def __init__(
        self,
        name: str = "ExportAgent",
        role: str = "Multi-Format Export Specialist",
        room: str = "Room 4 (Output)",
        output_dir: Optional[Union[str, Path]] = None,
        chunk_size: int = 50000,
    ):
        super().__init__(name=name, role=role, room=room)
        default_dir = PROJECT_ROOT / "outputs" / "exports"
        self.output_dir = Path(output_dir) if output_dir is not None else default_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = max(100, int(chunk_size))

    def _to_dataframe(self, result: Any) -> pd.DataFrame:
        """Convert tabular result payload into a pandas DataFrame."""
        if isinstance(result, pd.DataFrame):
            return result
        if isinstance(result, list):
            if not result:
                raise ValueError("Cannot export an empty list.")
            return pd.DataFrame(result)
        if isinstance(result, dict):
            if "data" in result and isinstance(result["data"], pd.DataFrame):
                return result["data"]
            if "findings" in result and isinstance(result["findings"], list):
                return pd.DataFrame(result["findings"])
            return pd.DataFrame([result])
        raise ValueError(f"Unsupported result type for tabular export: {type(result).__name__}")

    def export_data(
        self,
        result: Any,
        export_format: str,
        file_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Write `result` to disk in the requested `export_format` ('csv', 'xlsx', 'json', 'pdf').
        """
        if result is None:
            raise ValueError("ExportAgent requires a non-null 'result' payload.")
        if isinstance(result, pd.DataFrame) and result.empty:
            raise ValueError("ExportAgent cannot export an empty DataFrame.")

        fmt = str(export_format or "").strip().lower().lstrip(".")
        if fmt not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported export format '{export_format}'. "
                f"Supported formats: {sorted(self.SUPPORTED_FORMATS)}"
            )

        ts = int(time.time() * 1000)
        if file_path is not None:
            out_path = Path(file_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_path = self.output_dir / f"export_{ts}.{fmt}"

        rows_exported = 0

        if fmt == "csv":
            df = self._to_dataframe(result)
            rows_exported = len(df)
            df.to_csv(out_path, index=False, chunksize=self.chunk_size)

        elif fmt == "xlsx":
            try:
                import openpyxl  # noqa: F401
            except ImportError:
                raise ImportError(
                    "openpyxl is not installed. It is optional. Install it only after approval."
                )
            df = self._to_dataframe(result)
            rows_exported = len(df)
            df.to_excel(out_path, index=False, engine="openpyxl")

        elif fmt == "json":
            if isinstance(result, pd.DataFrame):
                rows_exported = len(result)
                records = result.to_dict(orient="records")
                out_path.write_text(json.dumps(records, indent=2, default=str), encoding="utf-8")
            elif isinstance(result, (dict, list)):
                rows_exported = len(result) if isinstance(result, list) else 1
                out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            else:
                raise ValueError(f"Cannot export type {type(result).__name__} to JSON.")

        elif fmt == "pdf":
            generator = ExecutiveReportGenerator(output_dir=out_path.parent)
            if isinstance(result, ReportContext):
                context = result
                rows_exported = context.num_rows
            elif isinstance(result, pd.DataFrame):
                rows_exported = len(result)
                preview_cols = ", ".join(str(c) for c in result.columns[:8])
                context = ReportContext(
                    dataset_name=out_path.stem,
                    task_type="Tabular Export",
                    num_rows=len(result),
                    num_columns=len(result.columns),
                    dq_score=100.0,
                    insights=[f"Exported {len(result)} rows across columns: {preview_cols}."],
                    final_recommendation="Dataset exported successfully for downstream consumption.",
                )
            elif isinstance(result, dict):
                findings = result.get("findings", result.get("insights", []))
                insight_lines: List[str] = []
                for item in (findings if isinstance(findings, list) else []):
                    if isinstance(item, dict):
                        insight_lines.append(f"{item.get('title', 'Finding')}: {item.get('statement', '')}")
                    else:
                        insight_lines.append(str(item))
                if not insight_lines:
                    insight_lines = [f"{k}: {v}" for k, v in list(result.items())[:10]]
                rows_exported = len(insight_lines)
                context = ReportContext(
                    dataset_name=str(result.get("dataset_name", out_path.stem)),
                    task_type=str(result.get("task_type", "Analytical Summary")),
                    num_rows=int(result.get("num_rows", rows_exported)),
                    num_columns=int(result.get("num_columns", 0)),
                    dq_score=float(result.get("dq_score", 100.0)),
                    insights=insight_lines,
                    final_recommendation=str(
                        result.get("final_recommendation", "Exported analytical summary report.")
                    ),
                )
            else:
                raise ValueError(f"Unsupported result type for PDF export: {type(result).__name__}")

            generator.generate_pdf(context, str(out_path))

        return {
            "status": "valid",
            "format": fmt,
            "file_path": str(out_path),
            "file_size_bytes": out_path.stat().st_size if out_path.exists() else 0,
            "rows_exported": rows_exported,
        }

    def execute(
        self,
        result: Any = None,
        export_format: str = "csv",
        file_path: Optional[Union[str, Path]] = None,
        task: str = "Export analytical results to target file format",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute file export with standard DataMateAgent envelope.
        """
        payload = result if result is not None else kwargs.get("data")
        fmt = kwargs.get("format") or export_format

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Export result to format '{fmt}'",
        )

        export_info = self.export_data(
            result=payload,
            export_format=fmt,
            file_path=file_path,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = f"Exported {export_info['rows_exported']} record(s) to {export_info['file_path']}"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": export_info,
            "file_path": export_info["file_path"],
            "format": export_info["format"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
