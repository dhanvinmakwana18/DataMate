"""Task Execution Lifecycle, Scope Control, and Verification Gate Engine.

Implements the 8-stage execution lifecycle:
  UNDERSTAND -> PLAN -> ENVIRONMENT_CHECK -> RESOURCE_CHECK ->
  RESOURCE_ACQUISITION -> EXECUTION -> RESULT_VALIDATION -> COMPLETION

Enforces scope control (EDA vs modeling), stage-level verification checks,
partial failure recovery without restarting completed stages, and a strict
completion gate before a task can enter COMPLETED.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import inspect
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional
import uuid

from backend.core.cmapss_eda import detect_subset_from_query, run_cmapss_eda
from backend.core.dataset_cache import DatasetLookupResult, PersistentDatasetCache
from backend.core.environment import EnvironmentInfo, detect_environment, redact_secrets


class TaskStage(str, Enum):
    UNDERSTAND = "UNDERSTAND"
    PLAN = "PLAN"
    ENVIRONMENT_CHECK = "ENVIRONMENT_CHECK"
    RESOURCE_CHECK = "RESOURCE_CHECK"
    RESOURCE_ACQUISITION = "RESOURCE_ACQUISITION"
    EXECUTION = "EXECUTION"
    RESULT_VALIDATION = "RESULT_VALIDATION"
    COMPLETION = "COMPLETION"


STAGE_ORDER: List[TaskStage] = [
    TaskStage.UNDERSTAND,
    TaskStage.PLAN,
    TaskStage.ENVIRONMENT_CHECK,
    TaskStage.RESOURCE_CHECK,
    TaskStage.RESOURCE_ACQUISITION,
    TaskStage.EXECUTION,
    TaskStage.RESULT_VALIDATION,
    TaskStage.COMPLETION,
]


def _wants_eda(query: str) -> bool:
    q = (query or "").lower()
    return any(
        kw in q
        for kw in (
            "eda",
            "exploratory",
            "analyze",
            "analyse",
            "analysis",
            "inspect",
            "profile",
            "sample",
            "visualiz",
            "chart",
            "statistic",
        )
    )


def _wants_modeling(query: str) -> bool:
    q = (query or "").lower()
    return any(
        kw in q
        for kw in (
            "train model",
            "build model",
            "predict rul",
            "rul model",
            "regression",
            "random forest",
            "xgboost",
            "neural network",
            "feature engineering",
            "deploy",
        )
    )


def detect_dataset_intent(query: str) -> bool:
    """Returns True when prompt asks to download, inspect, or analyze a dataset."""
    q = (query or "").lower()
    has_ds = any(
        kw in q
        for kw in (
            "kaggle",
            "nasa-cmaps",
            "cmapss",
            "cmaps",
            "fd001",
            "fd002",
            "fd003",
            "fd004",
            "dataset",
            ".csv",
            ".txt",
        )
    )
    return has_ds and (
        "download" in q or "get " in q or "fetch" in q or _wants_eda(q)
    )


def _detect_analysis_mode(query: str) -> str:
    q = (query or "").lower()
    if "correlation" in q and "exploratory" not in q and "full eda" not in q:
        return "correlations"
    if (
        any(kw in q for kw in ("descriptive stat", "calculate descriptive", "summary stat"))
        and "exploratory" not in q
        and "eda" not in q
    ):
        return "descriptive_stats"
    return "full"


@dataclass
class TaskExecutionState:
    task_id: str
    query: str
    scope: str
    requires_analysis: bool
    allow_modeling: bool
    dataset_query: str
    subset: str
    workspace_dir: str
    analysis_mode: str = "full"
    status: str = "RUNNING"
    current_stage: str = TaskStage.UNDERSTAND.value
    completed_stages: List[str] = field(default_factory=list)
    failed_stage: Optional[str] = None
    error: Optional[str] = None
    environment: Dict[str, Any] = field(default_factory=dict)
    dataset_lookup: Dict[str, Any] = field(default_factory=dict)
    verifications: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def mark_stage_complete(self, stage: TaskStage, evidence: Optional[Dict[str, Any]] = None) -> None:
        if stage.value not in self.completed_stages:
            self.completed_stages.append(stage.value)
        if evidence is not None:
            self.verifications[stage.value] = {"verified": True, **evidence}
        if self.failed_stage == stage.value:
            self.failed_stage = None
            self.error = None
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def mark_stage_failed(self, stage: TaskStage, error_msg: str) -> None:
        self.failed_stage = stage.value
        self.error = redact_secrets(error_msg)
        self.status = "FAILED"
        self.verifications[stage.value] = {"verified": False, "error": self.error}
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def save(self) -> Path:
        ws = Path(self.workspace_dir)
        ws.mkdir(parents=True, exist_ok=True)
        path = ws / "task_state.json"
        tmp = ws / "task_state.json.tmp"
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, workspace_dir: Path) -> "TaskExecutionState":
        path = Path(workspace_dir) / "task_state.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


class CompletionGateError(RuntimeError):
    """Raised when a task attempts to complete without verified outputs."""


def validate_completion_gate(state: TaskExecutionState) -> None:
    """Enforces strict verification before transitioning to COMPLETED."""
    required_prior = [s.value for s in STAGE_ORDER if s != TaskStage.COMPLETION]
    missing_stages = [s for s in required_prior if s not in state.completed_stages]
    if missing_stages:
        raise CompletionGateError(
            f"Completion gate blocked: incomplete lifecycle stage(s): {', '.join(missing_stages)}"
        )

    ds_verified = state.verifications.get(TaskStage.RESOURCE_ACQUISITION.value, {}).get("verified")
    if not ds_verified:
        raise CompletionGateError("Completion gate blocked: dataset resource acquisition not verified.")

    if state.requires_analysis:
        exec_ver = state.verifications.get(TaskStage.EXECUTION.value, {})
        if not exec_ver.get("verified"):
            raise CompletionGateError("Completion gate blocked: analysis execution not verified.")

        report_path = state.outputs.get("report_path")
        summary_path = state.outputs.get("summary_json_path")
        charts = state.outputs.get("charts", [])
        if not report_path or not Path(report_path).is_file() or Path(report_path).stat().st_size <= 0:
            raise CompletionGateError("Completion gate blocked: EDA report missing or empty.")
        if not summary_path or not Path(summary_path).is_file() or Path(summary_path).stat().st_size <= 0:
            raise CompletionGateError("Completion gate blocked: EDA summary JSON missing or empty.")
        if state.analysis_mode != "descriptive_stats" and not charts:
            raise CompletionGateError("Completion gate blocked: no exploratory visualization files verified.")
        for cp in charts:
            cpath = Path(cp)
            if not cpath.is_file() or cpath.stat().st_size <= 0:
                raise CompletionGateError(f"Completion gate blocked: visualization missing or empty: {cp}")


class TaskExecutionEngine:
    """Orchestrates end-to-end verified dataset tasks using Environment + PersistentDatasetCache."""

    def __init__(
        self,
        cache: Optional[PersistentDatasetCache] = None,
        env_info: Optional[EnvironmentInfo] = None,
        analysis_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    ):
        self.cache = cache or PersistentDatasetCache()
        self.env_info = env_info or detect_environment()
        self.analysis_runner = analysis_runner or run_cmapss_eda

    def run_dataset_task(
        self,
        query: str,
        dataset_query: Optional[str] = None,
        subset: Optional[str] = None,
        workspace_dir: Optional[Path] = None,
        allow_modeling: Optional[bool] = None,
        existing_state: Optional[TaskExecutionState] = None,
    ) -> TaskExecutionState:
        """Executes or resumes an 8-stage verified dataset workflow."""
        if existing_state is not None:
            state = existing_state
            state.status = "RUNNING"
        else:
            task_id = f"task_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            ws = Path(workspace_dir).resolve() if workspace_dir else self.cache.create_workspace(task_id)
            q_lower = (query or "").lower()
            requires_analysis = _wants_eda(query) or "fd00" in q_lower
            if "list" in q_lower and "file" in q_lower and not _wants_eda(query):
                requires_analysis = False
            modeling_allowed = bool(allow_modeling) if allow_modeling is not None else _wants_modeling(query)
            detected_subset = (subset or detect_subset_from_query(query, default="FD001")).upper()
            analysis_mode = _detect_analysis_mode(query) if requires_analysis else "resource_only"
            state = TaskExecutionState(
                task_id=task_id,
                query=query,
                scope="modeling" if modeling_allowed else ("eda" if requires_analysis else "resource_only"),
                requires_analysis=requires_analysis,
                allow_modeling=modeling_allowed,
                dataset_query=dataset_query or query,
                subset=detected_subset,
                workspace_dir=str(ws),
                analysis_mode=analysis_mode,
            )
            state.save()

        lookup_result: Optional[DatasetLookupResult] = None
        eda_result: Optional[Dict[str, Any]] = None

        try:
            # Stage 1: UNDERSTAND
            if TaskStage.UNDERSTAND.value not in state.completed_stages:
                state.current_stage = TaskStage.UNDERSTAND.value
                ref = self.cache.normalize_reference(state.dataset_query)
                state.mark_stage_complete(
                    TaskStage.UNDERSTAND,
                    {
                        "source": ref.source,
                        "dataset_id": ref.dataset_id,
                        "subset": state.subset,
                        "scope": state.scope,
                        "requires_analysis": state.requires_analysis,
                    },
                )
                state.save()

            # Stage 2: PLAN
            if TaskStage.PLAN.value not in state.completed_stages:
                state.current_stage = TaskStage.PLAN.value
                plan_steps = [
                    "Check runtime environment and active shell",
                    "Inspect persistent dataset cache before any network download",
                    "Acquire or reuse verified dataset",
                ]
                if state.requires_analysis:
                    plan_steps.extend(
                        [
                            f"Inspect contents, read documentation, and load {state.subset}",
                            "Compute descriptive statistics, missing/duplicate checks, sensor & cycle distributions",
                            "Generate exploratory charts and write EDA report inside task workspace",
                        ]
                    )
                if not state.allow_modeling:
                    plan_steps.append("Scope lock: skip RUL model training/prediction (EDA only)")
                state.mark_stage_complete(TaskStage.PLAN, {"steps": plan_steps})
                state.save()

            # Stage 3: ENVIRONMENT_CHECK
            if TaskStage.ENVIRONMENT_CHECK.value not in state.completed_stages:
                state.current_stage = TaskStage.ENVIRONMENT_CHECK.value
                env_dict = self.env_info.to_dict()
                state.environment = env_dict
                state.mark_stage_complete(
                    TaskStage.ENVIRONMENT_CHECK,
                    {
                        "os": env_dict["os_name"],
                        "shell": env_dict["active_shell"],
                        "python": env_dict["python_executable"],
                        "kaggle_cli_available": env_dict["kaggle_cli_available"],
                    },
                )
                state.save()

            # Stage 4: RESOURCE_CHECK
            if TaskStage.RESOURCE_CHECK.value not in state.completed_stages:
                state.current_stage = TaskStage.RESOURCE_CHECK.value
                inspection = self.cache.inspect_dataset(state.dataset_query)
                state.dataset_lookup = {
                    "dataset_id": inspection.ref.dataset_id,
                    "source": inspection.ref.source,
                    "state_before": inspection.state.value,
                    "cache_dir": str(inspection.cache_dir),
                    "local_path": str(inspection.local_path),
                    "download_required": inspection.download_required,
                }
                state.mark_stage_complete(TaskStage.RESOURCE_CHECK, state.dataset_lookup)
                state.save()

            # Stage 5: RESOURCE_ACQUISITION
            if TaskStage.RESOURCE_ACQUISITION.value not in state.completed_stages:
                state.current_stage = TaskStage.RESOURCE_ACQUISITION.value
                lookup_result = self.cache.resolve_or_acquire(
                    state.dataset_query,
                    env_info=self.env_info,
                )
                manifest = lookup_result.manifest or {}
                if not manifest.get("integrity_verified"):
                    raise RuntimeError("Dataset integrity check failed after acquisition.")
                state.dataset_lookup.update(
                    {
                        "state_after": lookup_result.state.value,
                        "local_path": str(lookup_result.local_path),
                        "manifest_path": str(lookup_result.manifest_path),
                        "file_count": manifest.get("file_count", 0),
                        "total_size_bytes": manifest.get("total_size_bytes", 0),
                        "download_required": lookup_result.download_required,
                        "reused": lookup_result.reused,
                    }
                )
                state.outputs["dataset_local_path"] = str(lookup_result.local_path)
                state.outputs["manifest_path"] = str(lookup_result.manifest_path)
                state.outputs["dataset_reused"] = bool(lookup_result.reused)
                state.mark_stage_complete(
                    TaskStage.RESOURCE_ACQUISITION,
                    {
                        "local_path": str(lookup_result.local_path),
                        "file_count": manifest.get("file_count", 0),
                        "total_size_bytes": manifest.get("total_size_bytes", 0),
                        "reused": lookup_result.reused,
                        "download_required": lookup_result.download_required,
                    },
                )
                state.save()

            # Stage 6: EXECUTION
            if TaskStage.EXECUTION.value not in state.completed_stages:
                state.current_stage = TaskStage.EXECUTION.value
                dataset_path = Path(state.outputs["dataset_local_path"])
                if state.requires_analysis:
                    sig = inspect.signature(self.analysis_runner)
                    run_kwargs: Dict[str, Any] = {
                        "dataset_dir": dataset_path,
                        "workspace_dir": Path(state.workspace_dir),
                        "subset": state.subset,
                        "allow_modeling": state.allow_modeling,
                    }
                    if "analysis_mode" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        run_kwargs["analysis_mode"] = state.analysis_mode
                    eda_result = self.analysis_runner(**run_kwargs)
                    state.outputs.update(
                        {
                            "subset": eda_result.get("subset", state.subset),
                            "analysis_mode": eda_result.get("analysis_mode", state.analysis_mode),
                            "train_shape": eda_result.get("structure", {}).get("train_shape"),
                            "test_shape": eda_result.get("structure", {}).get("test_shape"),
                            "trajectories": eda_result.get("trajectories"),
                            "quality": eda_result.get("quality"),
                            "sensors": eda_result.get("sensors"),
                            "charts": eda_result.get("charts", []),
                            "report_path": eda_result.get("report_path"),
                            "summary_json_path": eda_result.get("summary_json_path"),
                            "modeling_executed": eda_result.get("modeling_executed", False),
                        }
                    )
                    state.mark_stage_complete(
                        TaskStage.EXECUTION,
                        {
                            "subset": state.subset,
                            "analysis_mode": state.analysis_mode,
                            "train_shape": state.outputs.get("train_shape"),
                            "charts_generated": len(state.outputs.get("charts", [])),
                            "modeling_executed": state.outputs.get("modeling_executed", False),
                        },
                    )
                else:
                    # Download/inspection-only scope explicitly confirmed
                    state.mark_stage_complete(
                        TaskStage.EXECUTION,
                        {"mode": "resource_only", "dataset_local_path": str(dataset_path)},
                    )
                state.save()

            # Stage 7: RESULT_VALIDATION
            if TaskStage.RESULT_VALIDATION.value not in state.completed_stages:
                state.current_stage = TaskStage.RESULT_VALIDATION.value
                checks: Dict[str, Any] = {}
                ds_path = Path(state.outputs["dataset_local_path"])
                if not ds_path.exists():
                    raise RuntimeError(f"Verified dataset path missing: {ds_path}")
                checks["dataset_exists"] = True

                if state.requires_analysis:
                    rp = Path(state.outputs["report_path"])
                    sp = Path(state.outputs["summary_json_path"])
                    report_text = rp.read_text(encoding="utf-8")
                    summary_data = json.loads(sp.read_text(encoding="utf-8"))
                    charts_list = state.outputs.get("charts", [])
                    charts_verified = [
                        {"path": cp, "size_bytes": Path(cp).stat().st_size}
                        for cp in charts_list
                        if Path(cp).is_file() and Path(cp).stat().st_size > 0
                    ]
                    if len(charts_verified) != len(charts_list) or (
                        state.analysis_mode != "descriptive_stats" and not charts_verified
                    ):
                        raise RuntimeError("One or more EDA charts failed validation.")
                    if "Scope Control" not in report_text or summary_data.get("modeling_executed"):
                        if not state.allow_modeling:
                            raise RuntimeError("Scope control violation: modeling executed during EDA task.")
                    checks.update(
                        {
                            "report_bytes": rp.stat().st_size,
                            "summary_bytes": sp.stat().st_size,
                            "charts_verified": len(charts_verified),
                        }
                    )

                state.mark_stage_complete(TaskStage.RESULT_VALIDATION, checks)
                state.save()

            # Stage 8: COMPLETION (Strict Gate)
            state.current_stage = TaskStage.COMPLETION.value
            validate_completion_gate(state)
            state.mark_stage_complete(TaskStage.COMPLETION, {"gate": "passed"})
            state.status = "COMPLETED"
            state.save()
            return state

        except Exception as exc:
            failed = TaskStage(state.current_stage)
            state.mark_stage_failed(failed, str(exc))
            state.save()
            return state

    def resume_task(self, workspace_dir: Path) -> TaskExecutionState:
        """Resumes a previously failed or interrupted task from its last failed stage."""
        state = TaskExecutionState.load(workspace_dir)
        return self.run_dataset_task(
            query=state.query,
            dataset_query=state.dataset_query,
            subset=state.subset,
            workspace_dir=workspace_dir,
            allow_modeling=state.allow_modeling,
            existing_state=state,
        )

    def format_execution_report(self, state: TaskExecutionState) -> str:
        """Formats Phase 6 UX status blocks strictly from verified TaskExecutionState outputs."""
        env_block = self.env_info.format_ux_block()

        ds = state.dataset_lookup
        reused = state.outputs.get("dataset_reused", ds.get("reused", False))
        dl_req = ds.get("download_required", False)
        ds_block = "\n".join(
            [
                "[DATASET]",
                f"Dataset: {ds.get('dataset_id', state.dataset_query)}",
                f"Cache status: {'FOUND' if reused else 'DOWNLOADED'}",
                f"Integrity: {'VERIFIED' if state.verifications.get('RESOURCE_ACQUISITION', {}).get('verified') else 'UNVERIFIED'}",
                f"Download required: {'YES' if dl_req else 'NO'}",
                "Using existing dataset." if reused else f"Saved to {ds.get('local_path')}.",
            ]
        )

        exec_ok = state.verifications.get("EXECUTION", {}).get("verified", False)
        val_ok = state.verifications.get("RESULT_VALIDATION", {}).get("verified", False)
        subset = state.subset

        if state.status == "FAILED":
            analysis_block = "\n".join(
                [
                    "[ANALYSIS]",
                    f"Status: FAILED at stage {state.failed_stage}",
                    f"Error: {state.error}",
                ]
            )
            out_block = "\n".join(
                [
                    "[OUTPUT]",
                    "Task status: FAILED",
                    f"Workspace: {state.workspace_dir}",
                ]
            )
            return "\n\n".join([env_block, ds_block, analysis_block, out_block])

        if state.requires_analysis:
            charts = state.outputs.get("charts", [])
            analysis_block = "\n".join(
                [
                    "[ANALYSIS]",
                    f"Dataset inspection: {'COMPLETE' if val_ok else 'PENDING'}",
                    f"{subset} loading: {'COMPLETE' if exec_ok else 'PENDING'} (shape={state.outputs.get('train_shape')})",
                    f"Statistical analysis: {'COMPLETE' if exec_ok else 'PENDING'}",
                    f"Missing-value analysis: {'COMPLETE' if exec_ok else 'PENDING'}",
                    f"Visualizations: {'COMPLETE' if charts else 'NONE'} ({len(charts)} chart(s))",
                ]
            )
            out_block = "\n".join(
                [
                    "[OUTPUT]",
                    f"EDA report: GENERATED ({state.outputs.get('report_path')})",
                    f"Charts: GENERATED ({len(charts)} file(s))",
                    f"Dataset reused: {'YES' if reused else 'NO'}",
                    f"Task status: {state.status}",
                ]
            )
        else:
            analysis_block = "\n".join(
                [
                    "[ANALYSIS]",
                    "Dataset inspection: COMPLETE (resource acquisition scope)",
                ]
            )
            out_block = "\n".join(
                [
                    "[OUTPUT]",
                    f"Dataset path: {state.outputs.get('dataset_local_path')}",
                    f"Dataset reused: {'YES' if reused else 'NO'}",
                    f"Task status: {state.status}",
                ]
            )

        return "\n\n".join([env_block, ds_block, analysis_block, out_block])
