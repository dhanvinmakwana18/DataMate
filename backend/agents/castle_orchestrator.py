"""DataMate Castle Central Integration & Orchestration Layer.

Connects Rooms 1-7 and the Domain Pavilion through their canonical room
orchestrators with standardized room execution envelopes, dependency-aware
workflows, selective room execution, timeout/error isolation, and multi-domain
routing while preserving the 9-Agent Swarm and MCP Brain.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Union

import pandas as pd

from backend.agents.domain_pavilion import AGENTS as DOMAIN_PAVILION_AGENTS, DomainPavilion
from backend.agents.room1_ingestion import AGENTS as ROOM1_AGENTS, DataIngestionRoom
from backend.agents.room2_processing import AGENTS as ROOM2_AGENTS, DataProcessingRoom
from backend.agents.room3_analysis import AGENTS as ROOM3_AGENTS, DataAnalysisRoom
from backend.agents.room4_output import AGENTS as ROOM4_AGENTS, DataOutputRoom
from backend.agents.room5_memory import AGENTS as ROOM5_AGENTS, DataMemoryRoom
from backend.agents.room6_evolution import AGENTS as ROOM6_AGENTS, DataEvolutionRoom
from backend.agents.room7_communication import AGENTS as ROOM7_AGENTS, DataCommunicationRoom
from backend.core.paths import get_reports_dir

logger = logging.getLogger(__name__)

CANONICAL_ROOM_ORDER: List[str] = [
    "ingestion",
    "processing",
    "analysis",
    "domain",
    "output",
    "memory",
    "evolution",
    "communication",
]

ROOM_ALIASES: Dict[str, str] = {
    "room1": "ingestion",
    "room1_ingestion": "ingestion",
    "ingestion": "ingestion",
    "room2": "processing",
    "room2_processing": "processing",
    "processing": "processing",
    "room3": "analysis",
    "room3_analysis": "analysis",
    "analysis": "analysis",
    "domain": "domain",
    "domain_pavilion": "domain",
    "pavilion": "domain",
    "room4": "output",
    "room4_output": "output",
    "output": "output",
    "reporting": "output",
    "room5": "memory",
    "room5_memory": "memory",
    "memory": "memory",
    "room6": "evolution",
    "room6_evolution": "evolution",
    "evolution": "evolution",
    "room7": "communication",
    "room7_communication": "communication",
    "communication": "communication",
}

# Upstream data dependencies when executing a multi-room pipeline.
# Note: memory, evolution, and communication do not hard-skip on data failure
# so that failed runs are still logged, analyzed, and reported.
ROOM_DEPENDENCIES: Dict[str, List[str]] = {
    "ingestion": [],
    "processing": ["ingestion"],
    "analysis": ["processing"],
    "domain": ["processing"],
    "output": ["processing"],
    "memory": [],
    "evolution": [],
    "communication": [],
}

CASTLE_AGENTS_BY_ROOM: Dict[str, List[Any]] = {
    "ingestion": ROOM1_AGENTS,
    "processing": ROOM2_AGENTS,
    "analysis": ROOM3_AGENTS,
    "output": ROOM4_AGENTS,
    "memory": ROOM5_AGENTS,
    "evolution": ROOM6_AGENTS,
    "communication": ROOM7_AGENTS,
    "domain": DOMAIN_PAVILION_AGENTS,
}


def normalize_room_name(room_name: str) -> str:
    """Resolve room alias to its canonical room key.

    Args:
        room_name: Raw room identifier (e.g. 'room1', 'ingestion', 'domain_pavilion').

    Returns:
        Canonical room key in CANONICAL_ROOM_ORDER.

    Raises:
        ValueError: If the room identifier is unknown.
    """
    key = str(room_name or "").strip().lower()
    if key not in ROOM_ALIASES:
        raise ValueError(
            f"Unknown Castle room '{room_name}'. Valid rooms: {CANONICAL_ROOM_ORDER}"
        )
    return ROOM_ALIASES[key]


class DataMateCastle:
    """Central orchestrator connecting Rooms 1-7 and the Domain Pavilion."""

    def __init__(
        self,
        domain: Optional[str] = None,
        output_dir: Optional[str] = None,
        storage_dir: Optional[str] = None,
        enable_communication: bool = False,
        default_timeout_seconds: Optional[float] = None,
    ) -> None:
        """Initialize all Castle rooms and the Domain Pavilion.

        Args:
            domain: Optional default domain for the Domain Pavilion ('sales', 'healthcare').
            output_dir: Directory for Room 4 generated visualizations, reports, and exports.
            storage_dir: Optional base directory for Room 5 memory and flywheel persistence.
            enable_communication: Whether Room 7 communication is enabled by default.
            default_timeout_seconds: Optional per-room execution timeout in seconds.
        """
        self.domain = domain
        self.output_dir = output_dir or str(get_reports_dir())
        self.storage_dir = storage_dir
        self.enable_communication = enable_communication
        self.default_timeout_seconds = default_timeout_seconds
        self._room_instances: Dict[str, Any] = {}

    def _get_room(self, room_key: str) -> Any:
        """Lazily instantiate a room orchestrator only when requested."""
        if room_key not in self._room_instances:
            if room_key == "ingestion":
                self._room_instances[room_key] = DataIngestionRoom()
            elif room_key == "processing":
                self._room_instances[room_key] = DataProcessingRoom()
            elif room_key == "analysis":
                self._room_instances[room_key] = DataAnalysisRoom()
            elif room_key == "output":
                self._room_instances[room_key] = DataOutputRoom(output_dir=self.output_dir)
            elif room_key == "memory":
                self._room_instances[room_key] = DataMemoryRoom(storage_dir=self.storage_dir)
            elif room_key == "evolution":
                self._room_instances[room_key] = DataEvolutionRoom()
            elif room_key == "communication":
                self._room_instances[room_key] = DataCommunicationRoom(enabled=self.enable_communication)
            elif room_key == "domain":
                self._room_instances[room_key] = DomainPavilion()
            else:
                raise ValueError(f"Unknown Castle room '{room_key}'")
        return self._room_instances[room_key]

    @property
    def ingestion_room(self) -> DataIngestionRoom:
        return self._get_room("ingestion")

    @property
    def processing_room(self) -> DataProcessingRoom:
        return self._get_room("processing")

    @property
    def analysis_room(self) -> DataAnalysisRoom:
        return self._get_room("analysis")

    @property
    def output_room(self) -> DataOutputRoom:
        return self._get_room("output")

    @property
    def memory_room(self) -> DataMemoryRoom:
        return self._get_room("memory")

    @property
    def evolution_room(self) -> DataEvolutionRoom:
        return self._get_room("evolution")

    @property
    def communication_room(self) -> DataCommunicationRoom:
        return self._get_room("communication")

    @property
    def domain_pavilion(self) -> DomainPavilion:
        return self._get_room("domain")

    @property
    def rooms(self) -> Dict[str, Any]:
        return {key: self._get_room(key) for key in CANONICAL_ROOM_ORDER}

    _ORCHESTRATOR_CLASSES: Dict[str, type] = {
        "ingestion": DataIngestionRoom,
        "processing": DataProcessingRoom,
        "analysis": DataAnalysisRoom,
        "domain": DomainPavilion,
        "output": DataOutputRoom,
        "memory": DataMemoryRoom,
        "evolution": DataEvolutionRoom,
        "communication": DataCommunicationRoom,
    }

    def get_architecture_map(self) -> Dict[str, Any]:
        """Return a structured map of rooms, agent classes, and dependencies."""
        room_map: Dict[str, Any] = {}
        total_agents = 0
        for room_key in CANONICAL_ROOM_ORDER:
            agent_classes = CASTLE_AGENTS_BY_ROOM.get(room_key, [])
            agent_names = [cls.__name__ for cls in agent_classes]
            total_agents += len(agent_names)
            orch_cls = self._ORCHESTRATOR_CLASSES[room_key]
            room_map[room_key] = {
                "orchestrator": orch_cls.__name__,
                "agents": agent_names,
                "agent_count": len(agent_names),
                "depends_on": list(ROOM_DEPENDENCIES.get(room_key, [])),
            }
        return {
            "rooms": room_map,
            "room_order": list(CANONICAL_ROOM_ORDER),
            "total_registered_agents": total_agents,
        }

    @staticmethod
    def _make_room_envelope(
        room: str,
        status: str,
        output: Optional[Dict[str, Any]] = None,
        agents_executed: Optional[List[str]] = None,
        latency_ms: float = 0.0,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a standardized room-level execution envelope."""
        return {
            "room": room,
            "status": status,
            "output": output or {},
            "agents_executed": list(agents_executed or []),
            "latency_ms": round(float(latency_ms), 2),
            "error": error,
        }

    def _run_room(
        self,
        room_key: str,
        fn: Callable[..., Dict[str, Any]],
        *args: Any,
        timeout_seconds: Optional[float] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute a single room orchestrator with timeout and error handling."""
        effective_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else self.default_timeout_seconds
        )
        start_ts = time.perf_counter()
        try:
            if effective_timeout is not None and effective_timeout > 0:
                executor = ThreadPoolExecutor(max_workers=1)
                future = executor.submit(fn, *args, **kwargs)
                try:
                    raw_out = future.result(timeout=effective_timeout)
                except FuturesTimeoutError:
                    executor.shutdown(wait=False, cancel_futures=True)
                    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                    err_msg = (
                        f"Room '{room_key}' timed out after {effective_timeout}s"
                    )
                    logger.error(err_msg)
                    return self._make_room_envelope(
                        room=room_key,
                        status="TIMEOUT",
                        output={},
                        agents_executed=[],
                        latency_ms=elapsed_ms,
                        error=err_msg,
                    )
                finally:
                    executor.shutdown(wait=False)
            else:
                raw_out = fn(*args, **kwargs)

            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            if not isinstance(raw_out, dict):
                raw_out = {"result": raw_out, "status": "SUCCESS"}

            raw_status = str(raw_out.get("status", "SUCCESS")).upper()
            status = "FAILED" if raw_status == "FAILED" else "SUCCESS"
            error = raw_out.get("error")

            agents_executed = raw_out.get("agents_executed")
            if not agents_executed:
                agent_used = raw_out.get("agent_used")
                agents_executed = [agent_used] if agent_used else []

            return self._make_room_envelope(
                room=room_key,
                status=status,
                output=raw_out,
                agents_executed=agents_executed,
                latency_ms=elapsed_ms,
                error=error,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            logger.error("Room '%s' raised unhandled exception: %s", room_key, exc)
            return self._make_room_envelope(
                room=room_key,
                status="FAILED",
                output={},
                agents_executed=[],
                latency_ms=elapsed_ms,
                error=str(exc),
            )

    @staticmethod
    def _extract_findings(
        analysis_out: Optional[Dict[str, Any]],
        domain_out: Optional[Dict[str, Any]],
    ) -> List[str]:
        """Synthesize human-readable findings from Room 3 and Domain Pavilion outputs."""
        findings: List[str] = []
        if isinstance(analysis_out, dict):
            insights = analysis_out.get("business_insights")
            if isinstance(insights, dict):
                summary = insights.get("summary")
                if isinstance(summary, str) and summary.strip():
                    findings.append(summary.strip())
                recs = insights.get("recommendations")
                if isinstance(recs, list):
                    for rec in recs[:3]:
                        if isinstance(rec, str) and rec.strip():
                            findings.append(rec.strip())

            anomalies = analysis_out.get("anomalies")
            if isinstance(anomalies, dict) and "anomaly_count" in anomalies:
                findings.append(
                    f"Detected {anomalies.get('anomaly_count', 0)} anomalous records."
                )

        if isinstance(domain_out, dict):
            dom_name = domain_out.get("domain")
            if dom_name:
                findings.append(f"Executed Domain Pavilion workflow for '{dom_name}'.")

        return findings

    def execute(
        self,
        source: Optional[Any] = None,
        df: Optional[pd.DataFrame] = None,
        query: Optional[str] = None,
        rooms: Optional[Sequence[str]] = None,
        domain: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        cleaning_rules: Optional[Dict[str, Any]] = None,
        schema_contract: Optional[Dict[str, Any]] = None,
        target_col: Optional[str] = None,
        run_feature_engineering: bool = False,
        batch_size: Optional[int] = None,
        task_type: Optional[str] = None,
        date_col: Optional[str] = None,
        value_col: Optional[str] = None,
        forecast_horizon: int = 7,
        domain_kwargs: Optional[Dict[str, Any]] = None,
        chart_spec: Optional[Dict[str, Any]] = None,
        dataset_name: str = "DataMate_Dataset",
        export_formats: Optional[List[str]] = None,
        generate_pdf: bool = False,
        tags: Optional[List[str]] = None,
        index_items: Optional[List[Dict[str, Any]]] = None,
        correctness_score: Optional[float] = None,
        evolution_request: Optional[str] = None,
        target_agent: Optional[str] = None,
        candidate_code: Optional[str] = None,
        allowed_domains: Optional[List[str]] = None,
        gateway_request: Optional[Dict[str, Any]] = None,
        webhook_event: Optional[Dict[str, Any]] = None,
        integration_request: Optional[Dict[str, Any]] = None,
        reasoning_prompt: Optional[str] = None,
        communication_enabled: Optional[bool] = None,
        room_timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute a complete or selective DataMate Castle workflow.

        Args:
            source: Data source (file path, SQL/API URI, or text) for Room 1.
            df: Optional pre-loaded DataFrame (allows bypassing Room 1).
            query: User analytical query or task description.
            rooms: Optional subset of rooms to run. Defaults to canonical pipeline.
            domain: Optional domain ('sales', 'healthcare', etc.) for Domain Pavilion.
            context: Optional context dictionary for Room 1 ingestion.
            cleaning_rules: Optional cleaning rules for Room 2.
            schema_contract: Optional schema validation contract for Room 2.
            target_col: Optional target column for Room 2/3/4.
            run_feature_engineering: Whether Room 2 runs feature engineering.
            batch_size: Optional batch size for Room 2 stream/batch processing.
            task_type: Optional ML task type ('classification' or 'regression') for Room 3.
            date_col: Optional date column for Room 3 forecasting / Domain Pavilion.
            value_col: Optional value column for Room 3 forecasting / Domain Pavilion.
            forecast_horizon: Forecast horizon for Room 3 / Domain Pavilion.
            domain_kwargs: Additional keyword arguments for DomainPavilion.execute().
            chart_spec: Optional chart specification for Room 4 VisualizationAgent.
            dataset_name: Dataset identifier for Room 4 reports/exports.
            export_formats: Export formats for Room 4 (e.g. ['json', 'csv']).
            generate_pdf: Whether Room 4 should generate a PDF report.
            tags: Optional tags for Room 5 episodic memory logging.
            index_items: Optional items to index in Room 5 semantic memory.
            correctness_score: Optional evaluation score for Room 5 LearningAgent.
            evolution_request: Optional request string for Room 6 TaskComplexity/AgentCreator.
            target_agent: Optional target agent name for Room 6 AgentOptimizerAgent.
            candidate_code: Optional Python code string for Room 6 SafetyValidatorAgent.
            allowed_domains: Optional domain whitelist for Room 6 AgentCreatorAgent.
            gateway_request: Optional outbound API request for Room 7 APIGatewayAgent.
            webhook_event: Optional inbound webhook payload for Room 7 WebhookAgent.
            integration_request: Optional external integration request for Room 7.
            reasoning_prompt: Optional prompt for Room 7 ExternalReasoningAgent.
            communication_enabled: Override for Room 7 enabled state.
            room_timeout_seconds: Optional per-room execution timeout in seconds.

        Returns:
            Standardized Castle execution dictionary containing:
                - status: Overall status ('SUCCESS', 'PARTIAL', or 'FAILED')
                - rooms: Mapping of room key -> standardized room envelope
                - room_order: Ordered list of rooms evaluated
                - data: Final processed pandas DataFrame (if available)
                - agents_executed: Flattened list of executed agents across all rooms
                - latency_ms: Total Castle execution time in milliseconds
                - error: Primary error message if any room failed
        """
        castle_start = time.perf_counter()
        effective_domain = domain if domain is not None else self.domain

        # Determine which rooms are requested
        if rooms is not None:
            requested_set: Set[str] = {normalize_room_name(r) for r in rooms}
            selected_rooms = [
                r for r in CANONICAL_ROOM_ORDER if r in requested_set
            ]
        else:
            selected_rooms = ["ingestion", "processing", "analysis", "output", "memory", "evolution"]
            if effective_domain:
                # Insert domain pavilion right after analysis
                idx = selected_rooms.index("analysis") + 1
                selected_rooms.insert(idx, "domain")
            if (
                communication_enabled
                or self.enable_communication
                or gateway_request is not None
                or webhook_event is not None
                or integration_request is not None
                or reasoning_prompt is not None
            ):
                selected_rooms.append("communication")

        room_envelopes: Dict[str, Dict[str, Any]] = {}
        active_df: Optional[pd.DataFrame] = df.copy() if isinstance(df, pd.DataFrame) else None
        failed_rooms: Set[str] = set()
        primary_error: Optional[str] = None
        collected_agent_logs: List[Dict[str, Any]] = []

        # ------------------------------------------------------------------
        # 1. Room 1 — Ingestion
        # ------------------------------------------------------------------
        if "ingestion" in selected_rooms:
            if active_df is not None and source is None:
                room_envelopes["ingestion"] = self._make_room_envelope(
                    room="ingestion",
                    status="SUCCESS",
                    output={
                        "status": "SUCCESS",
                        "data": active_df,
                        "source": "in_memory_dataframe",
                        "source_type": "dataframe",
                        "row_count": len(active_df),
                        "columns": list(active_df.columns),
                    },
                    agents_executed=[],
                    latency_ms=0.0,
                )
            else:
                env = self._run_room(
                    "ingestion",
                    self.ingestion_room.execute,
                    source=source,
                    context=context,
                    query=query,
                    timeout_seconds=room_timeout_seconds,
                )
                room_envelopes["ingestion"] = env
                if env["status"] == "SUCCESS":
                    maybe_df = env["output"].get("data")
                    if isinstance(maybe_df, pd.DataFrame):
                        active_df = maybe_df
                else:
                    failed_rooms.add("ingestion")
                    primary_error = primary_error or env["error"] or "Room 1 (ingestion) failed."
                collected_agent_logs.append(
                    {"room": "ingestion", "status": env["status"], "error": env["error"]}
                )

        # Helper to check whether a data-dependent room should be skipped
        def _upstream_failed(room_key: str) -> Optional[str]:
            for dep in ROOM_DEPENDENCIES.get(room_key, []):
                if dep in failed_rooms:
                    return f"Skipped '{room_key}' because upstream room '{dep}' failed."
            if room_key in {"processing", "analysis", "domain", "output"} and active_df is None:
                return f"Skipped '{room_key}' because no DataFrame is available."
            return None

        # ------------------------------------------------------------------
        # 2. Room 2 — Processing
        # ------------------------------------------------------------------
        if "processing" in selected_rooms:
            skip_reason = _upstream_failed("processing")
            if skip_reason:
                room_envelopes["processing"] = self._make_room_envelope(
                    room="processing",
                    status="SKIPPED",
                    error=skip_reason,
                )
                failed_rooms.add("processing")
            else:
                env = self._run_room(
                    "processing",
                    self.processing_room.execute,
                    df=active_df,
                    cleaning_rules=cleaning_rules,
                    schema_contract=schema_contract,
                    target_col=target_col,
                    run_feature_engineering=run_feature_engineering,
                    batch_size=batch_size,
                    timeout_seconds=room_timeout_seconds,
                )
                room_envelopes["processing"] = env
                if env["status"] == "SUCCESS":
                    maybe_df = env["output"].get("data")
                    if isinstance(maybe_df, pd.DataFrame):
                        active_df = maybe_df
                else:
                    failed_rooms.add("processing")
                    primary_error = primary_error or env["error"] or "Room 2 (processing) failed."
                collected_agent_logs.append(
                    {"room": "processing", "status": env["status"], "error": env["error"]}
                )

        # ------------------------------------------------------------------
        # 3. Room 3 — Analysis
        # ------------------------------------------------------------------
        analysis_output: Optional[Dict[str, Any]] = None
        if "analysis" in selected_rooms:
            skip_reason = _upstream_failed("analysis")
            if skip_reason:
                room_envelopes["analysis"] = self._make_room_envelope(
                    room="analysis",
                    status="SKIPPED",
                    error=skip_reason,
                )
                failed_rooms.add("analysis")
            else:
                env = self._run_room(
                    "analysis",
                    self.analysis_room.execute,
                    df=active_df,
                    target_col=target_col,
                    task_type=task_type,
                    date_col=date_col,
                    value_col=value_col,
                    forecast_horizon=forecast_horizon,
                    timeout_seconds=room_timeout_seconds,
                )
                room_envelopes["analysis"] = env
                if env["status"] == "SUCCESS":
                    analysis_output = env["output"]
                else:
                    failed_rooms.add("analysis")
                    primary_error = primary_error or env["error"] or "Room 3 (analysis) failed."
                collected_agent_logs.append(
                    {"room": "analysis", "status": env["status"], "error": env["error"]}
                )

        # ------------------------------------------------------------------
        # 4. Domain Pavilion (Agents 34-38)
        # ------------------------------------------------------------------
        domain_output: Optional[Dict[str, Any]] = None
        if "domain" in selected_rooms:
            skip_reason = _upstream_failed("domain")
            if skip_reason:
                room_envelopes["domain"] = self._make_room_envelope(
                    room="domain",
                    status="SKIPPED",
                    error=skip_reason,
                )
                failed_rooms.add("domain")
            else:
                dom_kwargs = dict(domain_kwargs or {})
                if date_col and "date_col" not in dom_kwargs:
                    dom_kwargs["date_col"] = date_col
                if value_col and "value_col" not in dom_kwargs:
                    dom_kwargs["value_col"] = value_col
                if target_col and "target_col" not in dom_kwargs:
                    dom_kwargs["target_col"] = target_col
                if (
                    target_col
                    and "outcome_col" not in dom_kwargs
                    and (effective_domain or "").lower() in {"healthcare", "clinical", "medical"}
                ):
                    dom_kwargs["outcome_col"] = target_col
                dom_kwargs.setdefault("horizon", forecast_horizon)

                env = self._run_room(
                    "domain",
                    self.domain_pavilion.execute,
                    domain=effective_domain or "sales",
                    df=active_df,
                    source=str(source or dataset_name),
                    timeout_seconds=room_timeout_seconds,
                    **dom_kwargs,
                )
                room_envelopes["domain"] = env
                if env["status"] == "SUCCESS":
                    domain_output = env["output"]
                else:
                    failed_rooms.add("domain")
                    primary_error = primary_error or env["error"] or "Domain Pavilion failed."
                collected_agent_logs.append(
                    {"room": "domain", "status": env["status"], "error": env["error"]}
                )

        # ------------------------------------------------------------------
        # 5. Room 4 — Output & Reporting
        # ------------------------------------------------------------------
        if "output" in selected_rooms:
            skip_reason = _upstream_failed("output")
            if skip_reason:
                room_envelopes["output"] = self._make_room_envelope(
                    room="output",
                    status="SKIPPED",
                    error=skip_reason,
                )
                failed_rooms.add("output")
            else:
                combined_analysis: Dict[str, Any] = {}
                if isinstance(analysis_output, dict):
                    combined_analysis.update(analysis_output)
                if isinstance(domain_output, dict):
                    combined_analysis["domain_pavilion"] = domain_output

                findings = self._extract_findings(analysis_output, domain_output)
                env = self._run_room(
                    "output",
                    self.output_room.execute,
                    df=active_df,
                    analysis_results=combined_analysis or None,
                    findings=findings or None,
                    chart_spec=chart_spec,
                    target_col=target_col,
                    dataset_name=dataset_name,
                    export_formats=export_formats or ["json"],
                    generate_pdf=generate_pdf,
                    timeout_seconds=room_timeout_seconds,
                )
                room_envelopes["output"] = env
                if env["status"] != "SUCCESS":
                    failed_rooms.add("output")
                    primary_error = primary_error or env["error"] or "Room 4 (output) failed."
                collected_agent_logs.append(
                    {"room": "output", "status": env["status"], "error": env["error"]}
                )

        # ------------------------------------------------------------------
        # 6. Room 5 — Memory & Learning (Always runs if selected, even on upstream failure)
        # ------------------------------------------------------------------
        evolution_suggestions: Optional[List[Dict[str, Any]]] = None
        if "memory" in selected_rooms:
            pipeline_status = "FAILED" if failed_rooms else "SUCCESS"
            effective_query = query or f"Castle pipeline execution for {dataset_name}"
            snapshot = {
                "dataset_name": dataset_name,
                "domain": effective_domain,
                "rooms_completed": list(room_envelopes.keys()),
                "status": pipeline_status,
                "row_count": len(active_df) if isinstance(active_df, pd.DataFrame) else 0,
            }
            env = self._run_room(
                "memory",
                self.memory_room.execute,
                query=effective_query,
                run_result=snapshot,
                source=str(source or dataset_name),
                tags=tags or ([effective_domain] if effective_domain else ["castle"]),
                index_items=index_items,
                correctness_score=correctness_score,
                run_status=pipeline_status,
                run_error=primary_error,
                timeout_seconds=room_timeout_seconds,
            )
            room_envelopes["memory"] = env
            if env["status"] == "SUCCESS":
                evo_block = env["output"].get("evolution")
                if isinstance(evo_block, dict):
                    suggestions = evo_block.get("suggestions")
                    if isinstance(suggestions, list):
                        evolution_suggestions = suggestions
            else:
                failed_rooms.add("memory")
                primary_error = primary_error or env["error"] or "Room 5 (memory) failed."
            collected_agent_logs.append(
                {"room": "memory", "status": env["status"], "error": env["error"]}
            )

        # ------------------------------------------------------------------
        # 7. Room 6 — Evolution & Creation (Receives Room 5 suggestions & logs)
        # ------------------------------------------------------------------
        if "evolution" in selected_rooms:
            evo_req = (
                evolution_request
                or query
                or f"Evaluate pipeline execution and optimize agents for {dataset_name}"
            )
            env = self._run_room(
                "evolution",
                self.evolution_room.execute,
                request=evo_req,
                domain=effective_domain or "general",
                agent_logs=collected_agent_logs,
                target_agent=target_agent,
                evolution_suggestions=evolution_suggestions,
                candidate_code=candidate_code,
                allowed_domains=allowed_domains,
                timeout_seconds=room_timeout_seconds,
            )
            room_envelopes["evolution"] = env
            if env["status"] != "SUCCESS":
                failed_rooms.add("evolution")
                primary_error = primary_error or env["error"] or "Room 6 (evolution) failed."
            collected_agent_logs.append(
                {"room": "evolution", "status": env["status"], "error": env["error"]}
            )

        # ------------------------------------------------------------------
        # 8. Room 7 — Communication Hub
        # ------------------------------------------------------------------
        if "communication" in selected_rooms:
            comm_flag = (
                communication_enabled
                if communication_enabled is not None
                else (
                    self.enable_communication
                    or gateway_request is not None
                    or webhook_event is not None
                    or integration_request is not None
                    or reasoning_prompt is not None
                )
            )
            env = self._run_room(
                "communication",
                self.communication_room.execute,
                gateway_request=gateway_request,
                webhook_event=webhook_event,
                integration_request=integration_request,
                reasoning_prompt=reasoning_prompt,
                enabled=comm_flag,
                timeout_seconds=room_timeout_seconds,
            )
            room_envelopes["communication"] = env
            if env["status"] != "SUCCESS":
                failed_rooms.add("communication")
                primary_error = primary_error or env["error"] or "Room 7 (communication) failed."

        # ------------------------------------------------------------------
        # Finalize Castle Envelope
        # ------------------------------------------------------------------
        all_agents_executed: List[str] = []
        for r_key in selected_rooms:
            r_env = room_envelopes.get(r_key)
            if r_env:
                all_agents_executed.extend(r_env.get("agents_executed", []))

        statuses = {
            room_envelopes[r]["status"]
            for r in selected_rooms
            if r in room_envelopes
        }
        if not failed_rooms and statuses == {"SUCCESS"}:
            overall_status = "SUCCESS"
        elif "SUCCESS" in statuses:
            overall_status = "PARTIAL"
        else:
            overall_status = "FAILED"

        total_latency_ms = round((time.perf_counter() - castle_start) * 1000.0, 2)

        return {
            "status": overall_status,
            "domain": effective_domain,
            "room_order": selected_rooms,
            "rooms": room_envelopes,
            "data": active_df,
            "agents_executed": all_agents_executed,
            "latency_ms": total_latency_ms,
            "error": primary_error,
        }


class MultiCastleOrchestrator:
    """Routes domain-specific requests across specialized DataMateCastle instances."""

    DOMAIN_KEYWORDS: Dict[str, List[str]] = {
        "sales": [
            "sales",
            "revenue",
            "churn",
            "customer",
            "rfm",
            "ltv",
            "retention",
            "mrr",
            "arr",
        ],
        "healthcare": [
            "healthcare",
            "clinical",
            "patient",
            "treatment",
            "hospital",
            "readmission",
            "outcome",
            "medical",
        ],
    }

    def __init__(
        self,
        output_dir: Optional[str] = None,
        storage_dir: Optional[str] = None,
    ) -> None:
        self.output_dir = output_dir or str(get_reports_dir())
        self.storage_dir = storage_dir
        self.castles: Dict[str, DataMateCastle] = {
            "general": DataMateCastle(
                domain=None, output_dir=output_dir, storage_dir=storage_dir
            ),
            "sales": DataMateCastle(
                domain="sales", output_dir=output_dir, storage_dir=storage_dir
            ),
            "healthcare": DataMateCastle(
                domain="healthcare", output_dir=output_dir, storage_dir=storage_dir
            ),
        }

    def detect_domain(
        self,
        query: Optional[str] = None,
        df: Optional[pd.DataFrame] = None,
        explicit_domain: Optional[str] = None,
    ) -> str:
        """Infer target domain from explicit setting, query keywords, or DataFrame columns."""
        if explicit_domain:
            norm = explicit_domain.strip().lower()
            if norm in {"sales", "retail", "commerce", "crm"}:
                return "sales"
            if norm in {"healthcare", "clinical", "medical", "patient"}:
                return "healthcare"
            return norm

        haystack_parts: List[str] = []
        if query:
            haystack_parts.append(query.lower())
        if isinstance(df, pd.DataFrame):
            haystack_parts.extend(str(c).lower() for c in df.columns)
        haystack = " ".join(haystack_parts)

        scores: Dict[str, int] = {"sales": 0, "healthcare": 0}
        for dom, keywords in self.DOMAIN_KEYWORDS.items():
            for kw in keywords:
                if kw in haystack:
                    scores[dom] += 1

        best_dom = max(scores, key=lambda k: scores[k])
        return best_dom if scores[best_dom] > 0 else "general"

    def route_and_execute(
        self,
        source: Optional[Any] = None,
        df: Optional[pd.DataFrame] = None,
        query: Optional[str] = None,
        domain: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Detect domain, select the appropriate Castle instance, and execute."""
        resolved_domain = self.detect_domain(
            query=query, df=df, explicit_domain=domain
        )
        if resolved_domain not in self.castles:
            self.castles[resolved_domain] = DataMateCastle(
                domain=resolved_domain,
                output_dir=self.output_dir,
                storage_dir=self.storage_dir,
            )

        castle = self.castles[resolved_domain]
        dom_arg = None if resolved_domain == "general" else resolved_domain
        result = castle.execute(
            source=source,
            df=df,
            query=query,
            domain=dom_arg,
            **kwargs,
        )
        result["routed_castle"] = resolved_domain
        return result


CastleOrchestrator = DataMateCastle
Castle = DataMateCastle

__all__ = [
    "CANONICAL_ROOM_ORDER",
    "ROOM_ALIASES",
    "ROOM_DEPENDENCIES",
    "CASTLE_AGENTS_BY_ROOM",
    "normalize_room_name",
    "DataMateCastle",
    "CastleOrchestrator",
    "Castle",
    "MultiCastleOrchestrator",
]
