"""
Room 6 (Evolution & Creation) - Agent 6.3 (Agent 28): Agent Optimizer Agent
Reviews one agent's execution logs (and optional evidence from Room 5's EvolutionAgent)
and suggests prompt or parameter changes.
Suggestions are strictly read-only (`auto_apply=False`, `human_review_required=True`)
and never automatically modify production code.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.core.memory import SemanticMemory


class AgentOptimizerAgent(DataMateAgent):
    """
    Room 6: Agent Prompt & Parameter Optimization Specialist (Agent 6.3 / Agent 28 in Master Plan).
    Analyzes one agent's execution logs and Room 5 failure evidence to recommend
    reviewable prompt or parameter adjustments.
    """

    def __init__(
        self,
        name: str = "AgentOptimizerAgent",
        role: str = "Agent Prompt & Parameter Optimizer",
        room: str = "Room 6 (Evolution)",
    ):
        super().__init__(name=name, role=role, room=room)
        self._semantic_memory = SemanticMemory()

    @staticmethod
    def _load_logs(
        agent_logs: Union[List[Dict[str, Any]], str, Path]
    ) -> List[Dict[str, Any]]:
        """Load agent execution log records from a list of dicts or a JSONL file."""
        if isinstance(agent_logs, list):
            records = [r for r in agent_logs if isinstance(r, dict)]
            if not records:
                raise ValueError("AgentOptimizerAgent requires a non-empty list of log dicts.")
            return records

        if isinstance(agent_logs, (str, Path)):
            path = Path(agent_logs)
            if not path.exists():
                raise ValueError(f"Agent log file does not exist: {path}")
            records = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        records.append(json.loads(line))
            if not records:
                raise ValueError(f"Agent log file is empty: {path}")
            return records

        raise ValueError("agent_logs must be a non-empty list of dicts or a valid JSONL file path.")

    def optimize_single_agent(
        self,
        records: List[Dict[str, Any]],
        target_agent: Optional[str] = None,
        evolution_suggestions: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Inspect logs for a single agent and synthesize prompt/parameter tuning suggestions.
        """
        resolved_agent = target_agent
        if not resolved_agent:
            for r in records:
                candidate = r.get("agent") or r.get("agent_name") or r.get("target_agent")
                if candidate:
                    resolved_agent = str(candidate)
                    break
        resolved_agent = resolved_agent or "TargetAgent"

        agent_records = [
            r
            for r in records
            if str(r.get("agent") or r.get("agent_name") or r.get("target_agent") or resolved_agent)
            == resolved_agent
        ]
        if not agent_records:
            agent_records = records

        latencies: List[float] = []
        error_messages: List[str] = []
        low_correctness_count = 0

        for rec in agent_records:
            lat = rec.get("latency_ms")
            if isinstance(lat, (int, float)) and not isinstance(lat, bool):
                latencies.append(float(lat))

            status = str(rec.get("status", "SUCCESS")).upper()
            err = str(rec.get("error") or rec.get("failure_pattern") or "").strip()
            if status in ("ERROR", "FAILED") or err:
                error_messages.append(err or "execution_error")

            c_score = rec.get("validated_correctness_score")
            if c_score is None:
                c_score = rec.get("correctness_score")
            if isinstance(c_score, (int, float)) and not isinstance(c_score, bool) and float(c_score) < 0.7:
                low_correctness_count += 1

        mean_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        suggestions: List[Dict[str, Any]] = []

        # 1. Error/failure driven parameter & prompt suggestions
        if error_messages:
            joined_errors = " ".join(error_messages).lower()
            if "timeout" in joined_errors or "memory" in joined_errors or "chunk" in joined_errors:
                suggestions.append({
                    "target_agent": resolved_agent,
                    "category": "parameter_tuning",
                    "parameter_changes": {"batch_size": 500, "timeout_seconds": 30},
                    "prompt_adjustment": None,
                    "rationale": f"Observed {len(error_messages)} timeout/resource error(s) in {resolved_agent} logs.",
                    "evidence_count": len(error_messages),
                    "auto_apply": False,
                    "human_review_required": True,
                })
            else:
                suggestions.append({
                    "target_agent": resolved_agent,
                    "category": "prompt_and_guard_tuning",
                    "parameter_changes": {"strict_schema_check": True},
                    "prompt_adjustment": (
                        f"Verify input schema and column types explicitly before executing {resolved_agent}; "
                        f"abstain with clear diagnostic when required fields are missing."
                    ),
                    "rationale": f"Observed {len(error_messages)} error event(s): '{error_messages[0][:80]}'.",
                    "evidence_count": len(error_messages),
                    "auto_apply": False,
                    "human_review_required": True,
                })

        # 2. Low validated correctness score -> grounding & temperature tuning
        if low_correctness_count > 0:
            suggestions.append({
                "target_agent": resolved_agent,
                "category": "prompt_and_parameter_tuning",
                "parameter_changes": {"temperature": 0.1, "top_k_context": 5},
                "prompt_adjustment": (
                    "Cite exact numeric values from computed deterministic statistics only; "
                    "do not extrapolate beyond provided evidence."
                ),
                "rationale": (
                    f"{low_correctness_count} run(s) recorded validated_correctness_score < 0.70."
                ),
                "evidence_count": low_correctness_count,
                "auto_apply": False,
                "human_review_required": True,
            })

        # 3. High latency -> batching/caching parameter tuning
        if mean_latency > 1500.0:
            suggestions.append({
                "target_agent": resolved_agent,
                "category": "parameter_tuning",
                "parameter_changes": {"enable_sample_cap": True, "max_rows_preview": 10000},
                "prompt_adjustment": None,
                "rationale": f"Mean execution latency is {mean_latency} ms (> 1500 ms threshold).",
                "evidence_count": len(latencies),
                "auto_apply": False,
                "human_review_required": True,
            })

        # 4. Incorporate upstream Room 5 EvolutionAgent (Agent 25) evidence if provided
        if evolution_suggestions:
            for evo in evolution_suggestions:
                if not isinstance(evo, dict):
                    continue
                evo_agent = str(evo.get("target_agent") or resolved_agent)
                if evo_agent == resolved_agent or target_agent is None:
                    suggestions.append({
                        "target_agent": evo_agent,
                        "category": "evolution_evidence_tuning",
                        "parameter_changes": {"enable_input_validation_gate": True},
                        "prompt_adjustment": str(evo.get("suggestion") or "Tighten pre-execution validation."),
                        "rationale": (
                            f"Room 5 EvolutionAgent flagged pattern '{evo.get('failure_pattern', 'unknown')}' "
                            f"({evo.get('occurrence_count', 1)} occurrence(s))."
                        ),
                        "evidence_count": int(evo.get("occurrence_count", 1)),
                        "auto_apply": False,
                        "human_review_required": True,
                    })

        # Default baseline confirmation if logs are healthy
        if not suggestions:
            suggestions.append({
                "target_agent": resolved_agent,
                "category": "no_change_recommended",
                "parameter_changes": {},
                "prompt_adjustment": None,
                "rationale": (
                    f"All {len(agent_records)} inspected log(s) for {resolved_agent} succeeded "
                    f"within normal latency ({mean_latency} ms). Keep current baseline parameters."
                ),
                "evidence_count": len(agent_records),
                "auto_apply": False,
                "human_review_required": True,
            })

        # Record pattern in core SemanticMemory for traceability
        self._semantic_memory.learn_pattern(
            f"optimizer_{resolved_agent}",
            {
                "records_reviewed": len(agent_records),
                "suggestion_count": len(suggestions),
                "mean_latency_ms": mean_latency,
            },
        )

        return {
            "target_agent": resolved_agent,
            "records_reviewed": len(agent_records),
            "mean_latency_ms": mean_latency,
            "error_count": len(error_messages),
            "low_correctness_count": low_correctness_count,
            "suggestions": suggestions,
        }

    def execute(
        self,
        agent_logs: Optional[Union[List[Dict[str, Any]], str, Path]] = None,
        target_agent: Optional[str] = None,
        evolution_suggestions: Optional[List[Dict[str, Any]]] = None,
        task: str = "Review single-agent logs and propose prompt/parameter optimizations",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute single-agent log optimization analysis with the standard DataMateAgent envelope.
        """
        logs_input = agent_logs if agent_logs is not None else kwargs.get("logs")
        if logs_input is None:
            raise ValueError("AgentOptimizerAgent requires 'agent_logs' (list of dicts or JSONL path).")

        records = self._load_logs(logs_input)

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Optimize agent logs ({len(records)} record(s))",
        )

        analysis = self.optimize_single_agent(
            records=records,
            target_agent=target_agent,
            evolution_suggestions=evolution_suggestions,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output_payload = {
            "status": "valid",
            "target_agent": analysis["target_agent"],
            "records_reviewed": analysis["records_reviewed"],
            "mean_latency_ms": analysis["mean_latency_ms"],
            "suggestions": analysis["suggestions"],
            "suggestion_count": len(analysis["suggestions"]),
            "auto_apply": False,
            "human_review_required": True,
        }

        log.status = "SUCCESS"
        log.output = (
            f"Generated {len(analysis['suggestions'])} suggestion(s) for {analysis['target_agent']}"
        )
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output_payload,
            "suggestions": analysis["suggestions"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
