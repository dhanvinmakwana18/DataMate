"""
Room 5 (Memory & Learning) - Agent 5.4 (Agent 25): Evolution Agent
Reads run outcome / failure logs in batches and synthesizes improvement suggestions
from repeated failure patterns or low-correctness runs.
Suggestions only — never automatically edits code or modifies existing agents.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class EvolutionAgent(DataMateAgent):
    """
    Room 5: Evolution Memory & Failure Analysis Specialist (Agent 5.4 / Agent 25 in Master Plan).
    Reads outcome logs in batches and emits evidence-backed improvement suggestions for Room 6.
    """

    def __init__(
        self,
        name: str = "EvolutionAgent",
        role: str = "Failure Pattern & Evolution Suggestion Specialist",
        room: str = "Room 5 (Memory)",
        batch_size: int = 100,
    ):
        super().__init__(name=name, role=role, room=room)
        self.batch_size = max(1, int(batch_size))

    def _load_log_entries(
        self, failure_log: Union[List[Dict[str, Any]], str, Path]
    ) -> List[Dict[str, Any]]:
        """Load log entries from a list of dicts or a JSONL file path in batches."""
        if isinstance(failure_log, list):
            return [item for item in failure_log if isinstance(item, dict)]

        if isinstance(failure_log, (str, Path)):
            path = Path(failure_log)
            if not path.exists():
                raise ValueError(f"Failure log file does not exist: {path}")
            entries: List[Dict[str, Any]] = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        entries.append(json.loads(line))
            return entries

        raise ValueError("failure_log must be a list of dicts or a valid log file path.")

    def analyze_failures(
        self, entries: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Group failures and low-correctness runs in batches and generate read-only suggestions.
        """
        grouped_failures: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for start in range(0, len(entries), self.batch_size):
            batch = entries[start : start + self.batch_size]
            for rec in batch:
                status = str(rec.get("status", "SUCCESS")).upper()
                err = str(rec.get("error") or "").strip()
                c_score = rec.get("validated_correctness_score")
                agent = str(rec.get("agent", "UnknownAgent"))

                is_failure = status in ("FAILED", "ERROR") or bool(err)
                is_low_quality = (
                    isinstance(c_score, (int, float))
                    and not isinstance(c_score, bool)
                    and float(c_score) < 0.6
                )

                if is_failure or is_low_quality:
                    pattern_key = f"{agent}::{err[:60] if err else 'low_correctness_score'}"
                    grouped_failures[pattern_key].append(rec)

        suggestions: List[Dict[str, Any]] = []
        for pattern_key, records in grouped_failures.items():
            agent_name, reason = pattern_key.split("::", 1)
            evidence_ids = [
                str(r.get("entry_id") or r.get("task_id") or idx)
                for idx, r in enumerate(records, start=1)
            ]
            priority = "High" if len(records) >= 2 else "Medium"

            if "missing" in reason.lower() or "column" in reason.lower():
                remediation = (
                    f"Add pre-execution schema column check before invoking {agent_name}."
                )
            elif "extension" in reason.lower() or "format" in reason.lower():
                remediation = (
                    f"Route unsupported file formats through FormatRouterAgent prior to {agent_name}."
                )
            elif reason == "low_correctness_score":
                remediation = (
                    f"Review grounding and threshold calibration for {agent_name} (observed score < 0.60)."
                )
            else:
                remediation = (
                    f"Add input validation guard in {agent_name} for recurring error: '{reason}'."
                )

            suggestions.append({
                "target_agent": agent_name,
                "failure_pattern": reason,
                "occurrence_count": len(records),
                "priority": priority,
                "suggestion": remediation,
                "evidence_ids": evidence_ids,
                "suggestion_only": True,
                "auto_apply": False,
            })

        suggestions.sort(key=lambda s: s["occurrence_count"], reverse=True)
        return suggestions

    def execute(
        self,
        failure_log: Optional[Union[List[Dict[str, Any]], str, Path]] = None,
        task: str = "Analyze failure logs and propose evolution suggestions",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute batch failure analysis and return read-only improvement suggestions.
        """
        source_log = failure_log if failure_log is not None else kwargs.get("log")
        if source_log is None:
            raise ValueError("EvolutionAgent requires 'failure_log' (list of entries or path).")

        entries = self._load_log_entries(source_log)

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Analyze {len(entries)} outcome log entry/entries",
        )

        suggestions = self.analyze_failures(entries)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output_payload = {
            "status": "valid",
            "records_analyzed": len(entries),
            "suggestions": suggestions,
            "suggestion_count": len(suggestions),
            "suggestion_only": True,
        }

        log.status = "SUCCESS"
        log.output = f"Generated {len(suggestions)} read-only evolution suggestion(s)"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output_payload,
            "suggestions": suggestions,
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }


# Alias for backward compatibility
EvolutionMemoryAgent = EvolutionAgent
