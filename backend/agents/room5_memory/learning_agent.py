"""
Room 5 (Memory & Learning) - Agent 5.3 (Agent 24): Learning Agent
Records run outcomes and validated correctness metrics into the append-only training log
and wraps DataMateFlywheelPipeline (backend/blueprints/flywheel_integration.py).
Enforces the engineering rule from DATAMATE_AI_CONTEXT.md:
`evaluation_score` (which measures speed and tool use) is NEVER used as a correctness
or training signal without an explicit validated `correctness_score`.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

from functools import lru_cache
import importlib.util
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from backend.agents.base_agent import DataMateAgent, ExecutionLog

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def _get_flywheel_cls():
    """Lazily load DataMateFlywheelPipeline only when LearningAgent is instantiated."""
    try:
        from backend.blueprints.flywheel_integration import DataMateFlywheelPipeline as cls
        return cls
    except (ImportError, PermissionError):
        _flywheel_path = PROJECT_ROOT / "backend" / "blueprints" / "flywheel_integration.py"
        _spec = importlib.util.spec_from_file_location("flywheel_integration", _flywheel_path)
        _module = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
        assert _spec is not None and _spec.loader is not None
        _spec.loader.exec_module(_module)
        return _module.DataMateFlywheelPipeline  # type: ignore[misc]


class LearningAgent(DataMateAgent):
    """
    Room 5: Continuous Learning Specialist (Agent 5.3 / Agent 24 in Master Plan).
    Records run outcomes into an append-only outcome log and forwards only records
    with a validated `correctness_score` to the Data Flywheel.
    """

    def __init__(
        self,
        name: str = "LearningAgent",
        role: str = "Outcome & Flywheel Learning Specialist",
        room: str = "Room 5 (Memory)",
        logs_dir: Optional[Union[str, Path]] = None,
    ):
        super().__init__(name=name, role=role, room=room)
        target_dir = Path(logs_dir) if logs_dir is not None else (PROJECT_ROOT / "production_logs")
        target_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = target_dir
        self.outcomes_log_path = self.logs_dir / "run_outcomes.jsonl"
        self._flywheel = _get_flywheel_cls()(logs_dir=self.logs_dir)

    def record_outcome(self, run_record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate and record a run outcome.
        Only forwards to `DataMateFlywheelPipeline.record_interaction()` when a validated
        `correctness_score` (float in [0.0, 1.0]) is explicitly present.
        """
        if not isinstance(run_record, dict) or not run_record:
            raise ValueError("LearningAgent requires a non-empty 'run_record' dictionary.")

        query = str(run_record.get("query") or run_record.get("user_query") or "").strip()
        if not query:
            raise ValueError("run_record must include a non-empty 'query' or 'user_query'.")

        status = str(run_record.get("status", "SUCCESS")).upper()
        agent_name = str(run_record.get("agent") or run_record.get("room") or "DataMatePipeline")
        response_summary = str(run_record.get("response") or run_record.get("output") or "")
        error_msg = run_record.get("error")
        telemetry_eval_score = run_record.get("evaluation_score")
        correctness_score = run_record.get("correctness_score")

        # Strict guard: evaluation_score is telemetry (speed/tool use), NOT a training signal
        training_eligible = False
        validated_score: Optional[float] = None
        flywheel_entry: Optional[Dict[str, Any]] = None

        if (
            correctness_score is not None
            and not isinstance(correctness_score, bool)
            and isinstance(correctness_score, (int, float))
        ):
            validated_score = round(max(0.0, min(1.0, float(correctness_score))), 4)
            training_eligible = status == "SUCCESS"
            if training_eligible:
                flywheel_entry = self._flywheel.record_interaction(
                    user_query=query,
                    agent_response=response_summary or "Verified analytical output",
                    evaluation_score=validated_score,
                )

        log_entry = {
            "entry_id": f"learn_{int(time.time() * 1000)}",
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "agent": agent_name,
            "status": status,
            "error": str(error_msg) if error_msg else None,
            "telemetry_evaluation_score": (
                float(telemetry_eval_score)
                if isinstance(telemetry_eval_score, (int, float)) and not isinstance(telemetry_eval_score, bool)
                else None
            ),
            "validated_correctness_score": validated_score,
            "training_eligible": training_eligible,
            "signal_type": (
                "validated_correctness"
                if training_eligible
                else "unvalidated_telemetry_excluded_from_training"
            ),
            "flywheel_logged": flywheel_entry is not None,
        }

        with open(self.outcomes_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")

        return log_entry

    def execute(
        self,
        run_record: Optional[Dict[str, Any]] = None,
        task: str = "Record run outcome into learning log",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute outcome logging with standard DataMateAgent envelope.
        """
        target_record = run_record if run_record is not None else kwargs.get("record")
        if not isinstance(target_record, dict) or not target_record:
            raise ValueError("LearningAgent requires a non-empty 'run_record' dictionary.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Log run outcome for query '{target_record.get('query', '')}'",
        )

        entry = self.record_outcome(target_record)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output_payload = {
            "status": "valid",
            "log_entry": entry,
            "outcomes_log_path": str(self.outcomes_log_path),
            "training_eligible": entry["training_eligible"],
            "flywheel_logged": entry["flywheel_logged"],
        }

        log.status = "SUCCESS"
        log.output = (
            f"Recorded outcome {entry['entry_id']} "
            f"(training_eligible={entry['training_eligible']})"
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
            "log_entry": entry,
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
