"""
Room 6 (Evolution & Creation) - Agent 6.2 (Agent 27): Task Complexity Agent
Labels a task 'simple', 'medium', or 'complex' with an explicit reason and model routing recommendation.
Uses a fast deterministic rule-based classifier first so routine routing requires zero API latency.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import re
import time
from typing import Any, Dict, List, Optional

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class TaskComplexityAgent(DataMateAgent):
    """
    Room 6: Task Complexity & Routing Specialist (Agent 6.2 / Agent 27 in Master Plan).
    Classifies incoming analytical or agent-creation tasks into 'simple', 'medium', or 'complex'
    with an auditable reason for the MCP Brain router.
    """

    _COMPLEX_KEYWORDS = {
        "multi-step", "multistep", "end-to-end", "forecast", "time-series", "timeseries",
        "causal", "optimization", "optimize", "hyperparameter", "cross-validate",
        "anomaly", "isolation forest", "pipeline", "join", "merge", "multi-table",
        "cohort", "segmentation", "churn", "fraud", "evolution", "flywheel", "deep research",
    }

    _MEDIUM_KEYWORDS = {
        "group by", "groupby", "correlation", "regression", "ttest", "t-test",
        "anova", "chi-square", "clean", "impute", "outlier", "iqr", "feature",
        "visualize", "chart", "plot", "distribution", "trend", "compare", "report",
    }

    _SIMPLE_KEYWORDS = {
        "count", "sum", "mean", "average", "min", "max", "head", "preview",
        "columns", "schema", "rows", "shape", "load", "read", "summary", "describe",
    }

    def __init__(
        self,
        name: str = "TaskComplexityAgent",
        role: str = "Task Complexity & Routing Specialist",
        room: str = "Room 6 (Evolution)",
    ):
        super().__init__(name=name, role=role, room=room)

    def assess_complexity(self, task_description: str) -> Dict[str, Any]:
        """
        Deterministically classify `task_description` as 'simple', 'medium', or 'complex'
        with an explicit reason and model routing recommendation.

        Args:
            task_description: Natural-language task or query string.

        Returns:
            Dict with keys `label`, `reason`, `score`, `matched_signals`, and `recommended_tier`.
        """
        if not isinstance(task_description, str) or not task_description.strip():
            raise ValueError("TaskComplexityAgent requires a non-empty 'task_description' string.")

        text = task_description.strip()
        lower = text.lower()
        words = re.findall(r"[a-z0-9_]+", lower)
        word_count = len(words)

        complex_hits = sorted([kw for kw in self._COMPLEX_KEYWORDS if kw in lower])
        medium_hits = sorted([kw for kw in self._MEDIUM_KEYWORDS if kw in lower])
        simple_hits = sorted([kw for kw in self._SIMPLE_KEYWORDS if kw in lower])

        clause_connectors = len(re.findall(r"\b(and then|after that|followed by|while|across|combine|versus)\b", lower))

        # Rule-based scoring
        score = 0
        score += len(complex_hits) * 3
        score += len(medium_hits) * 2
        score += clause_connectors * 2
        if word_count > 30:
            score += 2
        elif word_count > 14:
            score += 1

        if score >= 4 or len(complex_hits) >= 2 or (len(complex_hits) >= 1 and len(medium_hits) >= 1):
            label = "complex"
            signals = complex_hits + medium_hits[:2]
            reason = (
                f"Multi-stage or advanced analytical task ({word_count} words; "
                f"signals: {', '.join(signals) if signals else 'multi-clause workflow'})."
            )
            recommended_tier = "large_reasoning_model"
        elif score >= 2 or len(medium_hits) >= 1 or len(complex_hits) == 1:
            label = "medium"
            signals = medium_hits or complex_hits
            reason = (
                f"Standard multi-operation analytical task ({word_count} words; "
                f"signals: {', '.join(signals) if signals else 'moderate length'})."
            )
            recommended_tier = "mid_tier_analytical_model"
        else:
            label = "simple"
            signals = simple_hits
            reason = (
                f"Single-step lookup or basic descriptive request ({word_count} words"
                f"{'; signals: ' + ', '.join(signals) if signals else ''})."
            )
            recommended_tier = "local_fast_model"

        return {
            "label": label,
            "reason": reason,
            "complexity_score": score,
            "word_count": word_count,
            "matched_signals": signals,
            "recommended_tier": recommended_tier,
            "evaluation_method": "rule_based_first_pass",
        }

    def execute(
        self,
        task_description: Optional[str] = None,
        task: str = "Assess task complexity for model routing",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute complexity classification with the standard DataMateAgent envelope.
        """
        desc = (
            task_description
            if task_description is not None
            else (kwargs.get("query") or kwargs.get("request"))
        )
        if not isinstance(desc, str) or not desc.strip():
            raise ValueError("TaskComplexityAgent requires a non-empty 'task_description'.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Classify complexity for: '{desc.strip()[:80]}'",
        )

        assessment = self.assess_complexity(desc)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output_payload = {
            "status": "valid",
            "label": assessment["label"],
            "reason": assessment["reason"],
            "complexity_score": assessment["complexity_score"],
            "recommended_tier": assessment["recommended_tier"],
            "matched_signals": assessment["matched_signals"],
        }

        log.status = "SUCCESS"
        log.output = f"Label={assessment['label']} ({assessment['recommended_tier']})"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output_payload,
            "label": assessment["label"],
            "reason": assessment["reason"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
