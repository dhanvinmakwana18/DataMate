"""
Room 4 (Output & Reporting) - Agent 4.4 (Agent 20): Data Story Agent
Constructs a cohesive narrative from analytical findings ordered into three acts:
1. Context (What the Data Is)
2. Key Dynamics (What Changed & Evidence)
3. Action Plan (What To Do Next)
All numbers and claims are strictly grounded in the input findings and metadata.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from typing import Any, Dict, List, Optional

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class DataStoryAgent(DataMateAgent):
    """
    Room 4: Data Story Specialist (Agent 4.4 / Agent 20 in Master Plan).
    Explains findings sequentially from what the data is, to what changed, to what to do.
    """

    def __init__(
        self,
        name: str = "DataStoryAgent",
        role: str = "Data Storytelling Specialist",
        room: str = "Room 4 (Output)",
    ):
        super().__init__(name=name, role=role, room=room)

    def _normalize_findings(self, findings: Any) -> List[Dict[str, Any]]:
        """Normalize findings from list, BusinessInsightAgent envelope, or dict."""
        if isinstance(findings, dict):
            if "output" in findings and isinstance(findings["output"], dict):
                findings = findings["output"].get("findings", [])
            elif "findings" in findings:
                findings = findings["findings"]

        if not isinstance(findings, list):
            return []

        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(findings):
            if isinstance(item, dict):
                normalized.append({
                    "title": str(item.get("title", f"Finding {idx + 1}")),
                    "statement": str(item.get("statement", item.get("summary", ""))),
                    "impact_level": str(item.get("impact_level", "Medium")),
                    "recommended_action": str(item.get("recommended_action", "")),
                    "evidence": item.get("evidence", {}),
                })
            elif isinstance(item, str) and item.strip():
                normalized.append({
                    "title": f"Finding {idx + 1}",
                    "statement": item.strip(),
                    "impact_level": "Medium",
                    "recommended_action": "",
                    "evidence": {},
                })
        return normalized

    def build_story(
        self,
        findings: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
        forecast: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Build a structured 3-section narrative ('what_the_data_is', 'what_changed', 'what_to_do').
        """
        meta = metadata or {}
        dataset_name = meta.get("dataset_name", "the analyzed dataset")
        num_rows = meta.get("num_rows")
        num_cols = meta.get("num_columns")
        dq_score = meta.get("dq_score")

        # Section 1: What the data is
        scope_parts = [f"This analysis examined {dataset_name}"]
        if num_rows is not None and num_cols is not None:
            scope_parts.append(f"spanning {num_rows} records and {num_cols} attributes")
        if dq_score is not None:
            scope_parts.append(f"with a verified data quality score of {dq_score}/100")
        section_what_is = (
            " ".join(scope_parts)
            + f", surfacing {len(findings)} evidence-backed analytical finding(s)."
        )

        # Section 2: What changed / key patterns discovered
        change_sentences: List[str] = []
        for f in findings:
            stmt = f["statement"].strip().rstrip(".")
            change_sentences.append(f"[{f['impact_level']} Impact — {f['title']}] {stmt}.")

        if isinstance(forecast, dict) and forecast.get("forecast"):
            fc_vals = forecast["forecast"]
            change_sentences.append(
                f"Time-series projection ({forecast.get('selected_model', 'baseline')}) "
                f"estimates {len(fc_vals)} future steps moving from {fc_vals[0]} to {fc_vals[-1]}."
            )
        section_what_changed = " ".join(change_sentences)

        # Section 3: What to do next
        actions: List[str] = []
        for f in findings:
            act = f.get("recommended_action", "").strip()
            if act:
                actions.append(f"For {f['title']}: {act}")
        if not actions:
            actions.append("Continue monitoring core dataset metrics and review anomalies with domain owners.")
        section_what_to_do = " ".join(actions)

        narrative_text = (
            f"1. What the Data Is:\n{section_what_is}\n\n"
            f"2. What Changed & Key Patterns:\n{section_what_changed}\n\n"
            f"3. What To Do Next:\n{section_what_to_do}"
        )

        return {
            "sections": {
                "what_the_data_is": section_what_is,
                "what_changed": section_what_changed,
                "what_to_do": section_what_to_do,
            },
            "narrative_text": narrative_text,
            "findings_covered": len(findings),
        }

    def execute(
        self,
        findings: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
        forecast: Optional[Dict[str, Any]] = None,
        task: str = "Construct evidence-backed data narrative",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute data storytelling synthesis.
        """
        raw_findings = findings if findings is not None else kwargs.get("business_insights")
        norm_findings = self._normalize_findings(raw_findings)
        if not norm_findings:
            raise ValueError("DataStoryAgent requires a non-empty 'findings' list or dict.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Build data narrative from {len(norm_findings)} finding(s)",
        )

        story = self.build_story(
            findings=norm_findings,
            metadata=metadata,
            forecast=forecast,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output_payload = {
            "status": "valid",
            "narrative_text": story["narrative_text"],
            "sections": story["sections"],
            "findings_covered": story["findings_covered"],
        }

        log.status = "SUCCESS"
        log.output = story["narrative_text"]
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output_payload,
            "narrative_text": story["narrative_text"],
            "sections": story["sections"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
