"""
Room 6 (Evolution & Creation) - Agent 6.1 (Agent 26): Agent Creator Agent
Writes a structured agent specification from a user or domain request.
Enforces the architectural rule from DATAMATE_41_AGENTS_DETAILED.md and DATAMATE_AI_CONTEXT.md:
Spec only, no automatic code generation or production deployment (`spec_only=True`, `auto_deploy=False`).
Connects to Agent 27 (TaskComplexityAgent) for complexity labeling and requires human review.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from backend.agents.base_agent import DataMateAgent, ExecutionLog


class AgentCreatorAgent(DataMateAgent):
    """
    Room 6: Agent Specification Architect (Agent 6.1 / Agent 26 in Master Plan).
    Produces a structured, reviewable agent specification from a domain/user request
    without generating or deploying production code.
    """

    def __init__(
        self,
        name: str = "AgentCreatorAgent",
        role: str = "Agent Specification Architect",
        room: str = "Room 6 (Evolution)",
    ):
        super().__init__(name=name, role=role, room=room)

    @staticmethod
    def _derive_class_name(request: str, domain: str) -> str:
        """Derive a canonical PascalCase `*Agent` class name from a request or domain."""
        words = re.findall(r"[A-Za-z0-9]+", f"{domain} {request}")
        stop_words = {
            "create", "build", "make", "an", "a", "the", "agent", "for", "that",
            "to", "with", "and", "or", "in", "on", "of", "by", "from", "new",
            "specialist", "please", "need", "want", "analyze", "analyzes",
        }
        filtered = [w.capitalize() for w in words if w.lower() not in stop_words]
        stem = "".join(filtered[:3]) if filtered else "CustomSpecialist"
        if not stem.endswith("Agent"):
            stem = f"{stem}Agent"
        return stem

    @staticmethod
    def _derive_snake_filename(class_name: str) -> str:
        """Convert a PascalCase agent class name into a snake_case `_agent.py` filename."""
        s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", class_name)
        snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
        if not snake.endswith("_agent"):
            snake = f"{snake}_agent"
        return f"{snake}.py"

    def build_spec(
        self,
        request: str,
        domain: str = "general",
        required_inputs: Optional[List[str]] = None,
        expected_outputs: Optional[List[str]] = None,
        complexity_assessment: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Draft a structured agent specification dictionary for human review.

        Args:
            request: Natural-language description of the requested agent capability.
            domain: Target domain or room (e.g., 'sales', 'finance', 'manufacturing').
            required_inputs: Optional explicit list of input field names.
            expected_outputs: Optional explicit list of output field names.
            complexity_assessment: Optional output from TaskComplexityAgent (Agent 27).

        Returns:
            Dictionary containing the structured agent specification.
        """
        if not isinstance(request, str) or not request.strip():
            raise ValueError("AgentCreatorAgent requires a non-empty 'request' string.")

        clean_req = request.strip()
        clean_domain = (domain or "general").strip().lower()
        class_name = self._derive_class_name(clean_req, clean_domain)
        file_name = self._derive_snake_filename(class_name)

        inputs = required_inputs or ["df", "target_column", "config"]
        outputs = expected_outputs or ["status", "findings", "evidence_metrics"]

        spec: Dict[str, Any] = {
            "spec_id": f"spec_{int(time.time() * 1000)}",
            "created_at": datetime.now().isoformat(),
            "proposed_agent_name": class_name,
            "proposed_file_name": file_name,
            "target_domain": clean_domain,
            "base_class": "DataMateAgent",
            "request_summary": clean_req,
            "responsibilities": [
                f"Validate input data and parameters for: {clean_req}",
                "Compute deterministic, evidence-backed metrics without LLM math fabrication",
                "Return standard DataMateAgent execution envelope with traceable metrics",
            ],
            "input_contract": {
                "required_fields": list(inputs),
                "validation_policy": "Raise ValueError with a clear message on invalid or empty input",
            },
            "output_contract": {
                "envelope_fields": [
                    "task_id",
                    "agent",
                    "role",
                    "status",
                    "output",
                    "latency_ms",
                    "tools_used",
                    "evaluation_score",
                ],
                "payload_fields": list(outputs),
            },
            "safety_constraints": {
                "allow_shell_calls": False,
                "allow_unapproved_network": False,
                "allowed_write_directory": "outputs/",
                "requires_safety_validator_gate": True,
            },
            "complexity_check": complexity_assessment,
            "spec_only": True,
            "code_generated": False,
            "auto_deploy": False,
            "human_review_required": True,
            "review_status": "PENDING_HUMAN_REVIEW",
        }
        return spec

    def execute(
        self,
        request: Optional[str] = None,
        domain: str = "general",
        required_inputs: Optional[List[str]] = None,
        expected_outputs: Optional[List[str]] = None,
        complexity_assessment: Optional[Dict[str, Any]] = None,
        task: str = "Draft agent specification for human review",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute agent specification drafting with the standard DataMateAgent envelope.
        """
        req_str = request if request is not None else kwargs.get("specification")
        if not isinstance(req_str, str) or not req_str.strip():
            raise ValueError("AgentCreatorAgent requires a non-empty 'request' string.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Draft agent spec for request: '{req_str.strip()[:80]}'",
        )

        spec = self.build_spec(
            request=req_str,
            domain=domain,
            required_inputs=required_inputs,
            expected_outputs=expected_outputs,
            complexity_assessment=complexity_assessment,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        output_payload = {
            "status": "valid",
            "agent_spec": spec,
            "spec_only": True,
            "auto_deploy": False,
            "human_review_required": True,
        }

        log.status = "SUCCESS"
        log.output = f"Drafted spec '{spec['proposed_agent_name']}' (PENDING_HUMAN_REVIEW)"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": output_payload,
            "agent_spec": spec,
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
