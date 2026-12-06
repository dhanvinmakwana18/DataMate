"""
Room 7 (Communication Hub) - Agent 7.1 (Agent 30): External Reasoning Agent
Provider-neutral optional external model reasoning call for a second opinion.
Disabled by default (`enabled=False`); requires explicit opt-in per DATAMATE_41_AGENTS_DETAILED.md.
Maintains strict provider neutrality (US/EU model defaults only; no mandatory NVIDIA dependency),
enforces rate limiting, handles provider timeouts/errors gracefully, and scrubs any API keys or secrets.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import re
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional

from backend.agents.base_agent import DataMateAgent, ExecutionLog

_SECRET_PATTERN = re.compile(
    r"(nvapi-[A-Za-z0-9_\-]+|sk-[A-Za-z0-9_\-]+|Bearer\s+[A-Za-z0-9_\-\.]+)",
    re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    """Replace any accidental key or bearer token pattern with '[REDACTED]'."""
    if not isinstance(text, str):
        return ""
    return _SECRET_PATTERN.sub("[REDACTED]", text)


class ExternalReasoningAgent(DataMateAgent):
    """
    Room 7: Provider-Neutral External Reasoning Specialist (Agent 7.1 / Agent 30 in Master Plan).
    Provides an optional second-opinion reasoning call when explicitly enabled by the MCP Brain.
    """

    _BLOCKED_ORIGIN_PREFIXES = ("deepseek", "qwen", "baichuan", "yi-", "glm-", "moonshot", "kimi")

    def __init__(
        self,
        name: str = "ExternalReasoningAgent",
        role: str = "Provider-Neutral Second-Opinion Reasoning Specialist",
        room: str = "Room 7 (Communication)",
        enabled: bool = False,
        provider_name: str = "neutral_openai_compatible",
        model_name: str = "mistralai/mistral-large-latest",
        max_calls_per_minute: int = 10,
        timeout_seconds: float = 15.0,
        provider_fn: Optional[Callable[[str, str, float], str]] = None,
    ):
        super().__init__(name=name, role=role, room=room)
        if any(p in model_name.lower() for p in self._BLOCKED_ORIGIN_PREFIXES):
            raise ValueError(
                f"Model '{model_name}' violates project model-origin policy. Use US/EU-origin models only."
            )
        self.enabled = bool(enabled)
        self.provider_name = provider_name.strip() or "neutral_provider"
        self.model_name = model_name.strip()
        self.max_calls_per_minute = max(1, int(max_calls_per_minute))
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._provider_fn = provider_fn
        self._call_timestamps: Deque[float] = deque()

    def _check_rate_limit(self) -> bool:
        """Return True if within the per-minute call budget, pruning timestamps older than 60s."""
        now = time.monotonic()
        while self._call_timestamps and (now - self._call_timestamps[0]) > 60.0:
            self._call_timestamps.popleft()
        if len(self._call_timestamps) >= self.max_calls_per_minute:
            return False
        self._call_timestamps.append(now)
        return True

    def request_second_opinion(
        self,
        prompt: str,
        system_prompt: str = "Provide a concise, evidence-grounded analytical second opinion.",
        enabled: Optional[bool] = None,
        provider_fn: Optional[Callable[[str, str, float], str]] = None,
    ) -> Dict[str, Any]:
        """
        Execute an external reasoning request when explicitly enabled.
        Never exposes credentials or raw exceptions containing secrets.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("ExternalReasoningAgent requires a non-empty 'prompt' string.")

        is_enabled = self.enabled if enabled is None else bool(enabled)
        if not is_enabled:
            return {
                "status": "disabled",
                "enabled": False,
                "provider": self.provider_name,
                "model": self.model_name,
                "response": None,
                "reason": "ExternalReasoningAgent is disabled by default. Pass enabled=True to invoke.",
            }

        if not self._check_rate_limit():
            return {
                "status": "rate_limited",
                "enabled": True,
                "provider": self.provider_name,
                "model": self.model_name,
                "response": None,
                "reason": f"Rate limit exceeded ({self.max_calls_per_minute} calls/min).",
            }

        active_fn = provider_fn or self._provider_fn
        if active_fn is None:
            return {
                "status": "unavailable",
                "enabled": True,
                "provider": self.provider_name,
                "model": self.model_name,
                "response": None,
                "reason": "No external provider callable configured for offline/provider-neutral mode.",
            }

        try:
            raw_reply = active_fn(prompt.strip(), system_prompt.strip(), self.timeout_seconds)
            if not isinstance(raw_reply, str) or not raw_reply.strip():
                return {
                    "status": "invalid",
                    "enabled": True,
                    "provider": self.provider_name,
                    "model": self.model_name,
                    "response": None,
                    "reason": "External provider returned an empty or non-string response.",
                }
            safe_reply = redact_secrets(raw_reply.strip())
            return {
                "status": "valid",
                "enabled": True,
                "provider": self.provider_name,
                "model": self.model_name,
                "response": safe_reply,
                "reason": "Second opinion retrieved successfully.",
            }
        except TimeoutError as exc:
            return {
                "status": "timeout",
                "enabled": True,
                "provider": self.provider_name,
                "model": self.model_name,
                "response": None,
                "reason": f"External provider timed out: {redact_secrets(str(exc))}",
            }
        except Exception as exc:
            return {
                "status": "error",
                "enabled": True,
                "provider": self.provider_name,
                "model": self.model_name,
                "response": None,
                "reason": f"External provider error: {redact_secrets(str(exc))}",
            }

    def execute(
        self,
        prompt: Optional[str] = None,
        system_prompt: str = "Provide a concise, evidence-grounded analytical second opinion.",
        enabled: Optional[bool] = None,
        provider_fn: Optional[Callable[[str, str, float], str]] = None,
        task: str = "Request optional external reasoning second opinion",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute external reasoning call with standard DataMateAgent execution envelope.
        """
        prompt_str = prompt if prompt is not None else kwargs.get("query")
        if not isinstance(prompt_str, str) or not prompt_str.strip():
            raise ValueError("ExternalReasoningAgent requires a non-empty 'prompt' string.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"External reasoning request ({len(prompt_str.strip())} chars)",
        )

        result = self.request_second_opinion(
            prompt=prompt_str,
            system_prompt=system_prompt,
            enabled=enabled,
            provider_fn=provider_fn,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = f"External reasoning status={result['status']} (provider={self.provider_name})"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": result,
            "response": result["response"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }


# Legacy plan alias
ClaudeIntegrationAgent = ExternalReasoningAgent
