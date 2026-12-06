"""
Room 7 (Communication Hub) - Agent 7.3 (Agent 32): Webhook Agent
Receives and verifies HMAC-SHA256 signed inbound webhook events and queues verified
event records to trigger Room 1 Ingestion (Agents 1 to 5).
Disabled by default (`enabled=False`) per Room 7 communication hub policy.
Never exposes webhook secrets or embedded credentials in logs or outputs.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

from collections import deque
from datetime import datetime
import hashlib
import hmac
import json
import time
from typing import Any, Deque, Dict, Optional, Union

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.agents.room7_communication.api_gateway_agent import sanitize_dict


class WebhookAgent(DataMateAgent):
    """
    Room 7: Signed Inbound Webhook Specialist (Agent 7.3 / Agent 32 in Master Plan).
    Verifies HMAC-SHA256 webhook signatures in constant time and queues verified event records
    for Room 1 Ingestion.
    """

    def __init__(
        self,
        name: str = "WebhookAgent",
        role: str = "Signed Inbound Webhook Specialist",
        room: str = "Room 7 (Communication)",
        enabled: bool = False,
        max_queue_size: int = 1000,
    ):
        super().__init__(name=name, role=role, room=room)
        self.enabled = bool(enabled)
        self.max_queue_size = max(1, int(max_queue_size))
        self.event_queue: Deque[Dict[str, Any]] = deque(maxlen=self.max_queue_size)

    @staticmethod
    def compute_hmac_sha256(payload_bytes: bytes, secret: str) -> str:
        """Compute hex HMAC-SHA256 digest for `payload_bytes` using `secret`."""
        return hmac.new(
            secret.encode("utf-8"),
            payload_bytes,
            hashlib.sha256,
        ).hexdigest()

    def process_webhook(
        self,
        payload: Union[Dict[str, Any], str],
        signature: Optional[str] = None,
        secret: Optional[str] = None,
        event_type: str = "dataset.uploaded",
        source: str = "external_webhook",
        enabled: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Verify a signed inbound webhook payload and return an event record.
        """
        if isinstance(payload, dict):
            if not payload:
                raise ValueError("WebhookAgent requires a non-empty 'payload'.")
            canonical_str = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            parsed_dict = payload
        elif isinstance(payload, str) and payload.strip():
            canonical_str = payload.strip()
            try:
                parsed_obj = json.loads(canonical_str)
                parsed_dict = parsed_obj if isinstance(parsed_obj, dict) else {"raw_body": parsed_obj}
            except json.JSONDecodeError as exc:
                raise ValueError(f"Webhook payload string is not valid JSON: {exc}") from exc
        else:
            raise ValueError("WebhookAgent requires a non-empty dict or JSON string 'payload'.")

        is_enabled = self.enabled if enabled is None else bool(enabled)
        safe_payload = sanitize_dict(parsed_dict)

        if not is_enabled:
            return {
                "status": "disabled",
                "enabled": False,
                "verified": False,
                "queued": False,
                "event_record": None,
                "reason": "WebhookAgent is disabled by default. Pass enabled=True to process events.",
            }

        if not isinstance(secret, str) or not secret.strip():
            return {
                "status": "invalid",
                "enabled": True,
                "verified": False,
                "queued": False,
                "event_record": None,
                "reason": "Missing webhook signing secret for HMAC verification.",
            }

        if not isinstance(signature, str) or not signature.strip():
            return {
                "status": "invalid",
                "enabled": True,
                "verified": False,
                "queued": False,
                "event_record": None,
                "reason": "Missing inbound webhook signature header.",
            }

        clean_sig = signature.strip()
        if clean_sig.lower().startswith("sha256="):
            clean_sig = clean_sig.split("=", 1)[1].strip()

        expected_sig = self.compute_hmac_sha256(canonical_str.encode("utf-8"), secret.strip())
        if not hmac.compare_digest(clean_sig.lower(), expected_sig.lower()):
            return {
                "status": "invalid",
                "enabled": True,
                "verified": False,
                "queued": False,
                "event_record": None,
                "reason": "HMAC-SHA256 signature verification failed.",
            }

        event_record = {
            "event_id": f"evt_{int(time.time() * 1000)}_{len(self.event_queue) + 1}",
            "received_at": datetime.now().isoformat(),
            "event_type": event_type.strip() or "dataset.uploaded",
            "source": source.strip() or "external_webhook",
            "verified": True,
            "target_room": "Room 1 (Ingestion)",
            "sanitized_payload": safe_payload,
        }
        self.event_queue.append(event_record)

        return {
            "status": "valid",
            "enabled": True,
            "verified": True,
            "queued": True,
            "queue_depth": len(self.event_queue),
            "event_record": event_record,
        }

    def execute(
        self,
        payload: Optional[Union[Dict[str, Any], str]] = None,
        signature: Optional[str] = None,
        secret: Optional[str] = None,
        event_type: str = "dataset.uploaded",
        source: str = "external_webhook",
        enabled: Optional[bool] = None,
        task: str = "Verify and queue signed inbound webhook event",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute webhook signature verification and queueing with the standard DataMateAgent envelope.
        """
        body = payload if payload is not None else kwargs.get("http_payload")
        if body is None:
            raise ValueError("WebhookAgent requires a non-empty 'payload'.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Verify inbound webhook event_type='{event_type}' from source='{source}'",
        )

        result = self.process_webhook(
            payload=body,
            signature=signature,
            secret=secret,
            event_type=event_type,
            source=source,
            enabled=enabled,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = f"Webhook status={result['status']} (verified={result['verified']})"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": result,
            "event_record": result["event_record"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
