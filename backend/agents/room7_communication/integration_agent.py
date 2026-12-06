"""
Room 7 (Communication Hub) - Agent 7.4 (Agent 33): Integration Agent
Connects to one configured external service at a time (CRM, spreadsheet, warehouse, or REST API).
Disabled by default (`enabled=False`) per Room 7 communication hub policy.
Fed by Agent 31 (APIGatewayAgent) and supports writing results through Agent 21 (ExportAgent).
Redacts credentials in service configurations and responses so secrets are never exposed.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from typing import Any, Callable, Dict, Optional

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.agents.room7_communication.api_gateway_agent import sanitize_dict
from backend.agents.room7_communication.external_reasoning_agent import redact_secrets


class IntegrationAgent(DataMateAgent):
    """
    Room 7: Single-Connector External Integration Specialist (Agent 7.4 / Agent 33 in Master Plan).
    Executes requests against one configured external connector at a time when explicitly enabled.
    """

    _SUPPORTED_CONNECTOR_TYPES = {"crm", "spreadsheet", "warehouse", "rest_api", "webhook_sink"}

    def __init__(
        self,
        name: str = "IntegrationAgent",
        role: str = "External Service Connector Specialist",
        room: str = "Room 7 (Communication)",
        enabled: bool = False,
        timeout_seconds: float = 10.0,
        connector_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any], float], Dict[str, Any]]] = None,
    ):
        super().__init__(name=name, role=role, room=room)
        self.enabled = bool(enabled)
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._connector_fn = connector_fn

    def call_service(
        self,
        service_config: Dict[str, Any],
        request_payload: Dict[str, Any],
        enabled: Optional[bool] = None,
        connector_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any], float], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Validate `service_config` and execute a single connector call when enabled.
        """
        if not isinstance(service_config, dict) or not service_config:
            raise ValueError("IntegrationAgent requires a non-empty 'service_config' dictionary.")
        if not isinstance(request_payload, dict):
            raise ValueError("IntegrationAgent requires 'request_payload' to be a dictionary.")

        service_name = str(service_config.get("service_name") or "").strip()
        if not service_name:
            raise ValueError("service_config must include a non-empty 'service_name'.")

        connector_type = str(service_config.get("service_type") or "rest_api").lower().strip()
        if connector_type not in self._SUPPORTED_CONNECTOR_TYPES:
            raise ValueError(
                f"Unsupported service_type '{connector_type}'. "
                f"Supported types: {sorted(self._SUPPORTED_CONNECTOR_TYPES)}"
            )

        safe_config = sanitize_dict(service_config)
        safe_request = sanitize_dict(request_payload)
        is_enabled = self.enabled if enabled is None else bool(enabled)

        if not is_enabled:
            return {
                "status": "disabled",
                "enabled": False,
                "service_name": service_name,
                "service_type": connector_type,
                "sanitized_config": safe_config,
                "response": None,
                "export_handoff": None,
                "reason": "IntegrationAgent is disabled by default. Pass enabled=True to connect.",
            }

        active_fn = connector_fn or self._connector_fn
        if active_fn is None:
            return {
                "status": "unavailable",
                "enabled": True,
                "service_name": service_name,
                "service_type": connector_type,
                "sanitized_config": safe_config,
                "response": None,
                "export_handoff": None,
                "reason": "No external connector transport callable provided for offline mode.",
            }

        try:
            raw_res = active_fn(service_config, request_payload, self.timeout_seconds)
            if not isinstance(raw_res, dict):
                return {
                    "status": "invalid",
                    "enabled": True,
                    "service_name": service_name,
                    "service_type": connector_type,
                    "sanitized_config": safe_config,
                    "response": None,
                    "export_handoff": None,
                    "reason": "External connector returned a non-dict response.",
                }
            safe_res = sanitize_dict(raw_res)
            return {
                "status": "valid",
                "enabled": True,
                "service_name": service_name,
                "service_type": connector_type,
                "sanitized_config": safe_config,
                "sanitized_request": safe_request,
                "response": safe_res,
                "export_handoff": {
                    "target_agent": "ExportAgent",
                    "ready_for_export": True,
                    "record_count": len(safe_res.get("records", [])) if isinstance(safe_res.get("records"), list) else 1,
                },
            }
        except TimeoutError as exc:
            return {
                "status": "timeout",
                "enabled": True,
                "service_name": service_name,
                "service_type": connector_type,
                "sanitized_config": safe_config,
                "response": None,
                "export_handoff": None,
                "reason": f"Connector timed out: {redact_secrets(str(exc))}",
            }
        except Exception as exc:
            return {
                "status": "error",
                "enabled": True,
                "service_name": service_name,
                "service_type": connector_type,
                "sanitized_config": safe_config,
                "response": None,
                "export_handoff": None,
                "reason": f"Connector failure: {redact_secrets(str(exc))}",
            }

    def execute(
        self,
        service_config: Optional[Dict[str, Any]] = None,
        request_payload: Optional[Dict[str, Any]] = None,
        enabled: Optional[bool] = None,
        connector_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any], float], Dict[str, Any]]] = None,
        task: str = "Connect to configured external service",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute single-service integration call with the standard DataMateAgent envelope.
        """
        cfg = service_config if service_config is not None else kwargs.get("config")
        req = request_payload if request_payload is not None else kwargs.get("request", {})
        if not isinstance(cfg, dict) or not cfg:
            raise ValueError("IntegrationAgent requires a non-empty 'service_config' dictionary.")
        if not isinstance(req, dict):
            raise ValueError("IntegrationAgent requires 'request_payload' to be a dictionary.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Connector call to service='{cfg.get('service_name', '')}'",
        )

        result = self.call_service(
            service_config=cfg,
            request_payload=req,
            enabled=enabled,
            connector_fn=connector_fn,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = f"Connector '{result['service_name']}' status={result['status']}"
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
