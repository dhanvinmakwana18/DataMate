"""
Room 7 (Communication Hub) - Agent 7.2 (Agent 31): API Gateway Agent
Exposes DataMate Castle rooms and the MCP Brain through a unified FastAPI route set (`APIRouter`)
and dispatches structured inbound requests.
Disabled by default (`enabled=False`) per Room 7 communication hub policy.
Sanitizes request/response metadata so API keys and tokens are never logged or returned.
Inherits from DataMateAgent (NeMo Toolkit Agent Architecture).
"""

import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter

from backend.agents.base_agent import DataMateAgent, ExecutionLog
from backend.agents.room7_communication.external_reasoning_agent import redact_secrets

_SENSITIVE_KEYS = {"api_key", "apikey", "secret", "token", "password", "authorization", "nvidia_api_key"}


def sanitize_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively redact sensitive credential keys and secret patterns in dictionaries."""
    cleaned: Dict[str, Any] = {}
    for k, v in data.items():
        if str(k).lower().strip() in _SENSITIVE_KEYS:
            cleaned[k] = "[REDACTED]"
        elif isinstance(v, dict):
            cleaned[k] = sanitize_dict(v)
        elif isinstance(v, str):
            cleaned[k] = redact_secrets(v)
        else:
            cleaned[k] = v
    return cleaned


class APIGatewayAgent(DataMateAgent):
    """
    Room 7: Unified FastAPI Gateway Specialist (Agent 7.2 / Agent 31 in Master Plan).
    Provides a single FastAPI route set and request dispatcher serving as the front door
    to the MCP Brain and Castle rooms.
    """

    def __init__(
        self,
        name: str = "APIGatewayAgent",
        role: str = "Unified FastAPI Gateway Specialist",
        room: str = "Room 7 (Communication)",
        enabled: bool = False,
        route_handlers: Optional[Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]] = None,
    ):
        super().__init__(name=name, role=role, room=room)
        self.enabled = bool(enabled)
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = dict(
            route_handlers or {}
        )
        self.router = self._build_fastapi_router()

    def register_route_handler(
        self,
        route: str,
        handler: Callable[[Dict[str, Any]], Dict[str, Any]],
    ) -> None:
        """Register an in-process handler callable for a gateway route (e.g., '/v1/analyze')."""
        if not isinstance(route, str) or not route.strip().startswith("/"):
            raise ValueError("Gateway route must be a non-empty string starting with '/'.")
        self._handlers[route.strip()] = handler

    def _build_fastapi_router(self) -> APIRouter:
        """Build the unified FastAPI APIRouter exposing Castle status and dispatch endpoints."""
        router = APIRouter(prefix="/v1/castle", tags=["castle-gateway"])

        @router.get("/status")
        def gateway_status() -> Dict[str, Any]:
            return {
                "gateway": self.name,
                "enabled": self.enabled,
                "registered_routes": sorted(list(self._handlers.keys())),
            }

        @router.post("/dispatch")
        def gateway_dispatch(request_body: Dict[str, Any]) -> Dict[str, Any]:
            return self.dispatch_request(request_body, enabled=self.enabled)

        return router

    def dispatch_request(
        self,
        request_data: Dict[str, Any],
        enabled: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Validate, sanitize, and route a gateway request to the target handler or status endpoint.
        """
        if not isinstance(request_data, dict) or not request_data:
            raise ValueError("APIGatewayAgent requires a non-empty 'request_data' dictionary.")

        route = str(request_data.get("route") or "").strip()
        if not route.startswith("/"):
            raise ValueError("request_data['route'] must be a valid path starting with '/'.")

        method = str(request_data.get("method") or "POST").upper().strip()
        raw_payload = request_data.get("payload") or {}
        if not isinstance(raw_payload, dict):
            raise ValueError("request_data['payload'] must be a dictionary.")

        safe_payload = sanitize_dict(raw_payload)
        is_enabled = self.enabled if enabled is None else bool(enabled)

        if not is_enabled:
            return {
                "status": "disabled",
                "http_status": 503,
                "enabled": False,
                "route": route,
                "method": method,
                "sanitized_payload": safe_payload,
                "response": None,
                "reason": "APIGatewayAgent is disabled by default. Set enabled=True to accept requests.",
            }

        if route in ("/health", "/v1/castle/status"):
            return {
                "status": "valid",
                "http_status": 200,
                "enabled": True,
                "route": route,
                "method": method,
                "sanitized_payload": safe_payload,
                "response": {
                    "gateway_status": "operational",
                    "registered_routes": sorted(list(self._handlers.keys())),
                },
            }

        handler = self._handlers.get(route)
        if handler is None:
            return {
                "status": "valid",
                "http_status": 200,
                "enabled": True,
                "route": route,
                "method": method,
                "sanitized_payload": safe_payload,
                "response": {
                    "routed_to": "mcp_brain_queue",
                    "accepted": True,
                    "payload_keys": sorted(list(safe_payload.keys())),
                },
            }

        try:
            handler_res = handler(safe_payload)
            safe_res = sanitize_dict(handler_res) if isinstance(handler_res, dict) else {"result": redact_secrets(str(handler_res))}
            return {
                "status": "valid",
                "http_status": 200,
                "enabled": True,
                "route": route,
                "method": method,
                "sanitized_payload": safe_payload,
                "response": safe_res,
            }
        except Exception as exc:
            return {
                "status": "error",
                "http_status": 502,
                "enabled": True,
                "route": route,
                "method": method,
                "sanitized_payload": safe_payload,
                "response": None,
                "reason": f"Downstream handler error: {redact_secrets(str(exc))}",
            }

    def execute(
        self,
        request_data: Optional[Dict[str, Any]] = None,
        enabled: Optional[bool] = None,
        task: str = "Route inbound API gateway request",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Execute API Gateway routing with the standard DataMateAgent envelope.
        """
        req = request_data if request_data is not None else kwargs.get("request")
        if not isinstance(req, dict) or not req:
            raise ValueError("APIGatewayAgent requires a non-empty 'request_data' dictionary.")

        start_time = time.perf_counter()
        task_id = f"task_{int(time.time() * 1000)}"

        log = ExecutionLog(
            task_id=task_id,
            agent_name=self.name,
            agent_role=self.role,
            task_input=f"Gateway {req.get('method', 'POST')} {req.get('route', '')}",
        )

        result = self.dispatch_request(request_data=req, enabled=enabled)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        log.status = "SUCCESS"
        log.output = f"Gateway {result['route']} -> HTTP {result['http_status']} ({result['status']})"
        log.latency_ms = latency_ms
        log.evaluation_score = self.evaluate_execution(log)
        self.history.append(log)

        return {
            "task_id": task_id,
            "agent": self.name,
            "role": self.role,
            "status": "SUCCESS",
            "output": result,
            "http_status": result["http_status"],
            "latency_ms": round(latency_ms, 2),
            "tools_used": len(log.tool_calls),
            "evaluation_score": log.evaluation_score,
        }
