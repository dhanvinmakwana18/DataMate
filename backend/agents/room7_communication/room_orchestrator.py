"""
Room 7 (Communication Hub) - Room Orchestrator
Coordinates Agents 30 to 33:
- Agent 30: ExternalReasoningAgent (provider-neutral optional second-opinion reasoning, off by default)
- Agent 31: APIGatewayAgent (unified FastAPI route set & front door to MCP Brain, off by default)
- Agent 32: WebhookAgent (HMAC-SHA256 signed inbound event verifier & queue for Room 1, off by default)
- Agent 33: IntegrationAgent (single-service external connector fed by Agent 31, off by default)
"""

from typing import Any, Callable, Dict, Optional, Union

from backend.agents.room7_communication.external_reasoning_agent import ExternalReasoningAgent
from backend.agents.room7_communication.api_gateway_agent import APIGatewayAgent
from backend.agents.room7_communication.webhook_agent import WebhookAgent
from backend.agents.room7_communication.integration_agent import IntegrationAgent


class DataCommunicationRoom:
    """
    Room 7: Communication Hub Orchestrator.
    All four agents default to `enabled=False` and require explicit opt-in per call or config.
    """

    def __init__(
        self,
        enabled: bool = False,
        provider_fn: Optional[Callable[[str, str, float], str]] = None,
        connector_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any], float], Dict[str, Any]]] = None,
    ):
        self.enabled = bool(enabled)
        self.reasoning_agent = ExternalReasoningAgent(
            enabled=self.enabled,
            provider_fn=provider_fn,
        )
        self.gateway_agent = APIGatewayAgent(enabled=self.enabled)
        self.webhook_agent = WebhookAgent(enabled=self.enabled)
        self.integration_agent = IntegrationAgent(
            enabled=self.enabled,
            connector_fn=connector_fn,
        )

        # Wire Agent 31 (APIGatewayAgent) -> Agent 33 (IntegrationAgent)
        self.gateway_agent.register_route_handler(
            "/v1/integrate",
            self._handle_gateway_integration,
        )

    def _handle_gateway_integration(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Internal route handler connecting APIGatewayAgent (31) to IntegrationAgent (33)."""
        service_cfg = payload.get("service_config") or {
            "service_name": payload.get("service_name", "default_connector"),
            "service_type": payload.get("service_type", "rest_api"),
        }
        req_body = payload.get("request_payload") or payload
        res = self.integration_agent.execute(
            service_config=service_cfg,
            request_payload=req_body,
            enabled=True,
        )
        return res["output"]

    def execute(
        self,
        gateway_request: Optional[Dict[str, Any]] = None,
        webhook_event: Optional[Dict[str, Any]] = None,
        integration_request: Optional[Dict[str, Any]] = None,
        reasoning_prompt: Optional[str] = None,
        enabled: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Execute configured Room 7 communication hub operations:
        - `gateway_request`: routed through Agent 31 (`APIGatewayAgent`)
        - `webhook_event`: verified and queued by Agent 32 (`WebhookAgent`)
        - `integration_request`: executed by Agent 33 (`IntegrationAgent`)
        - `reasoning_prompt`: evaluated by Agent 30 (`ExternalReasoningAgent`)
        """
        if (
            gateway_request is None
            and webhook_event is None
            and integration_request is None
            and reasoning_prompt is None
        ):
            raise ValueError(
                "DataCommunicationRoom requires at least one of: "
                "'gateway_request', 'webhook_event', 'integration_request', or 'reasoning_prompt'."
            )

        is_enabled = self.enabled if enabled is None else bool(enabled)
        agents_executed = []

        gateway_out: Optional[Dict[str, Any]] = None
        if gateway_request is not None:
            gw_res = self.gateway_agent.execute(
                request_data=gateway_request,
                enabled=is_enabled,
            )
            gateway_out = gw_res["output"]
            agents_executed.append(self.gateway_agent.name)

        webhook_out: Optional[Dict[str, Any]] = None
        if webhook_event is not None:
            wh_res = self.webhook_agent.execute(
                payload=webhook_event.get("payload"),
                signature=webhook_event.get("signature"),
                secret=webhook_event.get("secret"),
                event_type=str(webhook_event.get("event_type", "dataset.uploaded")),
                source=str(webhook_event.get("source", "external_webhook")),
                enabled=is_enabled,
            )
            webhook_out = wh_res["output"]
            agents_executed.append(self.webhook_agent.name)

        integration_out: Optional[Dict[str, Any]] = None
        if integration_request is not None:
            int_res = self.integration_agent.execute(
                service_config=integration_request.get("service_config"),
                request_payload=integration_request.get("request_payload", {}),
                enabled=is_enabled,
            )
            integration_out = int_res["output"]
            agents_executed.append(self.integration_agent.name)

        reasoning_out: Optional[Dict[str, Any]] = None
        if reasoning_prompt is not None:
            ext_res = self.reasoning_agent.execute(
                prompt=reasoning_prompt,
                enabled=is_enabled,
            )
            reasoning_out = ext_res["output"]
            agents_executed.append(self.reasoning_agent.name)

        return {
            "status": "SUCCESS",
            "enabled": is_enabled,
            "gateway": gateway_out,
            "webhook": webhook_out,
            "integration": integration_out,
            "external_reasoning": reasoning_out,
            "agents_executed": agents_executed,
        }


# Alias for naming consistency
CommunicationRoom = DataCommunicationRoom
