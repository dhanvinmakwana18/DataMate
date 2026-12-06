"""
Room 7: Communication Hub Agents
Agents 30 to 33 for External Reasoning, Unified API Gateway, Signed Webhooks, and External Integrations.
All four agents are disabled by default (`enabled=False`) and require explicit opt-in.
"""

from .external_reasoning_agent import ExternalReasoningAgent, ClaudeIntegrationAgent
from .api_gateway_agent import APIGatewayAgent
from .webhook_agent import WebhookAgent
from .integration_agent import IntegrationAgent
from .room_orchestrator import DataCommunicationRoom, CommunicationRoom

AGENTS = [
    ExternalReasoningAgent,
    APIGatewayAgent,
    WebhookAgent,
    IntegrationAgent,
]

__all__ = [
    "ExternalReasoningAgent",
    "ClaudeIntegrationAgent",
    "APIGatewayAgent",
    "WebhookAgent",
    "IntegrationAgent",
    "DataCommunicationRoom",
    "CommunicationRoom",
    "AGENTS",
]
