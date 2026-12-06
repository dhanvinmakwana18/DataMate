"""
Focused offline verification & integration test suite for Room 7 (Communication Hub | Agents 30-33).
All external calls use mocks; no live network requests or real credentials are used.
"""

import json
import pytest

from backend.agents.room7_communication import (
    AGENTS,
    ExternalReasoningAgent,
    APIGatewayAgent,
    WebhookAgent,
    IntegrationAgent,
    DataCommunicationRoom,
)


def test_external_reasoning_agent_offline_and_redaction():
    """Verify Agent 30 is off by default, provider-neutral when enabled, and redacts secrets."""
    assert AGENTS == [
        ExternalReasoningAgent,
        APIGatewayAgent,
        WebhookAgent,
        IntegrationAgent,
    ]

    agent = ExternalReasoningAgent()
    # 1. Disabled by default
    disabled_res = agent.execute(prompt="Review anomaly threshold selection")
    assert disabled_res["status"] == "SUCCESS"
    assert disabled_res["output"]["status"] == "disabled"
    assert disabled_res["output"]["enabled"] is False
    assert disabled_res["output"]["response"] is None

    # 2. Enabled with mock provider callable + secret scrubbing
    def mock_provider(prompt: str, sys_prompt: str, timeout: float) -> str:
        return "Second opinion: IQR threshold 1.5 is appropriate (auth Bearer secret_tok_123)."

    enabled_res = agent.execute(
        prompt="Review anomaly threshold selection",
        enabled=True,
        provider_fn=mock_provider,
    )
    assert enabled_res["output"]["status"] == "valid"
    assert "[REDACTED]" in enabled_res["output"]["response"]
    assert "secret_tok_123" not in enabled_res["output"]["response"]

    # 3. Timeout handling
    def timeout_provider(prompt: str, sys_prompt: str, timeout: float) -> str:
        raise TimeoutError("Mock provider timed out")

    timeout_res = agent.execute(
        prompt="Review anomaly threshold selection",
        enabled=True,
        provider_fn=timeout_provider,
    )
    assert timeout_res["output"]["status"] == "timeout"

    # 4. Reject disallowed model origins and empty prompt
    with pytest.raises(ValueError):
        ExternalReasoningAgent(model_name="deepseek-r1")

    with pytest.raises(ValueError):
        agent.execute(prompt="   ")


def test_api_gateway_agent_routing_and_sanitization():
    """Verify Agent 31 is disabled by default, routes when enabled, and sanitizes credentials."""
    gw = APIGatewayAgent()

    # 1. Disabled by default
    dis_res = gw.execute(
        request_data={"route": "/v1/analyze", "method": "POST", "payload": {"query": "Sales Q1"}}
    )
    assert dis_res["output"]["status"] == "disabled"
    assert dis_res["output"]["http_status"] == 503

    # 2. Register route handler and invoke with enabled=True
    gw.register_route_handler("/v1/analyze", lambda body: {"handled": True, "query": body.get("query")})
    en_res = gw.execute(
        request_data={
            "route": "/v1/analyze",
            "method": "POST",
            "payload": {"query": "Sales Q1", "api_key": "sensitive_value"},
        },
        enabled=True,
    )
    assert en_res["output"]["status"] == "valid"
    assert en_res["output"]["http_status"] == 200
    assert en_res["output"]["sanitized_payload"]["api_key"] == "[REDACTED]"
    assert en_res["output"]["response"]["handled"] is True

    with pytest.raises(ValueError):
        gw.execute(request_data={"route": "invalid_route_no_slash"})


def test_webhook_agent_hmac_verification():
    """Verify Agent 32 checks HMAC-SHA256 signatures and queues verified events for Room 1."""
    wh = WebhookAgent()
    payload = {"dataset": "orders_2026.csv", "rows": 1200}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    test_secret = "webhook_test_signing_secret"
    valid_sig = f"sha256={WebhookAgent.compute_hmac_sha256(canonical.encode('utf-8'), test_secret)}"

    # 1. Disabled by default
    dis_res = wh.execute(payload=payload, signature=valid_sig, secret=test_secret)
    assert dis_res["output"]["status"] == "disabled"
    assert dis_res["output"]["verified"] is False

    # 2. Valid signature when enabled
    ok_res = wh.execute(
        payload=payload,
        signature=valid_sig,
        secret=test_secret,
        event_type="dataset.ingested",
        source="crm_webhook",
        enabled=True,
    )
    assert ok_res["output"]["status"] == "valid"
    assert ok_res["output"]["verified"] is True
    assert ok_res["output"]["queued"] is True
    assert ok_res["output"]["event_record"]["target_room"] == "Room 1 (Ingestion)"

    # 3. Invalid signature rejected
    bad_res = wh.execute(
        payload=payload,
        signature="sha256=0000deadbeef",
        secret=test_secret,
        enabled=True,
    )
    assert bad_res["output"]["status"] == "invalid"
    assert bad_res["output"]["verified"] is False

    with pytest.raises(ValueError):
        wh.execute(payload={})


def test_integration_agent_connector_and_redaction():
    """Verify Agent 33 connects to one configured external service with mocked transport."""
    integ = IntegrationAgent()
    cfg = {
        "service_name": "salesforce_crm",
        "service_type": "crm",
        "endpoint": "https://crm.example.com/api/leads",
        "token": "crm_secret_token",
    }

    # 1. Disabled by default
    dis_res = integ.execute(service_config=cfg, request_payload={"limit": 10})
    assert dis_res["output"]["status"] == "disabled"
    assert dis_res["output"]["sanitized_config"]["token"] == "[REDACTED]"

    # 2. Enabled with mock connector callable
    def mock_connector(c: dict, r: dict, timeout: float) -> dict:
        return {"records": [{"id": 1, "segment": "Enterprise"}], "synced": True}

    en_res = integ.execute(
        service_config=cfg,
        request_payload={"limit": 10},
        enabled=True,
        connector_fn=mock_connector,
    )
    assert en_res["output"]["status"] == "valid"
    assert en_res["output"]["response"]["synced"] is True
    assert en_res["output"]["export_handoff"]["target_agent"] == "ExportAgent"
    assert en_res["output"]["export_handoff"]["record_count"] == 1

    with pytest.raises(ValueError):
        integ.execute(
            service_config={"service_name": "bad", "service_type": "unsupported_type"},
            request_payload={},
        )


def test_data_communication_room_integration():
    """Verify end-to-end DataCommunicationRoom coordination across Agents 30 to 33."""
    payload = {"table": "revenue_q3", "action": "sync"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    secret = "room7_hmac_secret"
    sig = WebhookAgent.compute_hmac_sha256(canonical.encode("utf-8"), secret)

    room = DataCommunicationRoom(
        enabled=True,
        provider_fn=lambda p, s, t: "Confirmed: revenue growth is statistically significant.",
        connector_fn=lambda c, r, t: {"records": [{"region": "EMEA", "revenue": 420000}]},
    )

    result = room.execute(
        gateway_request={
            "route": "/v1/integrate",
            "method": "POST",
            "payload": {
                "service_config": {"service_name": "snowflake_dw", "service_type": "warehouse"},
                "request_payload": {"query_id": "q_101"},
            },
        },
        webhook_event={
            "payload": payload,
            "signature": sig,
            "secret": secret,
            "event_type": "warehouse.sync",
            "source": "snowflake",
        },
        integration_request={
            "service_config": {"service_name": "hubspot_crm", "service_type": "crm"},
            "request_payload": {"cohort": "2026_Q3"},
        },
        reasoning_prompt="Validate whether EMEA revenue trend requires seasonal adjustment.",
    )

    assert result["status"] == "SUCCESS"
    assert len(result["agents_executed"]) == 4
    assert result["gateway"]["status"] == "valid"
    assert result["gateway"]["response"]["status"] == "valid"
    assert result["webhook"]["verified"] is True
    assert result["integration"]["status"] == "valid"
    assert result["external_reasoning"]["status"] == "valid"
