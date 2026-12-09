"""Gate client contract tests — fully offline, Gate stubbed at HTTP."""

from __future__ import annotations

import json

import pytest

from helpers import RECORD_ID, GateStub, run, verdict_body
from runledge_litellm.client import (
    Allowed,
    Blocked,
    GateCheckInput,
    GateClient,
    GateUnavailableError,
    PendingApproval,
    Shaped,
    parse_gate_verdict,
    reason_from_checks,
    GateCheck,
)

CHECK = GateCheckInput(
    agent="test-agent",
    action_type="llm.call",
    target_system="openai/gpt-4o",
    summary="LLM call to openai/gpt-4o",
    metadata={"model": "openai/gpt-4o"},
)


def make_client(stub: GateStub) -> GateClient:
    return GateClient(
        base_url="https://runledge.com",
        api_key="rlk_test_key",
        transport=stub.transport(),
    )


def test_preflight_request_shape():
    stub = GateStub()
    client = make_client(stub)
    run(client.check(CHECK))
    assert len(stub.requests) == 1
    path, body, headers = stub.requests[0]
    assert path == "/api/public/v1/preflight"
    # The body is exactly { action: {...} } — nested, nothing else.
    assert set(body.keys()) == {"action"}
    action = body["action"]
    assert action["agent"] == "test-agent"
    assert action["action_type"] == "llm.call"
    assert action["target_system"] == "openai/gpt-4o"
    assert action["metadata"]["summary"] == "LLM call to openai/gpt-4o"
    assert action["metadata"]["model"] == "openai/gpt-4o"
    # No open_approval field anywhere (it exists only on the MCP tool).
    assert "open_approval" not in json.dumps(body)
    assert headers["authorization"] == "Bearer rlk_test_key"


def test_verdict_allowed_and_shaped():
    stub = GateStub(preflight_body=verdict_body("allowed"))
    verdict = run(make_client(stub).check(CHECK))
    assert isinstance(verdict, Allowed)
    assert verdict.decision_record_id == RECORD_ID

    stub = GateStub(preflight_body=verdict_body("shaped"))
    verdict = run(make_client(stub).check(CHECK))
    assert isinstance(verdict, Shaped)


def test_verdict_blocked_reason_from_failed_checks_only():
    checks = [
        {"name": "Spend cap", "passed": False, "effect": "block"},
        {"name": "Destination allowlist", "passed": True, "effect": "block"},
        {"name": "PII screen", "passed": False, "effect": "block"},
    ]
    stub = GateStub(preflight_body=verdict_body("blocked", checks=checks))
    verdict = run(make_client(stub).check(CHECK))
    assert isinstance(verdict, Blocked)
    assert "Spend cap (block)" in verdict.reason
    assert "PII screen (block)" in verdict.reason
    assert "Destination allowlist" not in verdict.reason


def test_verdict_pending_approval():
    stub = GateStub(preflight_body=verdict_body("pending_approval"))
    verdict = run(make_client(stub).check(CHECK))
    assert isinstance(verdict, PendingApproval)
    assert verdict.decision_record_id == RECORD_ID


def test_pending_without_record_id_is_unavailable():
    stub = GateStub(preflight_body=verdict_body("pending_approval", record_id=None))
    with pytest.raises(GateUnavailableError):
        run(make_client(stub).check(CHECK))


def test_unknown_decision_is_unavailable():
    with pytest.raises(GateUnavailableError):
        parse_gate_verdict({"data": {"decision": "held"}})
    with pytest.raises(GateUnavailableError):
        parse_gate_verdict({"not": "an object with a decision"})
    with pytest.raises(GateUnavailableError):
        parse_gate_verdict(["not", "a", "dict"])


def test_http_error_and_bad_json_and_transport_failure_are_unavailable():
    stub = GateStub(preflight_status=500, preflight_body={"error": "boom"})
    with pytest.raises(GateUnavailableError) as excinfo:
        run(make_client(stub).check(CHECK))
    assert excinfo.value.status == 500

    stub = GateStub(preflight_raw=b"<html>not json</html>")
    with pytest.raises(GateUnavailableError):
        run(make_client(stub).check(CHECK))

    stub = GateStub(fail_preflight=True)
    with pytest.raises(GateUnavailableError):
        run(make_client(stub).check(CHECK))


def test_reason_from_checks_empty():
    assert reason_from_checks([]) == "No failed check was reported."
    assert reason_from_checks([GateCheck(name="X", passed=True)]) == "No failed check was reported."


def test_open_approval_body_and_outcomes():
    stub = GateStub(approvals_status=200)
    client = make_client(stub)
    result = run(client.open_approval(CHECK, RECORD_ID))
    assert result.kind == "opened"
    bodies = stub.bodies_for("/approvals")
    assert len(bodies) == 1
    body = bodies[0]
    assert body["decision_record_id"] == RECORD_ID
    assert body["idempotency_key"] == RECORD_ID
    assert body["requested_by"] == "test-agent"
    assert body["summary"] == "LLM call to openai/gpt-4o"
    assert body["proposed_action"] == client.build_action(CHECK)

    stub = GateStub(approvals_status=403)
    result = run(make_client(stub).open_approval(CHECK, RECORD_ID))
    assert result.kind == "forbidden"

    stub = GateStub(approvals_status=500)
    result = run(make_client(stub).open_approval(CHECK, RECORD_ID))
    assert result.kind == "failed"
    assert result.status == 500


def test_record_action_flat_body_and_outcomes():
    record = {
        "agent": "test-agent",
        "action_type": "llm.call",
        "target_system": "openai/gpt-4o",
        "status": "executed",
        "model_cost_usd": 0.0123,
    }
    stub = GateStub(actions_status=200)
    result = run(make_client(stub).record_action(record))
    assert result.kind == "recorded"
    bodies = stub.bodies_for("/actions")
    assert bodies == [record]  # sent flat, exactly as given — not nested

    stub = GateStub(actions_status=403)
    result = run(make_client(stub).record_action(record))
    assert result.kind == "forbidden"

    stub = GateStub(fail_actions=True)
    result = run(make_client(stub).record_action(record))
    assert result.kind == "failed"  # never raises
