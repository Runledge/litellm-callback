"""Callback tests — fully offline, Gate stubbed at the HTTP layer."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from helpers import RECORD_ID, GateStub, run, verdict_body
from runledge_litellm.callback import HTTPException, RunledgeGateCallback
from runledge_litellm.client import GateClient
from runledge_litellm.config import RunledgeConfig

SECRET = "sk-secret-argument-value-1234567890"

BLOCKED_CHECKS = [
    {"name": "Spend cap", "passed": False, "effect": "block"},
    {"name": "Destination allowlist", "passed": True, "effect": "block"},
]


def make_callback(stub: GateStub, mode: str = "enforce", on_outage: str = "allow",
                  api_key: str | None = "rlk_test_key") -> RunledgeGateCallback:
    config = RunledgeConfig(
        api_key=api_key, agent_name="test-agent", mode=mode, on_outage=on_outage
    )
    client = GateClient(
        base_url="https://runledge.com", api_key=api_key or "", transport=stub.transport()
    )
    return RunledgeGateCallback(config=config, client=client)


def sample_data() -> dict:
    return {
        "model": "openai/gpt-4o",
        "messages": [{"role": "user", "content": "weather in SF?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            },
            {"type": "function", "function": {"name": "send_email"}},
        ],
    }


def pre_call(callback: RunledgeGateCallback, data: dict):
    return run(
        callback.async_pre_call_hook(
            user_api_key_dict=SimpleNamespace(), cache=None, data=data, call_type="completion"
        )
    )


# -- verdict paths --------------------------------------------------------


def test_allow_returns_data_and_stashes_decision_id():
    stub = GateStub(preflight_body=verdict_body("allowed"))
    callback = make_callback(stub)
    data = sample_data()
    result = pre_call(callback, data)
    assert result is data
    assert data["metadata"]["runledge_decision_record_id"] == RECORD_ID


def test_shaped_returns_data_with_note(caplog):
    stub = GateStub(preflight_body=verdict_body("shaped"))
    callback = make_callback(stub)
    with caplog.at_level(logging.INFO, logger="runledge_litellm"):
        result = pre_call(callback, sample_data())
    assert result is not None
    assert "shaped" in caplog.text and "cannot rewrite" in caplog.text


def test_blocked_raises_403_with_reason_from_checks():
    stub = GateStub(preflight_body=verdict_body("blocked", checks=BLOCKED_CHECKS))
    callback = make_callback(stub)
    with pytest.raises(HTTPException) as excinfo:
        pre_call(callback, sample_data())
    assert excinfo.value.status_code == 403
    assert "Blocked by Runledge" in excinfo.value.detail
    assert "Spend cap (block)" in excinfo.value.detail
    assert "Destination allowlist" not in excinfo.value.detail


def test_pending_opens_approval_then_raises_held():
    stub = GateStub(preflight_body=verdict_body("pending_approval"), approvals_status=200)
    callback = make_callback(stub)
    with pytest.raises(HTTPException) as excinfo:
        pre_call(callback, sample_data())
    assert excinfo.value.status_code == 403
    detail = excinfo.value.detail
    assert "Held by Runledge — a person must decide" in detail
    assert "https://runledge.com/app/approvals" in detail
    assert RECORD_ID in detail
    assert "approval is open" in detail
    # The approvals call carried the same action and the idempotency key.
    bodies = stub.bodies_for("/approvals")
    assert len(bodies) == 1
    assert bodies[0]["idempotency_key"] == RECORD_ID
    assert bodies[0]["decision_record_id"] == RECORD_ID
    assert bodies[0]["proposed_action"]["action_type"] == "llm.call"


def test_pending_with_check_only_key_gets_capability_guidance():
    stub = GateStub(preflight_body=verdict_body("pending_approval"), approvals_status=403)
    callback = make_callback(stub)
    with pytest.raises(HTTPException) as excinfo:
        pre_call(callback, sample_data())
    assert excinfo.value.status_code == 403
    detail = excinfo.value.detail
    assert "Held by Runledge" in detail
    assert "cannot open approvals" in detail
    assert "Check-only key still receives Held verdicts" in detail


# -- tool declaration summary ----------------------------------------------


def test_tool_names_only_never_argument_bodies():
    data = sample_data()
    data["messages"].append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "run_query", "arguments": json.dumps({"api_key": SECRET})},
                }
            ],
        }
    )
    stub = GateStub(preflight_body=verdict_body("allowed"))
    callback = make_callback(stub)
    pre_call(callback, data)
    bodies = stub.bodies_for("/preflight")
    assert len(bodies) == 1
    action = bodies[0]["action"]
    assert action["metadata"]["tool_names"] == "get_weather, send_email, run_query"
    assert "get_weather" in action["metadata"]["summary"]
    wire = json.dumps(bodies[0])
    assert SECRET not in wire
    assert "arguments" not in wire


# -- shadow mode -------------------------------------------------------------


def test_shadow_blocked_proceeds_and_never_opens_approval():
    stub = GateStub(preflight_body=verdict_body("blocked", checks=BLOCKED_CHECKS))
    callback = make_callback(stub, mode="shadow")
    data = sample_data()
    result = pre_call(callback, data)
    assert result is data
    assert data["metadata"]["runledge_shadow_decision"] == "blocked"

    stub = GateStub(preflight_body=verdict_body("pending_approval"))
    callback = make_callback(stub, mode="shadow")
    data = sample_data()
    result = pre_call(callback, data)
    assert result is data
    assert stub.bodies_for("/approvals") == []  # shadow never opens an approval
    assert data["metadata"]["runledge_shadow_decision"] == "pending_approval"


# -- outage postures -----------------------------------------------------------


def test_outage_allow_proceeds_with_local_fallback_label(caplog):
    stub = GateStub(fail_preflight=True)
    callback = make_callback(stub, on_outage="allow")
    with caplog.at_level(logging.WARNING, logger="runledge_litellm"):
        result = pre_call(callback, sample_data())
    assert result is not None
    assert "LOCAL fallback (not a Runledge decision)" in caplog.text
    assert "Nothing was recorded" in caplog.text


def test_outage_block_raises_503_labelled_local():
    stub = GateStub(fail_preflight=True)
    callback = make_callback(stub, on_outage="block")
    with pytest.raises(HTTPException) as excinfo:
        pre_call(callback, sample_data())
    assert excinfo.value.status_code == 503
    assert "LOCAL fallback (not a Runledge decision)" in excinfo.value.detail


def test_outage_ask_fails_closed_in_a_gateway():
    stub = GateStub(fail_preflight=True)
    callback = make_callback(stub, on_outage="ask")
    with pytest.raises(HTTPException) as excinfo:
        pre_call(callback, sample_data())
    assert excinfo.value.status_code == 503
    assert "no person to ask" in excinfo.value.detail


def test_outage_in_shadow_proceeds():
    stub = GateStub(fail_preflight=True)
    callback = make_callback(stub, mode="shadow", on_outage="block")
    result = pre_call(callback, sample_data())
    assert result is not None


# -- unconfigured ---------------------------------------------------------------


def test_unconfigured_enforce_raises_setup_instruction():
    stub = GateStub()
    callback = make_callback(stub, api_key=None)
    with pytest.raises(HTTPException) as excinfo:
        pre_call(callback, sample_data())
    assert "RUNLEDGE_API_KEY" in excinfo.value.detail
    assert stub.requests == []  # nothing was sent anywhere


def test_unconfigured_shadow_proceeds():
    stub = GateStub()
    callback = make_callback(stub, mode="shadow", api_key=None)
    result = pre_call(callback, sample_data())
    assert result is not None
    assert stub.requests == []


# -- success event: the record -----------------------------------------------------


def fake_response(cost_in_hidden: bool = False):
    return SimpleNamespace(
        id="chatcmpl-123",
        model="gpt-4o-2024-08-06",
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        _hidden_params={"response_cost": 0.0123} if cost_in_hidden else {},
    )


def success_kwargs() -> dict:
    return {
        "model": "openai/gpt-4o",
        "call_type": "completion",
        "response_cost": 0.0123,
        "litellm_call_id": "call-abc",
        "metadata": {"runledge_decision_record_id": RECORD_ID},
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
    }


def test_success_event_records_flat_body_with_real_cost():
    stub = GateStub(actions_status=200)
    callback = make_callback(stub)
    start = datetime(2026, 12, 9, 12, 0, 0)
    run(
        callback.async_log_success_event(
            kwargs=success_kwargs(),
            response_obj=fake_response(),
            start_time=start,
            end_time=start + timedelta(seconds=2),
        )
    )
    bodies = stub.bodies_for("/actions")
    assert len(bodies) == 1
    record = bodies[0]
    assert record["status"] == "executed"
    assert record["agent"] == "test-agent"
    assert record["action_type"] == "llm.call"
    assert record["target_system"] == "openai/gpt-4o"
    assert record["model"] == "openai/gpt-4o"
    assert record["model_cost_usd"] == pytest.approx(0.0123)
    assert record["tokens_in"] == 100
    assert record["tokens_out"] == 50
    assert record["latency_ms"] == 2000
    assert record["decision_record_id"] == RECORD_ID
    assert record["idempotency_key"] == "litellm:call-abc"
    assert record["metadata"]["source"] == "runledge-litellm"
    assert record["metadata"]["tool_names"] == "get_weather"


def test_success_event_cost_falls_back_to_standard_logging_object():
    stub = GateStub(actions_status=200)
    callback = make_callback(stub)
    kwargs = success_kwargs()
    del kwargs["response_cost"]
    kwargs["standard_logging_object"] = {"response_cost": 0.5, "id": "slo-id"}
    run(
        callback.async_log_success_event(
            kwargs=kwargs, response_obj=fake_response(),
            start_time=datetime(2026, 12, 9), end_time=datetime(2026, 12, 9),
        )
    )
    record = stub.bodies_for("/actions")[0]
    assert record["model_cost_usd"] == pytest.approx(0.5)


def test_success_event_recording_failure_never_raises(caplog):
    # 403: key cannot record — logged as guidance, call already happened.
    stub = GateStub(actions_status=403)
    callback = make_callback(stub)
    with caplog.at_level(logging.ERROR, logger="runledge_litellm"):
        run(
            callback.async_log_success_event(
                kwargs=success_kwargs(), response_obj=fake_response(),
                start_time=datetime(2026, 12, 9), end_time=datetime(2026, 12, 9),
            )
        )
    assert "Record actions or Full access" in caplog.text

    # Transport failure on /actions — also swallowed.
    stub = GateStub(fail_actions=True)
    callback = make_callback(stub)
    run(
        callback.async_log_success_event(
            kwargs=success_kwargs(), response_obj=fake_response(),
            start_time=datetime(2026, 12, 9), end_time=datetime(2026, 12, 9),
        )
    )

    # Even a client that raises unexpectedly cannot break the event.
    class ExplodingClient:
        async def record_action(self, record):
            raise RuntimeError("boom")

    callback = RunledgeGateCallback(
        config=RunledgeConfig(api_key="rlk_test_key", agent_name="test-agent"),
        client=ExplodingClient(),
    )
    run(
        callback.async_log_success_event(
            kwargs=success_kwargs(), response_obj=fake_response(),
            start_time=datetime(2026, 12, 9), end_time=datetime(2026, 12, 9),
        )
    )
