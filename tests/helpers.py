"""Shared test helpers: an offline stub of the Gate's HTTP layer."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

import httpx

RECORD_ID = "11111111-2222-3333-4444-555555555555"


def run(coro):
    return asyncio.run(coro)


def verdict_body(decision: str, checks: Optional[list] = None, record_id: Optional[str] = RECORD_ID):
    """A preflight response in the real wire shape: { data: PreflightResult }."""
    data: dict[str, Any] = {
        "allowed": decision == "allowed",
        "decision": decision,
        "required_approvals": 1 if decision == "pending_approval" else 0,
        "approver_scope": "approvers" if decision == "pending_approval" else None,
        "checks": checks if checks is not None else [],
        "execution_enforced": False,
    }
    if record_id is not None:
        data["decision_record_id"] = record_id
    return {"data": data}


class GateStub:
    """An httpx MockTransport handler standing in for the Gate.

    Records every request as (path, parsed_json_body, headers) and
    answers per path from the configured responses.
    """

    def __init__(
        self,
        preflight_body: Optional[dict] = None,
        preflight_status: int = 200,
        preflight_raw: Optional[bytes] = None,
        approvals_status: int = 200,
        actions_status: int = 200,
        fail_preflight: bool = False,
        fail_actions: bool = False,
    ) -> None:
        self.preflight_body = preflight_body if preflight_body is not None else verdict_body("allowed")
        self.preflight_status = preflight_status
        self.preflight_raw = preflight_raw
        self.approvals_status = approvals_status
        self.actions_status = actions_status
        self.fail_preflight = fail_preflight
        self.fail_actions = fail_actions
        self.requests: list[tuple[str, Any, dict]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        raw = request.content
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {}
        self.requests.append((request.url.path, body, dict(request.headers)))
        path = request.url.path
        if path.endswith("/preflight"):
            if self.fail_preflight:
                raise httpx.ConnectError("connection refused", request=request)
            if self.preflight_raw is not None:
                return httpx.Response(self.preflight_status, content=self.preflight_raw)
            return httpx.Response(self.preflight_status, json=self.preflight_body)
        if path.endswith("/approvals"):
            return httpx.Response(self.approvals_status, json={"data": {"status": "open"}})
        if path.endswith("/actions"):
            if self.fail_actions:
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(self.actions_status, json={"data": {"id": "action-1"}})
        return httpx.Response(404, json={"error": "not found"})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    def bodies_for(self, suffix: str) -> list[Any]:
        return [body for path, body, _ in self.requests if path.endswith(suffix)]
