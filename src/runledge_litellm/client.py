"""Runledge Gate client — the thin-client kit, in Python.

This module is a contract port of the TypeScript kit that ships with
Runledge Guard (``src/client.ts`` in runledge-guard). There is no code
sharing between the two — LiteLLM is Python — but the contract and the
fail posture are identical:

* Same request shapes, verified against the live API's OpenAPI spec.
* Any failure to reach the Gate, or any response that cannot be
  understood, raises :class:`GateUnavailableError` and the caller applies
  its local fallback posture. A fallback is a local choice, never a
  Runledge decision.

The contract (verified against the live API):

  POST /api/public/v1/preflight
    body: { action: { agent, action_type, target_system, metadata } }
    200:  { data: PreflightResult } — the result is wrapped in "data".
    PreflightResult.decision is exactly one of:
      allowed | shaped | blocked | pending_approval
    There is no open_approval field on this endpoint (that flag exists
    only on the MCP tool) and no top-level reason field: a blocked
    result explains itself through the failed entries in its checks
    array. Action metadata values are scalars (string <= 500 chars,
    number, boolean, null) — no arrays or nested objects.

  POST /api/public/v1/approvals   (requires an Approvals-capable key)
    Opens the approval for a pending_approval result, keyed by the
    preflight's decision_record_id.

  POST /api/public/v1/actions     (requires a Record-actions key)
    Records a completed action. The body is the flat RecordAction
    schema: { agent, action_type, target_system, status, model,
    tokens_in, tokens_out, model_cost_usd, decision_record_id,
    idempotency_key, metadata, ... } — it is NOT nested under "action".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import httpx

SOURCE = "runledge-litellm"
PREFLIGHT_PATH = "/api/public/v1/preflight"
APPROVALS_PATH = "/api/public/v1/approvals"
ACTIONS_PATH = "/api/public/v1/actions"
#: The console approval queue. The API returns no per-approval URL.
APPROVALS_QUEUE_URL = "https://runledge.com/app/approvals"

#: The API caps metadata string values at 500 characters.
MAX_METADATA_STRING = 500


class GateUnavailableError(Exception):
    """The Gate could not be reached, or its response could not be understood."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class GateCheckInput:
    """One action to check with the Gate."""

    agent: str
    action_type: str
    target_system: str
    #: Human-readable summary of the action (goes into metadata).
    summary: str
    #: Extra scalar metadata merged alongside the summary (e.g. model).
    metadata: dict[str, Union[str, int, float, bool, None]] = field(default_factory=dict)


@dataclass
class GateCheck:
    name: Optional[str] = None
    passed: Optional[bool] = None
    effect: Optional[str] = None
    mode: Optional[str] = None


@dataclass
class Allowed:
    decision_record_id: Optional[str] = None


@dataclass
class Shaped:
    decision_record_id: Optional[str] = None


@dataclass
class Blocked:
    reason: str
    decision_record_id: Optional[str] = None


@dataclass
class PendingApproval:
    decision_record_id: str
    checks: list[GateCheck] = field(default_factory=list)


GateVerdict = Union[Allowed, Shaped, Blocked, PendingApproval]


@dataclass
class OpenApprovalResult:
    """Outcome of trying to open the approval for a Held action.

    A Check-only key still receives Held verdicts; it just cannot open
    the approval, which the API reports as 403 ("forbidden").
    """

    kind: str  # "opened" | "forbidden" | "failed"
    detail: str = ""
    status: Optional[int] = None


@dataclass
class RecordResult:
    """Outcome of trying to record a completed action. Never raised."""

    kind: str  # "recorded" | "forbidden" | "failed"
    detail: str = ""
    status: Optional[int] = None


def _truncate(value: str) -> str:
    return value if len(value) <= MAX_METADATA_STRING else value[:MAX_METADATA_STRING]


def _parse_checks(raw: Any) -> list[GateCheck]:
    if not isinstance(raw, list):
        return []
    checks: list[GateCheck] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        check = GateCheck()
        if isinstance(entry.get("name"), str):
            check.name = entry["name"]
        if isinstance(entry.get("passed"), bool):
            check.passed = entry["passed"]
        if isinstance(entry.get("effect"), str):
            check.effect = entry["effect"]
        if isinstance(entry.get("mode"), str):
            check.mode = entry["mode"]
        checks.append(check)
    return checks


def reason_from_checks(checks: list[GateCheck]) -> str:
    """Build a human-readable deny reason from a result's failed checks.

    The preflight result has no top-level reason field; the failed
    entries in the checks array (name + effect) are the explanation.
    """
    failed = [c for c in checks if c.passed is False]
    if not failed:
        return "No failed check was reported."
    parts = []
    for check in failed:
        name = check.name or "Unnamed check"
        parts.append(f"{name} ({check.effect})" if check.effect else name)
    return "; ".join(parts)


def parse_gate_verdict(body: Any) -> GateVerdict:
    """Parse a Gate preflight response body into a verdict.

    The result is wrapped: { data: PreflightResult }. Anything
    unrecognised raises GateUnavailableError so callers fall back
    rather than guess.
    """
    if not isinstance(body, dict):
        raise GateUnavailableError("Gate response was not a JSON object")
    data = body.get("data") if isinstance(body.get("data"), dict) else body
    decision = data.get("decision")
    if not isinstance(decision, str):
        raise GateUnavailableError("Gate response carried no decision")
    checks = _parse_checks(data.get("checks"))
    record_id = data.get("decision_record_id")
    record_id = record_id if isinstance(record_id, str) and record_id else None
    if decision == "allowed":
        return Allowed(decision_record_id=record_id)
    if decision == "shaped":
        return Shaped(decision_record_id=record_id)
    if decision == "blocked":
        return Blocked(reason=reason_from_checks(checks), decision_record_id=record_id)
    if decision == "pending_approval":
        if record_id is None:
            raise GateUnavailableError(
                "Gate response was pending_approval without a decision_record_id"
            )
        return PendingApproval(decision_record_id=record_id, checks=checks)
    raise GateUnavailableError(f"Unrecognised Gate decision: {decision}")


class GateClient:
    """Async Gate client. One client per callback instance."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 10.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._transport = transport
        self._client = http_client

    # -- request shapes -------------------------------------------------

    def build_action(self, check: GateCheckInput) -> dict[str, Any]:
        """The action object, nested under "action" in preflight/approvals bodies."""
        metadata: dict[str, Any] = {"summary": _truncate(check.summary)}
        for key, value in check.metadata.items():
            metadata[key] = _truncate(value) if isinstance(value, str) else value
        return {
            "agent": check.agent,
            "action_type": check.action_type,
            "target_system": check.target_system,
            "metadata": metadata,
        }

    def build_request_body(self, check: GateCheckInput) -> dict[str, Any]:
        """The exact preflight request body: the action, nested. Nothing else."""
        return {"action": self.build_action(check)}

    def build_approval_body(
        self, check: GateCheckInput, decision_record_id: str
    ) -> dict[str, Any]:
        """The exact approvals request body for opening a Held action's approval."""
        return {
            "summary": _truncate(check.summary),
            "requested_by": check.agent,
            "proposed_action": self.build_action(check),
            "decision_record_id": decision_record_id,
            "idempotency_key": decision_record_id,
        }

    # -- transport ------------------------------------------------------

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _headers(self) -> dict[str, str]:
        return {
            "content-type": "application/json",
            "authorization": f"Bearer {self._api_key}",
            "x-runledge-litellm": SOURCE,
        }

    async def _post(self, path: str, body: dict[str, Any]) -> httpx.Response:
        return await self._get_client().post(path, json=body, headers=self._headers())

    # -- operations -----------------------------------------------------

    async def check(self, check_input: GateCheckInput) -> GateVerdict:
        """Check one action with the Gate. Raises GateUnavailableError."""
        try:
            response = await self._post(PREFLIGHT_PATH, self.build_request_body(check_input))
        except httpx.HTTPError as err:
            raise GateUnavailableError(f"Gate request failed: {err}") from err
        if response.status_code >= 400:
            raise GateUnavailableError(
                f"Gate responded with HTTP {response.status_code}",
                status=response.status_code,
            )
        try:
            body = response.json()
        except (json.JSONDecodeError, ValueError) as err:
            raise GateUnavailableError("Gate response was not valid JSON") from err
        return parse_gate_verdict(body)

    async def open_approval(
        self, check_input: GateCheckInput, decision_record_id: str
    ) -> OpenApprovalResult:
        """Open the approval for a pending_approval verdict. Never raises:
        the Held verdict already stands whatever happens here, so failures
        are reported as values for the caller to phrase."""
        try:
            response = await self._post(
                APPROVALS_PATH, self.build_approval_body(check_input, decision_record_id)
            )
        except httpx.HTTPError as err:
            return OpenApprovalResult(kind="failed", detail=str(err))
        if response.status_code == 403:
            return OpenApprovalResult(kind="forbidden", status=403)
        if response.status_code >= 400:
            return OpenApprovalResult(
                kind="failed",
                status=response.status_code,
                detail=f"the approvals endpoint responded with HTTP {response.status_code}",
            )
        return OpenApprovalResult(kind="opened")

    async def record_action(self, record: dict[str, Any]) -> RecordResult:
        """Record a completed action (POST /actions, flat RecordAction body).

        Never raises: the provider call has already happened by the time
        this runs, so a recording failure must not break it. Failures are
        reported as values for the caller to log.
        """
        try:
            response = await self._post(ACTIONS_PATH, record)
        except httpx.HTTPError as err:
            return RecordResult(kind="failed", detail=str(err))
        if response.status_code == 403:
            return RecordResult(kind="forbidden", status=403)
        if response.status_code >= 400:
            return RecordResult(
                kind="failed",
                status=response.status_code,
                detail=f"the actions endpoint responded with HTTP {response.status_code}",
            )
        return RecordResult(kind="recorded")
