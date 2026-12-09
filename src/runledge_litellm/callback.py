"""Runledge Gate callback for LiteLLM.

A LiteLLM ``CustomLogger`` that sends each LLM call to the
[Runledge Gate](https://runledge.com) as a check **before the call runs**,
and records the completed call — with its real token cost — afterwards.

The callback is transport, not a decision-maker. It carries the call to
the Gate and carries the Gate's verdict back. Every verdict comes from
the Gate and your rules; the callback makes no decisions of its own.

HONESTY BOUNDARY — what the gateway can and cannot see:

  The gateway sees LLM-call requests (and the tool calls *declared
  inside them*) before the model call runs, because that is where this
  callback sits. It does NOT see the agent's downstream local tool
  execution — when the agent later runs a tool on its own machine, no
  gateway is in that path. That side is record-only: it reaches the
  record only if something connected to the Gate records it (for
  example Runledge Guard, the pre-tool-use hook). Nothing in this
  callback checks or records downstream tool execution, and it must
  never be described as doing so.

Mechanism (LiteLLM): ``async_pre_call_hook`` runs in the LiteLLM proxy
after auth, before the provider call. Returning the request data lets
the call proceed; raising ``HTTPException`` rejects it, so the call
never reaches the provider. ``async_log_success_event`` receives the
completed call with its real response cost, which is what gets recorded.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Optional

try:  # The LiteLLM proxy runs on FastAPI, so this is the class the
    # proxy itself raises and renders. Library-only installs may not
    # have FastAPI; the stand-in below carries the same attributes.
    from fastapi import HTTPException
except ImportError:  # pragma: no cover - exercised only without fastapi

    class HTTPException(Exception):  # type: ignore[no-redef]
        """Minimal stand-in for fastapi.HTTPException (status_code/detail)."""

        def __init__(
            self,
            status_code: int,
            detail: Any = None,
            headers: Optional[dict] = None,
        ) -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail
            self.headers = headers


from litellm.integrations.custom_logger import CustomLogger

from .client import (
    APPROVALS_QUEUE_URL,
    Allowed,
    Blocked,
    GateCheckInput,
    GateClient,
    GateUnavailableError,
    PendingApproval,
    Shaped,
)
from .config import RunledgeConfig

logger = logging.getLogger("runledge_litellm")

#: Request metadata keys the callback uses to hand the pre-call check's
#: decision record id to the success-event recording of the same call.
DECISION_RECORD_METADATA_KEY = "runledge_decision_record_id"
SHADOW_DECISION_METADATA_KEY = "runledge_shadow_decision"

MAX_TOOL_NAMES = 25

_ACTION_TYPES = {
    "completion": "llm.call",
    "acompletion": "llm.call",
    "text_completion": "llm.call",
    "atext_completion": "llm.call",
    "responses": "llm.call",
    "aresponses": "llm.call",
    "embedding": "llm.embedding",
    "aembedding": "llm.embedding",
    "image_generation": "llm.image",
    "aimage_generation": "llm.image",
    "audio_transcription": "llm.transcription",
    "aaudio_transcription": "llm.transcription",
    "moderation": "llm.moderation",
    "amoderation": "llm.moderation",
}


def action_type_for(call_type: Optional[str]) -> str:
    return _ACTION_TYPES.get(call_type or "", "llm.call")


def declared_tool_names(data: Any) -> list[str]:
    """Names of the tools a request declares — names only, never arguments.

    Sources: the request's ``tools`` array (the function declarations a
    caller offers the model) and any ``tool_calls`` already present on
    messages in the request (prior turns). Only each tool's *name* is
    read. Argument bodies are never read, summarised, or sent.
    """
    names: list[str] = []

    def _add(name: Any) -> None:
        if isinstance(name, str) and name and name not in names:
            names.append(name)

    if not isinstance(data, dict):
        return names
    tools = data.get("tools")
    if isinstance(tools, list):
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            function = tool.get("function")
            if isinstance(function, dict):
                _add(function.get("name"))
            _add(tool.get("name"))
    messages = data.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            tool_calls = message.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if isinstance(function, dict):
                    _add(function.get("name"))
                _add(tool_call.get("name"))
    return names[:MAX_TOOL_NAMES]


def build_check_input(
    config: RunledgeConfig, data: dict, call_type: Optional[str]
) -> GateCheckInput:
    """Build the Gate check for one LLM call.

    target_system is the model string (LiteLLM model strings carry the
    provider prefix when there is one, e.g. "openai/gpt-4o"). The
    summary and metadata name the model and the declared tools — tool
    names only, never argument bodies.
    """
    model = data.get("model")
    model = model if isinstance(model, str) and model else "unknown model"
    tool_names = declared_tool_names(data)
    summary = f"LLM call to {model}"
    if tool_names:
        summary += f" declaring tools: {', '.join(tool_names)}"
    metadata: dict[str, Any] = {"model": model[:500]}
    if tool_names:
        # Preflight metadata values are scalars; names travel as one string.
        metadata["tool_names"] = ", ".join(tool_names)[:500]
    if call_type:
        metadata["call_type"] = call_type
    return GateCheckInput(
        agent=config.agent_name,
        action_type=action_type_for(call_type),
        target_system=model[:120],
        summary=summary,
        metadata=metadata,
    )


def _is_uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        uuid.UUID(value)
    except (ValueError, AttributeError, TypeError):
        return False
    return True


class RunledgeGateCallback(CustomLogger):
    """Check LLM calls with the Runledge Gate; record completed calls.

    Runs in a LiteLLM proxy (gateway) deployment: the pre-call hook is a
    proxy hook. See the module docstring for the honesty boundary.
    """

    # This hook judges request content and rejects it, so payload scans
    # (e.g. batch records) should reach it too (LiteLLM >= 1.113).
    enforces_request_content = True

    def __init__(
        self,
        config: Optional[RunledgeConfig] = None,
        client: Optional[GateClient] = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else RunledgeConfig.from_env()
        self._client = client

    @property
    def client(self) -> GateClient:
        if self._client is None:
            self._client = GateClient(
                base_url=self.config.base_url,
                api_key=self.config.api_key or "",
                timeout_seconds=self.config.timeout_seconds,
            )
        return self._client

    # -- pre-call: the check ---------------------------------------------

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any = None,
        cache: Any = None,
        data: Optional[dict] = None,
        call_type: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional[dict]:
        # LiteLLM version shim: older versions call this hook as
        # (user_api_key_dict, data, call_type) with no cache argument,
        # positionally — in that case the request data lands in `cache`.
        if isinstance(cache, dict) and data is None:
            data, cache = cache, None
        if data is None:
            data = kwargs.get("data")
        if call_type is None:
            call_type = kwargs.get("call_type")
        if not isinstance(data, dict):
            return data

        config = self.config
        if not config.configured:
            message = (
                "Runledge callback is not configured: set RUNLEDGE_API_KEY to a "
                "workspace API key (Check access to check, Approvals to open "
                "Holds, Record actions to record completed calls)."
            )
            if config.mode == "shadow":
                logger.error(message)
                return data
            raise HTTPException(status_code=500, detail=message)

        check_input = build_check_input(config, data, call_type)
        try:
            verdict = await self.client.check(check_input)
        except GateUnavailableError as err:
            return self._apply_outage(err, data)

        if isinstance(verdict, Allowed):
            self._stash(data, verdict.decision_record_id, shadow_decision=None)
            return data
        if isinstance(verdict, Shaped):
            # The Gate shaped the action and the record carries the
            # shaped form. The call proceeds as issued, with this note:
            # the callback cannot rewrite the provider call in v1.
            logger.info(
                "Runledge: the Gate shaped this call — the record carries the "
                "shaped form. The call runs as issued: the Runledge LiteLLM "
                "callback v1 cannot rewrite it."
            )
            self._stash(data, verdict.decision_record_id, shadow_decision=None)
            return data
        if isinstance(verdict, Blocked):
            if config.mode == "shadow":
                logger.info("Runledge (shadow): the Gate would have Blocked this call — %s", verdict.reason)
                self._stash(data, verdict.decision_record_id, shadow_decision="blocked")
                return data
            raise HTTPException(
                status_code=403, detail=f"Blocked by Runledge — {verdict.reason}"
            )
        if isinstance(verdict, PendingApproval):
            if config.mode == "shadow":
                # Shadow never opens an approval (Runledge Guard parity):
                # it checks and records, and the call always proceeds.
                logger.info(
                    "Runledge (shadow): the Gate would have Held this call "
                    "(decision record: %s). No approval was opened.",
                    verdict.decision_record_id,
                )
                self._stash(data, verdict.decision_record_id, shadow_decision="pending_approval")
                return data
            opened = await self.client.open_approval(check_input, verdict.decision_record_id)
            held_line = (
                f"Held by Runledge — a person must decide: {APPROVALS_QUEUE_URL} "
                f"(decision record: {verdict.decision_record_id})"
            )
            if opened.kind == "opened":
                raise HTTPException(
                    status_code=403,
                    detail=held_line
                    + " The approval is open — the call can be retried once it is approved.",
                )
            if opened.kind == "forbidden":
                raise HTTPException(
                    status_code=403,
                    detail=held_line
                    + " This API key cannot open approvals — it needs Approvals or Full access."
                    " A Check-only key still receives Held verdicts; it just cannot open the approval.",
                )
            raise HTTPException(
                status_code=403,
                detail=held_line + f" The approval could not be opened ({opened.detail}).",
            )
        return data  # pragma: no cover - parse_gate_verdict only returns the above

    def _apply_outage(self, err: GateUnavailableError, data: dict) -> dict:
        """Apply the local on_outage fallback. A fallback is a local
        choice made by configuration; it is never a Runledge decision,
        and nothing is recorded for a call the Gate never saw."""
        config = self.config
        label = (
            f"LOCAL fallback (not a Runledge decision): the Gate could not be "
            f"reached ({err}). The Runledge LiteLLM callback applied your local "
            f'RUNLEDGE_ON_OUTAGE setting, "{config.on_outage}". '
            f"Nothing was recorded for this action."
        )
        if config.mode == "shadow":
            logger.warning("%s Shadow mode: the call proceeds.", label)
            return data
        if config.on_outage == "allow":
            logger.warning(label)
            return data
        # "block", and "ask": a gateway has no one to ask, so "ask" fails
        # closed like "block" — see the README for the reasoning.
        logger.error(label)
        if config.on_outage == "ask":
            label += (
                ' The setting was "ask", but a gateway has no person to ask, '
                "so the call is stopped."
            )
        raise HTTPException(status_code=503, detail=label)

    @staticmethod
    def _stash(
        data: dict, decision_record_id: Optional[str], shadow_decision: Optional[str]
    ) -> None:
        """Hand the check's decision record id to this call's success
        event, via the request metadata LiteLLM carries through."""
        if decision_record_id is None and shadow_decision is None:
            return
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
            data["metadata"] = metadata
        if decision_record_id is not None:
            metadata[DECISION_RECORD_METADATA_KEY] = decision_record_id
        if shadow_decision is not None:
            metadata[SHADOW_DECISION_METADATA_KEY] = shadow_decision

    # -- success event: the record ----------------------------------------

    async def async_log_success_event(
        self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any, **_extra: Any
    ) -> None:
        # The provider call already happened. Recording must never
        # break it, so nothing in here raises.
        try:
            await self._record_success(kwargs, response_obj, start_time, end_time)
        except Exception:  # noqa: BLE001 - deliberate: see above
            logger.exception("Runledge: failed to record the completed call")

    async def _record_success(
        self, kwargs: dict, response_obj: Any, start_time: Any, end_time: Any
    ) -> None:
        config = self.config
        if not config.configured:
            logger.debug("Runledge: not configured; completed call was not recorded.")
            return
        if not isinstance(kwargs, dict):
            kwargs = {}

        model = kwargs.get("model")
        if not (isinstance(model, str) and model):
            model = getattr(response_obj, "model", None)
        model = model if isinstance(model, str) and model else "unknown model"

        metadata_in = kwargs.get("metadata")
        metadata_in = metadata_in if isinstance(metadata_in, dict) else {}

        tool_names = declared_tool_names(kwargs)
        summary = f"LLM call to {model}"
        if tool_names:
            summary += f" declaring tools: {', '.join(tool_names)}"

        record: dict[str, Any] = {
            "agent": config.agent_name,
            "action_type": action_type_for(kwargs.get("call_type")),
            "target_system": model[:120],
            "status": "executed",
            "model": model[:120],
            "metadata": {"summary": summary, "source": "runledge-litellm"},
        }
        if tool_names:
            record["metadata"]["tool_names"] = ", ".join(tool_names)[:500]

        cost = self._extract_cost(kwargs, response_obj)
        if cost is not None:
            record["model_cost_usd"] = cost
        tokens_in, tokens_out = self._extract_tokens(kwargs, response_obj)
        if tokens_in is not None:
            record["tokens_in"] = tokens_in
        if tokens_out is not None:
            record["tokens_out"] = tokens_out
        latency_ms = self._latency_ms(start_time, end_time)
        if latency_ms is not None:
            record["latency_ms"] = latency_ms

        decision_record_id = metadata_in.get(DECISION_RECORD_METADATA_KEY)
        if _is_uuid(decision_record_id):
            record["decision_record_id"] = decision_record_id
        shadow_decision = metadata_in.get(SHADOW_DECISION_METADATA_KEY)
        if isinstance(shadow_decision, str) and shadow_decision:
            record["metadata"]["shadow_decision"] = shadow_decision

        call_id = (
            kwargs.get("litellm_call_id")
            or getattr(response_obj, "id", None)
        )
        slo = kwargs.get("standard_logging_object")
        if not call_id and isinstance(slo, dict):
            call_id = slo.get("id")
        if isinstance(call_id, str) and call_id:
            record["idempotency_key"] = f"litellm:{call_id}"[:200]

        result = await self.client.record_action(record)
        if result.kind == "recorded":
            logger.debug("Runledge: recorded completed call to %s.", model)
        elif result.kind == "forbidden":
            logger.error(
                "Runledge: the completed call was NOT recorded — this API key "
                "cannot record actions; it needs Record actions or Full access."
            )
        else:
            logger.warning(
                "Runledge: the completed call was not recorded (%s).", result.detail
            )

    @staticmethod
    def _extract_cost(kwargs: dict, response_obj: Any) -> Optional[float]:
        """The real cost of the completed call, from the success event.

        LiteLLM puts the computed response cost on the event kwargs
        (from the response's hidden params); fall back to the standard
        logging object, then to computing it from the response itself.
        """
        candidates = [kwargs.get("response_cost")]
        slo = kwargs.get("standard_logging_object")
        if isinstance(slo, dict):
            candidates.append(slo.get("response_cost"))
        hidden = getattr(response_obj, "_hidden_params", None)
        if isinstance(hidden, dict):
            candidates.append(hidden.get("response_cost"))
        for candidate in candidates:
            if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                return float(candidate)
        try:
            from litellm import completion_cost

            computed = completion_cost(completion_response=response_obj)
            if isinstance(computed, (int, float)):
                return float(computed)
        except Exception:  # noqa: BLE001 - cost is best-effort on this path
            pass
        return None

    @staticmethod
    def _extract_tokens(kwargs: dict, response_obj: Any) -> tuple[Optional[int], Optional[int]]:
        usage = getattr(response_obj, "usage", None)
        prompt = getattr(usage, "prompt_tokens", None)
        completion = getattr(usage, "completion_tokens", None)
        if prompt is None or completion is None:
            slo = kwargs.get("standard_logging_object")
            if isinstance(slo, dict):
                if prompt is None:
                    prompt = slo.get("prompt_tokens")
                if completion is None:
                    completion = slo.get("completion_tokens")
        def _as_int(value: Any) -> Optional[int]:
            return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
        return _as_int(prompt), _as_int(completion)

    @staticmethod
    def _latency_ms(start_time: Any, end_time: Any) -> Optional[int]:
        try:
            if isinstance(start_time, datetime) and isinstance(end_time, datetime):
                return int((end_time - start_time).total_seconds() * 1000)
            if isinstance(start_time, (int, float)) and isinstance(end_time, (int, float)):
                return int((end_time - start_time) * 1000)
        except Exception:  # noqa: BLE001
            return None
        return None


#: Ready-made instance for LiteLLM proxy config wiring:
#:   litellm_settings:
#:     callbacks: ["runledge_litellm.callback.handler"]
#: Configuration is read from the environment at import; a missing key
#: surfaces at call time (see async_pre_call_hook), never at import.
handler = RunledgeGateCallback()
