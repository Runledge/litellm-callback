"""Configuration for the Runledge LiteLLM callback, from environment variables.

  RUNLEDGE_API_KEY        Workspace API key (required to check/record).
                          Checks need Check access, opening a Hold needs
                          Approvals, recording completed calls needs
                          Record actions; a Full key covers all three.
                          A key's access is fixed when the key is created.
  RUNLEDGE_AGENT_NAME     Agent name sent with each check.
                          Default: "litellm".
  RUNLEDGE_MODE           "enforce" (default) or "shadow".
                          Shadow checks and records but never rejects.
  RUNLEDGE_ON_OUTAGE      "allow" (default), "block", or "ask" — the
                          local fallback applied when the Gate cannot be
                          reached. A gateway has no one to ask, so "ask"
                          fails closed like "block" (see README).
  RUNLEDGE_BASE_URL       Gate base URL. Default: "https://runledge.com".
  RUNLEDGE_TIMEOUT_SECONDS  Gate request timeout. Default: 10.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional

DEFAULT_BASE_URL = "https://runledge.com"
DEFAULT_AGENT_NAME = "litellm"

_VALID_MODES = ("enforce", "shadow")
_VALID_OUTAGE = ("ask", "block", "allow")


@dataclass
class RunledgeConfig:
    api_key: Optional[str] = None
    agent_name: str = DEFAULT_AGENT_NAME
    mode: str = "enforce"
    on_outage: str = "allow"
    base_url: str = DEFAULT_BASE_URL
    timeout_seconds: float = 10.0

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "RunledgeConfig":
        source = os.environ if env is None else env

        def _get(name: str) -> Optional[str]:
            value = source.get(name)
            return value.strip() if isinstance(value, str) and value.strip() else None

        mode = (_get("RUNLEDGE_MODE") or "enforce").lower()
        if mode not in _VALID_MODES:
            mode = "enforce"
        on_outage = (_get("RUNLEDGE_ON_OUTAGE") or "allow").lower()
        if on_outage not in _VALID_OUTAGE:
            on_outage = "allow"
        try:
            timeout = float(_get("RUNLEDGE_TIMEOUT_SECONDS") or 10.0)
        except ValueError:
            timeout = 10.0
        agent_name = (_get("RUNLEDGE_AGENT_NAME") or DEFAULT_AGENT_NAME)[:120]
        return cls(
            api_key=_get("RUNLEDGE_API_KEY"),
            agent_name=agent_name,
            mode=mode,
            on_outage=on_outage,
            base_url=(_get("RUNLEDGE_BASE_URL") or DEFAULT_BASE_URL).rstrip("/"),
            timeout_seconds=timeout,
        )
