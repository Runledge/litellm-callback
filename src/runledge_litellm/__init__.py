"""Runledge Gate callback for LiteLLM.

Checks each LLM call with the Runledge Gate before it runs, and records
the completed call (with its real token cost) afterwards. See
``runledge_litellm.callback`` for the honesty boundary: the gateway sees
LLM-call requests and the tool calls declared inside them — never the
agent's downstream local tool execution.
"""

from .callback import RunledgeGateCallback, handler
from .client import (
    APPROVALS_QUEUE_URL,
    GateClient,
    GateUnavailableError,
)
from .config import RunledgeConfig

__all__ = [
    "APPROVALS_QUEUE_URL",
    "GateClient",
    "GateUnavailableError",
    "RunledgeConfig",
    "RunledgeGateCallback",
    "handler",
]

__version__ = "0.1.0"
