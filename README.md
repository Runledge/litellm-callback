# Runledge LiteLLM Callback

A [LiteLLM](https://docs.litellm.ai) callback that sends each LLM call
to the [Runledge Gate](https://runledge.com) as a check **before the call
runs** — and records the completed call, with its real token cost, after
it finishes.

The callback is transport, not a decision-maker. It carries the call to
the Gate and carries the Gate's verdict back. Every verdict comes from
the Gate and your rules; the callback makes no decisions of its own.

> **Coverage, stated plainly:** The Gate checks what connects to it; it does
> not claim what never connects. Calls that do not pass through this
> gateway are not checked and are not recorded by this callback.

## What the gateway can and cannot see

This boundary is the whole design, so it is stated before anything else:

- The gateway sits in front of the **LLM call**. This callback sees the
  call request — the model, and the tool calls *declared inside the
  request* — before the model is called, and can stop the call there.
- The gateway does **not** see the agent's downstream local tool
  execution. When an agent later runs a tool on its own machine, no
  gateway is in that path. That side is **record-only**: it reaches the
  record only if something connected to the Gate records it (for
  example [Runledge Guard](https://github.com/Runledge/guard), the
  pre-tool-use hook, which checks tool calls where they actually run).

Nothing in this callback checks or records downstream tool execution,
and it should never be described as doing so.

## Install

```sh
pip install git+https://github.com/Runledge/litellm-callback
```

Wire it into a LiteLLM proxy (gateway) deployment — the pre-call hook
is a proxy hook:

```yaml
# config.yaml
litellm_settings:
  callbacks: ["runledge_litellm.callback.handler"]
```

or programmatically:

```python
import litellm
from runledge_litellm import RunledgeGateCallback

litellm.callbacks = [RunledgeGateCallback()]
```

Requirements: Python ≥ 3.9, a running LiteLLM deployment. The callback
adds one Gate check per LLM call (an HTTP round-trip to runledge.com);
budget that latency into your gateway timeouts.

## Configure

Configuration is environment variables:

| Variable | Values | Default |
| --- | --- | --- |
| `RUNLEDGE_API_KEY` | A workspace API key (see below) | — required |
| `RUNLEDGE_AGENT_NAME` | The agent name sent with each check | `litellm` |
| `RUNLEDGE_MODE` | `enforce` · `shadow` | `enforce` |
| `RUNLEDGE_ON_OUTAGE` | `allow` · `block` · `ask` | `allow` |
| `RUNLEDGE_BASE_URL` | Gate base URL override | `https://runledge.com` |
| `RUNLEDGE_TIMEOUT_SECONDS` | Gate request timeout | `10` |

**The API key.** Create the key in your Runledge workspace's API key
settings. Access is per capability, and this callback uses three of
them:

- **Check** — lets the callback check calls with the Gate.
- **Approvals** — lets a Held verdict open an approval for a person to
  decide. Check alone still checks and can be Held — the callback just
  cannot open the approval, and its Held message will say so.
- **Record actions** — lets the callback record completed calls. Without
  it, checks still run; completed calls are not recorded, and the
  callback logs that.

A **Full** key covers all three. A key's access is fixed when the key
is created and cannot be changed later — if you need different access,
create a new key.

With no key configured, the callback does not silently pass in enforce
mode: it rejects calls with a setup instruction naming the missing
variable. In shadow mode it logs the same instruction and lets calls
proceed.

## How it works

For each LLM call, the callback sends one check to the Gate
(`POST /api/public/v1/preflight`) with the action nested in the request:
the configured agent name (`litellm` unless you set
`RUNLEDGE_AGENT_NAME`), the action type (`llm.call` for completions;
embeddings, image, transcription, and moderation calls map to their own
types), the target system (the model string, which carries the provider
prefix when there is one), and a summary naming the model and the tools
the request declares. **Only tool names are sent — never argument
bodies.** No estimated cost is sent with the check; the real cost is
recorded after the call, from LiteLLM's own accounting.

The Gate's verdict decides what happens:

- **Allowed** — the call proceeds.
- **Shaped** — the Gate shaped the action, and the record carries the
  shaped form. The call proceeds as issued, and the callback logs a
  note saying so: callback v1 cannot rewrite the provider call.
- **Held** — the Gate returns `pending_approval`, and the callback
  opens the approval (`POST /api/public/v1/approvals`, which needs an
  Approvals-capable key). The call is rejected with HTTP 403 and the
  message: *"Held by Runledge — a person must decide:
  https://runledge.com/app/approvals (decision record: \<id\>)"*. The
  approval is decided in the dashboard or by email, as usual; the
  caller can retry once it is approved. The callback never polls or
  waits. If the key cannot open approvals, the same Held message adds
  that the key needs Approvals or Full access.
- **Blocked** — the call is rejected with HTTP 403, with the reason
  built from the checks that failed. The call never reaches the
  provider.

After a call completes, the callback records it
(`POST /api/public/v1/actions`): the same action, status `executed`,
the model, the token counts, the latency, and the **real response cost**
from LiteLLM's success event. Recording is best-effort by design — the
provider call has already happened, so a recording failure is logged
and never breaks the caller's response.

### Shadow mode

With `RUNLEDGE_MODE=shadow`, checks are sent and completed calls are
recorded, but no call is ever rejected, whatever the verdict — and no
approval is opened for a Held verdict. This is the on-ramp: install in
shadow mode, watch what your rules would have caught, then switch to
`enforce`.

### When the Gate cannot be reached

If the Gate is unreachable or its response cannot be understood, the
callback applies your local `RUNLEDGE_ON_OUTAGE` setting and labels it
in its logs and error messages as a **LOCAL fallback**. A fallback
outcome is a local choice made by your configuration; it is not a
Runledge decision, and nothing is recorded for a call the Gate never
saw.

The default is `allow`, deliberately: this callback sits in a gateway,
in front of *all* of a deployment's LLM traffic. A gateway that blocks
by default would turn a Runledge outage into a total LLM outage for
every caller behind it — the fallback would do more damage than the
gap it guards. So the shipped default lets calls proceed, loudly
logged as a local fallback. If your deployment would rather fail
closed, set `RUNLEDGE_ON_OUTAGE=block`: calls are then rejected with
HTTP 503 while the Gate is unreachable. `ask` is accepted for parity
with Runledge Guard's settings, but a gateway has no person to ask, so
`ask` behaves as `block` and its message says exactly that.

## Pricing note

A Hold raised through this callback bills like any other Hold, at
recording. Shadow-mode checks are Allowed-class unless one of your
rules says otherwise. Current plan terms are at
[runledge.com/pricing](https://runledge.com/pricing).

## What this callback does not do (v1)

- It does not see or check the agent's downstream local tool execution
  (see the boundary above). Use Runledge Guard for the tool side.
- It cannot rewrite a call the Gate shaped; the record carries the
  shaped form and the call runs as issued.
- It does not poll or wait for approval decisions.
- It records completed (successful) calls. Calls that fail at the
  provider are not recorded by this callback in v1.
- No telemetry anywhere beyond the Gate check and the record
  themselves.

## Development

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest   # fully offline; the Gate is stubbed at the HTTP layer
```

Layout: `src/runledge_litellm/callback.py` is the LiteLLM callback,
`src/runledge_litellm/config.py` reads the environment, and
`src/runledge_litellm/client.py` is the Gate client (checks, opening
approvals, recording) — a contract port of the client that ships with
Runledge Guard: same request shapes, same fail posture.
