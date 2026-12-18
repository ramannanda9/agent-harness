"""
harness/parking.py — stopping a run on purpose, and starting it again later.

A run **parks** when it stops at a phase boundary for a reason other than finishing:
it records why on its state (``RunState.parked``), releases its lease and ends its
stream with a ``PARKED`` event. Nothing is lost: resuming a parked run is the
ordinary resume from its step log.

Four things park a run:

- **A pause.** ``runtime.pause(ckp_id)`` from any process that reaches the store,
  or ``agent.pause()`` in process. Checked after every phase, so a tool or
  sub-agent already running finishes first.
- **A deferred approval.** An approver raises :class:`ApprovalDeferred` once it has
  sent the request somewhere (a ticket, a message, a web page). The worker is free
  until ``runtime.answer(...)`` brings the decision back.
- **A rate limit.** A model call or tool call that fails with a 429 / overloaded
  error (the model API, an API a tool calls, a remote MCP server's transport)
  parks the run until the provider's ``Retry-After`` (or
  ``AgentConfig.rate_limit_backoff_seconds``); ``runtime.wake_due()`` makes the
  same call again. The agent catches it, so no client or tool needs a wrapper.
  ``AgentConfig.park_on_rate_limit=False`` keeps the old behaviour.
- **ParkRun, from anything the agent calls.** A tool raises :class:`ParkRun`
  (``tools.builtin.wait.WaitTool`` lets the model do it), or the model client
  does (a spend cap, business hours): resume at a time (``runtime.wake_due()``)
  or when an event is signalled (``runtime.signal(event, payload)``). From a
  tool, the call's observation is what woke it; from the model client, the same
  model call is made again.

Stores that can park keep an index of parked runs and of pause requests, so a run
can be found and woken without reading every log. ``FileCheckpointStore`` and
``PostgresCheckpointStore`` do; with another store a run still parks on a deferred
approval or a wait, and resumes by its ckp_id, but can't be paused from outside,
woken or signalled.

Only a top-level run parks. A sub-agent's or an orchestrated agent's run is held by
its parent, which can't be parked from inside: there a deferred approval is a
rejection (the gate fails closed) and a wait is a tool error.
"""

from __future__ import annotations

import email.utils
import time
from typing import Any


class ParkRun(Exception):
    """Raised by a tool to park the run until a time, an event, or both.

    ``until`` is a Unix time; ``event`` a name ``runtime.signal`` is called with.
    With both, whichever comes first resumes it. With neither, only an explicit
    resume does.
    """

    def __init__(
        self,
        *,
        until: float | None = None,
        event: str | None = None,
        note: str = "",
        reason: str = "wait",
    ) -> None:
        super().__init__(note or f"{reason} until={until} event={event}")
        self.until = until
        self.event = event
        self.note = note
        self.reason = reason  # what parked it, for /tasks and PARKED events


class ApprovalDeferred(Exception):
    """Raised by an approver that won't answer now: park the run until it does.

    The approver has already sent the request on (it holds the ``approval_id``);
    the answer comes back through ``runtime.answer(ckp_id, approval_id, ...)``.
    """


def rate_limited(exc: BaseException) -> bool:
    """Whether a model call failed because the provider is rate limiting or
    overloaded (HTTP 429 / 529, or the SDKs' RateLimitError / OverloadedError)."""
    status = getattr(exc, "status_code", None)
    if status is None:  # httpx.HTTPStatusError and the like keep it on the response
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (429, 529):
        return True
    name = type(exc).__name__
    return name.endswith("RateLimitError") or name.endswith("OverloadedError")


def retry_after(exc: BaseException) -> float | None:
    """Seconds the provider asked us to wait (``retry-after-ms`` / ``retry-after``),
    or None when it didn't say."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        ms = headers.get("retry-after-ms")
        if ms is not None:
            return max(float(ms) / 1000, 0.0)
        value = headers.get("retry-after")
        if value is None:
            return None
        try:
            return max(float(value), 0.0)
        except ValueError:
            when = email.utils.parsedate_to_datetime(value)
            return max(when.timestamp() - time.time(), 0.0)
    except (TypeError, ValueError, AttributeError):
        return None


def park_for(exc: BaseException, backoff_seconds: float) -> ParkRun:
    """The ParkRun for a rate limit: until the provider's Retry-After, or the backoff."""
    delay = retry_after(exc)
    return ParkRun(
        until=time.time() + (backoff_seconds if delay is None else delay),
        note=str(exc)[:300],
        reason="rate_limited",
    )


def supports_parking(store: Any) -> bool:
    """True if ``store`` keeps an index of parked runs and pause requests."""
    return all(
        callable(getattr(store, name, None))
        for name in ("park", "unpark", "parked", "request_pause", "pause_requested")
    )
