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

**Parks go up, wakes come down.** A sub-agent's or a plan task's run parks into
its parent: its own log records why, and the parent parks on that step with
``reason="child"``, up to the root (the run a caller started). Only the root is in
the parked index, with the earliest ``until``, every ``event`` and every pending
approval of the runs below it. Waking, signalling, answering or pausing the root
reaches the run that waits; one whose own condition hasn't come parks again at
once. A run can park only if every run above it can (and it keeps a run log);
otherwise a deferred approval is a rejection and a wait or a rate limit is an
error, as before.

**Who resumes it.** A timed park is held in place: the call that started the
run waits and continues. An event or approval ends the stream; whoever sends it
(``signal``, ``answer``) resumes the run. A run whose holder stopped stays
parked until the app resumes it (``resume_stream``, or ``wake_due`` from cron
or at boot). Each run records its queue (``AgentRuntime(queue=)``) and its
pipeline, so a changed one isn't resumed by mistake (``PipelineChanged``).
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import time
from dataclasses import dataclass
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


@dataclass
class ChildParked:
    """A delegation's terminal value when its sub-agent parked (not a result)."""

    agent_id: str
    ckp_id: str
    parked: dict[str, Any]


# Parks whose calls run again on resume (a refused call; a child to continue),
# as opposed to a wait, whose call gets what woke it as its observation.
RERUN_REASONS = frozenset({"rate_limited", "child"})


def parked_events(parked: dict[str, Any]) -> list[str]:
    """Every event a parked run (or any run below it) waits for."""
    events = list(parked.get("events") or [])
    if parked.get("event") and parked["event"] not in events:
        events.append(parked["event"])
    return events


def parked_approvals(parked: dict[str, Any]) -> list[dict[str, Any]]:
    """Every approval a parked run (or any run below it) waits for, oldest first."""
    if parked.get("reason") == "approval" and parked.get("approval"):
        return [parked["approval"]]
    return list(parked.get("approvals") or [])


def wake_meets(
    parked: dict[str, Any], wake: dict[str, Any] | None, decisions: dict[str, Any]
) -> bool:
    """Whether what woke the root is what this run waits for.

    No wake and no decisions is a forced resume (``resume_agent(key)``): go on.
    A child park goes on if any child's condition is met; the rest park again.
    """
    if wake is None and not decisions:
        return True
    if any(a.get("approval_id") in decisions for a in parked_approvals(parked)):
        return True
    wake = wake or {}
    if wake.get("event") is not None and wake["event"] in parked_events(parked):
        return True
    until = parked.get("until")
    at = wake.get("at", time.time())
    return isinstance(until, int | float) and until <= at


def combine_held(held: list[dict[str, Any]]) -> dict[str, Any]:
    """A parent's parked record from the calls it holds (children, rate limits).

    It wakes at the earliest ``until`` below it, and on any event or answer any
    of them waits for. Rate limits alone wait for the latest Retry-After.
    """
    untils = [h["until"] for h in held if isinstance(h.get("until"), int | float)]
    children = [h for h in held if h["reason"] == "child"]
    until = (min(untils) if children else max(untils)) if untils else None
    events: list[str] = []
    approvals: list[dict[str, Any]] = []
    for h in held:
        for e in h.get("events") or []:
            if e not in events:
                events.append(e)
        approvals.extend(h.get("approvals") or [])
    return {
        "reason": "child" if children else "rate_limited",
        "until": until,
        "events": events,
        "approvals": approvals,
        "note": next((h.get("note") for h in held if h.get("note")), ""),
        "held": held,
    }


def child_entry(action: int | str, child: ChildParked) -> dict[str, Any]:
    """What a parent records about one parked child."""
    return {
        "action": action,
        "reason": "child",
        "agent_id": child.agent_id,
        "ckp_id": child.ckp_id,
        "child_reason": child.parked.get("reason"),
        "until": child.parked.get("until"),
        "events": parked_events(child.parked),
        "approvals": parked_approvals(child.parked),
        "note": child.parked.get("note", ""),
    }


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


class PipelineChanged(RuntimeError):
    """A parked run's pipeline (prompt, tools, plan agents) isn't the one resuming it."""

    def __init__(self, key: str) -> None:
        super().__init__(
            f"Run {key!r} parked under a different pipeline than this runtime builds "
            "(its agent's prompt or tools, or a plan's agents, changed). Resume it with "
            "allow_changed=True to carry on anyway."
        )
        self.key = key


def agent_fingerprint(config: Any, tools: dict[str, Any]) -> str:
    """What makes an agent the same agent on resume: its id, prompt and tools.

    Tools are duck-typed, so each counts by name and implementing class.
    """
    shape = {
        "agent_id": config.agent_id,
        "system_prompt": config.system_prompt,
        "tools": sorted(
            f"{name}={type(tool).__module__}.{type(tool).__qualname__}"
            for name, tool in tools.items()
        ),
    }
    return hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()[:16]


def plan_fingerprint(agents: dict[str, Any]) -> str:
    """A plan's pipeline: every agent it can hand a task to."""
    shape = sorted((aid, a._park_tags.get("pipeline", "")) for aid, a in agents.items())
    return hashlib.sha256(json.dumps(shape).encode()).hexdigest()[:16]


# ── Run status (crash recovery) ───────────────────────────────────────────────
#
# The parked index holds one entry per root run the runtime started, not only
# parked ones: ``running`` from before its first event until it parks or ends,
# so a run whose process died is still listed (``AgentRuntime.unfinished``);
# ``done`` / ``failed`` once it ends, kept only for a run given an explicit
# ``run_id``, so a retry with that id gets its result rather than a second run.
# ``parked()`` lists only parked entries, as before.

RUNNING, DONE, FAILED = "running", "done", "failed"
STATUS_REASONS = frozenset({RUNNING, DONE, FAILED})


class RunIdConflict(ValueError):
    """A ``run_id`` reused for different work (another goal than its run's)."""

    def __init__(self, key: str) -> None:
        super().__init__(
            f"Run {key!r} exists with a different goal. A run_id names one piece of "
            "work: use a new id for new work."
        )
        self.key = key


async def mark_running(store: Any, key: str, status: dict[str, Any] | None) -> None:
    """Index a root run as running (``status``: what the runtime knows of it)."""
    if status is not None and supports_parking(store):
        await store.park(key, {**status, "reason": RUNNING})


async def mark_ended(
    store: Any,
    key: str,
    status: dict[str, Any] | None,
    *,
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    """A root run ended: keep its result for a retry of its explicit run_id, or
    drop its entry (nobody can retry an id they never chose)."""
    if status is None or not supports_parking(store):
        return
    if not status.get("explicit"):
        await store.unpark(key)
    elif error is not None:
        await store.park(key, {**status, "reason": FAILED, "error": error})
    else:
        await store.park(key, {**status, "reason": DONE, "result": result})


def exit_code(result: dict[str, Any]) -> int:
    """A process exit code for a run's result: 0 answered, 75 parked
    (EX_TEMPFAIL: not done, try again later), 1 failed."""
    if result.get("parked"):
        return 75
    if result.get("error"):
        return 1
    return 0
