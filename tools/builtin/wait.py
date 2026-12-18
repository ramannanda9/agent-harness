"""WaitTool — lets the model park its run until a time or an event (harness/parking.py).

Register it like any tool. The run stops after this step, frees its worker, and
resumes when ``runtime.wake_due()`` finds it due or ``runtime.signal(event, ...)``
names its event; the call's observation is the event's payload, or that the time
came. A sub-agent or plan task waits too, parking its root; with no checkpoint
store the call is a tool error.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from harness.parking import ParkRun


class WaitTool:
    """``wait(seconds=, until=, event=, reason=)``: resume after ``seconds``, at
    ``until`` (ISO 8601), or when ``event`` is signalled, whichever comes first.
    Describe it in the agent's system prompt, as with any tool."""

    name = "wait"
    cacheable = False

    def __init__(self, *, max_seconds: float | None = None) -> None:
        self._max_seconds = max_seconds

    async def execute(
        self,
        seconds: float | None = None,
        until: str | None = None,
        event: str | None = None,
        reason: str = "",
        **_: Any,
    ) -> Any:
        at = _deadline(seconds, until)
        if at is None and not event:
            return "Error: give seconds, until or event."
        if self._max_seconds is not None:  # never parked longer than this, event or not
            cap = time.time() + self._max_seconds
            at = cap if at is None else min(at, cap)
        raise ParkRun(until=at, event=event or None, note=reason)


def _deadline(seconds: float | None, until: str | None) -> float | None:
    times = []
    if seconds is not None:
        times.append(time.time() + max(float(seconds), 0.0))
    if until:
        parsed = datetime.fromisoformat(until.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        times.append(parsed.timestamp())
    return min(times) if times else None
