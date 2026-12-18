"""
harness/parking.py — stopping a run on purpose, and starting it again later.

A run **parks** when it stops at a phase boundary for a reason other than finishing:
it records why on its state (``RunState.parked``), releases its lease and ends its
stream with a ``PARKED`` event. Nothing is lost: resuming a parked run is the
ordinary resume from its step log.

Three things park a run:

- **A pause.** ``runtime.pause(ckp_id)`` from any process that reaches the store,
  or ``agent.pause()`` in process. Checked after every phase, so a tool or
  sub-agent already running finishes first.
- **A deferred approval.** An approver raises :class:`ApprovalDeferred` once it has
  sent the request somewhere (a ticket, a message, a web page). The worker is free
  until ``runtime.answer(...)`` brings the decision back.
- **A wait.** A tool raises :class:`ParkRun` (``tools.builtin.wait.WaitTool`` lets the
  model do it): resume at a time (``runtime.wake_due()``) or when an event is
  signalled (``runtime.signal(event, payload)``).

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

from typing import Any


class ParkRun(Exception):
    """Raised by a tool to park the run until a time, an event, or both.

    ``until`` is a Unix time; ``event`` a name ``runtime.signal`` is called with.
    With both, whichever comes first resumes it. With neither, only an explicit
    resume does.
    """

    def __init__(
        self, *, until: float | None = None, event: str | None = None, note: str = ""
    ) -> None:
        super().__init__(note or f"wait until={until} event={event}")
        self.until = until
        self.event = event
        self.note = note


class ApprovalDeferred(Exception):
    """Raised by an approver that won't answer now: park the run until it does.

    The approver has already sent the request on (it holds the ``approval_id``);
    the answer comes back through ``runtime.answer(ckp_id, approval_id, ...)``.
    """


def supports_parking(store: Any) -> bool:
    """True if ``store`` keeps an index of parked runs and pause requests."""
    return all(
        callable(getattr(store, name, None))
        for name in ("park", "unpark", "parked", "request_pause", "pause_requested")
    )
