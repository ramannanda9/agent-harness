"""
harness/runlog.py — a run's history as an append-only log of states.

A checkpoint used to be one snapshot, overwritten in place: resuming could only
go back to the last write, and nothing earlier survived. Here a run is a log of
records, one per phase transition, each holding the whole ``RunState`` except
working memory, which is stored as the messages added since the previous record
(and in full whenever earlier messages were rewritten by summarization, or every
``FULL_EVERY`` records so loading never walks far).

Folding the records up to any ``seq`` gives the exact state the run was in at
that point, so the same log serves three things:

- **resume** — fold to the last record and keep driving;
- **history** — list where the run has been, step by step;
- **fork** — fold to an earlier record and continue from there as a new run.
  Nothing is replayed: the record already holds every model response and tool
  result up to that point, so only the steps after the fork run again.

Stores that only know ``read``/``write``/``delete`` still work: the agent falls
back to writing snapshots, as before, and history and fork are unavailable.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

# A record stores memory in full at least this often, bounding how many
# records a load folds over.
FULL_EVERY = 20


class CorruptLogError(ValueError):
    """The log cannot be folded: a delta has nothing to apply to."""


class RunInUse(RuntimeError):
    """Another process (or task) is already driving this run."""

    def __init__(self, key: str) -> None:
        super().__init__(f"Run {key!r} is already being driven elsewhere")
        self.key = key


def supports_log(store: Any) -> bool:
    """True when ``store`` keeps a per-run log rather than one snapshot."""
    return callable(getattr(store, "append", None)) and callable(getattr(store, "records", None))


def _memory_delta(prev: dict | None, cur: dict) -> dict:
    """Store ``cur`` as an append to ``prev`` when it is one; else in full."""
    if prev and cur and "messages" in prev and "messages" in cur:
        pm, cm = prev["messages"], cur["messages"]
        meta_same = all(prev.get(k) == v for k, v in cur.items() if k != "messages")
        if meta_same and len(cm) >= len(pm) and cm[: len(pm)] == pm:
            return {"append": cm[len(pm) :]}
    return {"full": cur}


def fold(records: list[dict], upto: int | None = None) -> dict | None:
    """The full state dict at record ``upto`` (default: the last record)."""
    meta: dict | None = None
    messages: list | None = None
    state: dict | None = None
    for r in records:
        if upto is not None and r["seq"] > upto:
            break
        m = r["memory"]
        if "full" in m:
            full = m["full"] or {}
            meta = {k: v for k, v in full.items() if k != "messages"}
            messages = list(full["messages"]) if "messages" in full else None
        else:
            if messages is None:
                raise CorruptLogError(f"record {r['seq']} appends to memory that was never stored")
            messages.extend(m["append"])
        state = r["state"]
    if state is None:
        return None
    memory = dict(meta or {})
    if messages is not None:
        memory["messages"] = messages
    return {**state, "memory": memory}


def history(records: list[dict]) -> list[dict]:
    """Where a run has been: one entry per record."""
    return [
        {
            "seq": r["seq"],
            "at": r.get("at"),
            "step": r["state"].get("step"),
            "phase": r["state"].get("phase"),
        }
        for r in records
    ]


class RunLog:
    """Writes one run's records, as deltas against the last one written.

    Writes are serialized: parallel tool calls landing at once each append a
    record, and their order must match ``seq``.
    """

    def __init__(self, store: Any, key: str) -> None:
        self._store = store
        self._key = key
        self._seq = -1
        self._last_state: dict | None = None
        self._last_memory: dict | None = None
        self._since_full = 0
        self._lock = asyncio.Lock()

    @property
    def key(self) -> str:
        return self._key

    async def open(self) -> None:
        """Continue an existing log (a resumed run) rather than start over."""
        records = await self._store.records(self._key)
        if not records:
            return
        folded = fold(records)
        self._seq = records[-1]["seq"]
        self._last_memory = folded.pop("memory")
        self._last_state = folded
        self._since_full = 0
        for r in reversed(records):
            if "full" in r["memory"]:
                break
            self._since_full += 1

    async def write(self, state: dict | Callable[[], dict], **extra: Any) -> None:
        """Append ``state`` (a ``RunState.to_dict()``) unless nothing changed.

        Pass a callable to take the snapshot under the write lock: parallel
        tool calls landing together then append in the order they snapshot,
        so a later record never holds an older state.
        """
        async with self._lock:
            if callable(state):
                state = state()
            memory = state.get("memory") or {}
            rest = {k: v for k, v in state.items() if k != "memory"}
            if rest == self._last_state and memory == self._last_memory:
                return
            if self._since_full + 1 >= FULL_EVERY:
                delta = {"full": memory}
            else:
                delta = _memory_delta(self._last_memory, memory)
            record = {
                "seq": self._seq + 1,
                "at": time.time(),
                "state": rest,
                "memory": delta,
                **extra,
            }
            await self._store.append(self._key, record)
            self._seq += 1
            self._last_state = rest
            self._last_memory = memory
            self._since_full = 0 if "full" in delta else self._since_full + 1


async def fork_run(store: Any, key: str, new_key: str, new_run_id: str, upto: int | None) -> dict:
    """Start ``new_key`` from the state ``key`` was in at record ``upto``.

    The source log is left untouched. Returns the forked state dict.
    """
    if not supports_log(store):
        raise TypeError(f"{type(store).__name__} keeps no history to fork from")
    records = await store.records(key)
    state = fold(records, upto)
    if state is None:
        raise KeyError(f"No history for {key!r}" + (f" at seq {upto}" if upto is not None else ""))
    state["run_id"] = new_run_id
    seq = upto if upto is not None else records[-1]["seq"]
    log = RunLog(store, new_key)
    await log.write(state, forked_from={"key": key, "seq": seq})
    return state
