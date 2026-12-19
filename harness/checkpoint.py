"""
harness/checkpoint.py — Pluggable checkpoint store for run state persistence.

Used by the HITL approval gate, agent step logs (crash-resume, history, fork)
and orchestrator checkpoints.

A checkpoint is a plain dict written under a run_id key.  The schema is
defined by the caller — agents write {run_id, agent_id, task, step, memory}
with an optional {pending: ...} field added by the HITL gate.

Two backends ship out of the box:

    FileCheckpointStore  — zero deps, files under ~/.agent-harness/checkpoints
    RedisCheckpointStore — for distributed / multi-process setups

Both share one interface so callers are backend-agnostic:

    read / write / delete — the latest state; ``write`` replaces it with a snapshot
    append / records      — a run's log of states (see harness/runlog.py)
    lease                 — hold a run exclusively while driving it
    park / unpark / parked, request_pause / pause_requested
                          — runs stopped on purpose, and asks to stop (harness/parking.py)

A custom store needs only read / write / delete; without append / records the
agent writes snapshots as before, and without lease nothing is locked.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from harness.runlog import RunInUse, fold

try:
    import fcntl
except ImportError:  # Windows: no advisory locks; leases are a no-op there
    fcntl = None  # type: ignore[assignment]


def maybe_resume_key() -> str | None:
    """
    Extract the --resume <key> value from sys.argv, or return None.

    Called automatically by AgentRuntime.dispatch_stream / run_stream so that
    scripts resume transparently without any resume-specific code.  Also
    available for scripts that need the key explicitly.
    """
    args = sys.argv[1:]
    if "--resume" not in args:
        return None
    idx = args.index("--resume")
    if idx + 1 >= len(args):
        print("Usage: --resume <ckp_id>", file=sys.stderr)
        sys.exit(1)
    return args[idx + 1]


class FileCheckpointStore:
    """
    Zero-dependency checkpoint store backed by files.

    Default directory: ~/.agent-harness/checkpoints/
    Override with the CHECKPOINT_DIR env var or by passing checkpoint_dir.

    An agent run is a log, ``<key>.log``: one JSON record per line, each written
    with a single ``write`` and ``fsync``. A crash mid-write can only leave a
    partial *last* line, which loading drops, so the run resumes from the record
    before it. Snapshots (orchestrations, and stores used without a log) are
    ``<key>.json``, written to a temporary file and renamed into place so a
    reader never sees half of one.
    """

    def __init__(self, checkpoint_dir: str | Path | None = None) -> None:
        self._dir = Path(
            checkpoint_dir
            or os.environ.get("CHECKPOINT_DIR", Path.home() / ".agent-harness" / "checkpoints")
        )
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str) -> Path:
        return self._dir / f"{run_id}.json"

    def _log_path(self, run_id: str) -> Path:
        return self._dir / f"{run_id}.log"

    def _parked_path(self, run_id: str) -> Path:
        return self._dir / f"{run_id}.parked"

    def _pause_path(self, run_id: str) -> Path:
        return self._dir / f"{run_id}.pause"

    async def write(self, run_id: str, data: dict) -> None:
        """Replace the stored state with a snapshot (and drop any log)."""
        path = self._path(run_id)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            f.write(json.dumps(data, default=str, indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        self._log_path(run_id).unlink(missing_ok=True)

    async def append(self, run_id: str, record: dict) -> None:
        line = json.dumps(record, default=str, separators=(",", ":")) + "\n"
        fd = os.open(self._log_path(run_id), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    async def records(self, run_id: str) -> list[dict]:
        path = self._log_path(run_id)
        if not path.exists():
            return []
        out: list[dict] = []
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if i == len(lines) - 1:
                    break  # torn final write: the run resumes from the record before
                raise
        return out

    async def read(self, run_id: str) -> dict | None:
        """The latest state: the log folded, else the snapshot."""
        records = await self.records(run_id)
        if records:
            return fold(records)
        path = self._path(run_id)
        if not path.exists():
            return None
        return json.loads(path.read_text())

    async def delete(self, run_id: str) -> None:
        self._path(run_id).unlink(missing_ok=True)
        self._log_path(run_id).unlink(missing_ok=True)
        await self.unpark(run_id)

    # ── Parked runs (harness/parking.py) ──────────────────────────────────────

    async def park(self, run_id: str, info: dict) -> None:
        """Index a parked run (and drop any pause request: it's been honoured)."""
        entry = {**info, "key": run_id, "at": time.time()}
        path = self._parked_path(run_id)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(entry, default=str))
        os.replace(tmp, path)
        self._pause_path(run_id).unlink(missing_ok=True)

    async def unpark(self, run_id: str) -> None:
        self._parked_path(run_id).unlink(missing_ok=True)
        self._pause_path(run_id).unlink(missing_ok=True)

    async def parked(
        self,
        *,
        due_by: float | None = None,
        event: str | None = None,
        queue: str | None = None,
        include_running: bool = False,
    ) -> list[dict]:
        """Parked runs, oldest first: all, or those due by a time or waiting for an
        event; only one queue's (``AgentRuntime(queue=)``) when given. With
        ``include_running``, runs indexed as running too (crashed, or live)."""
        out = []
        for path in self._dir.glob("*.parked"):
            try:
                entry = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue  # unparked or being replaced as we read
            if (
                (queue is None or entry_queue(entry) == queue)
                and _listed(entry, include_running)
                and _matches(entry, due_by, event)
            ):
                out.append(entry)
        return sorted(out, key=lambda e: e.get("at", 0))

    async def entry(self, run_id: str) -> dict[str, Any] | None:
        """A run's index entry, whatever its reason (parked, running, done, failed)."""
        try:
            return dict(json.loads(self._parked_path(run_id).read_text()))
        except (OSError, json.JSONDecodeError):
            return None

    async def request_pause(self, run_id: str) -> None:
        self._pause_path(run_id).touch()

    async def pause_requested(self, run_id: str) -> bool:
        return self._pause_path(run_id).exists()

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str):
        """Hold the run exclusively while driving it.

        An ``flock`` on ``<key>.lock``: the OS drops it when the process dies, so
        a crashed owner never leaves a stale lease behind. The lock file itself
        stays (removing it would race a second owner); ``purge_old`` clears it.
        No-op where ``fcntl`` is unavailable (Windows).
        """
        if fcntl is None:
            yield
            return
        fd = os.open(self._dir / f"{run_id}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RunInUse(run_id) from None
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    @classmethod
    def purge_old(cls, days: int = 7, checkpoint_dir: str | Path | None = None) -> int:
        """Delete checkpoint files older than `days`. Returns count removed.

        A parked or running run's files are kept however old: it's waiting, or
        crashed and not yet recovered. A finished run's kept result goes with them.
        """
        store = cls(checkpoint_dir)
        cutoff = time.time() - days * 86_400
        removed = 0
        for p in store._dir.glob("*.parked"):
            try:
                ended = json.loads(p.read_text()).get("reason") in ("done", "failed")
            except (OSError, json.JSONDecodeError):
                continue
            if ended and p.stat().st_mtime < cutoff:
                p.unlink()
                removed += 1
        parked = {p.name[: -len(".parked")] for p in store._dir.glob("*.parked")}
        for pattern in ("*.json", "*.log", "*.lock", "*.pause"):
            for p in store._dir.glob(pattern):
                if p.stem in parked:
                    continue
                if p.stat().st_mtime < cutoff:
                    p.unlink()
                    removed += 1
        return removed


def entry_queue(entry: dict[str, Any]) -> str:
    """The queue a parked entry belongs to (entries from before queues: default)."""
    return str(entry.get("queue") or "default")


def _listed(entry: dict[str, Any], include_running: bool) -> bool:
    """Parked entries always; running ones on request; ended ones never."""
    reason = entry.get("reason")
    return reason not in ("done", "failed") and (include_running or reason != "running")


def _matches(entry: dict, due_by: float | None, event: str | None) -> bool:
    """Whether a parked run is due by ``due_by`` or waits for ``event`` (no filter: all)."""
    if due_by is None and event is None:
        return True
    until = entry.get("until")
    if due_by is not None and isinstance(until, int | float) and until <= due_by:
        return True
    from harness.parking import parked_events

    return event is not None and event in parked_events(entry)


class RedisCheckpointStore:
    """
    Checkpoint store backed by Redis.

    Checkpoints expire after ttl_seconds (default 24 h). A run's log is a Redis
    list (``ckp:log:<key>``); snapshots are plain keys (``ckp:<key>``).

    Usage:
        import redis.asyncio as redis
        client = redis.Redis(host="localhost", decode_responses=True)
        store = RedisCheckpointStore(client)
    """

    _KEY = "ckp:{}"
    _LOG = "ckp:log:{}"
    _LEASE = "ckp:lease:{}"

    def __init__(self, client: Any, ttl_seconds: int = 86_400, lease_seconds: float = 30) -> None:
        self._r = client
        self._ttl = ttl_seconds
        self._lease_ms = int(lease_seconds * 1000)

    async def write(self, run_id: str, data: dict) -> None:
        await self._r.set(self._KEY.format(run_id), json.dumps(data, default=str), ex=self._ttl)
        await self._r.delete(self._LOG.format(run_id))

    async def append(self, run_id: str, record: dict) -> None:
        key = self._LOG.format(run_id)
        await self._r.rpush(key, json.dumps(record, default=str))
        await self._r.expire(key, self._ttl)

    async def records(self, run_id: str) -> list[dict]:
        return [json.loads(r) for r in await self._r.lrange(self._LOG.format(run_id), 0, -1)]

    async def read(self, run_id: str) -> dict | None:
        records = await self.records(run_id)
        if records:
            return fold(records)
        raw = await self._r.get(self._KEY.format(run_id))
        return json.loads(raw) if raw else None

    async def delete(self, run_id: str) -> None:
        await self._r.delete(self._KEY.format(run_id), self._LOG.format(run_id))

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str):
        """Hold the run exclusively while driving it, across processes and hosts.

        ``SET NX PX``, renewed at a third of its lifetime while the run is live
        and released on exit. An owner that dies stops renewing, and the lease
        lapses after ``lease_seconds``.
        """
        key = self._LEASE.format(run_id)
        owner = uuid.uuid4().hex
        if not await self._r.set(key, owner, nx=True, px=self._lease_ms):
            raise RunInUse(run_id)

        async def renew() -> None:
            while True:
                await asyncio.sleep(self._lease_ms / 3000)
                if await self._r.get(key) != owner:
                    return
                await self._r.pexpire(key, self._lease_ms)

        renewer = asyncio.create_task(renew())
        try:
            yield
        finally:
            renewer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renewer
            if await self._r.get(key) == owner:
                await self._r.delete(key)


class _ResumeHint:
    """
    Async context manager that prints a --resume hint to stderr on interruption,
    but only when a checkpoint actually exists in the store.

    Two keys:
      check_key  — where the checkpoint lives in the store (verified on exit).
                   Defaults to resume_key when not supplied.
      resume_key — printed in the hint; what the human passes to --resume.

    For orchestrated agents these differ: check_key is the namespaced agent key
    (f"{run_id}:{agent_id}") while resume_key is the bare orchestrator run_id.

    Set ``hint.done = True`` before leaving the managed block to suppress the
    message on clean success.
    """

    def __init__(
        self,
        resume_key: str,
        checkpoint_store: Any,
        label: str = "Run",
        *,
        check_key: str | None = None,
    ) -> None:
        self._resume_key = resume_key
        self._check_key = check_key if check_key is not None else resume_key
        self._store = checkpoint_store
        self._label = label
        self.done: bool = False

    async def __aenter__(self) -> _ResumeHint:
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        if not self.done and self._store is not None and self._resume_key:
            checkpoint = await self._store.read(self._check_key)
            if checkpoint is not None:
                script = sys.argv[0] if sys.argv else "your_script.py"
                print(
                    f"\n  {self._label} interrupted — checkpoint saved."
                    f"\n  Resume: python {script} --resume {self._resume_key}\n",
                    file=sys.stderr,
                )
        return False
