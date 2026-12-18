"""Background sub-agent tasks for ``PersistentAgent``: kept, parkable, recoverable.

A background task runs a sub-agent on its own copy (``clone_for_run``) while the
chat carries on. Its record (status, answer, the sub-agent's run key, why it is
parked) is kept in the session store when the store can keep it
(``save_background_task`` / ``load_background_task`` / ``list_background_tasks``:
the in-memory, SQLite and Postgres session stores all can), else in this process.

When the sub-agent has a checkpoint store that keeps a run log, its task can also:

- **park** (harness/parking.py) on a deferred approval, a wait or a pause, and be
  resumed by ``answer`` / ``signal`` / ``wake_due``, its result landing in the
  record to be collected as usual;
- **survive a restart**: ``recover`` resumes tasks still marked running that no
  live worker holds (the run's lease decides), from the sub-agent's run log;
- **be cancelled from any worker**: a task running elsewhere is asked to pause,
  and is cancelled when it parks.

Without such a store a task behaves as before: it lives and dies with this
process, and an approval in it blocks.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import os
import socket
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from harness.agent_tree import find_agent, subagent_tool_agent
from harness.events import EventType
from harness.parking import supports_parking
from harness.runlog import RunInUse, supports_log
from tools.builtin.background import (
    BackgroundDelegateTool,
    CheckBackgroundTaskTool,
    CollectBackgroundTaskTool,
)

if TYPE_CHECKING:
    from agents.base import BaseAgent

logger = logging.getLogger(__name__)

_STORE_METHODS = ("save_background_task", "load_background_task", "list_background_tasks")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class BackgroundTaskState:
    """A background sub-agent task.

    ``status``: running, parked, cancelling (asked to stop while running in
    another process), done, failed or cancelled.
    """

    task_id: str
    session_id: str
    agent_id: str
    instruction: str
    status: str = "running"
    answer: str = ""
    confidence: float = 0.0
    steps: int = 0
    error: str = ""
    collected: bool = False
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    # The sub-agent run's checkpoint key, and why it is parked (harness.parking).
    ckp_id: str = ""
    parked: dict[str, Any] | None = None
    # Which process is driving it: "<host>:<pid>:<nonce>", so a task whose
    # process is gone can be told from one running elsewhere.
    owner: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BackgroundTaskState:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


class BackgroundTaskManager:
    """Own background sub-agent tasks and the LLM-visible task tools."""

    def __init__(
        self,
        *,
        coordinator: BaseAgent,
        session_store: Any,
        session_id_provider: Callable[[], str],
        apply_overrides: Callable[[Any], None],
        session_message_factory: Callable[[str], Any],
        defer_approvals: bool = False,
        hold_parked_seconds: float = 300.0,
        auto_wake: bool = True,
    ) -> None:
        self._coordinator = coordinator
        self._session_store = session_store
        self._session_id_provider = session_id_provider
        self._apply_overrides = apply_overrides
        self._session_message_factory = session_message_factory
        # Park a task's gated calls for the person instead of asking the
        # sub-agent's approver (PersistentAgentConfig.background_approvals).
        self._defer_approvals = defer_approvals
        # Nothing to schedule (harness/parking.py): a short timed park is held
        # in this process; a waker (started on first use, and when a task parks
        # for longer) resumes the rest, and picks up a stopped process's tasks.
        self._hold_parked_seconds = hold_parked_seconds
        self._auto_wake = auto_wake
        self._waker: asyncio.Task[None] | None = None
        self._waker_nudge: asyncio.Event | None = None
        self._started = False
        self._kept = all(callable(getattr(session_store, n, None)) for n in _STORE_METHODS)
        self._tasks: dict[str, BackgroundTaskState] = {}  # when the store can't keep them
        self._handles: dict[str, asyncio.Task[None]] = {}
        self._owner = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"

    # ── Records ───────────────────────────────────────────────────────────────

    async def _save(self, task: BackgroundTaskState) -> None:
        task.updated_at = _now()
        if self._kept:
            await self._session_store.save_background_task(dataclasses.asdict(task))
        else:
            self._tasks[task.task_id] = copy_background_task(task)

    async def _get(self, task_id: str) -> BackgroundTaskState | None:
        if self._kept:
            data = await self._session_store.load_background_task(task_id)
            return BackgroundTaskState.from_dict(data) if data else None
        task = self._tasks.get(task_id)
        return copy_background_task(task) if task else None

    async def _all(self, session_id: str | None = None) -> list[BackgroundTaskState]:
        if self._kept:
            rows = await self._session_store.list_background_tasks(session_id)
            tasks = [BackgroundTaskState.from_dict(r) for r in rows]
        else:
            tasks = [
                copy_background_task(t)
                for t in self._tasks.values()
                if session_id is None or t.session_id == session_id
            ]
        return sorted(tasks, key=lambda t: t.created_at, reverse=True)

    async def _owned(self, session_id: str, task_id: str) -> BackgroundTaskState:
        task = await self._get(task_id)
        if task is None or task.session_id != session_id:
            raise ValueError(f"background task not found: {task_id}")
        return task

    # ── Starting, listing, collecting, cancelling ─────────────────────────────

    async def start(self, session_id: str, agent_id: str, instruction: str) -> BackgroundTaskState:
        instruction = instruction.strip()
        if not instruction:
            raise ValueError("background task instruction is required")
        agent = find_agent(self._coordinator, agent_id)
        if agent is None or agent is self._coordinator:
            raise ValueError(f"unknown sub-agent {agent_id!r}")
        await self.ensure_started()
        await self._use_session(session_id)
        task_id = f"bg_{uuid.uuid4().hex[:12]}"
        worker = self._worker(agent)
        task = BackgroundTaskState(
            task_id=task_id,
            session_id=session_id,
            agent_id=agent_id,
            instruction=instruction,
            ckp_id=worker._checkpoint_key(task_id),
            owner=self._owner,
        )
        await self._save(task)
        self._spawn(task, worker.run_stream(task=instruction, run_id=task_id))
        return copy_background_task(task)

    async def list(self, session_id: str | None = None) -> list[BackgroundTaskState]:
        return await self._all(session_id)

    async def collect(self, session_id: str, task_id: str) -> BackgroundTaskState:
        task = await self._owned(session_id, task_id)
        if task.status in ("running", "parked", "cancelling"):
            raise ValueError(f"background task still {task.status}: {task_id}")
        if not task.collected:
            await self._session_store.append_messages(
                session_id,
                [self._session_message_factory(render_background_result(task))],
            )
            task.collected = True
            await self._save(task)
        return task

    async def cancel(self, session_id: str, task_id: str) -> BackgroundTaskState:
        task = await self._owned(session_id, task_id)
        handle = self._handles.get(task_id)
        if task.status == "running" and handle is not None and not handle.done():
            handle.cancel()
            task.status = "cancelled"
            task.error = "cancelled by user"
            await self._save(task)
        elif task.status == "parked":
            await self._finish_cancel(task)
        elif task.status in ("running", "cancelling"):  # not running here
            store = self._store_for(task.agent_id)
            if supports_parking(store) and await self._driven_elsewhere(task, store):
                await store.request_pause(task.ckp_id)  # cancelled when it parks
                task.status = "cancelling"
                await self._save(task)
            else:
                # Nobody is driving it (its process stopped), or nothing could
                # stop it if somebody were: mark it. A live run that finishes
                # after all writes its own result over this.
                await self._finish_cancel(task)
        return task

    # ── Parked tasks (harness/parking.py) ─────────────────────────────────────

    async def answer(
        self,
        session_id: str,
        task_id: str,
        approval_id: str,
        *,
        approved: bool,
        correction: str | None = None,
    ) -> BackgroundTaskState:
        """Answer the deferred approval a parked task waits for, and resume it."""
        from harness.hitl import ApprovalResponse
        from harness.parking import parked_approvals

        task = await self._owned(session_id, task_id)
        waiting = parked_approvals(task.parked or {}) if task.status == "parked" else []
        if not waiting:
            raise ValueError(f"background task {task_id} isn't waiting for an approval")
        if approval_id not in {a.get("approval_id") for a in waiting}:
            raise ValueError(f"background task {task_id} isn't waiting for {approval_id!r}")
        decision = ApprovalResponse(
            approval_id=approval_id, approved=approved, correction=correction
        )
        return await self._resume(task, decisions={approval_id: decision})

    async def signal(self, event: str, payload: Any = None) -> list[BackgroundTaskState]:
        """Resume every parked task waiting for ``event`` (its own, or a sub-agent's)."""
        from harness.parking import parked_events

        waiting = [
            t
            for t in await self._all()
            if t.status == "parked" and event in parked_events(t.parked or {})
        ]
        return [await self._resume(t, wake={"event": event, "payload": payload}) for t in waiting]

    async def wake_due(
        self, now: float | None = None, session_id: str | None = None
    ) -> list[BackgroundTaskState]:
        """Resume every parked task whose wait has come due (in one session, if given)."""
        now = time.time() if now is None else now

        def due(t: BackgroundTaskState) -> bool:
            until = (t.parked or {}).get("until")
            return t.status == "parked" and isinstance(until, int | float) and until <= now

        tasks = await self._all() if session_id is None else await self.list(session_id)
        return [await self._resume(t, wake={"at": now}) for t in tasks if due(t)]

    async def recover(self) -> list[BackgroundTaskState]:
        """Pick up tasks left running (or being cancelled) by a process that stopped.

        Call it when a worker starts, or on a schedule. A task some live worker
        is still driving is left alone: its run's lease refuses the resume.
        A task whose sub-agent keeps no run log can't be told apart from one
        running elsewhere, so it is left as it is.
        """
        picked: list[BackgroundTaskState] = []
        for task in await self._all():
            if task.status not in ("running", "cancelling") or task.task_id in self._handles:
                continue
            store = self._store_for(task.agent_id)
            if not supports_log(store):
                if _owner_gone(task.owner, self._owner):
                    task.status = "failed"
                    task.error = "its process stopped, and nothing was saved to resume from"
                    await self._save(task)
                continue
            if await self._driven_elsewhere(task, store):
                continue
            if await store.read(task.ckp_id) is None:
                task.status, task.error = "failed", "stopped before it recorded any progress"
                await self._save(task)
            elif task.status == "cancelling":
                await self._finish_cancel(task)
            else:
                picked.append(await self._resume(task))
        return picked

    async def _resume(
        self,
        task: BackgroundTaskState,
        *,
        decisions: dict[str, Any] | None = None,
        wake: dict[str, Any] | None = None,
    ) -> BackgroundTaskState:
        from harness.runstate import load_state

        agent = find_agent(self._coordinator, task.agent_id)
        if agent is None:
            raise ValueError(f"unknown sub-agent {task.agent_id!r}")
        worker = self._worker(agent)
        store = worker._checkpoint_store
        checkpoint = await store.read(task.ckp_id) if store is not None else None
        if checkpoint is None:
            raise ValueError(f"nothing saved to resume background task {task.task_id} from")
        await self._use_session(task.session_id)
        worker._decisions = dict(decisions or {})
        worker._wake = wake
        task.status, task.parked, task.error = "running", None, ""
        task.owner = self._owner
        await self._save(task)
        self._spawn(task, worker._resume_stream(load_state(checkpoint)))
        return copy_background_task(task)

    async def _finish_cancel(self, task: BackgroundTaskState) -> None:
        store = self._store_for(task.agent_id)
        if store is not None and task.ckp_id:
            await store.delete(task.ckp_id)  # its log, and its parked entry
        task.status, task.parked, task.error = "cancelled", None, "cancelled by user"
        await self._save(task)

    # ── Running ───────────────────────────────────────────────────────────────

    def _worker(self, agent: BaseAgent) -> BaseAgent:
        """A copy of the sub-agent for one task: two tasks on the same sub-agent
        must not share working memory. It may park when its runs can resume."""
        worker = agent.clone_for_run()
        worker._can_park = worker._checkpoint_resume_enabled and supports_log(
            worker._checkpoint_store
        )
        if worker._can_park and self._defer_approvals:
            worker._approver = _defer_to_person
        return worker

    async def _driven_elsewhere(self, task: BackgroundTaskState, store: Any) -> bool:
        """Is some live worker driving this task's run? Its lease says so."""
        lease = getattr(store, "lease", None)
        if not callable(lease):
            return not _owner_gone(task.owner, self._owner)
        try:
            async with lease(task.ckp_id):
                return False
        except RunInUse:
            return True

    def _store_for(self, agent_id: str) -> Any:
        agent = find_agent(self._coordinator, agent_id)
        return getattr(agent, "_checkpoint_store", None)

    async def _use_session(self, session_id: str) -> None:
        if self._session_id_provider() != session_id:
            self._apply_overrides(await self._session_store.load(session_id))

    def _spawn(self, task: BackgroundTaskState, stream: AsyncIterator[Any]) -> None:
        handle = asyncio.create_task(self._run(task, stream))
        self._handles[task.task_id] = handle

        def forget(done: asyncio.Task[None]) -> None:
            if self._handles.get(task.task_id) is done:  # a resume may have replaced it
                del self._handles[task.task_id]

        handle.add_done_callback(forget)

    async def _run(self, task: BackgroundTaskState, stream: AsyncIterator[Any]) -> None:
        last_done: dict[str, Any] | None = None
        last_error = ""
        parked: dict[str, Any] | None = None
        try:
            async for event in stream:
                if event.parent_agent_id:
                    continue  # a delegation inside the task: not the task's own end
                if event.type == EventType.TASK_DONE:
                    last_done = event.payload
                elif event.type == EventType.ERROR:
                    last_error = event.error
                elif event.type == EventType.PARKED:
                    parked = event.payload.get("parked") or {}
        except RunInUse:
            return  # another worker is driving it; its record is that worker's to write
        except asyncio.CancelledError:
            task.status = "cancelled"
            task.error = "cancelled by user"
            await self._save(task)
            raise
        except Exception as exc:  # noqa: BLE001 — store for /tasks
            task.status = "failed"
            task.error = f"{type(exc).__name__}: {exc}"
        else:
            if parked is not None:
                current = await self._get(task.task_id)
                if current is not None and current.status == "cancelling":
                    await self._finish_cancel(task)  # it parked because we asked it to stop
                    return
                task.status, task.parked = "parked", parked
                await self._save(task)
                await self._after_park(task)
                return
            elif last_done is not None:
                task.status = "done"
                task.answer = str(last_done.get("answer", ""))
                task.confidence = float(last_done.get("confidence", 0.0) or 0.0)
                task.steps = int(last_done.get("steps", 0) or 0)
            else:
                task.status = "failed"
                task.error = last_error or "sub-agent stream ended without TASK_DONE"
        await self._save(task)

    # ── Waking without a schedule ─────────────────────────────────────────────

    async def _after_park(self, task: BackgroundTaskState) -> None:
        """Hold a short timed park here; leave a longer one to the waker."""
        until = (task.parked or {}).get("until")
        reason = (task.parked or {}).get("reason")
        if (
            self._hold_parked_seconds <= 0
            or reason == "paused"
            or not isinstance(until, int | float)
            or until - time.time() > self._hold_parked_seconds
        ):
            self._start_waker()
            return
        await asyncio.sleep(max(until - time.time(), 0.0))
        current = await self._get(task.task_id)
        if current is None or current.status != "parked" or current.parked != task.parked:
            return  # answered, signalled, cancelled or woken meanwhile
        try:
            await self._resume(current, wake={"at": time.time()})
        except ValueError:
            logger.warning("couldn't resume background task %s", task.task_id, exc_info=True)

    async def ensure_started(self) -> None:
        """Once per process: pick up tasks a stopped process left, and start the
        waker if any task is parked. PersistentAgent calls this on first use."""
        if self._started:
            return
        self._started = True
        if not self._auto_wake:
            return
        await self.recover()
        if any(t.status == "parked" for t in await self._all()):
            self._start_waker()

    def _start_waker(self) -> None:
        if not self._auto_wake:
            return
        if self._waker is None or self._waker.done():
            self._waker = asyncio.get_running_loop().create_task(self._wake_loop())
        elif self._waker_nudge is not None:
            self._waker_nudge.set()

    async def _wake_loop(self, interval: float = 15.0) -> None:
        nudge = self._waker_nudge = asyncio.Event()
        while True:
            now = time.time()
            next_due = interval
            try:
                await self.wake_due(now)
                for t in await self._all():
                    until = (t.parked or {}).get("until")
                    if t.status == "parked" and isinstance(until, int | float) and until > now:
                        next_due = min(next_due, until - now)
            except Exception:  # noqa: BLE001 - a store hiccup: try again next tick
                logger.exception("waking background tasks failed")
            nudge.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(nudge.wait(), timeout=max(next_due, 0.01))

    async def aclose(self) -> None:
        """Stop the waker (parked tasks stay parked, for the next process)."""
        waker, self._waker = self._waker, None
        if waker is not None:
            waker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await waker

    # ── Tools ─────────────────────────────────────────────────────────────────

    def install_tools(self) -> None:
        tools = getattr(self._coordinator, "_tools", {})
        if not isinstance(tools, dict):
            return
        background_tools: dict[str, Any] = {}
        for tool in list(tools.values()):
            sub = subagent_tool_agent(tool)
            if sub is None:
                continue
            background = BackgroundDelegateTool(
                agent_id=sub.config.agent_id,
                start_task=self.start,
                session_id_provider=self._session_id_provider,
            )
            background_tools.setdefault(background.name, background)
        if background_tools:
            background_tools.setdefault(
                CheckBackgroundTaskTool.name,
                CheckBackgroundTaskTool(
                    list_tasks=self.list,
                    session_id_provider=self._session_id_provider,
                ),
            )
            background_tools.setdefault(
                CollectBackgroundTaskTool.name,
                CollectBackgroundTaskTool(
                    collect_task=self.collect,
                    session_id_provider=self._session_id_provider,
                ),
            )
        for name, tool in background_tools.items():
            tools.setdefault(name, tool)
            if name not in self._coordinator.config.allowed_tools:
                self._coordinator.config.allowed_tools.append(name)


async def _defer_to_person(req: Any) -> Any:
    """The chat's approver for background tasks: park, and wait for the person."""
    from harness.parking import ApprovalDeferred

    raise ApprovalDeferred


def _owner_gone(owner: str, me: str) -> bool:
    """Whether the process that was driving a task has stopped, as far as we can tell.

    Ours (but no longer running here) is gone; another process on this host is
    gone if its pid is; one on another host can't be checked, so isn't.
    """
    if not owner or owner == me:
        return True
    host, _, rest = owner.partition(":")
    pid = rest.partition(":")[0]
    if host != socket.gethostname() or not pid.isdigit():
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False  # alive (or this process, under another manager): leave it


def copy_background_task(task: BackgroundTaskState) -> BackgroundTaskState:
    return dataclasses.replace(task, parked=dict(task.parked) if task.parked else None)


def render_background_result(task: BackgroundTaskState) -> str:
    header = f"[Background task {task.task_id}] {task.agent_id} {task.status}: {task.instruction}"
    if task.status == "done":
        return f"{header}\n\n{task.answer}\n\nconfidence={task.confidence:.2f} steps={task.steps}"
    return f"{header}\n\nerror: {task.error or task.status}"
