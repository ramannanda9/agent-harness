"""Background tasks: kept in the session store, parkable, recoverable, cancellable anywhere.

Sessions in SQLite and runs in files always; in Postgres too when
AH_TEST_POSTGRES_DSN is set. A "worker" is a PersistentAgent over the same stores,
as a second process would be.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid

import pytest

from agents.base import AgentConfig, BaseAgent
from harness.checkpoint import FileCheckpointStore
from harness.hitl import ApprovalRequest, ApprovalResponse
from harness.parking import ApprovalDeferred
from harness.persistent import PersistentAgent, SQLiteSessionStore
from harness.runtime import BudgetGuard, GuardrailConfig, Tracer
from memory.manager import MemoryManager
from memory.stores import InMemoryEpisodicStore, InMemorySemanticStore
from tests.conftest import ScriptedLLM
from tools.builtin.subagent import SubAgentTool
from tools.builtin.wait import WaitTool

DSN = os.environ.get("AH_TEST_POSTGRES_DSN")


@pytest.fixture(params=["local", "postgres"])
async def stores(request, tmp_path):
    """(session store factory, checkpoint store factory): each call is a new process's view."""
    if request.param == "local":
        yield (
            lambda: SQLiteSessionStore(tmp_path / "sessions.sqlite"),
            lambda: FileCheckpointStore(tmp_path / "ckp"),
        )
        return
    if not DSN:
        pytest.skip("AH_TEST_POSTGRES_DSN not set")
    from harness.postgres import PostgresCheckpointStore, PostgresSessionStore

    opened: list = []

    def make(cls):
        def factory():
            store = cls(DSN)
            opened.append(store)
            return store

        return factory

    yield make(PostgresSessionStore), make(PostgresCheckpointStore)
    for store in opened:
        await store.close()


class Approver:
    def __init__(self, defer: bool = True) -> None:
        self.defer, self.asked = defer, []

    async def __call__(self, req: ApprovalRequest):
        self.asked.append(req)
        if self.defer:
            raise ApprovalDeferred
        return ApprovalResponse(approval_id=req.approval_id, approved=True)


class Ledger:
    """Side effects every worker sees, as a real far end would."""

    def __init__(self) -> None:
        self.charges: list[int] = []
        self.calls = 0
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.crash_first = False


class Charge:
    name = "charge"

    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger

    async def execute(self, amount: int) -> str:
        self.ledger.charges.append(amount)
        return f"charged {amount}"


class Crash(BaseException):
    """The process died. Nothing in the harness handles a BaseException."""


class Slow:
    """Blocks until released; can crash the first time, like a process dying mid-call."""

    name = "slow"

    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger

    async def execute(self, q: str = "") -> str:
        self.ledger.calls += 1
        self.ledger.started.set()
        if self.ledger.crash_first and self.ledger.calls == 1:
            raise Crash
        await self.ledger.release.wait()
        return f"slow {q}"


def helper_script(*actions: dict):
    def react(system, messages, kwargs) -> dict:
        done = sum(1 for m in messages if m["role"] == "assistant")
        if done < len(actions):
            task = next(str(m["content"]) for m in messages if m["role"] == "user")
            args = {k: task if v == "{task}" else v for k, v in actions[done]["args"].items()}
            return {"thought": f"step {done}", **actions[done], "args": args}
        last = next((str(m["content"]) for m in reversed(messages) if m["role"] == "user"), "")
        return {
            "thought": "done",
            "action": "finish",
            "answer": f"ok: {last.removeprefix('Observation: ')[:200]}",
            "confidence": 1.0,
        }

    return react


def worker(
    stores,
    ledger: Ledger,
    *actions: dict,
    approver=None,
    hitl=(),
    ckp=True,
    approvals="chat",
    limited: int = 0,
    retry: str = "600",
    hold: float = 0.0,
    auto_wake: bool = False,
):
    """A PersistentAgent over the shared stores: one process. ``limited``: the
    model refuses that many calls with a rate limit, asking for ``retry`` seconds."""
    make_sessions, make_ckp = stores
    llm = ScriptedLLM({"helper": helper_script(*actions)})
    if limited:
        from tests.test_park_on_rate_limit import RateLimitError

        scripted, refusals = llm, [limited]

        class Limited:
            async def complete(self, system, messages, **kwargs):
                text = system or next(
                    (str(m["content"]) for m in messages if m["role"] == "system"), ""
                )
                if "helper" in text and refusals[0] > 0:
                    refusals[0] -= 1
                    raise RateLimitError({"retry-after": retry})
                return await scripted.complete(system, messages, **kwargs)

        llm = Limited()
    memory = MemoryManager(
        semantic_store=InMemorySemanticStore(), episodic_store=InMemoryEpisodicStore(), llm=llm
    )

    def agent(agent_id, prompt, tools, **kw):
        return BaseAgent(
            config=AgentConfig(
                agent_id=agent_id,
                role="r",
                system_prompt=prompt,
                allowed_tools=list(tools),
                max_steps=10,
                hitl_tools=list(kw.pop("hitl", ())),
            ),
            tools=tools,
            memory=memory,
            tracer=Tracer(),
            guard=BudgetGuard(GuardrailConfig(max_total_cost_usd=10.0, max_wall_time_seconds=60)),
            llm=llm,
            **kw,
        )

    helper = agent(
        "helper",
        "helper ReAct.",
        {"charge": Charge(ledger), "slow": Slow(ledger), "wait": WaitTool()},
        hitl=hitl,
        checkpoint_store=make_ckp() if ckp else None,
        approver=approver,
    )
    coordinator = agent("coordinator", "coordinator.", {"delegate_helper": SubAgentTool(helper)})
    from harness.persistent import PersistentAgentConfig

    return PersistentAgent(
        coordinator=coordinator,
        session_store=make_sessions(),
        memory=memory,
        llm=llm,
        config=PersistentAgentConfig(
            background_approvals=approvals,
            # Off unless a test is about them: these test the mechanics.
            background_hold_seconds=hold,
            background_auto_wake=auto_wake,
        ),
    )


async def until(app: PersistentAgent, session: str, task_id: str, *statuses: str):
    for _ in range(400):
        task = next(t for t in await app.list_background_tasks(session) if t.task_id == task_id)
        if task.status in statuses:
            return task
        await asyncio.sleep(0.01)
    raise AssertionError(f"{task_id} stayed {task.status}, wanted {statuses}")


def sid() -> str:
    return f"s-{uuid.uuid4().hex[:8]}"


# ── Kept records ─────────────────────────────────────────────────────────────


async def test_a_finished_task_is_still_there_for_another_worker(stores):
    s, ledger = sid(), Ledger()
    app = worker(stores, ledger, {"action": "charge", "args": {"amount": 3}})
    started = await app.start_background_subagent(s, "helper", "pay 3")
    await until(app, s, started.task_id, "done")

    other = worker(stores, ledger)
    [task] = await other.list_background_tasks(s)
    assert task.task_id == started.task_id and task.answer == "ok: charged 3"
    collected = await other.collect_background_task(s, task.task_id)
    assert collected.collected
    assert (await other.list_background_tasks(s))[0].collected  # saved


async def test_two_tasks_on_one_sub_agent_dont_share_a_run(stores):
    s, ledger = sid(), Ledger()
    app = worker(stores, ledger, {"action": "slow", "args": {"q": "{task}"}})
    a = await app.start_background_subagent(s, "helper", "first")
    b = await app.start_background_subagent(s, "helper", "second")
    for _ in range(100):  # both in flight at once
        if ledger.calls == 2:
            break
        await asyncio.sleep(0.01)
    ledger.release.set()
    done = [await until(app, s, t.task_id, "done") for t in (a, b)]
    assert [t.answer for t in done] == ["ok: slow first", "ok: slow second"]


# ── Parked tasks ─────────────────────────────────────────────────────────────


async def test_a_gated_call_parks_the_task_for_the_person(stores):
    s, ledger = sid(), Ledger()
    pay = {"action": "charge", "args": {"amount": 9}}
    app = worker(stores, ledger, pay, hitl=["charge"])
    started = await app.start_background_subagent(s, "helper", "pay 9")
    task = await until(app, s, started.task_id, "parked")
    assert task.parked["reason"] == "approval" and ledger.charges == []
    with pytest.raises(ValueError):
        await app.collect_background_task(s, task.task_id)

    [pending] = await app.pending_approvals(s)
    assert pending["task_id"] == task.task_id and pending["tool"] == "charge"
    assert pending["args"] == {"amount": 9}

    other = worker(stores, ledger, pay, hitl=["charge"])  # answered on another worker
    with pytest.raises(ValueError):
        await other.answer_background_task(s, task.task_id, "not-this-one", approved=True)
    await other.answer_background_task(s, task.task_id, pending["approval_id"], approved=True)
    done = await until(other, s, task.task_id, "done")
    assert done.answer == "ok: charged 9" and ledger.charges == [9]
    assert await other.pending_approvals(s) == []


async def test_inherit_keeps_the_sub_agents_own_approver(stores):
    s, ledger, approver = sid(), Ledger(), Approver()
    pay = {"action": "charge", "args": {"amount": 9}}
    app = worker(stores, ledger, pay, approver=approver, hitl=["charge"], approvals="inherit")
    started = await app.start_background_subagent(s, "helper", "pay 9")
    task = await until(app, s, started.task_id, "parked")  # this approver defers too
    assert len(approver.asked) == 1
    await app.answer_background_task(
        s, task.task_id, task.parked["approval"]["approval_id"], approved=False
    )
    assert (await until(app, s, task.task_id, "done")).status == "done"
    assert ledger.charges == [] and len(approver.asked) == 1


async def test_the_person_answers_in_the_chat(stores):
    from harness.events import EventType
    from harness.persistent_controls import PersistentCommandHandler

    s, ledger = sid(), Ledger()
    pay = {"action": "charge", "args": {"amount": 9}}
    app = worker(stores, ledger, pay, hitl=["charge"])
    started = await app.start_background_subagent(s, "helper", "pay 9")
    await until(app, s, started.task_id, "parked")

    events = [e async for e in app.chat("anything new?", session_id=s)]
    shown = [e for e in events if e.type == EventType.APPROVAL_PENDING]
    assert [e.payload["task_id"] for e in shown] == [started.task_id]
    assert shown[0].payload["tool"] == "charge"

    controls = PersistentCommandHandler(app)
    listing = (await controls.handle("/tasks", session_id=s)).text
    assert "waiting for approval of charge" in listing
    assert "isn't waiting" in (await controls.handle("/tasks approve bg_nope", session_id=s)).text
    reply = await controls.handle(f"/tasks approve {started.task_id}", session_id=s)
    assert reply.text.startswith("approved charge")
    assert (await until(app, s, started.task_id, "done")).answer == "ok: charged 9"


async def test_the_person_can_deny_in_the_chat(stores):
    from harness.persistent_controls import PersistentCommandHandler

    s, ledger = sid(), Ledger()
    app = worker(stores, ledger, {"action": "charge", "args": {"amount": 9}}, hitl=["charge"])
    started = await app.start_background_subagent(s, "helper", "pay 9")
    await until(app, s, started.task_id, "parked")
    reply = await PersistentCommandHandler(app).handle(
        f"/tasks deny {started.task_id}", session_id=s
    )
    assert reply.text.startswith("denied charge")
    await until(app, s, started.task_id, "done")
    assert ledger.charges == []


async def test_a_waiting_task_resumes_on_its_signal(stores):
    s, ledger = sid(), Ledger()
    event = f"reply-{uuid.uuid4().hex[:6]}"
    app = worker(stores, ledger, {"action": "wait", "args": {"event": event}})
    started = await app.start_background_subagent(s, "helper", "wait for a reply")
    task = await until(app, s, started.task_id, "parked")
    assert task.parked["event"] == event

    assert await app.signal_background_tasks("something-else") == []
    resumed = await app.signal_background_tasks(event, "they said yes")
    assert [t.task_id for t in resumed] == [task.task_id]
    assert (await until(app, s, task.task_id, "done")).answer == "ok: they said yes"


async def test_a_timed_wait_resumes_when_due(stores):
    s, ledger = sid(), Ledger()
    app = worker(stores, ledger, {"action": "wait", "args": {"seconds": 3600}})
    started = await app.start_background_subagent(s, "helper", "later")
    task = await until(app, s, started.task_id, "parked")
    assert await app.wake_background_tasks() == []
    await app.wake_background_tasks(now=time.time() + 3601)
    assert (await until(app, s, task.task_id, "done")).answer.startswith("ok: Waited until")


async def test_without_a_run_log_a_task_doesnt_park(stores):
    s, ledger = sid(), Ledger()
    pay = {"action": "charge", "args": {"amount": 9}}
    app = worker(
        stores, ledger, pay, approver=Approver(), hitl=["charge"], ckp=False, approvals="inherit"
    )
    started = await app.start_background_subagent(s, "helper", "pay 9")
    task = await until(app, s, started.task_id, "done", "failed", "parked")
    assert task.status == "done" and ledger.charges == []  # the deferral was a rejection


# ── Restarts ─────────────────────────────────────────────────────────────────


async def test_a_task_left_running_by_a_dead_process_is_recovered(stores):
    s, ledger = sid(), Ledger()
    ledger.crash_first = True
    ledger.release.set()
    slow = {"action": "slow", "args": {"q": "x"}}
    app = worker(stores, ledger, slow)
    started = await app.start_background_subagent(s, "helper", "slow work")
    await ledger.started.wait()
    handle = app._background._handles.get(started.task_id)
    if handle is not None:  # the process "dies" mid-call: its record still says running
        with pytest.raises(Crash):
            await handle
    assert (await app.list_background_tasks(s))[0].status == "running"

    other = worker(stores, ledger, slow)
    [picked] = await other.recover_background_tasks()
    assert picked.task_id == started.task_id
    assert (await until(other, s, started.task_id, "done")).answer == "ok: slow x"
    assert ledger.calls == 2  # the interrupted call ran again; nothing else did


async def test_recover_leaves_a_task_a_live_worker_is_driving(stores):
    s, ledger = sid(), Ledger()
    slow = {"action": "slow", "args": {"q": "x"}}
    app = worker(stores, ledger, slow)
    started = await app.start_background_subagent(s, "helper", "slow work")
    await ledger.started.wait()

    other = worker(stores, ledger, slow)
    await other.recover_background_tasks()  # the lease refuses it
    await asyncio.sleep(0.05)
    assert (await other.list_background_tasks(s))[0].status == "running"  # not marked failed
    ledger.release.set()
    assert (await until(app, s, started.task_id, "done")).answer == "ok: slow x"
    assert ledger.calls == 1


# ── Cancelling ───────────────────────────────────────────────────────────────


async def test_cancelling_a_parked_task_clears_its_run(stores):
    s, ledger = sid(), Ledger()
    event = f"never-{uuid.uuid4().hex[:6]}"
    app = worker(stores, ledger, {"action": "wait", "args": {"event": event}})
    started = await app.start_background_subagent(s, "helper", "wait")
    task = await until(app, s, started.task_id, "parked")
    cancelled = await app.cancel_background_task(s, task.task_id)
    assert cancelled.status == "cancelled"
    _, make_ckp = stores
    assert await make_ckp().read(task.ckp_id) is None
    assert await app.signal_background_tasks(event) == []


async def test_a_task_running_elsewhere_is_cancelled_at_its_next_step(stores):
    s, ledger = sid(), Ledger()
    slow_then_pay = (
        {"action": "slow", "args": {"q": "x"}},
        {"action": "charge", "args": {"amount": 1}},
    )
    app = worker(stores, ledger, *slow_then_pay)
    started = await app.start_background_subagent(s, "helper", "slow then pay")
    await ledger.started.wait()

    other = worker(stores, ledger)
    asked = await other.cancel_background_task(s, started.task_id)
    assert asked.status == "cancelling"
    ledger.release.set()  # the call finishes; the run stops before the next step
    task = await until(app, s, started.task_id, "cancelled")
    assert ledger.charges == []
    _, make_ckp = stores
    assert await make_ckp().read(task.ckp_id) is None


# ── Tasks a stopped process left behind ──────────────────────────────────────


def dead_pid() -> int:
    import subprocess

    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


async def left_running(app: PersistentAgent, s: str, owner: str, **extra) -> str:
    """A record a process wrote before it stopped: running, and nobody driving it."""
    task_id = f"bg_{uuid.uuid4().hex[:12]}"
    await app._session_store.save_background_task(
        {
            "task_id": task_id,
            "session_id": s,
            "agent_id": "helper",
            "instruction": "x",
            "status": "running",
            "ckp_id": f"{task_id}:helper",
            "owner": owner,
            **extra,
        }
    )
    return task_id


async def test_a_task_whose_process_died_without_a_run_log_is_marked_failed(stores):
    import socket

    s, ledger = sid(), Ledger()
    app = worker(stores, ledger, ckp=False)
    gone = await left_running(app, s, f"{socket.gethostname()}:{dead_pid()}:x")
    elsewhere = await left_running(app, s, "another-host:1:x")
    await app.recover_background_tasks()
    status = {t.task_id: t for t in await app.list_background_tasks(s)}
    assert status[gone].status == "failed" and "process stopped" in status[gone].error
    assert status[elsewhere].status == "running"  # can't tell: left alone


async def test_a_stuck_task_can_always_be_cancelled(stores):
    s, ledger = sid(), Ledger()
    no_log = worker(stores, ledger, ckp=False)
    elsewhere = await left_running(no_log, s, "another-host:1:x")
    assert (await no_log.cancel_background_task(s, elsewhere)).status == "cancelled"

    with_log = worker(stores, ledger)  # nobody holds its lease: cancelled at once
    orphan = await left_running(with_log, s, "another-host:1:x")
    assert (await with_log.cancel_background_task(s, orphan)).status == "cancelled"


async def test_drain_parks_running_runs_for_another_worker(tmp_path):
    from harness.runtime import AgentRegistry, AgentRuntime, ToolRegistry

    ledger = Ledger()
    llm = ScriptedLLM(
        {
            "helper": helper_script(
                {"action": "slow", "args": {"q": "x"}}, {"action": "charge", "args": {"amount": 1}}
            )
        }
    )

    def runtime() -> AgentRuntime:
        agents = AgentRegistry().register(
            AgentConfig(
                agent_id="helper",
                role="r",
                system_prompt="helper ReAct.",
                allowed_tools=["slow", "charge"],
                max_steps=10,
            )
        )
        tools = ToolRegistry().register(Slow(ledger)).register(Charge(ledger))
        return AgentRuntime(
            agent_registry=agents,
            tool_registry=tools,
            memory=MemoryManager(
                semantic_store=InMemorySemanticStore(),
                episodic_store=InMemoryEpisodicStore(),
                llm=llm,
            ),
            llm=llm,
            checkpoint_store=FileCheckpointStore(tmp_path),
        )

    rt = runtime()
    run = asyncio.create_task(rt.run_agent("helper", "slow then pay"))
    await ledger.started.wait()
    assert len(rt.running()) == 1
    draining = asyncio.create_task(rt.drain(timeout=5))
    await asyncio.sleep(0.02)
    ledger.release.set()  # the running call finishes; the run parks before the next step
    [key] = await draining
    parked = await run
    assert parked["parked"] == {"reason": "paused"} and rt.running() == []
    assert ledger.charges == []

    result = await runtime().resume_agent(key)  # the next worker
    assert result["answer"] == "ok: charged 1" and ledger.charges == [1] and ledger.calls == 1


async def test_a_rate_limited_task_parks_and_wakes(stores):
    from harness.persistent_controls import PersistentCommandHandler

    s, ledger = sid(), Ledger()
    app = worker(stores, ledger, {"action": "charge", "args": {"amount": 2}}, limited=1)
    started = await app.start_background_subagent(s, "helper", "pay 2")
    task = await until(app, s, started.task_id, "parked")
    assert task.parked["reason"] == "rate_limited" and ledger.charges == []
    listing = (await PersistentCommandHandler(app).handle("/tasks", session_id=s)).text
    assert "rate limited" in listing

    assert await app.wake_background_tasks() == []  # retry-after not passed yet
    await app.wake_background_tasks(now=time.time() + 601)
    assert (await until(app, s, task.task_id, "done")).answer == "ok: charged 2"


async def test_a_chat_turn_wakes_its_sessions_due_tasks(stores):
    s, other, ledger = sid(), sid(), Ledger()
    pay = {"action": "charge", "args": {"amount": 3}}
    app = worker(stores, ledger, pay, pay, limited=2, retry="0")
    mine = await app.start_background_subagent(s, "helper", "pay 3")
    await until(app, s, mine.task_id, "parked")
    theirs = await app.start_background_subagent(other, "helper", "pay 3")
    await until(app, other, theirs.task_id, "parked")

    [e async for e in app.chat("anything new?", session_id=s)]
    assert (await until(app, s, mine.task_id, "done")).answer == "ok: charged 3"
    [task] = [t for t in await app.list_background_tasks(other) if t.task_id == theirs.task_id]
    assert task.status == "parked"  # another session's: left for the schedule
    await app.cancel_background_task(other, theirs.task_id)  # Postgres is shared by tests


async def test_a_short_rate_limit_resumes_the_task_by_itself(stores):
    s, ledger = sid(), Ledger()
    pay = {"action": "charge", "args": {"amount": 4}}
    app = worker(stores, ledger, pay, limited=1, retry="0.05", hold=300)
    started = await app.start_background_subagent(s, "helper", "pay 4")
    done = await until(app, s, started.task_id, "done")  # nobody woke it
    assert done.answer == "ok: charged 4" and ledger.charges == [4]


async def test_a_longer_wait_is_resumed_by_the_waker(stores):
    s, ledger = sid(), Ledger()
    pay = {"action": "charge", "args": {"amount": 5}}
    app = worker(stores, ledger, pay, limited=1, retry="0.2", hold=0, auto_wake=True)
    try:
        started = await app.start_background_subagent(s, "helper", "pay 5")
        done = await until(app, s, started.task_id, "done")  # the waker, not a turn
        assert done.answer == "ok: charged 5"
    finally:
        await app.aclose()
