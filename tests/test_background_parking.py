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


def worker(stores, ledger: Ledger, *actions: dict, approver=None, hitl=(), ckp=True):
    """A PersistentAgent over the shared stores: one process."""
    make_sessions, make_ckp = stores
    llm = ScriptedLLM({"helper": helper_script(*actions)})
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
    return PersistentAgent(
        coordinator=coordinator, session_store=make_sessions(), memory=memory, llm=llm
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


async def test_a_deferred_approval_parks_the_task_until_answered(stores):
    s, ledger, approver = sid(), Ledger(), Approver()
    pay = {"action": "charge", "args": {"amount": 9}}
    app = worker(stores, ledger, pay, approver=approver, hitl=["charge"])
    started = await app.start_background_subagent(s, "helper", "pay 9")
    task = await until(app, s, started.task_id, "parked")
    assert task.parked["reason"] == "approval" and ledger.charges == []
    with pytest.raises(ValueError):
        await app.collect_background_task(s, task.task_id)

    approval_id = task.parked["approval"]["approval_id"]
    other = worker(stores, ledger, pay, approver=approver, hitl=["charge"])  # answered elsewhere
    with pytest.raises(ValueError):
        await other.answer_background_task(s, task.task_id, "not-this-one", approved=True)
    await other.answer_background_task(s, task.task_id, approval_id, approved=True)
    done = await until(other, s, task.task_id, "done")
    assert done.answer == "ok: charged 9" and ledger.charges == [9]
    assert len(approver.asked) == 1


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
    app = worker(stores, ledger, pay, approver=Approver(), hitl=["charge"], ckp=False)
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
