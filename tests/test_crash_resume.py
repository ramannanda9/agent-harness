"""
Crash at every point of a run, resume it, and check it ends as if nothing happened.

A scripted run (a parallel batch of three tools, then a single call, then
finish) is first run cleanly to count the records it writes. Then for every
record ``n`` the store "dies" on its n-th append — it raises a BaseException,
as a killed process would stop, and accepts nothing more — and a fresh agent
resumes from what was stored. Tool calls already in flight when the store dies
still complete, the way a request that reached a server still takes effect.

After each resume:
  - the answer and the working memory equal the clean run's;
  - the keyed tool (``charge``) and the checked tool (``email``) took effect
    exactly once per call; the plain tool (``lookup``) ran at most once more.

Also: the log format (deltas, periodic full memory, torn last line), leases,
history and fork, and the ``ask`` resume policy.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from agents.base import AgentConfig, BaseAgent
from harness.checkpoint import FileCheckpointStore, RedisCheckpointStore
from harness.events import EventType
from harness.hitl import ApprovalResponse
from harness.runlog import FULL_EVERY, RunInUse, RunLog, fold
from harness.runstate import load_state
from harness.runtime import BudgetGuard, GuardrailConfig, Tracer
from memory.manager import MemoryManager
from memory.stores import InMemoryEpisodicStore, InMemorySemanticStore
from tests.conftest import ScriptedLLM


class Crash(BaseException):
    """The process died. BaseException, so nothing in the agent handles it."""


class LogStore:
    """An in-memory store with a log, that can be made to die on its n-th append."""

    def __init__(self) -> None:
        self.logs: dict[str, list[dict]] = {}
        self.snapshots: dict[str, dict] = {}
        self.appends = 0
        self.die_at: int | None = None
        self.dead = False

    async def append(self, key: str, record: dict) -> None:
        if self.dead:
            raise Crash
        self.appends += 1
        if self.die_at is not None and self.appends >= self.die_at:
            self.dead = True
            raise Crash
        self.logs.setdefault(key, []).append(json.loads(json.dumps(record, default=str)))

    async def records(self, key: str) -> list[dict]:
        return list(self.logs.get(key, []))

    async def read(self, key: str) -> dict | None:
        if key in self.logs:
            return fold(self.logs[key])
        return self.snapshots.get(key)

    async def write(self, key: str, data: dict) -> None:
        if self.dead:
            raise Crash
        self.snapshots[key] = data
        self.logs.pop(key, None)

    async def delete(self, key: str) -> None:
        if self.dead:
            raise Crash
        self.logs.pop(key, None)
        self.snapshots.pop(key, None)

    def revive(self) -> LogStore:
        """The same data, seen by a new process."""
        fresh = LogStore()
        fresh.logs, fresh.snapshots = self.logs, self.snapshots
        return fresh


# ── The world the tools act on ────────────────────────────────────────────────


class World:
    def __init__(self) -> None:
        self.lookups = 0
        self.charges: dict[str, int] = {}  # idempotency key → amount (the API dedupes)
        self.sent: list[tuple[str, str]] = []  # every email that went out: (key, receipt)


class Lookup:
    """Read-only: re-running is harmless (on_resume defaults to "rerun")."""

    name = "lookup"

    def __init__(self, world: World) -> None:
        self.w = world

    async def execute(self, q: str) -> str:
        await asyncio.sleep(0)
        self.w.lookups += 1
        return f"found {q}"


class Charge:
    """Re-run with the same key; the payment API drops the repeat."""

    name = "charge"
    accepts_idempotency_key = True

    def __init__(self, world: World) -> None:
        self.w = world

    async def execute(self, amount: int, idempotency_key: str) -> str:
        await asyncio.sleep(0)
        self.w.charges.setdefault(idempotency_key, amount)
        return f"charged {amount}"


class Email:
    """Can't be deduped by the far end, but can tell whether it already went."""

    name = "email"
    accepts_idempotency_key = True
    on_resume = "check"

    def __init__(self, world: World) -> None:
        self.w = world

    async def execute(self, to: str, idempotency_key: str) -> str:
        await asyncio.sleep(0)
        receipt = f"sent to {to}"
        self.w.sent.append((idempotency_key, receipt))  # no dedupe at the far end
        return receipt

    async def already_done(self, key: str, args: dict) -> str | None:
        return next((receipt for k, receipt in self.w.sent if k == key), None)


def script(system, messages, kwargs) -> dict:
    """What the model does, from how many steps the transcript already holds."""
    done = sum(1 for m in messages if m["role"] == "assistant")
    if done == 0:
        return {
            "thought": "three things at once",
            "actions": [
                {"tool": "lookup", "args": {"q": "price"}},
                {"tool": "charge", "args": {"amount": 5}},
                {"tool": "email", "args": {"to": "ann"}},
            ],
        }
    if done == 1:
        return {"thought": "one more", "action": "charge", "args": {"amount": 7}}
    return {"thought": "done", "action": "finish", "answer": "ok", "confidence": 1.0}


CONFIG = AgentConfig(
    agent_id="payer",
    role="r",
    system_prompt="ReAct.",
    allowed_tools=["lookup", "charge", "email"],
    max_steps=10,
)


def make_agent(store: Any, world: World, *, config: AgentConfig = CONFIG, approver=None):
    llm = ScriptedLLM({"react": script})
    tools = {"lookup": Lookup(world), "charge": Charge(world), "email": Email(world)}
    memory = MemoryManager(
        semantic_store=InMemorySemanticStore(), episodic_store=InMemoryEpisodicStore(), llm=llm
    )
    return BaseAgent(
        config=config,
        tools=tools,
        memory=memory,
        tracer=Tracer(),
        guard=BudgetGuard(GuardrailConfig(max_total_cost_usd=10.0, max_wall_time_seconds=60)),
        llm=llm,
        checkpoint_store=store,
        approver=approver,
    )


async def drain(stream) -> dict:
    result: dict = {}
    async for event in stream:
        if event.type == EventType.TASK_DONE and not event.parent_agent_id:
            result = event.payload
        elif event.type == EventType.ERROR and not event.parent_agent_id:
            result = {"error": event.error}
    return result


async def clean_run() -> tuple[dict, list[dict], int, World]:
    store, world = LogStore(), World()
    agent = make_agent(store, world)
    result = await agent.run("pay", run_id="r1")
    return result, agent._working_memory.get_messages(), store.appends, world


async def test_clean_run_shape():
    result, _, appends, world = await clean_run()
    assert result["answer"] == "ok"
    assert appends >= 8  # a record per transition, plus one per landed call
    assert world.lookups == 1
    assert sorted(world.charges.values()) == [5, 7]
    assert len(world.sent) == 1


@pytest.mark.parametrize("die_at", range(1, 40))
async def test_crash_anywhere_then_resume(die_at: int):
    expected, expected_memory, appends, _ = await clean_run()
    if die_at > appends:
        pytest.skip(f"the clean run writes only {appends} records")

    store, world = LogStore(), World()
    store.die_at = die_at
    with pytest.raises(Crash):
        await make_agent(store, world).run("pay", run_id="r1")
    await asyncio.sleep(0.01)  # calls already in flight finish, as on a real server

    store = store.revive()
    stored = await store.read("r1:payer")
    agent = make_agent(store, world)
    if stored is None:  # died before anything was recorded: start again
        result = await agent.run("pay", run_id="r1")
    else:
        result = await drain(agent._resume_stream(load_state(stored)))

    assert result.get("answer") == expected["answer"], result
    assert agent._working_memory.get_messages() == expected_memory
    assert sorted(world.charges.values()) == [5, 7]  # each charge exactly once
    assert len(world.sent) == 1  # the email exactly once
    assert 1 <= world.lookups <= 2  # a plain tool at most once more
    assert "r1:payer" not in store.logs  # a finished run clears its log


# ── Log format ───────────────────────────────────────────────────────────────


def _state(n: int, messages: list) -> dict:
    return {
        "kind": "agent",
        "run_id": "r",
        "step": n,
        "memory": {"messages": list(messages), "max_tokens": 100, "summarization_count": 0},
    }


async def test_memory_is_stored_as_appends_and_folds_back():
    store = LogStore()
    log = RunLog(store, "k")
    msgs: list = []
    for n in range(5):
        msgs.append({"role": "user", "content": f"m{n}"})
        await log.write(_state(n, msgs))
    records = store.logs["k"]
    assert "full" in records[0]["memory"]
    assert all(r["memory"]["append"] == [msgs[i]] for i, r in enumerate(records) if i)
    assert fold(records)["memory"]["messages"] == msgs
    assert fold(records, upto=2)["memory"]["messages"] == msgs[:3]
    assert fold(records, upto=2)["step"] == 2


async def test_rewritten_memory_is_stored_in_full_and_unchanged_state_not_at_all():
    store = LogStore()
    log = RunLog(store, "k")
    await log.write(_state(0, [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]))
    await log.write(_state(0, [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]))
    assert len(store.logs["k"]) == 1  # nothing changed, nothing written
    summarized = _state(1, [{"role": "user", "content": "summary of a, b"}])
    summarized["memory"]["summarization_count"] = 1
    await log.write(summarized)
    assert "full" in store.logs["k"][1]["memory"]
    assert fold(store.logs["k"])["memory"]["messages"] == [
        {"role": "user", "content": "summary of a, b"}
    ]


async def test_full_memory_every_so_often_and_reopen_continues():
    store = LogStore()
    log = RunLog(store, "k")
    msgs: list = []
    for n in range(FULL_EVERY + 3):
        msgs.append({"role": "user", "content": f"m{n}"})
        await log.write(_state(n, msgs))
    fulls = [r["seq"] for r in store.logs["k"] if "full" in r["memory"]]
    assert fulls == [0, FULL_EVERY]

    reopened = RunLog(store, "k")  # a resumed run continues the same log
    await reopened.open()
    msgs.append({"role": "user", "content": "after"})
    await reopened.write(_state(99, msgs))
    last = store.logs["k"][-1]
    assert last["seq"] == FULL_EVERY + 3 and last["memory"] == {"append": [msgs[-1]]}
    assert fold(store.logs["k"])["memory"]["messages"] == msgs


async def test_file_store_drops_a_torn_last_line(tmp_path):
    store = FileCheckpointStore(tmp_path)
    log = RunLog(store, "r:a")
    for n in range(3):
        await log.write(_state(n, [{"role": "user", "content": str(i)} for i in range(n + 1)]))
    path = tmp_path / "r:a.log"
    path.write_text(path.read_text()[:-15])  # the process died mid-write
    state = await store.read("r:a")
    assert state["step"] == 1
    assert len(await store.records("r:a")) == 2


async def test_file_store_snapshot_write_is_atomic_and_replaces_the_log(tmp_path):
    store = FileCheckpointStore(tmp_path)
    await RunLog(store, "k").write(_state(0, []))
    await store.write("k", {"kind": "orchestrator", "run_id": "k"})
    assert await store.read("k") == {"kind": "orchestrator", "run_id": "k"}
    assert not (tmp_path / "k.log").exists()
    assert [p.name for p in tmp_path.iterdir()] == ["k.json"]  # no temp file left


async def test_redis_store_keeps_a_log():
    fakeredis = pytest.importorskip("fakeredis")
    store = RedisCheckpointStore(fakeredis.aioredis.FakeRedis(decode_responses=True))
    log = RunLog(store, "r:a")
    await log.write(_state(0, [{"role": "user", "content": "a"}]))
    await log.write(_state(1, [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]))
    assert (await store.read("r:a"))["step"] == 1
    await store.delete("r:a")
    assert await store.read("r:a") is None


# ── One owner per run ─────────────────────────────────────────────────────────


async def test_file_lease_is_exclusive_and_released(tmp_path):
    store = FileCheckpointStore(tmp_path)
    async with store.lease("r:a"):
        with pytest.raises(RunInUse):
            async with store.lease("r:a"):
                pass
    async with store.lease("r:a"):  # released on exit
        pass


async def test_redis_lease_is_exclusive_and_released():
    fakeredis = pytest.importorskip("fakeredis")
    store = RedisCheckpointStore(fakeredis.aioredis.FakeRedis(decode_responses=True))
    async with store.lease("r:a"):
        with pytest.raises(RunInUse):
            async with store.lease("r:a"):
                pass
    async with store.lease("r:a"):
        pass


async def test_a_run_already_being_driven_is_refused(tmp_path):
    store = FileCheckpointStore(tmp_path)
    async with store.lease("r1:payer"):
        with pytest.raises(RunInUse):
            await make_agent(store, World()).run("pay", run_id="r1")


async def test_file_store_end_to_end(tmp_path):
    store, world = FileCheckpointStore(tmp_path), World()
    result = await make_agent(store, world).run("pay", run_id="r1")
    assert result["answer"] == "ok"
    assert not (tmp_path / "r1:payer.log").exists()


# ── History and fork ──────────────────────────────────────────────────────────


async def test_history_and_fork_from_an_earlier_step():
    from harness.runtime import AgentRegistry, AgentRuntime, ToolRegistry

    keep = AgentConfig(**{**CONFIG.__dict__, "keep_history": True})
    store, world = LogStore(), World()
    await make_agent(store, world, config=keep).run("pay", run_id="r1")
    runtime = AgentRuntime(
        agent_registry=AgentRegistry(),
        tool_registry=ToolRegistry(),
        memory=None,
        llm=ScriptedLLM(),
        checkpoint_store=store,
    )
    steps = await runtime.history("r1:payer")
    assert steps[-1]["phase"] == "done"
    second = next(s for s in steps if s["step"] == 1 and s["phase"] == "think")

    original = list(store.logs["r1:payer"])
    new_key = await runtime.fork("r1:payer", second["seq"])
    assert store.logs["r1:payer"] == original  # the source is untouched
    forked = load_state(await store.read(new_key))
    assert forked.step == 1 and forked.run_id == new_key.split(":")[0]
    assert store.logs[new_key][0]["forked_from"] == {"key": "r1:payer", "seq": second["seq"]}

    # Continuing the fork runs only the steps after it: one more charge.
    agent = make_agent(store, world, config=keep)
    result = await drain(agent._resume_stream(forked))
    assert result["answer"] == "ok"
    assert world.lookups == 1 and len(world.sent) == 1
    assert sorted(world.charges.values()) == [5, 7, 7]


# ── The "ask" policy ─────────────────────────────────────────────────────────


class Transfer(Charge):
    name = "charge"
    accepts_idempotency_key = False
    on_resume = "ask"

    async def execute(self, amount: int) -> str:
        self.w.charges[f"t{len(self.w.charges)}"] = amount
        return f"charged {amount}"


@pytest.mark.parametrize("approve", [True, False])
async def test_ask_before_running_a_call_that_may_have_run(approve: bool):
    asked: list = []

    async def approver(req):
        asked.append(req)
        return ApprovalResponse(approval_id=req.approval_id, approved=approve)

    # Die on the record that would land the second charge's result.
    _, _, _, _ = await clean_run()
    store, world = LogStore(), World()
    agent = make_agent(store, world, approver=approver)
    agent._tools["charge"] = Transfer(world)
    store.die_at = 10_000
    original_land = store.append

    async def die_after_charge(key, record):
        actions = record["state"].get("actions") or []
        if any(
            a["tool"] == "charge" and a["args"] == {"amount": 7} and a["status"] == "executed"
            for a in actions
        ):
            store.dead = True
            raise Crash
        await original_land(key, record)

    store.append = die_after_charge
    with pytest.raises(Crash):
        await agent.run("pay", run_id="r1")
    assert sorted(world.charges.values()) == [5, 7]

    store = store.revive()
    agent = make_agent(store, world, approver=approver)
    agent._tools["charge"] = Transfer(world)
    result = await drain(agent._resume_stream(load_state(await store.read("r1:payer"))))
    assert result["answer"] == "ok"
    assert len(asked) == 1 and "may already have run" in asked[0].note
    assert sorted(world.charges.values()) == ([5, 7, 7] if approve else [5, 7])
