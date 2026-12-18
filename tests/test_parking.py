"""Parked runs: pause, deferred approvals and waits (harness/parking.py).

Run against FileCheckpointStore always, and PostgresCheckpointStore when
AH_TEST_POSTGRES_DSN is set.
"""

from __future__ import annotations

import os
import time
import uuid

import pytest

from agents.base import AgentConfig, BaseAgent
from harness.checkpoint import FileCheckpointStore
from harness.events import EventType
from harness.hitl import ApprovalRequest
from harness.parking import ApprovalDeferred, ParkRun, supports_parking
from harness.runstate import Phase, RunState, load_state
from harness.runtime import AgentRegistry, AgentRuntime, ToolRegistry
from memory.manager import MemoryManager
from memory.stores import InMemoryEpisodicStore, InMemorySemanticStore
from tests.conftest import ScriptedLLM
from tests.test_crash_resume import Charge, Lookup, World, drain
from tools.builtin.wait import WaitTool

DSN = os.environ.get("AH_TEST_POSTGRES_DSN")


@pytest.fixture(params=["file", "postgres"])
async def store(request, tmp_path):
    if request.param == "file":
        yield FileCheckpointStore(tmp_path)
        return
    if not DSN:
        pytest.skip("AH_TEST_POSTGRES_DSN not set")
    from harness.postgres import PostgresCheckpointStore

    pg = PostgresCheckpointStore(DSN)
    yield pg
    await pg.close()


def last_observation(messages: list[dict]) -> str:
    text = next((str(m["content"]) for m in reversed(messages) if m["role"] == "user"), "")
    return text.removeprefix("Observation: ")


def steps(*actions: dict):
    """A model that takes ``actions`` in order, then finishes quoting the last observation."""

    def react(system, messages, kwargs) -> dict:
        done = sum(1 for m in messages if m["role"] == "assistant")
        if done < len(actions):
            return {"thought": f"step {done}", **actions[done]}
        return {
            "thought": "done",
            "action": "finish",
            "answer": f"ok: {last_observation(messages)[:200]}",
            "confidence": 1.0,
        }

    return ScriptedLLM({"react": react})


class Approver:
    """Sends every request on (records it) and defers, or answers yes."""

    def __init__(self, defer: bool = True) -> None:
        self.defer = defer
        self.asked: list[ApprovalRequest] = []

    async def __call__(self, req: ApprovalRequest):
        from harness.hitl import ApprovalResponse

        self.asked.append(req)
        if self.defer:
            raise ApprovalDeferred
        return ApprovalResponse(approval_id=req.approval_id, approved=True)


def runtime_for(store, llm, world: World, *, hitl=(), approver=None) -> AgentRuntime:
    agents = AgentRegistry().register(
        AgentConfig(
            agent_id="payer",
            role="r",
            system_prompt="ReAct.",
            allowed_tools=["lookup", "charge", "wait"],
            hitl_tools=list(hitl),
            max_steps=10,
        )
    )
    tools = ToolRegistry().register(Lookup(world)).register(Charge(world)).register(WaitTool())
    return AgentRuntime(
        agent_registry=agents,
        tool_registry=tools,
        memory=MemoryManager(
            semantic_store=InMemorySemanticStore(),
            episodic_store=InMemoryEpisodicStore(),
            llm=llm,
        ),
        llm=llm,
        checkpoint_store=store,
        approver=approver,
        hold_parked_seconds=0,  # these test parking itself: never held, never taken over
        watch_parked=False,
    )


def agent_for(store, llm, tools: dict, *, hitl=(), approver=None) -> BaseAgent:
    from harness.runtime import BudgetGuard, GuardrailConfig, Tracer

    return BaseAgent(
        config=AgentConfig(
            agent_id="payer",
            role="r",
            system_prompt="ReAct.",
            allowed_tools=list(tools),
            hitl_tools=list(hitl),
            max_steps=10,
        ),
        tools=tools,
        memory=MemoryManager(
            semantic_store=InMemorySemanticStore(), episodic_store=InMemoryEpisodicStore(), llm=llm
        ),
        tracer=Tracer(),
        guard=BudgetGuard(GuardrailConfig(max_total_cost_usd=10.0, max_wall_time_seconds=60)),
        llm=llm,
        checkpoint_store=store,
        approver=approver,
    )


# ── Waits ────────────────────────────────────────────────────────────────────


async def test_a_wait_for_an_event_parks_and_the_signal_resumes_it(store):
    event = f"paid-{uuid.uuid4().hex[:6]}"
    world = World()
    rt = runtime_for(
        store,
        steps(
            {"action": "wait", "args": {"event": event}}, {"action": "lookup", "args": {"q": "x"}}
        ),
        world,
    )
    parked = await rt.run_agent("payer", "collect")
    assert parked["parked"]["reason"] == "wait" and parked["parked"]["event"] == event
    key = parked["ckp_id"]
    assert [e["key"] for e in await rt.parked(event=event)] == [key]
    assert world.lookups == 0

    assert await rt.signal(f"{event}-other") == {}  # not what it waits for
    results = await rt.signal(event, "receipt-9")
    assert results[key]["answer"].startswith("ok:")
    assert world.lookups == 1
    assert await rt.parked(event=event) == []
    assert await store.read(key) is None  # finished: log cleared


async def test_the_signal_payload_is_what_the_wait_returns(store):
    event = f"reply-{uuid.uuid4().hex[:6]}"
    rt = runtime_for(store, steps({"action": "wait", "args": {"event": event}}), World())
    key = (await rt.run_agent("payer", "ask"))["ckp_id"]
    assert (await rt.signal(event, "they said yes"))[key]["answer"] == "ok: they said yes"


async def test_a_timed_wait_resumes_only_once_due(store):
    rt = runtime_for(store, steps({"action": "wait", "args": {"seconds": 3600}}), World())
    parked = await rt.run_agent("payer", "later")
    key, until = parked["ckp_id"], parked["parked"]["until"]
    assert until == pytest.approx(time.time() + 3600, abs=5)

    assert key not in await rt.wake_due()
    results = await rt.wake_due(now=until + 1)
    assert results[key]["answer"].startswith("ok: Waited until")


async def test_a_wait_in_a_batch_lets_the_rest_run_once(store):
    event = f"go-{uuid.uuid4().hex[:6]}"
    world = World()
    batch = {
        "actions": [
            {"tool": "lookup", "args": {"q": "a"}},
            {"tool": "wait", "args": {"event": event}},
            {"tool": "charge", "args": {"amount": 5}},
        ]
    }
    rt = runtime_for(store, steps(batch), world)
    key = (await rt.run_agent("payer", "batch"))["ckp_id"]
    assert world.lookups == 1 and sorted(world.charges.values()) == [5]
    stored = load_state(await store.read(key))
    # The wait hasn't happened yet: recorded as approved, not executed.
    assert [a.status.value for a in stored.actions] == ["executed", "approved", "executed"]
    await rt.signal(event)
    assert world.lookups == 1 and sorted(world.charges.values()) == [5]  # not run again


async def test_a_wait_with_neither_time_nor_event_is_a_tool_error(store):
    rt = runtime_for(store, steps({"action": "wait", "args": {}}), World())
    result = await rt.run_agent("payer", "x")
    assert "parked" not in result and "give seconds, until or event" in result["answer"]


class SeesParked:
    """A lookup that records which runs are listed as parked while it runs."""

    name = "lookup"

    def __init__(self, store) -> None:
        self.store, self.seen = store, None

    async def execute(self, q: str) -> str:
        self.seen = [e["key"] for e in await self.store.parked()]
        return f"found {q}"


async def test_a_resumed_run_is_no_longer_listed_as_parked(store):
    event = f"e-{uuid.uuid4().hex[:6]}"
    run_id = f"r-{uuid.uuid4().hex[:6]}"
    tool = SeesParked(store)
    llm = steps(
        {"action": "wait", "args": {"event": event}}, {"action": "lookup", "args": {"q": "a"}}
    )
    agent = agent_for(store, llm, {"wait": WaitTool(), "lookup": tool})
    assert (await agent.run("w", run_id=run_id))["parked"]["event"] == event
    state = load_state(await store.read(f"{run_id}:payer"))
    resumed = agent_for(store, llm, {"wait": WaitTool(), "lookup": tool})
    assert (await drain(resumed._resume_stream(state)))["answer"] == "ok: found a"
    assert f"{run_id}:payer" not in tool.seen


# ── Deferred approvals ───────────────────────────────────────────────────────


async def test_a_deferred_approval_frees_the_worker_until_answered(store):
    world, approver = World(), Approver()
    rt = runtime_for(
        store,
        steps({"action": "charge", "args": {"amount": 7}}),
        world,
        hitl=["charge"],
        approver=approver,
    )
    parked = await rt.run_agent("payer", "pay")
    assert parked["parked"]["reason"] == "approval"
    request = parked["parked"]["approval"]
    assert request["tool"] == "charge" and request["args"] == {"amount": 7}
    assert request["approval_id"] == approver.asked[0].approval_id
    assert world.charges == {}  # nothing ran while it waited

    with pytest.raises(ValueError):
        await rt.answer(parked["ckp_id"], "not-this-one", approved=True)
    result = await rt.answer(parked["ckp_id"], request["approval_id"], approved=True)
    assert result["answer"].startswith("ok: charged 7")
    assert sorted(world.charges.values()) == [7]
    assert len(approver.asked) == 1  # answered, not asked again


async def test_a_rejected_deferral_skips_the_call(store):
    world = World()
    rt = runtime_for(
        store,
        steps({"action": "charge", "args": {"amount": 7}}),
        world,
        hitl=["charge"],
        approver=Approver(),
    )
    parked = await rt.run_agent("payer", "pay")
    approval_id = parked["parked"]["approval"]["approval_id"]
    result = await rt.answer(parked["ckp_id"], approval_id, approved=False)
    assert "rejected" in result["answer"].lower() and world.charges == {}


async def test_resuming_without_an_answer_asks_again(store):
    approver = Approver()
    rt = runtime_for(
        store,
        steps({"action": "charge", "args": {"amount": 7}}),
        World(),
        hitl=["charge"],
        approver=approver,
    )
    key = (await rt.run_agent("payer", "pay"))["ckp_id"]
    again = await rt.resume_agent(key)
    assert again["parked"]["reason"] == "approval"
    assert len(approver.asked) == 2
    assert approver.asked[0].approval_id == approver.asked[1].approval_id


# ── Pause ────────────────────────────────────────────────────────────────────


class PauseMidRun:
    """A tool that, while running, asks for its own run to pause."""

    name = "lookup"

    def __init__(self, store, key: str) -> None:
        self.store, self.key, self.calls = store, key, 0

    async def execute(self, q: str) -> str:
        self.calls += 1
        await self.store.request_pause(self.key)
        return f"found {q}"


async def test_a_pause_from_outside_parks_after_the_running_phase(store):
    run_id = f"r-{uuid.uuid4().hex[:6]}"
    key = f"{run_id}:payer"
    tool = PauseMidRun(store, key)
    llm = steps({"action": "lookup", "args": {"q": "a"}})
    agent = agent_for(store, llm, {"lookup": tool})
    events = [e async for e in agent.run_stream("look", run_id=run_id)]
    assert events[-1].type == EventType.PARKED
    assert events[-1].payload["parked"] == {"reason": "paused"}
    assert tool.calls == 1  # the call finished before the pause took effect
    assert not await store.pause_requested(key)  # honoured
    assert [e["reason"] for e in await store.parked() if e["key"] == key] == ["paused"]

    state = load_state(await store.read(key))
    assert state.parked == {"reason": "paused"}
    result = await drain(agent_for(store, llm, {"lookup": tool})._resume_stream(state))
    assert result["answer"] == "ok: found a" and tool.calls == 1
    assert [e for e in await store.parked() if e["key"] == key] == []


async def test_agent_pause_in_process(store):
    run_id = f"r-{uuid.uuid4().hex[:6]}"
    llm = steps({"action": "lookup", "args": {"q": "a"}})
    world = World()
    agent = agent_for(store, llm, {"lookup": Lookup(world)})
    agent.pause()
    result = await agent.run("look", run_id=run_id)
    assert result["parked"] == {"reason": "paused"} and world.lookups == 0


async def test_runtime_pause_goes_through_the_store(store):
    rt = runtime_for(store, steps(), World())
    await rt.pause("some-run:payer")
    assert await store.pause_requested("some-run:payer")


# ── Where parking doesn't apply ──────────────────────────────────────────────


async def test_a_nested_run_cant_park(store):
    world = World()
    llm = steps(
        {"action": "charge", "args": {"amount": 7}},
        {"action": "wait", "args": {"event": "never"}},
    )
    parent = agent_for(
        store,
        llm,
        {"charge": Charge(world), "wait": WaitTool()},
        hitl=["charge"],
        approver=Approver(),
    )
    nested = parent.clone_for_run()
    result = await nested.run("pay", run_id=f"r-{uuid.uuid4().hex[:6]}")
    assert "parked" not in result
    assert world.charges == {}  # the deferral was a rejection: fails closed
    assert "can't wait here" in result["answer"]


def test_a_chat_coordinator_doesnt_park():
    from harness.persistent import InMemorySessionStore, PersistentAgent
    from tools.builtin.subagent import SubAgentTool

    llm = steps()
    helper = agent_for(None, llm, {})
    coordinator = agent_for(None, llm, {"delegate_payer": SubAgentTool(helper)})
    PersistentAgent(
        coordinator=coordinator,
        session_store=InMemorySessionStore(),
        memory=coordinator._memory,
        llm=llm,
    )
    assert coordinator._parkable() is False
    assert helper._parkable() is False  # a background task runs it top-level


async def test_purge_keeps_a_parked_run(tmp_path):
    store = FileCheckpointStore(tmp_path)
    rt = runtime_for(store, steps({"action": "wait", "args": {"event": "e"}}), World())
    key = (await rt.run_agent("payer", "x"))["ckp_id"]
    await store.write("old:payer", {"kind": "agent"})
    old = time.time() - 30 * 86_400
    for path in tmp_path.iterdir():
        os.utime(path, (old, old))
    FileCheckpointStore.purge_old(days=7, checkpoint_dir=tmp_path)
    assert await store.read(key) is not None
    assert await store.read("old:payer") is None


# ── Pieces ───────────────────────────────────────────────────────────────────


def test_parked_survives_a_state_round_trip():
    state = RunState(run_id="r", agent_id="a", task="t", phase=Phase.ACT)
    state.parked = {"reason": "wait", "until": 1.5, "event": None, "action": 0}
    assert RunState.from_dict(state.to_dict()).parked == state.parked
    assert RunState.from_dict({"run_id": "r", "agent_id": "a", "task": "t"}).parked is None


def test_stores_that_park():
    from harness.checkpoint import RedisCheckpointStore

    assert supports_parking(FileCheckpointStore.__new__(FileCheckpointStore))
    assert not supports_parking(RedisCheckpointStore(client=None))
    assert not supports_parking(None)


async def test_wait_tool_arguments():
    tool = WaitTool(max_seconds=60)
    with pytest.raises(ParkRun) as caught:
        await tool.execute(seconds=10, event="e", reason="reply")
    park = caught.value
    assert park.until == pytest.approx(time.time() + 10, abs=2) and park.event == "e"
    with pytest.raises(ParkRun) as caught:
        await tool.execute(until="2999-01-01T00:00:00Z")
    assert caught.value.until == pytest.approx(time.time() + 60, abs=2)  # capped
    with pytest.raises(ParkRun) as caught:
        await WaitTool().execute(event="only")
    assert caught.value.until is None and caught.value.event == "only"
    assert "give seconds" in await tool.execute()
