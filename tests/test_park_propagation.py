"""Parks go up, wakes come down: sub-agents and plan tasks park into their root.

Runs in files always, and in Postgres too when AH_TEST_POSTGRES_DSN is set.
"""

from __future__ import annotations

import asyncio
import os
import time

import pytest

from agents.base import AgentConfig, BaseAgent
from harness.checkpoint import FileCheckpointStore
from harness.hitl import ApprovalRequest
from harness.parking import ApprovalDeferred
from harness.runtime import (
    AgentRegistry,
    AgentRuntime,
    BudgetGuard,
    GuardrailConfig,
    ToolRegistry,
    Tracer,
)
from memory.manager import MemoryManager
from memory.stores import InMemoryEpisodicStore, InMemorySemanticStore
from tests.conftest import ScriptedLLM
from tests.test_park_on_rate_limit import RateLimitError
from tools.builtin.subagent import SubAgentTool
from tools.builtin.wait import WaitTool

DSN = os.environ.get("AH_TEST_POSTGRES_DSN")


@pytest.fixture(params=["local", "postgres"])
async def store(request, tmp_path):
    """A checkpoint store factory: each call is a new process's view."""
    if request.param == "local":
        yield lambda: FileCheckpointStore(tmp_path / "ckp")
        return
    if not DSN:
        pytest.skip("AH_TEST_POSTGRES_DSN not set")
    from harness.postgres import PostgresCheckpointStore

    opened: list = []

    def make():
        opened.append(PostgresCheckpointStore(DSN))
        return opened[-1]

    yield make
    for s in opened:
        await s.close()


# Each test parks in its own queue: the Postgres database is shared between
# runs, and a queue is exactly what keeps one app's runs from another's.
QUEUE = "default"


@pytest.fixture(autouse=True)
def _own_queue(request):
    global QUEUE
    QUEUE = request.node.name


def react(*steps: dict):
    """Each step's action in turn, then finish with the last observation."""

    def script(system, messages, kwargs) -> dict:
        done = sum(1 for m in messages if m["role"] == "assistant")
        if done < len(steps):
            return {"thought": f"step {done}", **steps[done]}
        last = next((str(m["content"]) for m in reversed(messages) if m["role"] == "user"), "")
        return {
            "thought": "done",
            "action": "finish",
            "answer": unwrap(last.removeprefix("Observation: "))[:400],
            "confidence": 1.0,
        }

    return script


def unwrap(text: str) -> str:
    """A delegation's observation is its result dict: keep the answer inside."""
    import json

    while True:
        try:
            value = json.loads(text)
        except ValueError:
            return text
        if not isinstance(value, dict) or "answer" not in value:
            return text
        text = str(value["answer"])


class Api:
    """A tool whose API refuses its first ``refusals`` calls with a rate limit."""

    def __init__(self, name="api", refusals=1, retry="30") -> None:
        self.name, self.refusals, self.retry, self.calls = name, refusals, retry, 0

    async def execute(self, q: str = "") -> str:
        self.calls += 1
        if self.calls <= self.refusals:
            raise RateLimitError({"retry-after": self.retry})
        return f"{self.name} answered {q}"


class Charge:
    name = "charge"

    def __init__(self) -> None:
        self.charges: list[int] = []

    async def execute(self, amount: int) -> str:
        self.charges.append(amount)
        return f"charged {amount}"


class Slow:
    name = "slow"

    def __init__(self) -> None:
        self.started, self.release, self.calls = asyncio.Event(), asyncio.Event(), 0

    async def execute(self, q: str = "") -> str:
        self.calls += 1
        self.started.set()
        await self.release.wait()
        return f"slow {q}"


async def defer(req: ApprovalRequest):
    raise ApprovalDeferred


def memory(llm) -> MemoryManager:
    return MemoryManager(
        semantic_store=InMemorySemanticStore(), episodic_store=InMemoryEpisodicStore(), llm=llm
    )


def sub_agent(agent_id: str, llm, *tools, hitl=(), approver=None, delegates=()) -> SubAgentTool:
    """A sub-agent behind its tool. It has no store of its own: it uses its parent's."""
    all_tools = {t.name: t for t in tools} | {d.name: d for d in delegates}
    agent = BaseAgent(
        config=AgentConfig(
            agent_id=agent_id,
            role=agent_id,
            system_prompt=f"{agent_id} ReAct.",
            allowed_tools=list(all_tools),
            hitl_tools=list(hitl),
            max_steps=10,
        ),
        tools=all_tools,
        memory=memory(llm),
        tracer=Tracer(),
        guard=BudgetGuard(GuardrailConfig()),
        llm=llm,
        approver=approver,
    )
    return SubAgentTool(agent)


def runtime(store, llm, *tools, approver=None) -> AgentRuntime:
    agents = AgentRegistry().register(
        AgentConfig(
            agent_id="boss",
            role="boss",
            system_prompt="boss ReAct.",
            allowed_tools=[t.name for t in tools],
            max_steps=10,
        )
    )
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return AgentRuntime(
        agent_registry=agents,
        tool_registry=registry,
        memory=memory(llm),
        llm=llm,
        checkpoint_store=store(),
        approver=approver,
        hold_parked_seconds=0,
        watch_parked=False,
        queue=QUEUE,
    )


def delegate(tool: str = "delegate_helper", task: str = "do it") -> dict:
    return {"action": tool, "args": {"task": task}}


def call(tool: str, **args) -> dict:
    return {"action": tool, "args": args}


# ── Delegations ──────────────────────────────────────────────────────────────


async def test_a_sub_agents_rate_limit_parks_the_root_and_reruns_only_its_call(store):
    api = Api()
    llm = ScriptedLLM(
        {"helper react.": react(call("api", q="x")), "boss react.": react(delegate())}
    )
    helper = sub_agent("helper", llm, api)
    rt = runtime(store, llm, helper)

    parked = await rt.run_agent("boss", "go")
    assert parked["parked"]["reason"] == "child"
    [held] = parked["parked"]["held"]
    assert held["agent_id"] == "helper" and held["child_reason"] == "rate_limited"
    assert parked["parked"]["until"] == pytest.approx(time.time() + 30, abs=3)
    assert api.calls == 1
    keys = {e["key"] for e in await rt.parked()}
    assert parked["ckp_id"] in keys and held["ckp_id"] not in keys  # only the root is indexed

    def boss_thoughts() -> int:
        return sum(
            "boss react." in (str(c["system"]) + str(c["messages"])).lower() for c in llm.calls
        )

    boss_calls = boss_thoughts()
    later = runtime(store, llm, helper)  # this run only: Postgres is shared by tests
    result = await later.resume_agent(parked["ckp_id"], wake={"at": parked["parked"]["until"] + 1})
    assert result["answer"] == "api answered x"
    assert api.calls == 2
    # The boss didn't think again before the sub-agent finished: it resumed the call.
    assert boss_thoughts() == boss_calls + 1  # only its final step
    assert parked["ckp_id"] not in {e["key"] for e in await rt.parked()}


async def test_a_signal_reaches_a_sub_agent_two_levels_down(store):
    llm = ScriptedLLM(
        {
            "leaf react.": react(call("wait", event="ready", reason="for the go")),
            "mid react.": react(delegate("delegate_leaf")),
            "boss react.": react(delegate("delegate_mid")),
        }
    )
    leaf = sub_agent("leaf", llm, WaitTool())
    mid = sub_agent("mid", llm, delegates=[leaf])
    rt = runtime(store, llm, mid)

    parked = await rt.run_agent("boss", "go")
    assert parked["parked"]["events"] == ["ready"]
    [held] = parked["parked"]["held"]
    assert held["agent_id"] == "mid" and held["child_reason"] == "child"

    results = await runtime(store, llm, mid).signal("ready", "go ahead")
    assert results[parked["ckp_id"]]["answer"] == "go ahead"


async def test_an_approval_deferred_in_a_sub_agent_is_answered_at_the_root(store):
    charge = Charge()
    llm = ScriptedLLM(
        {"helper react.": react(call("charge", amount=7)), "boss react.": react(delegate())}
    )
    helper = sub_agent("helper", llm, charge, hitl=["charge"], approver=defer)
    rt = runtime(store, llm, helper)

    parked = await rt.run_agent("boss", "pay")
    [approval] = parked["parked"]["approvals"]
    assert approval["tool"] == "charge" and approval["args"] == {"amount": 7}
    assert charge.charges == []

    with pytest.raises(ValueError):
        await rt.answer(parked["ckp_id"], "not-this-one", approved=True)
    result = await runtime(store, llm, helper).answer(
        parked["ckp_id"], approval["approval_id"], approved=True
    )
    assert result["answer"] == "charged 7" and charge.charges == [7]


async def test_two_waiting_sub_agents_each_resume_on_their_own_condition(store):
    api = Api(retry="1")
    llm = ScriptedLLM(
        {
            "fast react.": react(call("api", q="f")),
            "slowpoke react.": react(call("wait", event="later", seconds=60)),
            "boss react.": react(
                {
                    "actions": [
                        {"tool": "delegate_fast", "args": {"task": "a"}},
                        {"tool": "delegate_slowpoke", "args": {"task": "b"}},
                    ]
                }
            ),
        }
    )
    fast, slowpoke = sub_agent("fast", llm, api), sub_agent("slowpoke", llm, WaitTool())
    rt = runtime(store, llm, fast, slowpoke)

    parked = await rt.run_agent("boss", "both")
    assert parked["parked"]["until"] == pytest.approx(time.time() + 1, abs=0.5)  # earliest
    assert parked["parked"]["events"] == ["later"]

    results = await rt.wake_due(now=parked["parked"]["until"] + 1)
    again = results[parked["ckp_id"]]
    assert again["parked"]["reason"] == "child"  # slowpoke still waits
    assert [h["agent_id"] for h in again["parked"]["held"]] == ["slowpoke"]
    assert again["parked"]["until"] == pytest.approx(time.time() + 60, abs=3)
    assert api.calls == 2

    done = (await rt.signal("later", "now"))[parked["ckp_id"]]
    assert "api answered f" in done["answer"] and "now" in done["answer"]
    assert api.calls == 2  # the fast child's call wasn't made a third time


async def test_pausing_the_root_parks_its_sub_agent(store):
    slow = Slow()
    llm = ScriptedLLM(
        {
            "helper react.": react(call("slow", q="1"), call("slow", q="2")),
            "boss react.": react(delegate()),
        }
    )
    helper = sub_agent("helper", llm, slow)
    rt = runtime(store, llm, helper)

    run = asyncio.create_task(rt.run_agent("boss", "go"))
    await slow.started.wait()
    draining = asyncio.create_task(rt.drain(timeout=5))
    await asyncio.sleep(0.02)
    slow.release.set()  # the running call finishes; the helper parks before its next
    await draining
    parked = await run
    [held] = parked["parked"]["held"]
    assert held["child_reason"] == "paused" and slow.calls == 1

    result = await runtime(store, llm, helper).resume_agent(parked["ckp_id"])
    assert result["answer"] == "slow 2" and slow.calls == 2


async def test_under_a_root_that_cant_park_a_sub_agent_fails_as_before(store):
    api = Api(refusals=99)
    llm = ScriptedLLM(
        {"helper react.": react(call("api", q="x")), "boss react.": react(delegate())}
    )
    helper = sub_agent("helper", llm, api)
    rt = runtime(store, llm, helper)
    rt._checkpoint_store = None  # no store: nothing can park

    result = await rt.run_agent("boss", "go")
    assert "parked" not in result and "rate limited" in result["answer"]


# ── Plans ────────────────────────────────────────────────────────────────────


def synthesize(system, messages, kwargs) -> dict:
    import json

    results = json.loads(str(messages[-1]["content"]).split("Agent results:\n", 1)[1])
    return {"answer": " | ".join(r["answer"] for r in results), "confidence": 1.0}


def plan_runtime(store, llm, agents: dict[str, list], **runtime_args) -> AgentRuntime:
    registry, tools = AgentRegistry(), ToolRegistry()
    for agent_id, agent_tools in agents.items():
        registry.register(
            AgentConfig(
                agent_id=agent_id,
                role=agent_id,
                system_prompt=f"{agent_id} ReAct.",
                allowed_tools=[t.name for t in agent_tools],
                max_steps=10,
            )
        )
        for tool in agent_tools:
            tools.register(tool)
    args = {"hold_parked_seconds": 0, "watch_parked": False, "queue": QUEUE} | runtime_args
    return AgentRuntime(
        agent_registry=registry,
        tool_registry=tools,
        memory=memory(llm),
        llm=llm,
        checkpoint_store=store(),
        **args,
    )


async def test_a_plan_task_parks_the_plan_and_the_plan_resumes_to_its_answer(store):
    from orchestrator.planner import Plan, Task

    api = Api(retry="20")
    llm = ScriptedLLM(
        {
            "fetcher react.": react(call("api", q="data")),
            "writer react.": react(),
            "synthesis agent": synthesize,
        }
    )
    rt = plan_runtime(store, llm, {"fetcher": [api], "writer": []})
    plan = Plan([Task("t1", "fetcher", "get"), Task("t2", "writer", "write", depends_on=["t1"])])

    parked = await rt.run_with_plan(plan, "report")
    assert parked["parked"]["reason"] == "child"
    [held] = parked["parked"]["held"]
    assert held["action"] == "t1" and held["child_reason"] == "rate_limited"
    assert parked["parked"]["until"] == pytest.approx(time.time() + 20, abs=3)
    writer_ran = any("writer react." in str(c["messages"]).lower() for c in llm.calls)
    assert not writer_ran  # it depends on the parked task

    rt2 = plan_runtime(store, llm, {"fetcher": [api], "writer": []})
    results = await rt2.wake_due(now=parked["parked"]["until"] + 1)
    done = results[parked["ckp_id"]]
    assert "api answered data" in done["answer"] and api.calls == 2
    assert parked["ckp_id"] not in {e["key"] for e in await rt2.parked()}


async def test_a_plan_parks_only_after_its_other_tasks_finish(store):
    from orchestrator.planner import Plan, Task

    api, other = Api(retry="20"), Api("other", refusals=0)
    llm = ScriptedLLM(
        {
            "fetcher react.": react(call("api", q="a")),
            "helper react.": react(call("other", q="b")),
            "synthesis agent": synthesize,
        }
    )
    rt = plan_runtime(store, llm, {"fetcher": [api], "helper": [other]})
    plan = Plan([Task("t1", "fetcher", "get a"), Task("t2", "helper", "get b")])

    parked = await rt.run_with_plan(plan, "both")
    assert [h["action"] for h in parked["parked"]["held"]] == ["t1"]
    assert other.calls == 1

    done = await rt.resume(parked["ckp_id"])  # forced: no need to wait for the time
    assert "api answered a" in done["answer"] and "other answered b" in done["answer"]
    assert other.calls == 1  # the finished task wasn't run again


async def test_pausing_a_plan_parks_its_running_task(store):
    from orchestrator.planner import Plan, Task

    slow = Slow()
    llm = ScriptedLLM(
        {
            "worker react.": react(call("slow", q="1"), call("slow", q="2")),
            "synthesis agent": synthesize,
        }
    )
    rt = plan_runtime(store, llm, {"worker": [slow]})
    run = asyncio.create_task(rt.run_with_plan(Plan([Task("t1", "worker", "go")]), "go"))
    await slow.started.wait()
    draining = asyncio.create_task(rt.drain(timeout=5))
    await asyncio.sleep(0.02)
    slow.release.set()
    await draining
    parked = await run
    assert parked["parked"]["held"][0]["child_reason"] == "paused" and slow.calls == 1

    done = await plan_runtime(store, llm, {"worker": [slow]}).resume(parked["ckp_id"])
    assert done["answer"] == "slow 2" and slow.calls == 2


async def test_a_signal_reaches_a_waiting_plan_task(store):
    from orchestrator.planner import Plan, Task

    llm = ScriptedLLM(
        {"waiter react.": react(call("wait", event="ready")), "synthesis agent": synthesize}
    )
    rt = plan_runtime(store, llm, {"waiter": [WaitTool()]})
    parked = await rt.run_with_plan(Plan([Task("t1", "waiter", "wait")]), "wait")
    assert parked["parked"]["events"] == ["ready"]

    results = await plan_runtime(store, llm, {"waiter": [WaitTool()]}).signal("ready", "the go")
    assert results[parked["ckp_id"]]["answer"] == "the go"


# ── Nothing to schedule ──────────────────────────────────────────────────────


def single(store, llm, *tools, **runtime_args) -> AgentRuntime:
    return plan_runtime(store, llm, {"boss": list(tools)}, **runtime_args)


async def test_a_short_rate_limit_is_held_in_place(store):
    api = Api(retry="0.05")
    llm = ScriptedLLM({"boss react.": react(call("api", q="x"))})
    rt = single(store, llm, api, hold_parked_seconds=300)

    events = [e async for e in rt.run_agent_stream("boss", "go")]
    kinds = [e.type.value for e in events if not e.parent_agent_id]
    assert "parked" in kinds and "resumed" in kinds  # parked, then went on by itself
    assert events[-1].payload["answer"] == "api answered x" and api.calls == 2
    assert await rt.parked() == [] or all(
        e["key"] != events[-1].payload.get("ckp_id") for e in await rt.parked()
    )


async def test_a_signal_in_this_process_reaches_the_held_call(store):
    llm = ScriptedLLM({"boss react.": react(call("wait", event="go", seconds=60))})
    rt = single(store, llm, WaitTool(), hold_parked_seconds=300)

    run = asyncio.create_task(rt.run_agent("boss", "go"))
    for _ in range(200):
        if rt._held:
            break
        await asyncio.sleep(0.01)
    [key] = rt._held
    assert await rt.signal("go", "now") == {}  # delivered to the held call, not resumed here
    result = await asyncio.wait_for(run, 5)
    assert result["answer"] == "now"


async def test_drain_lets_held_calls_return_parked(store):
    api = Api(retry="60")
    llm = ScriptedLLM({"boss react.": react(call("api", q="x"))})
    rt = single(store, llm, api, hold_parked_seconds=300)

    run = asyncio.create_task(rt.run_agent("boss", "go"))
    for _ in range(200):
        if rt._held:
            break
        await asyncio.sleep(0.01)
    await rt.drain(timeout=5)
    result = await asyncio.wait_for(run, 5)
    assert result["parked"]["reason"] == "rate_limited" and api.calls == 1


async def test_a_longer_wait_ends_parked_and_the_next_caller_resumes_it(store):
    """Past the hold limit the stream ends; nothing runs in the background. The
    next call (a CLI's --resume, a webhook, a later request) carries on."""
    api = Api(retry="0.1")
    llm = ScriptedLLM({"boss react.": react(call("api", q="x"))})
    parked = await single(store, llm, api, hold_parked_seconds=0).run_agent("boss", "go")
    assert parked["parked"]["reason"] == "rate_limited"
    await asyncio.sleep(0.2)
    assert api.calls == 1  # nobody resumed it

    later = single(store, llm, api)  # say, a new process
    events = [e async for e in later.resume_stream(parked["ckp_id"])]
    assert events[-1].payload["answer"] == "api answered x" and api.calls == 2


# ── Two resumers, one run ────────────────────────────────────────────────────


async def test_a_resume_that_read_the_run_before_another_finished_it_doesnt_run_it_again(store):
    """A reads the parked run; B resumes it to the end; A must not drive its stale copy."""
    from harness.runlog import RunInUse

    charge = Charge()
    llm = ScriptedLLM({"boss react.": react(call("wait", seconds=1), call("charge", amount=3))})
    rt = single(store, llm, WaitTool(), charge)
    parked = await rt.run_agent("boss", "pay")
    key = parked["ckp_id"]

    late = single(store, llm, WaitTool(), charge)._resume_root(key, wake={"at": time.time() + 5})
    await late.__anext__()  # read the parked state, not yet leased
    done = await single(store, llm, WaitTool(), charge).resume_agent(key)
    assert done["answer"] == "charged 3" and charge.charges == [3]

    with pytest.raises(RunInUse):
        async for _ in late:
            pass
    assert charge.charges == [3]  # not charged twice


async def test_two_resumers_of_a_plan_run_it_once(store):
    from orchestrator.planner import Plan, Task

    first, second = Api("first", refusals=0), Api("second", refusals=0)
    llm = ScriptedLLM(
        {
            "waiter react.": react(call("wait", seconds=1)),
            "afterwards react.": react(call("second", q="b")),
            "synthesis agent": synthesize,
        }
    )
    agents = {"waiter": [WaitTool()], "afterwards": [second]}
    plan = Plan([Task("t1", "waiter", "wait"), Task("t2", "afterwards", "go", depends_on=["t1"])])
    parked = await plan_runtime(store, llm, agents).run_with_plan(plan, "go")
    key = parked["ckp_id"]

    a, b = plan_runtime(store, llm, agents), plan_runtime(store, llm, agents)
    wake = {"at": time.time() + 5}
    results = await asyncio.gather(
        _collect_or_in_use(a._resume_root(key, wake=wake)),
        _collect_or_in_use(b._resume_root(key, wake=wake)),
    )
    assert sorted(r.get("in_use", False) for r in results) == [False, True]
    assert second.calls == 1 and first.calls == 0  # the second task ran once


async def _collect_or_in_use(stream) -> dict:
    from harness.runlog import RunInUse
    from harness.runtime import _collect

    try:
        return await _collect(stream)
    except RunInUse:
        return {"in_use": True}


async def test_a_stale_plan_resume_steps_back(store):
    """A read the parked plan; B resumed it to the end; A's copy must not run."""
    from harness.runlog import RunInUse
    from harness.runstate import load_state
    from orchestrator.planner import Plan, Task

    second = Api("second", refusals=0)
    llm = ScriptedLLM(
        {
            "waiter react.": react(call("wait", seconds=1)),
            "afterwards react.": react(call("second", q="b")),
            "synthesis agent": synthesize,
        }
    )
    agents = {"waiter": [WaitTool()], "afterwards": [second]}
    plan = Plan([Task("t1", "waiter", "wait"), Task("t2", "afterwards", "go", depends_on=["t1"])])
    rt = plan_runtime(store, llm, agents)
    parked = await rt.run_with_plan(plan, "go")
    stale = load_state(await rt._checkpoint_store.read(parked["ckp_id"]))

    await plan_runtime(store, llm, agents).resume(parked["ckp_id"])
    assert second.calls == 1
    orchestrator, _, _ = plan_runtime(store, llm, agents)._build_orchestrator(
        run_id=parked["ckp_id"]
    )
    with pytest.raises(RunInUse):
        async for _ in orchestrator.resume_stream(stale):
            pass
    assert second.calls == 1


async def test_an_explicit_resume_that_loses_the_race_says_so(store):
    from harness.runlog import RunInUse

    llm = ScriptedLLM({"boss react.": react(call("wait", event="e"))})
    rt = single(store, llm, WaitTool())
    parked = await rt.run_agent("boss", "go")
    async with rt._checkpoint_store.lease(parked["ckp_id"]):  # another worker drives it
        with pytest.raises(RunInUse):
            await single(store, llm, WaitTool()).resume_agent(parked["ckp_id"])


# ── Which pipeline a parked run belongs to ───────────────────────────────────


async def test_a_run_parked_under_another_pipeline_isnt_resumed_unless_allowed(store):
    from harness.parking import PipelineChanged

    llm = ScriptedLLM({"boss react.": react(call("wait", event="e"), call("charge", amount=1))})
    charge = Charge()
    parked = await single(store, llm, WaitTool(), charge).run_agent("boss", "pay")
    key = parked["ckp_id"]
    assert parked["parked"]["pipeline"]

    changed = single(store, llm, WaitTool(), charge, Api())  # a new tool since
    with pytest.raises(PipelineChanged):
        await changed.resume_agent(key, wake={"event": "e"})
    assert charge.charges == []
    done = await changed.resume_agent(key, wake={"event": "e"}, allow_changed=True)
    assert done["answer"] == "charged 1"


async def test_the_same_pipeline_resumes_as_before(store):
    llm = ScriptedLLM({"boss react.": react(call("wait", event="e"), call("charge", amount=1))})
    parked = await single(store, llm, WaitTool(), Charge()).run_agent("boss", "pay")
    later = single(store, llm, WaitTool(), Charge())  # a new process, same code
    assert (await later.resume_agent(parked["ckp_id"], wake={"event": "e"}))["answer"]


async def test_a_plan_parked_with_other_agents_isnt_resumed(store):
    from harness.parking import PipelineChanged
    from orchestrator.planner import Plan, Task

    llm = ScriptedLLM(
        {"waiter react.": react(call("wait", event="e")), "synthesis agent": synthesize}
    )
    plan = Plan([Task("t1", "waiter", "wait")])
    parked = await plan_runtime(store, llm, {"waiter": [WaitTool()]}).run_with_plan(plan, "go")
    grown = plan_runtime(store, llm, {"waiter": [WaitTool()], "newcomer": []})
    with pytest.raises(PipelineChanged):
        await grown.resume(parked["ckp_id"])


async def test_each_queue_sees_and_signals_only_its_own_runs(store):
    llm = ScriptedLLM({"boss react.": react(call("wait", event="ping"), call("charge", amount=2))})
    charge = Charge()
    billing = single(store, llm, WaitTool(), charge, queue="billing")
    parked = await billing.run_agent("boss", "pay")

    search = single(store, llm, WaitTool(), charge, queue="search")
    assert parked["ckp_id"] not in {e["key"] for e in await search.parked()}
    assert await search.signal("ping") == {} and charge.charges == []

    assert parked["ckp_id"] in {e["key"] for e in await billing.parked()}
    woke = await billing.signal("ping")
    assert woke[parked["ckp_id"]]["answer"] == "charged 2"


async def test_one_run_under_a_changed_pipeline_doesnt_stop_a_signal_waking_the_rest(store):
    llm = ScriptedLLM({"boss react.": react(call("wait", event="go"), call("charge", amount=1))})
    old = await single(store, llm, WaitTool(), Charge(), queue="mixed").run_agent("boss", "a")
    charge = Charge()
    rt = single(store, llm, WaitTool(), charge, Api(), queue="mixed")  # the deploy added a tool
    new = await rt.run_agent("boss", "b")
    woke = await rt.signal("go")
    assert new["ckp_id"] in woke and old["ckp_id"] not in woke
    assert old["ckp_id"] in {e["key"] for e in await rt.parked()}
    await rt.resume_agent(old["ckp_id"], wake={"event": "go"}, allow_changed=True)  # tidy up
