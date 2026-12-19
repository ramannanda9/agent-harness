"""After a crash: a run is found and continued, and a run_id names one piece of work.

Runs in files always, and in Postgres too when AH_TEST_POSTGRES_DSN is set.
"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest

from agents.base import AgentConfig
from harness.checkpoint import FileCheckpointStore
from harness.events import EventType
from harness.parking import PipelineChanged, RunIdConflict, exit_code
from harness.runlog import RunInUse
from harness.runtime import AgentRegistry, AgentRuntime, ToolRegistry
from orchestrator.planner import Plan, Task
from tests.conftest import ScriptedLLM
from tests.test_park_on_rate_limit import RateLimitError
from tests.test_park_propagation import call, memory, react, synthesize

DSN = os.environ.get("AH_TEST_POSTGRES_DSN")


@pytest.fixture(params=["local", "postgres"])
async def store(request, tmp_path):
    """A checkpoint store factory: each call is a new process's view."""
    if request.param == "local":
        yield lambda **_: FileCheckpointStore(tmp_path / "ckp")
        return
    if not DSN:
        pytest.skip("AH_TEST_POSTGRES_DSN not set")
    from harness.postgres import PostgresCheckpointStore

    opened: list = []

    def make(**kwargs):
        opened.append(PostgresCheckpointStore(DSN, **kwargs))
        return opened[-1]

    yield make
    for s in opened:
        await s.close()


@pytest.fixture
def queue(request) -> str:
    """Each test's runs in a queue of its own: the Postgres database is shared."""
    return f"{request.node.name}-{uuid.uuid4().hex[:8]}"


def rid() -> str:
    """A run id no earlier run used (Postgres keeps finished runs' results)."""
    return f"order-{uuid.uuid4().hex[:12]}"


class Crash(BaseException):
    """The process dying mid-step: nothing in the agent catches it."""


class Pay:
    """A tool whose process dies during its first ``crashes`` calls."""

    name = "pay"
    description = "pay"

    def __init__(self, crashes: int = 1) -> None:
        self.crashes, self.calls = crashes, 0

    async def execute(self, q: str = "") -> str:
        self.calls += 1
        if self.calls <= self.crashes:
            raise Crash
        return f"paid {q}"


def runtime(
    store, queue, *tools, prompt="payer ReAct.", llm=None, store_args=None, **runtime_args
) -> AgentRuntime:
    llm = llm or ScriptedLLM({"payer react.": react(call("pay", q="42"))})
    agents = AgentRegistry().register(
        AgentConfig(
            agent_id="payer",
            role="payer",
            system_prompt=prompt,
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
        checkpoint_store=store(**(store_args or {})),
        hold_parked_seconds=0,
        queue=queue,
        **runtime_args,
    )


async def crash(rt: AgentRuntime, run_id: str | None = None) -> str:
    """Run until the process dies; return the run's key, as the store lists it."""
    before = {e["key"] for e in await rt.unfinished()}
    with pytest.raises(Crash):
        await rt.run_agent("payer", "refund order 42", run_id=run_id)
    [key] = {e["key"] for e in await rt.unfinished()} - before
    return key


# ── Found and continued ──────────────────────────────────────────────────────


async def test_a_crashed_run_is_listed_and_recover_finishes_it(store, queue):
    pay = Pay()
    key = await crash(runtime(store, queue, pay))
    after = runtime(store, queue, pay)  # the restarted process
    [entry] = await after.unfinished()
    assert entry["key"] == key and entry["reason"] == "running"
    assert await after.parked() == []  # not parked: it never stopped on purpose

    results = await after.recover(wait_for_leases=False)
    assert results[key]["answer"] == "paid 42" and pay.calls == 2
    assert await after.unfinished() == []


def agent_calls(llm) -> int:
    """The agent's own model calls (memory writes call the model too, later)."""
    return sum(1 for c in llm.calls if c["kwargs"].get("source") == "agent:payer")


async def test_the_same_run_id_continues_a_crashed_run(store, queue):
    pay, order = Pay(), rid()
    llm = ScriptedLLM({"payer react.": react(call("pay", q="42"))})
    key = await crash(runtime(store, queue, pay, llm=llm), run_id=order)
    assert key == f"{order}:payer" and agent_calls(llm) == 1
    again = runtime(store, queue, pay, llm=llm)
    result = await again.run_agent("payer", "refund order 42", run_id=order)
    assert result["answer"] == "paid 42" and pay.calls == 2
    assert agent_calls(llm) == 2  # continued: the first decision isn't made again


async def test_a_run_that_crashes_after_a_resume_is_still_listed(store, queue):
    class LimitedThenCrash:
        name, description = "pay", "pay"

        def __init__(self) -> None:
            self.calls = 0

        async def execute(self, q: str = "") -> str:
            self.calls += 1
            if self.calls == 1:
                raise RateLimitError({"retry-after": "0"})
            if self.calls == 2:
                raise Crash
            return f"paid {q}"

    pay = LimitedThenCrash()
    parked = await runtime(store, queue, pay).run_agent("payer", "refund order 42")
    key = parked["ckp_id"]
    with pytest.raises(Crash):
        await runtime(store, queue, pay).resume(key)
    after = runtime(store, queue, pay)
    assert [(e["key"], e["reason"]) for e in await after.unfinished()] == [(key, "running")]
    assert (await after.recover(wait_for_leases=False))[key]["answer"] == "paid 42"


async def test_recover_drops_a_run_that_died_before_recording_anything(store, queue):
    rt = runtime(store, queue, Pay())
    s = rt._checkpoint_store
    await s.park("never-recorded:payer", {"reason": "running", "queue": queue, "goal": "g"})
    assert await rt.recover(wait_for_leases=False) == {}
    assert await s.entry("never-recorded:payer") is None
    assert await rt.unfinished() == []


async def test_recover_skips_a_run_live_elsewhere(store, queue):
    pay = Pay()
    key = await crash(runtime(store, queue, pay))
    other = store()
    async with other.lease(key):  # another process is driving it
        assert await runtime(store, queue, pay).recover(wait_for_leases=False) == {}
    assert pay.calls == 1
    assert [e["key"] for e in await runtime(store, queue, pay).unfinished()] == [key]


async def test_recover_waits_out_a_lease_its_dead_owner_left(store, queue):
    """A Postgres lease outlives a killed owner until it expires."""
    s = store()
    if isinstance(s, FileCheckpointStore):
        pytest.skip("an flock goes with its process")
    pay = Pay()
    key = await crash(runtime(store, queue, pay))
    async with s._tx() as conn:  # what a killed owner leaves: a lease nobody renews
        await conn.execute(
            """
            INSERT INTO ah_leases (key, owner, expires_at)
            VALUES (%s, 'killed', now() + interval '300 milliseconds')
            ON CONFLICT (key) DO UPDATE SET owner = 'killed', expires_at = EXCLUDED.expires_at
            """,
            (key,),
        )
    after = runtime(store, queue, pay, store_args={"lease_seconds": 0.4})
    assert await after.recover(wait_for_leases=False) == {}
    results = await after.recover()
    assert results[key]["answer"] == "paid 42" and pay.calls == 2


async def test_recover_finishes_due_timed_parks_and_leaves_awaited_ones(store, queue):
    class Limited:
        name = "pay"
        description = "pay"
        calls = 0

        async def execute(self, q: str = "") -> str:
            Limited.calls += 1
            if Limited.calls == 1:
                raise RateLimitError({"retry-after": "0"})
            return f"paid {q}"

    rt = runtime(store, queue, Limited())
    parked = await rt.run_agent("payer", "refund order 42")
    assert parked["parked"]["reason"] == "rate_limited"
    await asyncio.sleep(0.01)
    results = await runtime(store, queue, Limited()).recover(wait_for_leases=False)
    assert results[parked["ckp_id"]]["answer"] == "paid 42"


async def test_recover_leaves_other_queues_and_changed_pipelines(store, queue):
    pay = Pay()
    key = await crash(runtime(store, queue, pay))
    assert await runtime(store, f"{queue}-other", pay).recover(wait_for_leases=False) == {}
    changed = runtime(store, queue, pay, prompt="payer ReAct, reworded.")
    assert await changed.recover(wait_for_leases=False) == {}
    assert pay.calls == 1
    with pytest.raises(PipelineChanged):
        await changed.resume(key)
    result = await changed.resume(key, allow_changed=True)
    assert result["answer"] == "paid 42"


async def test_recover_says_when_it_lacks_a_runs_agent(store, queue, caplog):
    """A queue's processes should all register the same agents: say so when not."""
    pay = Pay()
    key = await crash(runtime(store, queue, pay))
    other = AgentRuntime(
        agent_registry=AgentRegistry().register(
            AgentConfig(
                agent_id="clerk", role="clerk", system_prompt="clerk ReAct.", allowed_tools=[]
            )
        ),
        tool_registry=ToolRegistry(),
        memory=memory(ScriptedLLM()),
        llm=ScriptedLLM(),
        checkpoint_store=store(),
        queue=queue,
    )
    with caplog.at_level("WARNING", logger="harness.runtime"):
        assert await other.recover(wait_for_leases=False) == {}
    assert key in caplog.text and "payer" in caplog.text
    assert [e["key"] for e in await other.unfinished()] == [key]  # left for a runtime that can


# ── A run_id names one piece of work ─────────────────────────────────────────


async def test_a_finished_run_id_returns_its_answer_without_running_again(store, queue):
    pay, order = Pay(crashes=0), rid()
    llm = ScriptedLLM({"payer react.": react(call("pay", q="42"))})
    first = await runtime(store, queue, pay, llm=llm).run_agent("payer", "refund", run_id=order)
    model_calls = agent_calls(llm)

    events = [
        e
        async for e in runtime(store, queue, pay, llm=llm).run_agent_stream(
            "payer", "refund", run_id=order
        )
    ]
    assert [e.type for e in events] == [EventType.TASK_DONE]
    again = events[-1].payload
    assert again["answer"] == first["answer"] == "paid 42" and again["replayed"] is True
    assert pay.calls == 1 and agent_calls(llm) == model_calls


async def test_a_run_id_reused_for_another_goal_is_refused(store, queue):
    pay, order = Pay(crashes=0), rid()
    await runtime(store, queue, pay).run_agent("payer", "refund order 42", run_id=order)
    with pytest.raises(RunIdConflict):
        await runtime(store, queue, pay).run_agent("payer", "refund order 43", run_id=order)
    assert pay.calls == 1


async def test_a_run_id_live_elsewhere_raises_run_in_use(store, queue):
    pay, order = Pay(), rid()
    key = await crash(runtime(store, queue, pay), run_id=order)
    async with store().lease(key):
        with pytest.raises(RunInUse):
            await runtime(store, queue, pay).run_agent("payer", "refund order 42", run_id=order)
    assert pay.calls == 1


async def test_a_failed_run_id_continues_from_its_log(store, queue):
    """A transient failure (a model error after the SDK's retries) isn't the answer:
    the retry, a queue redelivering the same message say, carries on."""

    class Flaky(ScriptedLLM):
        failed = False

        async def complete(self, system, messages, **kwargs):
            if sum(1 for m in messages if m["role"] == "assistant") == 1 and not self.failed:
                self.failed = True
                raise RuntimeError("upstream 500")
            return await super().complete(system, messages, **kwargs)

    pay, order = Pay(crashes=0), rid()
    llm = Flaky({"payer react.": react(call("pay", q="42"))})
    failed = await runtime(store, queue, pay, llm=llm).run_agent("payer", "refund", run_id=order)
    assert "upstream 500" in failed["error"] and pay.calls == 1
    result = await runtime(store, queue, pay, llm=llm).run_agent("payer", "refund", run_id=order)
    assert result["answer"] == "paid 42" and pay.calls == 1  # not paid twice


async def test_without_a_run_id_each_call_is_new_and_leaves_nothing_behind(store, queue):
    pay = Pay(crashes=0)
    rt = runtime(store, queue, pay)
    for _ in range(2):
        assert (await rt.run_agent("payer", "refund order 42"))["answer"] == "paid 42"
    assert pay.calls == 2  # each call a new run
    s = rt._checkpoint_store
    if isinstance(s, FileCheckpointStore):
        left = list(s._dir.glob("*.parked"))
    else:
        async with s._tx() as conn:
            cur = await conn.execute("SELECT key FROM ah_parked WHERE queue = %s", (queue,))
            left = await cur.fetchall()
    assert left == []  # no running entry, and no result kept: nobody can retry its id


async def test_an_orchestration_run_id_returns_its_answer_once(store, queue):
    pay, order = Pay(crashes=0), rid()
    llm = ScriptedLLM({"payer react.": react(call("pay", q="42")), "synthesis agent": synthesize})
    plan = Plan([Task("t1", "payer", "pay it")])
    rt = runtime(store, queue, pay, llm=llm)
    first = await rt.run_with_plan(plan, "refund", run_id=order)
    again = await runtime(store, queue, pay, llm=llm).run_with_plan(plan, "refund", run_id=order)
    assert again["answer"] == first["answer"] and again["replayed"] is True
    assert pay.calls == 1


# ── Exit codes and purging ───────────────────────────────────────────────────


def test_exit_codes_say_answered_parked_or_failed():
    assert exit_code({"answer": "ok"}) == 0
    assert exit_code({"answer": "", "parked": {"reason": "rate_limited"}}) == 75
    assert exit_code({"answer": "", "error": "max steps"}) == 1


async def test_purging_drops_kept_results_but_not_unfinished_runs(store, queue):
    pay, order = Pay(crashes=0), rid()
    rt = runtime(store, queue, pay)
    await rt.run_agent("payer", "refund order 42", run_id=order)
    crashed = await crash(runtime(store, queue, Pay()))
    s = rt._checkpoint_store
    assert (await s.entry(f"{order}:payer"))["reason"] == "done"
    await asyncio.sleep(0.01)
    if isinstance(s, FileCheckpointStore):
        FileCheckpointStore.purge_old(days=0, checkpoint_dir=s._dir)
    else:
        await s.purge(days=0)
    assert await s.entry(f"{order}:payer") is None
    assert (await s.entry(crashed))["reason"] == "running"
    assert await s.read(crashed) is not None
