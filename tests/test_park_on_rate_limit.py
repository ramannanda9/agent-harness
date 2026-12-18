"""A rate-limited model or tool call parks the run; waking makes the call again."""

from __future__ import annotations

import asyncio
import email.utils
import time

import pytest

from agents.base import AgentConfig, BaseAgent
from harness.checkpoint import FileCheckpointStore
from harness.parking import ParkRun, park_for, rate_limited, retry_after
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


class Response:
    def __init__(self, headers: dict, status_code: int | None = None) -> None:
        self.headers = headers
        if status_code is not None:
            self.status_code = status_code


class RateLimitError(Exception):
    """Shaped like the SDKs': a status code, and the response with its headers."""

    status_code = 429

    def __init__(self, headers: dict | None = None) -> None:
        super().__init__("rate limited")
        self.response = Response(headers or {})


class HTTPStatusError(Exception):
    """Shaped like httpx's: the status code is only on the response."""

    def __init__(self, status: int, headers: dict | None = None) -> None:
        super().__init__(f"HTTP {status}")
        self.response = Response(headers or {}, status)


def react(*actions: dict):
    """Each step's action in turn, then finish with the last observation."""

    def script(system, messages, kwargs) -> dict:
        done = sum(1 for m in messages if m["role"] == "assistant")
        if done < len(actions):
            return {"thought": f"step {done}", **actions[done]}
        last = next((str(m["content"]) for m in reversed(messages) if m["role"] == "user"), "")
        return {
            "thought": "done",
            "action": "finish",
            "answer": f"ok: {last.removeprefix('Observation: ')[:300]}",
            "confidence": 1.0,
        }

    return script


class Limited:
    """A model that refuses its first ``refusals`` calls, then follows the script."""

    def __init__(self, *actions, refusals=1, headers=None, error=None) -> None:
        self.inner = ScriptedLLM({"a": react(*actions)})
        self.refusals, self.headers, self.error = refusals, headers, error
        self.calls = 0

    async def complete(self, system, messages, **kwargs):
        self.calls += 1
        if self.calls <= self.refusals:
            raise self.error or RateLimitError(self.headers)
        return await self.inner.complete(system, messages, **kwargs)


class LimitedStream(Limited):
    async def stream_complete(self, system, messages, **kwargs):
        self.calls += 1
        if self.calls <= self.refusals:
            raise RateLimitError(self.headers)
        yield '{"thought": "t", "action": "finish", "answer": "streamed", "confidence": 1}'


class Api:
    """A tool whose API refuses its first ``refusals`` calls."""

    def __init__(self, name="api", refusals=1, error=None) -> None:
        self.name, self.refusals, self.error = name, refusals, error
        self.calls = 0

    async def execute(self, q: str = "") -> str:
        self.calls += 1
        if self.calls <= self.refusals:
            raise self.error or RateLimitError({"retry-after": "30"})
        return f"{self.name} answered {q}"


def runtime(tmp_path, llm, *tools, hold=0.0, watch=None, **config) -> AgentRuntime:
    """Holding and watching off unless a test is about them: these test parking."""
    runtime_args = {"hold_parked_seconds": hold, "watch_parked": False} | (watch or {})
    agents = AgentRegistry().register(
        AgentConfig(
            agent_id="a",
            role="r",
            system_prompt="a ReAct.",
            allowed_tools=[t.name for t in tools],
            **config,
        )
    )
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return AgentRuntime(
        agent_registry=agents,
        tool_registry=registry,
        memory=MemoryManager(
            semantic_store=InMemorySemanticStore(),
            episodic_store=InMemoryEpisodicStore(),
            llm=ScriptedLLM(),
        ),
        llm=llm,
        checkpoint_store=FileCheckpointStore(tmp_path),
        **runtime_args,
    )


def due(parked: dict) -> float:
    return parked["parked"]["until"] + 1


# ── Model calls ──────────────────────────────────────────────────────────────


async def test_a_rate_limited_model_call_parks_until_retry_after_then_retries(tmp_path):
    model = Limited(headers={"retry-after": "30"})
    rt = runtime(tmp_path, model)
    parked = await rt.run_agent("a", "hello")
    assert parked["parked"]["reason"] == "rate_limited"
    assert parked["parked"]["until"] == pytest.approx(time.time() + 30, abs=3)

    assert await rt.wake_due() == {}  # not due yet
    results = await rt.wake_due(now=due(parked))
    assert results[parked["ckp_id"]]["answer"].startswith("ok:")
    assert model.calls == 2  # the refused call, then the same call again


async def test_without_retry_after_it_backs_off(tmp_path):
    rt = runtime(tmp_path, Limited(), rate_limit_backoff_seconds=90)
    parked = await rt.run_agent("a", "hello")
    assert parked["parked"]["until"] == pytest.approx(time.time() + 90, abs=3)


async def test_a_streaming_model_parks_too(tmp_path):
    rt = runtime(tmp_path, LimitedStream(headers={"retry-after-ms": "1500"}))
    parked = await rt.run_agent("a", "hello")
    assert parked["parked"]["until"] == pytest.approx(time.time() + 1.5, abs=2)
    assert (await rt.resume_agent(parked["ckp_id"]))["answer"] == "streamed"


async def test_other_model_errors_fail_as_before(tmp_path):
    rt = runtime(tmp_path, Limited(refusals=99, error=ValueError("bad key")))
    result = await rt.run_agent("a", "hello")
    assert "parked" not in result and "bad key" in result["error"]


async def test_turned_off_a_rate_limit_fails(tmp_path):
    rt = runtime(tmp_path, Limited(refusals=99), park_on_rate_limit=False)
    result = await rt.run_agent("a", "hello")
    assert "parked" not in result and "rate limited" in result["error"]


async def test_a_model_client_can_park_for_its_own_reasons(tmp_path):
    class SpendCap(Limited):
        async def complete(self, system, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise ParkRun(until=time.time() + 5, reason="spend_cap", note="over budget")
            return await self.inner.complete(system, messages, **kwargs)

    rt = runtime(tmp_path, SpendCap())
    parked = await rt.run_agent("a", "hello")
    assert parked["parked"]["reason"] == "spend_cap"
    assert (await rt.wake_due(now=due(parked)))[parked["ckp_id"]]["answer"].startswith("ok:")


async def test_a_nested_run_fails_instead(tmp_path):
    llm = Limited(refusals=99)
    agent = BaseAgent(
        config=AgentConfig(agent_id="a", role="r", system_prompt="a ReAct.", allowed_tools=[]),
        tools={},
        memory=MemoryManager(
            semantic_store=InMemorySemanticStore(), episodic_store=InMemoryEpisodicStore(), llm=llm
        ),
        tracer=Tracer(),
        guard=BudgetGuard(GuardrailConfig()),
        llm=llm,
        checkpoint_store=FileCheckpointStore(tmp_path),
    ).clone_for_run()
    result = await agent.run("hello", run_id="r1")
    assert "parked" not in result and result.get("error")


# ── Tool calls ───────────────────────────────────────────────────────────────


def call(tool: str, q: str = "x") -> dict:
    return {"action": tool, "args": {"q": q}}


async def test_a_rate_limited_tool_call_parks_then_runs_again(tmp_path):
    api = Api()
    rt = runtime(tmp_path, Limited(call("api"), refusals=0), api)
    parked = await rt.run_agent("a", "hello")
    assert parked["parked"]["reason"] == "rate_limited"
    assert parked["parked"]["until"] == pytest.approx(time.time() + 30, abs=3)
    assert api.calls == 1

    result = (await rt.wake_due(now=due(parked)))[parked["ckp_id"]]
    assert result["answer"] == "ok: api answered x" and api.calls == 2


async def test_an_http_429_from_a_transport_parks_too(tmp_path):
    """A remote MCP server's or an HTTP client's 429: the status is on the response."""
    api = Api(error=HTTPStatusError(429, {"retry-after": "7"}))
    rt = runtime(tmp_path, Limited(call("api"), refusals=0), api)
    parked = await rt.run_agent("a", "hello")
    assert parked["parked"]["until"] == pytest.approx(time.time() + 7, abs=3)
    assert (await rt.resume_agent(parked["ckp_id"]))["answer"] == "ok: api answered x"


async def test_parallel_calls_keep_what_ran_and_retry_what_was_refused(tmp_path):
    a, b, ok = Api("a1"), Api("b1", error=RateLimitError({"retry-after": "60"})), Api("c1", 0)
    both = {
        "actions": [
            {"tool": "a1", "args": {}},
            {"tool": "b1", "args": {}},
            {"tool": "c1", "args": {}},
        ]
    }
    rt = runtime(tmp_path, Limited(both, refusals=0), a, b, ok)
    parked = await rt.run_agent("a", "hello")
    assert parked["parked"]["until"] == pytest.approx(time.time() + 60, abs=3)  # the latest
    assert [h["action"] for h in parked["parked"]["held"]] == [0, 1]

    await rt.wake_due(now=due(parked))
    assert (a.calls, b.calls, ok.calls) == (2, 2, 1)  # c1 had run: not again


async def test_a_retried_call_isnt_asked_about_as_a_crash(tmp_path):
    api = Api()
    api.on_resume = "ask"  # a crashed start would ask the approver; a refusal doesn't
    rt = runtime(tmp_path, Limited(call("api"), refusals=0), api)
    parked = await rt.run_agent("a", "hello")
    result = await rt.resume_agent(parked["ckp_id"])
    assert result["answer"] == "ok: api answered x"


async def test_other_tool_errors_go_to_the_model(tmp_path):
    api = Api(error=ValueError("bad input"))
    result = await runtime(tmp_path, Limited(call("api"), refusals=0), api).run_agent("a", "hi")
    assert "parked" not in result and "bad input" in result["answer"]


async def test_turned_off_the_model_sees_the_tool_rate_limit(tmp_path):
    api = Api()
    rt = runtime(tmp_path, Limited(call("api"), refusals=0), api, park_on_rate_limit=False)
    result = await rt.run_agent("a", "hi")
    assert "parked" not in result and "rate limited" in result["answer"]


# ── Waking on its own ────────────────────────────────────────────────────────


async def eventually(condition, tries: int = 300) -> None:
    for _ in range(tries):
        if condition():
            return
        await asyncio.sleep(0.01)


def watching(**extra) -> dict:
    return {"watch_parked": True, "watch_interval": 0.02, "adopt_after_seconds": 0.05} | extra


async def test_a_worker_takes_over_a_run_its_holder_left(tmp_path):
    """Worker A parks a run and goes away; worker B, watching, finishes it."""
    api = Api(error=RateLimitError({"retry-after": "0.05"}))
    llm = Limited(call("api"), refusals=0)
    parked = await runtime(tmp_path, llm, api).run_agent("a", "hello")  # A: never holds
    delivered: dict = {}
    b = runtime(tmp_path, llm, api, watch=watching(on_done=delivered.__setitem__))
    await b.start()
    try:
        await eventually(lambda: delivered)
        assert delivered[parked["ckp_id"]]["answer"] == "ok: api answered x"
        assert api.calls == 2 and await b.parked() == []
    finally:
        await b.aclose()


async def test_a_held_run_isnt_taken_over_by_another_worker(tmp_path):
    """The holder resumes at its time; others wait adopt_after_seconds past it."""
    api = Api(error=RateLimitError({"retry-after": "0.2"}))
    llm = Limited(call("api"), refusals=0)
    taken: dict = {}
    b = runtime(
        tmp_path, llm, api, watch=watching(adopt_after_seconds=5, on_done=taken.__setitem__)
    )
    await b.start()
    try:
        done = await runtime(tmp_path, llm, api, hold=None).run_agent("a", "hello")  # A holds
        assert done["answer"] == "ok: api answered x" and api.calls == 2
        await asyncio.sleep(0.1)
        assert taken == {}
    finally:
        await b.aclose()


async def test_a_run_isnt_taken_over_until_well_past_due(tmp_path):
    """Its holder may be alive and about to resume it: wait adopt_after_seconds."""
    api = Api(error=RateLimitError({"retry-after": "0.02"}))
    llm = Limited(call("api"), refusals=0)
    await runtime(tmp_path, llm, api).run_agent("a", "hello")
    b = runtime(tmp_path, llm, api, watch=watching(watch_interval=0.01, adopt_after_seconds=5))
    await b.start()
    try:
        await asyncio.sleep(0.3)
        assert api.calls == 1 and len(await b.parked()) == 1
    finally:
        await b.aclose()


async def test_the_watcher_starts_on_first_use(tmp_path):
    api = Api(error=RateLimitError({"retry-after": "0.05"}))
    llm = Limited(call("api"), refusals=0)
    parked = await runtime(tmp_path, llm, api).run_agent("a", "hello")
    delivered: dict = {}
    b = runtime(tmp_path, llm, api, watch=watching(on_done=delivered.__setitem__))
    await b.signal("nothing-waits-for-this")  # any use
    try:
        await eventually(lambda: delivered)
        assert parked["ckp_id"] in delivered
    finally:
        await b.aclose()


async def test_a_worker_leaves_another_queues_runs_alone(tmp_path):
    api = Api(error=RateLimitError({"retry-after": "0.01"}))
    llm = Limited(call("api"), refusals=0)
    await runtime(tmp_path, llm, api, watch={"queue": "billing"}).run_agent("a", "hello")
    other = runtime(tmp_path, llm, api, watch=watching(queue="search"))
    await other.start()
    try:
        await asyncio.sleep(0.2)
        assert api.calls == 1 and await other.parked() == []
        assert len(await runtime(tmp_path, llm, api, watch={"queue": "billing"}).parked()) == 1
    finally:
        await other.aclose()


async def test_drain_stops_the_watcher(tmp_path):
    rt = runtime(tmp_path, Limited(call("api"), refusals=0), Api(refusals=0), watch=watching())
    await rt.start()
    watcher = rt._watcher
    await rt.drain(timeout=1)
    await asyncio.wait_for(watcher, 1)


# ── Recognising a rate limit ─────────────────────────────────────────────────


def test_what_counts_as_a_rate_limit():
    class OverloadedError(Exception):
        pass

    class Other(Exception):
        status_code = 500

    assert rate_limited(RateLimitError()) and rate_limited(OverloadedError())
    assert rate_limited(HTTPStatusError(429)) and rate_limited(HTTPStatusError(529))
    assert not rate_limited(HTTPStatusError(404))
    assert not rate_limited(Other()) and not rate_limited(ValueError())


def test_retry_after_forms():
    assert retry_after(RateLimitError({"retry-after-ms": "250"})) == 0.25
    assert retry_after(RateLimitError({"retry-after": "12"})) == 12
    later = email.utils.formatdate(time.time() + 60, usegmt=True)
    assert retry_after(RateLimitError({"retry-after": later})) == pytest.approx(60, abs=2)
    assert retry_after(RateLimitError({"retry-after": "soon"})) is None
    assert retry_after(RateLimitError()) is None
    assert retry_after(ValueError()) is None


def test_park_for_uses_retry_after_or_the_backoff():
    assert park_for(RateLimitError({"retry-after": "5"}), 60).until == pytest.approx(
        time.time() + 5, abs=1
    )
    park = park_for(RateLimitError(), 60)
    assert park.reason == "rate_limited" and park.until == pytest.approx(time.time() + 60, abs=1)
