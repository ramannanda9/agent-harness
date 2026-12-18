"""A model call the provider rate-limits parks the run (harness/llm/parking.py)."""

from __future__ import annotations

import asyncio
import email.utils
import time

import pytest

from agents.base import AgentConfig
from harness.checkpoint import FileCheckpointStore
from harness.llm.parking import ParkOnRateLimit
from harness.parking import ParkRun, rate_limited, retry_after
from harness.runtime import AgentRegistry, AgentRuntime, ToolRegistry
from memory.manager import MemoryManager
from memory.stores import InMemoryEpisodicStore, InMemorySemanticStore
from tests.conftest import ScriptedLLM


class Response:
    def __init__(self, headers: dict) -> None:
        self.headers = headers


class RateLimitError(Exception):
    """Shaped like the SDKs': a status code, and the response with its headers."""

    status_code = 429

    def __init__(self, headers: dict | None = None) -> None:
        super().__init__("rate limited")
        self.response = Response(headers or {})


class Limited:
    """A model that refuses its first ``refusals`` calls, then answers."""

    def __init__(self, refusals: int = 1, headers: dict | None = None, error=None) -> None:
        self.inner = ScriptedLLM()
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


def runtime(tmp_path, llm) -> AgentRuntime:
    agents = AgentRegistry().register(
        AgentConfig(agent_id="a", role="r", system_prompt="ReAct.", allowed_tools=[])
    )
    return AgentRuntime(
        agent_registry=agents,
        tool_registry=ToolRegistry(),
        memory=MemoryManager(
            semantic_store=InMemorySemanticStore(),
            episodic_store=InMemoryEpisodicStore(),
            llm=ScriptedLLM(),
        ),
        llm=llm,
        checkpoint_store=FileCheckpointStore(tmp_path),
    )


async def test_a_rate_limited_call_parks_until_retry_after_then_retries(tmp_path):
    model = Limited(headers={"retry-after": "30"})
    rt = runtime(tmp_path, ParkOnRateLimit(model))
    parked = await rt.run_agent("a", "hello")
    assert parked["parked"]["reason"] == "rate_limited"
    assert parked["parked"]["until"] == pytest.approx(time.time() + 30, abs=3)

    assert await rt.wake_due() == {}  # not due yet
    results = await rt.wake_due(now=parked["parked"]["until"] + 1)
    assert results[parked["ckp_id"]]["answer"].startswith("done:")
    assert model.calls == 2  # the refused call, then the same call again


async def test_without_retry_after_it_backs_off(tmp_path):
    rt = runtime(tmp_path, ParkOnRateLimit(Limited(), backoff_seconds=90))
    parked = await rt.run_agent("a", "hello")
    assert parked["parked"]["until"] == pytest.approx(time.time() + 90, abs=3)


async def test_a_streaming_model_parks_too(tmp_path):
    rt = runtime(tmp_path, ParkOnRateLimit(LimitedStream(headers={"retry-after-ms": "1500"})))
    parked = await rt.run_agent("a", "hello")
    assert parked["parked"]["until"] == pytest.approx(time.time() + 1.5, abs=2)
    result = await rt.resume_agent(parked["ckp_id"])
    assert result["answer"] == "streamed"


async def test_other_errors_fail_as_before(tmp_path):
    rt = runtime(tmp_path, ParkOnRateLimit(Limited(refusals=99, error=ValueError("bad key"))))
    result = await rt.run_agent("a", "hello")
    assert "parked" not in result and "bad key" in result["error"]


async def test_without_the_wrapper_a_rate_limit_fails(tmp_path):
    result = await runtime(tmp_path, Limited(refusals=99)).run_agent("a", "hello")
    assert "parked" not in result and "rate limited" in result["error"]


async def test_a_nested_run_fails_instead(tmp_path):
    from agents.base import BaseAgent
    from harness.runtime import BudgetGuard, GuardrailConfig, Tracer

    llm = ParkOnRateLimit(Limited(refusals=99))
    agent = BaseAgent(
        config=AgentConfig(agent_id="a", role="r", system_prompt="ReAct.", allowed_tools=[]),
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


def test_the_wrapper_streams_only_if_the_model_does():
    assert not hasattr(ParkOnRateLimit(Limited()), "stream_complete")
    assert hasattr(ParkOnRateLimit(LimitedStream()), "stream_complete")
    wrapped = ParkOnRateLimit(Limited())
    wrapped.inner  # other attributes pass through  # noqa: B018


def test_what_counts_as_a_rate_limit():
    class OverloadedError(Exception):
        pass

    class Other(Exception):
        status_code = 500

    assert rate_limited(RateLimitError()) and rate_limited(OverloadedError())
    assert not rate_limited(Other()) and not rate_limited(ValueError())


def test_retry_after_forms():
    assert retry_after(RateLimitError({"retry-after-ms": "250"})) == 0.25
    assert retry_after(RateLimitError({"retry-after": "12"})) == 12
    later = email.utils.formatdate(time.time() + 60, usegmt=True)
    assert retry_after(RateLimitError({"retry-after": later})) == pytest.approx(60, abs=2)
    assert retry_after(RateLimitError({"retry-after": "soon"})) is None
    assert retry_after(RateLimitError()) is None
    assert retry_after(ValueError()) is None


async def test_park_run_carries_its_reason():
    park = ParkRun(until=1.0, reason="rate_limited")
    assert park.reason == "rate_limited"
    assert ParkRun(event="e").reason == "wait"
    await asyncio.sleep(0)
