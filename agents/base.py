"""
BaseAgent — generic ReAct loop agent. Streaming-primary.

Every agent is an instance of BaseAgent configured via AgentConfig.
No subclassing needed for new domains — just register a new AgentConfig
with different role, system_prompt, and allowed_tools.

Execution model:
  - run_stream(task) is the canonical method — yields BusEvents for each
    THOUGHT, TOKEN (when the LLM client streams), ACTION, OBSERVATION,
    and finally TASK_DONE with the result payload.
  - run(task) is a thin drain: collects the stream and returns the final dict.
    Use it when you don't need real-time events.

Memory integration:
  - build_context() injected into system prompt at run start
  - write_working_fact() called after each tool observation
  - run-end write handled by Orchestrator, not BaseAgent

Token management:
  - WorkingMemory handles eviction via LLM summarization
  - max budget is configured per-agent via AgentConfig.working_memory_max_tokens
  - count_tokens defaults to chars/4; pass a custom counter to WorkingMemory
    if you need exact (e.g. tiktoken) counts.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import json
import logging
import os
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from harness.checkpoint import _ResumeHint
from harness.events import BusEvent, EventType
from harness.llm.reasoning import ReasoningEffort, validate_reasoning_effort
from harness.parking import (
    RERUN_REASONS,
    ApprovalDeferred,
    ChildParked,
    ParkRun,
    child_entry,
    combine_held,
    mark_ended,
    mark_running,
    park_for,
    rate_limited,
    supports_parking,
    wake_meets,
)
from harness.runlog import RunLog, supports_log
from harness.runstate import ActionState, ActionStatus, ErrorKind, Phase, RunState
from harness.skills import Skill
from harness.utils import fire
from memory.manager import MemoryManager
from memory.working import WorkingMemory

logger = logging.getLogger(__name__)


def _assistant_message(response: dict) -> str:
    """Serialize a model response for working memory.

    One function so the string written to WorkingMemory and the string
    persisted in a checkpoint are produced identically. ``default=str``
    matches what the checkpoint stores use, so a response containing a
    non-JSON-native value cannot serialize on one path and raise on the
    other.
    """
    return json.dumps(response, default=str)


def _resume_factory(tool: Any, state: Any) -> Any:
    """Zero-arg factory that continues a delegation from stored state.

    Mirrors :func:`_freeze_factory` — the fan-in helper takes factories, not
    iterators, so the captured value stays bound per driver.
    """

    def factory() -> Any:
        return tool.resume_stream(state)

    return factory


def _freeze_factory(tool: Any, args: dict) -> Any:
    """Bind ``tool`` and ``args`` into a zero-arg factory the fan-in helper
    can call to spawn one driver per parallel streaming tool.

    Defined at module scope (not inline) so the late-binding closure trap —
    every lambda capturing the same final loop variable — is avoided in
    the parallel-actions fan-out.
    """
    return lambda: tool.execute_stream(**args)


# ── Agent Config ──────────────────────────────────────────────────────────────


@dataclass
class AgentConfig:
    agent_id: str
    role: str  # plain English — used by planner for agent selection
    system_prompt: str
    allowed_tools: list[str]  # tool names from ToolRegistry
    max_steps: int = 10
    memory_context_enabled: bool = True
    confidence_from_llm: bool = True  # if False, confidence=1.0 on success
    stream_tokens: bool = False  # if True, TOKEN events are emitted as the LLM streams
    # Optional per-agent reasoning depth. Overrides the LLM adapter's default
    # for ReAct calls, including retries. Provider adapters validate which
    # levels their backend supports.
    reasoning_effort: ReasoningEffort | None = None
    # ``None`` → derive from ``llm.input_token_budget * 0.8`` at runtime
    # (each adapter reports a per-model context window; OpenAILLM /
    # AnthropicLLM / etc. expose ``input_token_budget``). Pass an explicit
    # int to hard-cap the WorkingMemory eviction threshold — useful for
    # cost-sensitive workloads or when feeding very small models.
    working_memory_max_tokens: int | None = None
    # Cap model-facing text appended after tool observations. Event payloads
    # and traces still carry the original tool result; this only protects the
    # next LLM prompt from oversized browser/MCP/shell observations. Set to
    # 0 or a negative value to disable the cap.
    max_observation_chars: int = 20_000
    hitl_tools: list[str] = None  # tools requiring human approval; None = no HITL
    # With a store that keeps a log (both built-in stores do), every phase
    # transition is recorded and this only asks AgentRuntime to create a store.
    # With a snapshot-only store, a checkpoint is written every N steps.
    # 0 = no periodic checkpoints (HITL gates still write one).
    checkpoint_every: int = 0
    # Keep a finished run's log instead of deleting it, so it can be listed
    # and forked (AgentRuntime.history / fork).
    keep_history: bool = False
    # A model or tool call that fails with a rate limit (429 / overloaded, after
    # the SDK's own retries) parks the run until the provider's Retry-After, or
    # this backoff; waking it makes the same call again. In a sub-agent or plan
    # task it parks the root. Where nothing can park (no checkpoint store, a
    # chat turn), and with this off, a rate-limited model call fails the run
    # and a tool's error goes to the model, as before.
    park_on_rate_limit: bool = True
    rate_limit_backoff_seconds: float = 60.0
    # Cache tool results within a single run, keyed by (tool_name, args).
    # Opt-in because not every tool is idempotent — a tool may also veto
    # caching for itself by exposing ``cacheable = False`` on its instance.
    # Designed for read-mostly multi-agent runs where agents redo each
    # other's lookups (HTTPFetch on stable URLs, ``kubectl get …`` style
    # discovery, MCP filesystem reads).
    cache_tool_results: bool = False
    # Prompt/context bundles attached explicitly to this agent. Skills do
    # not grant tools; they only add reusable instructions and hints to the
    # system prompt.
    skills: list[Skill] = None
    # Hard cap on how deep a SubAgentTool chain may recurse. Depth 0 = the
    # top-level agent invoked by AgentRuntime; depth 1 = a sub-agent
    # delegated to from the top; depth 2 = a sub-agent that itself
    # delegated. The default is conservative — most production setups want
    # one or two levels and a hard stop against an LLM hallucinating an
    # infinite delegation chain.
    max_subagent_depth: int = 3

    def __post_init__(self):
        self.reasoning_effort = validate_reasoning_effort(self.reasoning_effort)
        if self.hitl_tools is None:
            self.hitl_tools = []
        if self.skills is None:
            self.skills = []


# ── ReAct Response Schema ─────────────────────────────────────────────────────

# Injected into every agent's system prompt so LLM knows the expected format.
REACT_FORMAT = """
At each step, respond with a JSON object in one of three forms:

To use a single tool:
{
  "thought": "<brief reason, max 25 words>",
  "action": "<tool_name>",
  "args": { "<arg>": "<value>", ... }
}

To use multiple independent tools at once (they run in parallel — use this when \
the calls don't depend on each other):
{
  "thought": "<brief reason, max 25 words>",
  "actions": [
    {"tool": "<tool_name>", "args": { "<arg>": "<value>", ... }},
    {"tool": "<tool_name_2>", "args": { "<arg>": "<value>", ... }}
  ]
}

To finish:
{
  "thought": "<brief reason, max 25 words>",
  "action": "finish",
  "answer": "<comprehensive answer to the task>",
  "confidence": <0.0-1.0>
}

Available tools: __TOOL_LIST__
Return JSON only — no markdown, no preamble. Keep `thought` short; put details in
tool arguments or final `answer`, not in `thought`.
"""


# ── Base Agent ────────────────────────────────────────────────────────────────


class BaseAgent:
    """
    Generic ReAct agent. Configured entirely via AgentConfig + ToolRegistry.

    To create a new specialist agent:
        config = AgentConfig(
            agent_id="my_agent",
            role="does X using tools Y and Z",
            system_prompt="You are an expert at X...",
            allowed_tools=["tool_y", "tool_z"],
        )
        registry.register(config)
    No subclassing needed.
    """

    def __init__(
        self,
        config: AgentConfig,
        tools: dict[str, Any],  # name → Tool instance
        memory: MemoryManager,
        tracer,
        guard,
        llm,
        checkpoint_store: Any | None = None,  # FileCheckpointStore / RedisCheckpointStore
        steering_source_factory: Any | None = None,  # (BaseAgent) -> async ctx mgr
        approver: Any | None = None,  # async (ApprovalRequest) -> ApprovalResponse
    ) -> None:
        self.config = config
        self.role = config.role  # exposed for orchestrator planner prompt
        self._tools = tools
        self._memory = memory
        self._tracer = tracer
        self._guard = guard
        self._llm = llm
        self._checkpoint_store = checkpoint_store
        self._checkpoint_resume_enabled: bool = True
        self._hitl_resume_hint: str | None = None
        self._working_memory: WorkingMemory | None = None
        self._task: str = ""
        self._last_think_error: str | None = None
        self._last_think_exc: BaseException | None = None
        self._ckp_id: str = ""  # checkpoint key — unique per agent per run
        # The run's log, when the store keeps one (see harness/runlog.py);
        # None means snapshot-only persistence.
        self._log: RunLog | None = None
        # Set by the orchestrator to the task id, so two tasks driven by the
        # same agent_id in one run write to distinct checkpoint keys instead of
        # overwriting each other.
        self._ckp_scope: str | None = None
        # Async steering queue — items drained at the top of each ReAct
        # step (before checkpoint, before think). Created eagerly so
        # callers can steer() before run_stream starts.
        self._steering: asyncio.Queue[str] = asyncio.Queue()
        # Optional factory: called once at run_stream entry. Must return an
        # async context manager that, while active, may call agent.steer().
        # The agent owns the source's lifecycle — no live-instance registry.
        self._steering_source_factory = steering_source_factory
        # Who approves gated tool calls. None → the terminal prompt.
        self._approver = approver
        self._resume_key: str = (
            ""  # key printed in --resume banner; set by orchestrator to outer run_id
        )
        # Per-run tool-result cache. ``None`` when caching is off so the
        # hot path on ``_execute_tool`` skips the lookup entirely; a fresh
        # dict per BaseAgent instance bounds the lifetime to one run.
        self._tool_cache: dict[tuple[str, str], Any] | None = (
            {} if config.cache_tool_results else None
        )
        # SubAgentTool nesting depth. The top-level agent stays at 0; each
        # delegation hop bumps the sub-agent's depth by one. A
        # ``SubAgentTool.execute_stream`` invocation refuses if bumping
        # would exceed ``config.max_subagent_depth``, so an LLM that
        # hallucinates a recursive delegation chain gets stopped at a
        # bounded level rather than hanging the framework.
        self._subagent_depth: int = 0
        # Parking (harness.parking). ``_can_park``: may this agent park as a root
        # (clones can't unless told). ``_parent``: the run holding this one (a
        # delegating agent, or the orchestrator); a child parks into it, and
        # can only if every run above it can.
        self._can_park: bool = True
        self._parent: Any = None
        # What woke the root, handed down to the children this run resumes.
        self._down_wake: dict[str, Any] | None = None
        # Set by AgentRuntime: its queue and this agent's pipeline fingerprint,
        # stamped on a root's parked state (harness/parking.py).
        self._park_tags: dict[str, Any] = {}
        # Set by AgentRuntime on a root run it started: what it indexes the run
        # under (run_id, goal, queue, ...) while it runs and once it ends.
        self._run_status: dict[str, Any] | None = None
        self._pause_requested: bool = False
        # Approval decisions brought back to a run parked on a deferred
        # approval: approval_id -> ApprovalResponse, used instead of asking.
        self._decisions: dict[str, Any] = {}
        # What woke a run parked on a wait: {"event": name, "payload": ...}.
        self._wake: dict[str, Any] | None = None

    # ── Async steering ────────────────────────────────────────────────────────

    def clone_for_run(self, *, ckp_scope: str | None = None) -> BaseAgent:
        """A copy of this agent safe to drive as a separate, concurrent run.

        ``BaseAgent`` keeps a run's working memory, task, checkpoint key,
        steering queue and tool cache as instance attributes, and
        ``run_stream`` assigns them on entry. Driving one instance from two
        concurrent tasks therefore has the second run overwrite the first
        mid-flight: both continue in the *same* working memory, and both
        return the second task's answer while reporting success.

        Configuration, tools, memory, tracer, guard and LLM client are shared
        deliberately — they are either immutable or intentionally common to the
        whole run (the guard especially, which enforces one budget across it).

        Tools that carry per-invocation state say so by offering their own
        ``clone_for_run``; everything else is shared, since most tools are
        stateless and some deliberately hold a connection.
        """
        clone = copy.copy(self)
        clone._working_memory = None
        clone._task = ""
        clone._last_think_error = None
        clone._ckp_id = ""
        clone._ckp_scope = ckp_scope
        clone._resume_key = ""
        clone._subagent_depth = self._subagent_depth
        clone._steering = asyncio.Queue()
        clone._can_park = False
        clone._parent = None
        clone._run_status = None
        clone._down_wake = None
        clone._pause_requested = False
        clone._decisions = {}
        clone._wake = None
        clone._tool_cache = {} if self.config.cache_tool_results else None
        clone._tools = {
            name: (tool.clone_for_run() if hasattr(tool, "clone_for_run") else tool)
            for name, tool in self._tools.items()
        }
        return clone

    def pause(self) -> None:
        """Park this run at its next phase boundary (see harness.parking).

        A tool or sub-agent already running finishes first. From another
        process, use ``runtime.pause(ckp_id)``, which goes through the store.
        """
        self._pause_requested = True

    def _is_root(self) -> bool:
        """The run a caller started: nothing holds it."""
        return self._parent is None and (not self._resume_key or self._resume_key == self._ckp_id)

    def _parkable(self) -> bool:
        """A root parks if it may; a child parks into its parent, so only when it
        keeps a run log to resume from and every run above it can park too."""
        if self._parent is not None:
            return (
                self._checkpoint_resume_enabled
                and supports_log(self._checkpoint_store)
                and bool(self._parent._parkable())
            )
        return self._can_park and self._is_root()

    def steer(self, text: str) -> None:
        """Inject human guidance to be consumed at the next ReAct step boundary.

        Non-blocking and safe to call concurrently from any coroutine in the
        same event loop. Drained at the top of the next iteration (before
        the per-step checkpoint write and before the next think call), then
        appended to WorkingMemory as a user message and emitted as a
        HUMAN_GUIDANCE BusEvent.

        Worst-case latency = time remaining in the current tool +
        next-think duration. Guidance arriving after the last step began stays
        queued: the agent's next run reads it, unless ``take_steering`` gets
        there first.
        """
        if not text or not text.strip():
            return
        self._steering.put_nowait(text.strip())

    def take_steering(self) -> list[str]:
        """Remove and return the guidance no step has read yet, oldest first."""
        unread = []
        while not self._steering.empty():
            unread.append(self._steering.get_nowait())
        return unread

    async def _drain_steering(self, step: int) -> AsyncGenerator[BusEvent, None]:
        """Drain any queued guidance into WorkingMemory; yield one event each.

        Called at the top of each ReAct iteration. Items are FIFO. Empty
        queue is a no-op (zero overhead when no one is steering).
        """
        while not self._steering.empty():
            try:
                text = self._steering.get_nowait()
            except asyncio.QueueEmpty:
                break  # defensive — single consumer, should never fire
            await self._working_memory.append("user", f"Human guidance: {text}")
            self._tracer.log(
                "human_guidance",
                self.config.agent_id,
                {"step": step, "text": text},
            )
            yield BusEvent.human_guidance(self.config.agent_id, step=step, text=text)

    # ── Streaming entry point (canonical) ─────────────────────────────────────

    async def run_stream(
        self,
        task: str,
        run_id: str | None = None,
        *,
        prior_messages: list[tuple[str, str | list]] | None = None,
        pinned_priors: int = 0,
        precomputed_memory_context: Any = None,
    ) -> AsyncGenerator[BusEvent, None]:
        """Run the ReAct loop on ``task``, optionally seeded with prior
        conversation history.

        ``prior_messages``
            List of ``(role, content)`` pairs to append to WorkingMemory
            after the system prompt and before the current task. Used by
            ``PersistentAgent`` to feed cross-turn conversation history as
            real role messages instead of inline-rendered text — which
            makes the prompt prefix byte-identical between turns until
            the next compaction, unlocking OpenAI's automatic prefix
            cache and Anthropic's ``cache_control``.

        ``pinned_priors``
            How many of the *first* ``prior_messages`` to pin against
            WorkingMemory eviction. Designed for ``PersistentAgent`` to
            pin the rolling-summary priming pair so that even if a busy
            turn's tool observations push WM into summarisation, the
            session-level summary survives.
        """
        run_id = run_id or str(uuid.uuid4())
        self._ckp_id = self._checkpoint_key(run_id)
        if not self._resume_key:
            self._resume_key = self._ckp_id
        self._task = task
        self._working_memory = WorkingMemory(
            llm=self._llm,
            max_tokens=self.config.working_memory_max_tokens,
        )

        system = await self._build_system_prompt(
            task, precomputed_memory_context=precomputed_memory_context
        )
        await self._working_memory.append("system", system, pinned=True)
        if prior_messages:
            for idx, (role, content) in enumerate(prior_messages):
                await self._working_memory.append(role, content, pinned=idx < pinned_priors)
        await self._working_memory.append("user", task)

        # Steering source is owned by the agent for the duration of the run.
        # nullcontext when no factory is configured — zero overhead.
        source_cm = (
            self._steering_source_factory(self)
            if self._steering_source_factory is not None
            else contextlib.nullcontext()
        )
        state = RunState(
            run_id=run_id,
            agent_id=self.config.agent_id,
            task=task,
            memory=self._working_memory.to_dict(),
        )

        async with self._lease(), source_cm:
            await self._open_log(fresh=True)
            await mark_running(self._checkpoint_store, self._ckp_id, self._status())
            async with _ResumeHint(
                self._resume_key,
                self._checkpoint_store,
                f"Agent {self.config.agent_id}",
                check_key=self._ckp_id,
            ) as hint:
                async for event in self._run_stream_internal(state):
                    # ``parent_agent_id`` filtering: sub-agent events bubble up
                    # through this loop tagged with their invoker's id. A sub's
                    # TASK_DONE / ERROR is NOT terminal for the outer agent —
                    # the outer keeps running. Without this guard the FIRST
                    # delegated sub-agent that completes would wrongly clear
                    # the outer's checkpoint and suppress its resume hint.
                    if not event.parent_agent_id:
                        if event.type == EventType.TASK_DONE:
                            await self._clear_checkpoint(run_id)
                            await self._record_end(event)  # after: clearing unindexes
                            hint.done = True
                        elif event.type in (EventType.ERROR, EventType.PARKED):
                            await self._record_end(event)
                            # Terminal ERROR (max_steps, budget exceeded, mid-run
                            # crash translated to ERROR by ``_run_stream_internal``)
                            # is "the agent ran to completion but failed", NOT a
                            # user interrupt. Suppress the misleading "interrupted
                            # — Resume:" banner; leave the checkpoint intact so the
                            # user can deliberately resume with new config (higher
                            # max_steps, larger budget) if they want.
                            hint.done = True
                    yield event

    async def _resume_stream(self, state: RunState) -> AsyncGenerator[BusEvent, None]:
        """
        Re-enter the ReAct loop from a stored :class:`RunState`.

        The state carries everything needed to continue, so this rebuilds
        working memory and the task itself rather than requiring the caller
        to graft them on first — two callers used to do that identically and
        could drift.

        Actions still ``PENDING`` mean the run died at an approval prompt.
        Each is re-prompted; once the human responds the tool runs (or the
        correction is injected) before the loop continues.
        """
        run_id = state.run_id
        self._ckp_id = self._checkpoint_key(run_id)
        if not self._resume_key:
            self._resume_key = self._ckp_id
        # A parked run is stored; to check, once leased, it's still that one.
        loaded = _without_memory(state.to_dict()) if state.parked is not None else None
        self._task = state.task
        if state.memory:
            self._working_memory = WorkingMemory.from_dict(state.memory, llm=self._llm)
        else:
            # A state with no transcript still has a task, so rebuild the
            # opening messages rather than driving with no working memory at
            # all — that used to surface as an AttributeError deep in the
            # think path, which says nothing about what was wrong.
            self._working_memory = WorkingMemory(
                llm=self._llm, max_tokens=self.config.working_memory_max_tokens
            )
            await self._working_memory.append(
                "system", await self._build_system_prompt(state.task), pinned=True
            )
            await self._working_memory.append("user", state.task)

        # A run that reached FAILED still has somewhere to go: max_steps and an
        # unparseable response both leave working memory intact and are resumed
        # by thinking again, typically against a raised limit.
        if state.phase is Phase.FAILED and state.error_kind in (
            ErrorKind.MAX_STEPS,
            ErrorKind.UNPARSEABLE_THINK,
        ):
            state.phase = Phase.THINK
            state.error = None
            state.error_kind = None

        # Spending already recorded counts against this run, so a resumed run
        # cannot quietly start the budget over. The exception is a run that
        # failed *because* of the budget: restoring it there would re-raise at
        # the same point and make resume a no-op loop, so the operator's raised
        # GuardrailConfig is allowed to take effect instead.
        if state.budget and state.error_kind is not ErrorKind.BUDGET:
            if hasattr(self._guard, "restore"):
                self._guard.restore(state.budget)

        if state.parked is not None and not wake_meets(state.parked, self._wake, self._decisions):
            # Woken for another run in the tree: still waiting, so park again
            # without acting. Its log already says so; nothing to write.
            yield BusEvent.parked(
                self.config.agent_id,
                ckp_id=self._ckp_id,
                step=state.step,
                phase=state.phase.value,
                parked=state.parked,
            )
            return
        self._down_wake = self._wake
        if state.parked is not None:
            self._settle_parked(state)

        yield BusEvent.resumed(
            self.config.agent_id,
            step=state.step,
            phase=state.phase.value,
            # Only actions still needing a decision or a run — an action
            # already approved and executed is not what the run is waiting on.
            actions=[
                a.tool
                for a in state.actions
                if a.status in (ActionStatus.PENDING, ActionStatus.APPROVED)
            ],
        )

        source_cm = (
            self._steering_source_factory(self)
            if self._steering_source_factory is not None
            else contextlib.nullcontext()
        )
        async with self._lease(), source_cm:
            await self._still_current(loaded)
            store = self._checkpoint_store
            if self._status() is not None:
                await mark_running(store, self._ckp_id, self._status())  # resumed
            elif supports_parking(store):
                await store.unpark(self._ckp_id)  # resumed: no longer parked or paused
            await self._open_log(fresh=False)
            async with _ResumeHint(
                self._resume_key,
                self._checkpoint_store,
                f"Agent {self.config.agent_id}",
                check_key=self._ckp_id,
            ) as hint:
                async for event in self._run_stream_internal(state):
                    # See ``run_stream`` for why both branches gate on
                    # ``not event.parent_agent_id`` (sub-agent terminals are
                    # not terminal for the outer) and why a top-level ERROR
                    # marks ``done`` without clearing the checkpoint
                    # (it's "ran-but-failed", not an interrupt).
                    if not event.parent_agent_id:
                        if event.type == EventType.TASK_DONE:
                            await self._clear_checkpoint(run_id)
                            await self._record_end(event)  # after: clearing unindexes
                            hint.done = True
                        elif event.type in (EventType.ERROR, EventType.PARKED):
                            await self._record_end(event)
                            hint.done = True
                    yield event

    async def _run_stream_internal(self, state: RunState) -> AsyncGenerator[BusEvent, None]:
        try:
            async for event in self._drive(state):
                yield event
        except Exception as e:
            logger.exception("Agent %s stream crashed", self.config.agent_id)
            state.phase = Phase.FAILED
            state.error = str(e)
            state.error_kind = ErrorKind.CRASH
            yield BusEvent.error_event(self.config.agent_id, error=str(e))
        finally:
            if self._working_memory is not None:
                self._tracer.log(
                    "trajectory",
                    self.config.agent_id,
                    {
                        "run_id": state.run_id,
                        "messages": self._working_memory.get_messages(),
                        "summarization_count": self._working_memory.summarization_count,
                    },
                )

    # ── Blocking entry point (thin drain) ─────────────────────────────────────

    async def run(self, task: str, run_id: str | None = None) -> dict:
        result: dict = {}
        last_step = 0  # tracked from ACTION events so ERROR can report meaningful steps
        async for event in self.run_stream(task=task, run_id=run_id):
            if event.type == EventType.TASK_DONE:
                result = event.payload
            elif event.type == EventType.ACTION:
                last_step = event.payload.get("step", last_step) + 1
            elif event.type == EventType.ERROR:
                steps = event.payload.get("steps", last_step) if event.payload else last_step
                result = self._error_result(event.error, steps=steps)
            elif event.type == EventType.PARKED and not event.parent_agent_id:
                result = parked_result(self.config.agent_id, event.payload)
        return result

    # ── System Prompt ─────────────────────────────────────────────────────────

    async def _build_system_prompt(
        self,
        task: str,
        *,
        precomputed_memory_context: Any = None,
    ) -> str:
        """Build the system prompt.

        When ``precomputed_memory_context`` is the sentinel ``"_skip_"``
        (passed by ``PersistentAgent``), the live ``build_context`` lookup
        is skipped entirely — memory context is placed in user-message
        priors instead so the system prompt stays byte-stable across
        turns. Otherwise (the default for one-shot dispatch via
        AgentRuntime / Orchestrator), memory is fetched + rendered inline
        as before.
        """
        parts = [self.config.system_prompt]

        if self.config.skills:
            rendered_skills = "\n\n".join(skill.render() for skill in self.config.skills)
            if rendered_skills:
                parts.append("## Skills\n" + rendered_skills)

        memory_in_system_prompt = (
            self.config.memory_context_enabled and precomputed_memory_context != "_skip_"
        )
        if memory_in_system_prompt:
            mem_context = await self._memory.build_context(
                goal=task,
                agent_id=self.config.agent_id,
            )
            if not mem_context.is_empty():
                rendered = mem_context.render()
                if os.environ.get("DEBUG_MEMORY_CONTEXT") == "1":
                    print(f"\n[debug:memory] context injected for {self.config.agent_id}")
                    print("─" * 64)
                    print(rendered)
                    print("─" * 64)
                parts.append(rendered)
            elif os.environ.get("DEBUG_MEMORY_CONTEXT") == "1":
                print(f"\n[debug:memory] context injected for {self.config.agent_id}: (empty)")

        tool_list = ", ".join(self._tools.keys()) or "none"
        parts.append(REACT_FORMAT.replace("__TOOL_LIST__", tool_list))
        return "\n\n".join(parts)

    # ── ReAct Loop (stream) ───────────────────────────────────────────────────

    def _checkpoint_key(self, run_id: str) -> str:
        """Where this agent's state is stored for ``run_id``.

        Scoped by task when the orchestrator supplies one: a plan may name the
        same agent for two different tasks, and without the scope both would
        write to ``f"{run_id}:{agent_id}"`` and clobber each other.
        """
        if self._ckp_scope:
            return f"{run_id}:{self._ckp_scope}:{self.config.agent_id}"
        return f"{run_id}:{self.config.agent_id}"

    async def _drive(self, state: RunState) -> AsyncGenerator[BusEvent, None]:
        """Advance a run until it reaches a terminal phase.

        Starting a run and resuming one are the same operation — build a fresh
        state or load a stored one, then drive it. There is no separate resume
        implementation to fall out of step with this one.
        """
        await self._record(state)  # where the run starts, or resumes, from
        while not state.is_terminal:
            async for event in self._advance(state):
                yield event
            # Every transition is a record, so a crash resumes from the last
            # phase that finished rather than the last periodic checkpoint.
            # Terminal states are not: a finished run's log is deleted (unless
            # kept), and a failed one resumes from where it was still running.
            if not state.is_terminal or (state.phase is Phase.DONE and self.config.keep_history):
                await self._record(state)
            if not state.is_terminal and state.parked is None and await self._pause_wanted():
                state.parked = {"reason": "paused"}
            if state.parked is not None:
                yield await self._park(state)
                return

    async def _pause_wanted(self) -> bool:
        """Has anyone asked this run to pause: in process, or through the store."""
        if not self._parkable():
            return False
        if self._pause_requested:
            return True
        if self._parent is not None and await self._parent._pause_wanted():
            return True  # pausing the root parks the tree
        store = self._checkpoint_store
        if self._checkpoint_resume_enabled and supports_parking(store):
            return bool(await store.pause_requested(self._ckp_id))
        return False

    async def _park(self, state: RunState) -> BusEvent:
        """Stop here on purpose: record why, index it, and say so.

        The caller returns right after, so the lease is released and the
        stream ends with this event. Resuming is the ordinary resume.
        """
        self._pause_requested = False
        if self._parent is None and state.parked is not None:
            # The runtime's queue and pipeline fingerprint, for whoever resumes it.
            state.parked = {**state.parked, **self._park_tags}
        await self._persist(state)
        store = self._checkpoint_store
        # Only the root is indexed: a child is found, and woken, through it.
        if self._parent is None and self._checkpoint_resume_enabled and supports_parking(store):
            entry = {**(self._status() or {}), **state.parked, "agent_id": self.config.agent_id}
            await store.park(self._ckp_id, entry)
        return BusEvent.parked(
            self.config.agent_id,
            ckp_id=self._ckp_id,
            step=state.step,
            phase=state.phase.value,
            parked=state.parked or {},
        )

    def _settle_parked(self, state: RunState) -> None:
        """Clear a parked state on resume. A wait's call gets its observation:
        the signalled event's payload, or that the time came (or didn't)."""
        parked = state.parked or {}
        state.parked = None
        if parked.get("reason") in RERUN_REASONS:
            # Held calls run again: a child continues from its own log, and a
            # rate-limited call, refused rather than started, doesn't count as
            # an attempt (which would ask on_resume about it).
            for held in parked.get("held") or []:
                index = held.get("action")
                if held.get("reason") == "rate_limited" and isinstance(index, int):
                    if 0 <= index < len(state.actions):
                        action = state.actions[index]
                        action.attempts = max(action.attempts - 1, 0)
            return
        if parked.get("reason") != "wait":
            return  # a pause continues as it was; an approval is asked or answered
        index = parked.get("action")
        if not isinstance(index, int) or not 0 <= index < len(state.actions):
            return
        action = state.actions[index]
        action.observation = _wake_observation(parked, self._wake)
        action.status = ActionStatus.EXECUTED
        self._wake = None

    async def _advance(self, state: RunState) -> AsyncGenerator[BusEvent, None]:
        """Run exactly one phase."""
        handlers = {
            Phase.THINK: self._phase_think,
            Phase.APPROVE: self._phase_approve,
            Phase.ACT: self._phase_act,
            Phase.OBSERVE: self._phase_observe,
        }
        async for event in handlers[state.phase](state):
            yield event

    def _fail(self, state: RunState, error: str, kind: ErrorKind, *, steps: int | None = None):
        """Move to FAILED and build the ERROR event describing why."""
        state.phase = Phase.FAILED
        state.error = error
        state.error_kind = kind
        self._tracer.log(
            "task_result",
            self.config.agent_id,
            {
                "answer": "",
                "confidence": 0.0,
                "steps": steps if steps is not None else state.step,
                "error": error,
            },
        )
        if steps is not None:
            return BusEvent.error_event(self.config.agent_id, error=error, steps=steps)
        return BusEvent.error_event(self.config.agent_id, error=error)

    async def _persist(self, state: RunState) -> None:
        if self._checkpoint_store is None or not self._checkpoint_resume_enabled:
            return

        def snapshot() -> dict:
            state.memory = self._working_memory.to_dict()
            state.budget = self._guard.snapshot() if hasattr(self._guard, "snapshot") else None
            return state.to_dict()

        if self._log is not None:
            await self._log.write(snapshot)
        else:
            await self._checkpoint_store.write(self._ckp_id, snapshot())

    async def _record(self, state: RunState) -> None:
        """Persist a transition. Only with a log: a snapshot-only store keeps its
        periodic checkpoints, since each write there replaces the last."""
        if self._log is not None:
            await self._persist(state)

    async def _open_log(self, *, fresh: bool) -> None:
        """Start (or, resuming, continue) this run's log when the store keeps one."""
        store = self._checkpoint_store
        if store is None or not self._checkpoint_resume_enabled or not supports_log(store):
            self._log = None
            return
        if fresh:
            await store.delete(self._ckp_id)  # a reused run id starts over, as a write did
        self._log = RunLog(store, self._ckp_id)
        if not fresh:
            await self._log.open()

    async def _still_current(self, loaded: dict[str, Any] | None) -> None:
        """Refuse to drive a parked run someone else resumed since it was read.

        Two resumers (a held call and a signal, two workers) can both read a
        parked run before either takes the lease. The lease stops the second
        while the first drives it, but not after: it would then drive its stale
        copy and repeat what the first did. So once leased, the stored state
        must still be the parked one read; if the run finished or moved on,
        step back. (Only parked runs: a state resumed from elsewhere, or one
        never stored, is driven as given.)
        """
        if loaded is None:
            return
        from harness.runlog import RunInUse
        from harness.runstate import load_state

        store = self._checkpoint_store
        if store is None or not self._checkpoint_resume_enabled:
            return
        stored = await store.read(self._ckp_id)
        if stored is None or _without_memory(load_state(stored).to_dict()) != loaded:
            raise RunInUse(self._ckp_id)

    def _status(self) -> dict[str, Any] | None:
        """The run's index entry fields, for a root the runtime started."""
        if self._parent is not None or not self._checkpoint_resume_enabled:
            return None
        return self._run_status

    async def _record_end(self, event: BusEvent) -> None:
        """A root's answer or failure: index it as ended (harness.parking)."""
        if event.type == EventType.TASK_DONE:
            await mark_ended(
                self._checkpoint_store, self._ckp_id, self._status(), result=event.payload
            )
        elif event.type == EventType.ERROR:
            await mark_ended(
                self._checkpoint_store, self._ckp_id, self._status(), error=event.error
            )

    def _lease(self):
        """Hold this run exclusively while driving it, if the store can."""
        store = self._checkpoint_store
        lease = getattr(store, "lease", None)
        if store is None or not self._checkpoint_resume_enabled or not callable(lease):
            return contextlib.nullcontext()
        return lease(self._ckp_id)

    # ── THINK ─────────────────────────────────────────────────────────────────

    async def _phase_think(self, state: RunState) -> AsyncGenerator[BusEvent, None]:
        if state.step >= self.config.max_steps:
            yield self._fail(
                state,
                f"Max steps ({self.config.max_steps}) reached",
                ErrorKind.MAX_STEPS,
                steps=self.config.max_steps,
            )
            return

        try:
            self._guard.check()
        except RuntimeError as e:
            yield self._fail(state, str(e), ErrorKind.BUDGET)
            return

        # Drain steering before the checkpoint write so any queued guidance is
        # captured by the persisted working memory.
        async for guidance_event in self._drain_steering(state.step):
            yield guidance_event

        if (
            self._log is None
            and self.config.checkpoint_every > 0
            and state.step % self.config.checkpoint_every == 0
        ):
            await self._persist(state)

        # Think — yields TOKEN events when the LLM client supports streaming.
        response = None
        async for thought_event in self._think_stream():
            if thought_event.type == EventType.THOUGHT:
                response = thought_event.payload.get("response")
            yield thought_event

        if response is None:
            park = self._last_think_exc
            if (
                park is not None
                and self.config.park_on_rate_limit
                and rate_limited(park)
                and self._parkable()
            ):
                park = park_for(park, self.config.rate_limit_backoff_seconds)
            if isinstance(park, ParkRun) and self._parkable():
                # A rate-limited model call, or a client that raised ParkRun.
                # Parked at THINK: resuming makes the same model call again.
                state.parked = {
                    "reason": park.reason,
                    "until": park.until,
                    "event": park.event,
                    "note": park.note,
                }
                return
            yield self._fail(
                state,
                self._last_think_error or "LLM returned unparseable response",
                ErrorKind.UNPARSEABLE_THINK,
            )
            return

        self._tracer.log(
            "thought",
            self.config.agent_id,
            {
                "step": state.step,
                "thought": response.get("thought", ""),
                "action": response.get("action"),
            },
        )

        if response.get("action") == "finish":
            async for event in self._finish(state, response):
                yield event
            return

        state.assistant_message = _assistant_message(response)
        state.actions, state.parallel = self._actions_for(response)
        state.phase = Phase.APPROVE

    async def _finish(self, state: RunState, response: dict) -> AsyncGenerator[BusEvent, None]:
        await self._working_memory.append("assistant", _assistant_message(response))
        result = {
            "agent_id": self.config.agent_id,
            "answer": response.get("answer", ""),
            "confidence": (
                response.get("confidence", 1.0) if self.config.confidence_from_llm else 1.0
            ),
            "steps": state.step + 1,
            "metadata": {"summarizations": self._working_memory.summarization_count},
        }
        # Attach the current budget snapshot so dispatch_stream consumers can
        # read totals + per-call-site breakdown off the routed path's terminal
        # event, same shape as the orchestrator's DONE event.
        if self._guard is not None and hasattr(self._guard, "snapshot"):
            result["budget"] = self._guard.snapshot()
        logger.info(
            "Agent %s completed: steps=%d confidence=%.2f summarizations=%d",
            self.config.agent_id,
            result["steps"],
            result["confidence"],
            self._working_memory.summarization_count,
        )
        self._tracer.log(
            "task_result",
            self.config.agent_id,
            {
                "answer": result["answer"],
                "confidence": result["confidence"],
                "steps": result["steps"],
                "error": "",
            },
        )
        state.result = result
        state.phase = Phase.DONE
        yield BusEvent.task_done_agent(self.config.agent_id, result=result)

    def _actions_for(self, response: dict) -> tuple[list[ActionState], bool]:
        """Turn one model response into the actions this step will run.

        Single and parallel calls become the same list, so every later phase
        has one shape to handle. ``args`` is deep-copied here: it used to alias
        into the response dict that was also being persisted, so a tool that
        mutated its own kwargs retroactively changed what the record said the
        human had approved.

        Delegations that would exceed the sub-agent depth limit are refused
        *here*, before anyone is asked to approve them — there is no point
        prompting a human for a call that cannot run.
        """
        raw = response.get("actions")
        parallel = bool(raw) and isinstance(raw, list)
        specs = (
            [(a.get("tool", ""), a.get("args", {})) for a in raw]
            if parallel
            else [(response.get("action", ""), response.get("args", {}))]
        )

        actions: list[ActionState] = []
        for tool_name, args in specs:
            action = ActionState(tool=tool_name, args=copy.deepcopy(args or {}))
            refusal = self._delegation_refusal(tool_name)
            if refusal is not None:
                action.status = ActionStatus.EXECUTED
                action.observation = refusal
            actions.append(action)
        return actions, parallel

    def _delegation_refusal(self, tool_name: str) -> str | None:
        """Refusal text if delegating to this tool would exceed the depth cap."""
        from tools.builtin.subagent import SubAgentTool

        tool = self._tools.get(tool_name)
        if not isinstance(tool, SubAgentTool):
            return None
        if self._subagent_depth + 1 <= self.config.max_subagent_depth:
            return None
        return (
            f"Refused to delegate to {tool.name!r}: "
            f"max sub-agent depth {self.config.max_subagent_depth} "
            f"would be exceeded (current depth {self._subagent_depth})."
        )

    # ── APPROVE ───────────────────────────────────────────────────────────────

    async def _phase_approve(self, state: RunState) -> AsyncGenerator[BusEvent, None]:
        """Resolve the human gate for each action that still needs one.

        Actions are resolved one at a time and the decision is recorded on the
        state before the next prompt, so a run that dies partway through a
        batch resumes with the earlier answers intact instead of asking again
        or, worse, dropping them.
        """
        for action in state.actions:
            if action.status is not ActionStatus.PENDING:
                continue

            yield BusEvent.action(
                self.config.agent_id, step=state.step, tool=action.tool, args=action.args
            )

            approval = await self._gate_action(state, action)
            if approval is _DEFERRED:
                return  # parked at APPROVE; this action stays PENDING
            if approval is not None and approval.correction:
                # The human redirected instead of answering. Drop the batch,
                # feed the correction back, and think again.
                await self._inject_human_guidance(
                    state.assistant_message or "{}", approval.correction
                )
                state.actions = []
                state.assistant_message = None
                state.parallel = False
                state.step += 1
                state.phase = Phase.THINK
                # Persisted only once the state reflects the correction. Doing
                # it inside the helper wrote the pre-correction step, leaving a
                # checkpoint one step behind what the run had actually done.
                await self._persist(state)
                return

            action.status = (
                ActionStatus.APPROVED
                if approval is None or approval.approved
                else ActionStatus.REJECTED
            )

        state.phase = Phase.ACT

    # ── ACT ───────────────────────────────────────────────────────────────────

    async def _phase_act(self, state: RunState) -> AsyncGenerator[BusEvent, None]:
        """Run every approved action.

        An action approved and started before a crash is decided on resume by
        its tool's ``on_resume`` (see :meth:`_settle_retry`): by default it runs
        again, with the same idempotency key for tools that accept one.
        ``ActionState.attempts`` records each start so a crash loop is visible.
        """
        for action in state.actions:
            if action.status is ActionStatus.REJECTED:
                if action.observation is None:  # a policy denial already says why
                    action.observation = "Tool rejected by human: no reason given"
                action.status = ActionStatus.EXECUTED

        runnable = [a for a in state.actions if a.status is ActionStatus.APPROVED]
        if not runnable:
            state.phase = Phase.OBSERVE
            return

        gated = any(a.approval_id for a in state.actions)
        if gated:
            await self._persist(state)

        async for event in self._execute_actions(state, runnable):
            yield event

        if gated:
            await self._persist(state)
        if state.parked is not None:
            return  # parked at ACT on a wait; the call settles when the run resumes
        state.phase = Phase.OBSERVE

    async def _execute_actions(
        self, state: RunState, actions: list[ActionState]
    ) -> AsyncGenerator[BusEvent, None]:
        """Execute actions concurrently, bubbling any streaming tool's events.

        Mixed batches are supported: streaming tools push their events through
        the fan-in helper in arrival order while plain awaitables resolve under
        a single gather.
        """
        streaming: list[tuple[ActionState, Any]] = []
        plain_tasks: list[Any] = []

        # A call already started once may have taken effect before the run
        # stopped. Each tool says what that means (``on_resume``); calls it
        # settles are not run again.
        tools: dict[int, Any] = {}
        for action in actions:
            tool = tools[id(action)] = self._tool_for_invocation(action.tool)
            if action.attempts > 0 and not hasattr(tool, "execute_stream"):
                await self._settle_retry(state, action, tool)
        actions = [a for a in actions if a.status is ActionStatus.APPROVED]
        for action in actions:
            action.attempts += 1
        # Recorded before anything runs: a crash from here on resumes knowing
        # these calls were started.
        await self._record(state)

        async def land(action: ActionState, value: Any) -> None:
            action.observation = value
            action.status = ActionStatus.EXECUTED
            await self._record(state)

        waits: list[tuple[ActionState, ParkRun]] = []
        children: list[tuple[ActionState, ChildParked]] = []

        async def run_plain(action: ActionState, tool: Any) -> None:
            try:
                value = await self._execute_tool(
                    action.tool,
                    action.args,
                    tool=tool,
                    idempotency_key=self._call_key(state, action),
                )
            except ParkRun as park:
                waits.append((action, park))
                return
            await land(action, value)

        for action in actions:
            tool = tools[id(action)]
            if tool is not None and hasattr(tool, "execute_stream"):
                self._prepare_delegation(tool)
                # A delegation that started before a crash carries the id of
                # its own run. If that run's state is still live, continue it
                # rather than discarding however many steps it had done.
                resume_state = None
                if action.invocation_id and hasattr(tool, "load_resume_state"):
                    resume_state = await tool.load_resume_state(action.invocation_id)
                streaming.append(
                    (
                        action,
                        _resume_factory(tool, resume_state)
                        if resume_state is not None
                        else _freeze_factory(tool, action.args),
                    )
                )
            else:
                plain_tasks.append(run_plain(action, tool))

        if streaming:
            from harness.streaming import fan_in

            # ``asyncio.gather`` schedules its argument coroutines immediately,
            # so the plain tasks start running on this line — no extra
            # ``create_task`` wrapper needed (and modern ``create_task``
            # rejects gather's Future return value with TypeError).
            plain_future = asyncio.gather(*plain_tasks) if plain_tasks else None
            try:
                async for idx, item in fan_in([factory for _, factory in streaming]):
                    if isinstance(item, BusEvent):
                        # A delegation's run id exists only inside the tool
                        # until it rides out on this event. Recording it is
                        # what makes the sub-agent's checkpoint addressable —
                        # without it that state is written and then orphaned
                        # under a key nobody can name.
                        if item.type is EventType.SUBAGENT_START:
                            captured = item.payload.get("invocation_id")
                            started = streaming[idx][0]
                            if captured and started.invocation_id != captured:
                                started.invocation_id = captured
                                await self._persist(state)
                        yield item
                    elif isinstance(item, ChildParked):
                        children.append((streaming[idx][0], item))  # parks up
                    else:
                        # Streaming tools yield exactly one non-BusEvent
                        # terminal value — the observation the parent records.
                        await land(streaming[idx][0], item)
                if plain_future is not None:
                    await plain_future
            except Exception:
                if plain_future is not None:
                    plain_future.cancel()
                raise
        elif plain_tasks:
            await asyncio.gather(*plain_tasks)

        held = await self._park_on_wait(state, waits, children, land)
        for action in actions:
            if not any(action is h for h in held):
                action.status = ActionStatus.EXECUTED

    async def _park_on_wait(
        self, state: RunState, waits: list, children: list, land: Any
    ) -> list[ActionState]:
        """Turn what this step's calls asked for into a park.

        Held calls (sub-agents that parked, rate-limited calls) park the run and
        stay APPROVED to run again on resume: a child continues from its log, a
        refused call is made again. A wait in the same step is refused.
        Otherwise a wait: the first one parks the run (the rest are refused), and
        its call stays APPROVED until :meth:`_settle_parked` gives it an
        observation. Returns the actions held for the resume.
        """
        limited = [(a, p) for a, p in waits if p.reason == "rate_limited"]
        held = [
            {"action": self._index_of(state, a), "reason": "rate_limited", "until": p.until}
            | {"note": p.note}
            for a, p in limited
        ] + [child_entry(self._index_of(state, a), c) for a, c in children]
        if held and not self._parkable():  # can't happen: a child parks only if we can
            for action, park in limited:
                await land(action, f"Tool error ({action.tool}): {park.note}")
            for action, child in children:
                await land(action, f"Tool error ({action.tool}): sub-agent {child.agent_id} parked")
            held = []
            limited = []
        waits = [(a, p) for a, p in waits if p.reason != "rate_limited"]
        if held:
            for action, _park in waits:
                await land(
                    action,
                    f"Tool error ({action.tool}): can't wait while other calls in this step are held",
                )
            state.parked = combine_held(held)
            return [a for a, _ in limited] + [a for a, _ in children]
        waiting: ActionState | None = None
        for action, park in waits:
            if waiting is None and self._parkable():
                waiting = action
                state.parked = {
                    "reason": "wait",
                    "until": park.until,
                    "event": park.event,
                    "note": park.note,
                    "action": self._index_of(state, action),
                }
            elif waiting is None:
                await land(action, f"Tool error ({action.tool}): this run can't wait here")
            else:
                await land(action, f"Tool error ({action.tool}): one wait per step")
        return [waiting] if waiting is not None else []

    @staticmethod
    def _index_of(state: RunState, action: ActionState) -> int:
        return next(i for i, a in enumerate(state.actions) if a is action)

    def _call_key(self, state: RunState, action: ActionState) -> str:
        """The same key every time this call is attempted, across resumes."""
        index = next(i for i, a in enumerate(state.actions) if a is action)
        return f"{self._ckp_id}:{state.step}:{index}"

    async def _settle_retry(self, state: RunState, action: ActionState, tool: Any) -> None:
        """Decide a call that was started before the run stopped.

        ``on_resume`` on the tool:

        - ``"rerun"`` (default): run it again. Tools with
          ``accepts_idempotency_key`` get the same key as the first attempt.
        - ``"check"``: ``await tool.already_done(key, args)``; a result other than
          ``None`` is taken as the observation and the call is not repeated.
        - ``"ask"``: the approver decides whether to run it again.
        """
        policy = getattr(tool, "on_resume", "rerun")
        key = self._call_key(state, action)
        if policy == "check":
            done = await tool.already_done(key, action.args)
            if done is None:
                return
            action.observation = done
        elif policy == "ask":
            from harness.hitl import ApprovalRequest, ask_approver, request_approval

            req = ApprovalRequest(
                approval_id=str(uuid.uuid4()),
                run_id=self._resume_key,
                agent_id=self.config.agent_id,
                tool=action.tool,
                args=action.args,
                step=state.step,
                timestamp=datetime.now(timezone.utc).isoformat(),
                note="This call may already have run before the run stopped. Run it again?",
            )
            if self._approver is not None:
                answer = await ask_approver(self._approver, req, self._guard)
            else:
                answer = await request_approval(req, self._guard)
            if answer.approved and not answer.correction:
                return
            action.observation = "Not run again after the run stopped: " + (
                answer.correction or "the human declined"
            )
        else:
            return
        action.status = ActionStatus.EXECUTED
        await self._record(state)

    def _tool_for_invocation(self, name: str) -> Any:
        """The tool object this particular call should use.

        Tools that carry per-invocation state advertise it with
        ``clone_for_run`` and get a fresh copy per call. That matters most for
        a batch: two parallel actions naming the same tool would otherwise
        share one object, and for a delegating tool that means both
        delegations drive the *same* nested agent — the second overwrites the
        first's working memory mid-flight and both return the second's answer.

        Everything else is returned as-is. Most tools are stateless, and some
        deliberately hold a shared connection that must not be duplicated.
        """
        tool = self._tools.get(name)
        if tool is None:
            return None
        clone = getattr(tool, "clone_for_run", None)
        return clone() if callable(clone) else tool

    def _prepare_delegation(self, tool: Any) -> None:
        """Wire a sub-agent tool to this agent before it runs."""
        from tools.builtin.subagent import SubAgentTool

        if not isinstance(tool, SubAgentTool):
            return
        tool._agent._subagent_depth = self._subagent_depth + 1
        # Share the parent's guard so the sub-agent's check() enforces the
        # run-level budget and its bubbled TASK_DONE snapshot reflects real
        # token usage. Without this, sub-agents track an empty local guard
        # while the LLM reports tokens to the runtime's guard.
        tool._agent._guard = self._guard
        # Tell the tool who's invoking so its bubbled events carry the actual
        # parent's id in ``parent_agent_id``. Without this the tool defaults to
        # its own sub-agent id, which makes ``agent_id == parent_agent_id`` for
        # the immediate sub — useless to renderers that want indentation.
        tool._invoking_agent_id = self.config.agent_id
        # Parks go up, wakes come down (harness/parking.py): the sub-agent parks
        # into this run, and gets what woke this one, and the approval answers.
        child = tool._agent
        child._parent = self
        child._wake = self._down_wake
        child._decisions = self._decisions
        if (
            child._checkpoint_store is None
            and self._parkable()
            and supports_log(self._checkpoint_store)
        ):
            child._checkpoint_store = self._checkpoint_store  # so it can park and resume

    # ── OBSERVE ───────────────────────────────────────────────────────────────

    async def _phase_observe(self, state: RunState) -> AsyncGenerator[BusEvent, None]:
        """Record what the tools returned, then advance to the next step."""
        combined: list[dict] = []
        image_blocks: list[tuple[str, Any]] = []
        observation_events: list[BusEvent] = []

        for i, action in enumerate(state.actions):
            obs = action.observation
            is_img = _is_image_block(obs)
            obs_raw = "[image]" if is_img else str(obs)
            obs_display = obs_raw if is_img else obs_raw[:500]
            self._tracer.log(
                "action",
                self.config.agent_id,
                {
                    "step": state.step,
                    "tool": action.tool,
                    "args": action.args,
                    "observation": obs_display,
                },
            )
            observation_events.append(
                BusEvent.observation(
                    self.config.agent_id,
                    step=state.step,
                    tool=action.tool,
                    observation=obs_raw if state.parallel else obs_display,
                )
            )
            combined.append({"tool": action.tool, "result": obs_raw})
            if is_img:
                image_blocks.append((action.tool, obs))
            if obs and not isinstance(obs, str) and not is_img:
                key = (
                    f"step_{state.step}_{i}_{action.tool}"
                    if state.parallel
                    else f"step_{state.step}_{action.tool}"
                )
                fire(
                    self._memory.write_working_fact(
                        run_id=state.run_id,
                        agent_id=self.config.agent_id,
                        key=key,
                        value=obs,
                    )
                )

        message = state.assistant_message or "{}"
        if state.parallel:
            await self._record_parallel_observations(message, combined, image_blocks)
        elif state.actions:
            action = state.actions[0]
            await self._record_tool_observation(message, action.tool, action.observation)

        gated = any(a.approval_id for a in state.actions)
        state.step += 1
        state.actions = []
        state.assistant_message = None
        state.parallel = False
        state.phase = Phase.THINK
        if gated:
            await self._persist(state)

        for event in observation_events:
            yield event

    # ── Think ─────────────────────────────────────────────────────────────────

    async def _think_stream(self) -> AsyncGenerator[BusEvent, None]:
        """
        Streaming think: if the LLM client has `stream_complete`, forwards
        TOKEN events as text arrives, then parses the accumulated response
        into the action JSON and yields it as a THOUGHT event. Otherwise
        falls back to one `complete` call.
        """
        # Working memory stores the system prompt as a role="system"
        # entry for uniform summarisation + token accounting; split it
        # back out here so Anthropic's top-level ``system=`` contract is
        # honoured. OpenAI's adapter re-injects it inline when needed.
        # See ``_split_system`` docstring for the full rationale.
        system_text, messages = _split_system(self._working_memory.get_messages())

        # The ReAct loop should call the LLM only after a user task or
        # user observation. If working memory ends with an assistant
        # message, log the invalid shape, but do not fabricate a user
        # turn. Synthetic cues such as "Continue." hide the missing
        # observation and can make the model continue from the wrong
        # state.
        if messages and messages[-1].get("role") == "assistant":
            logger.warning(
                "Agent %s: messages end with assistant before LLM call; "
                "leaving messages unchanged. role_sequence=%r",
                self.config.agent_id,
                [m.get("role") for m in messages],
            )

        accumulated = ""
        before_usage = self._working_memory.context_usage()
        before_summarizations = self._working_memory.summarization_count

        yield BusEvent(
            type=EventType.CONTEXT,
            agent_id=self.config.agent_id,
            payload=before_usage,
        )

        # Tag ReAct spending so it shows up in BudgetGuard.breakdown alongside
        # classifier/router/planner/synthesizer. Per-agent attribution makes
        # multi-agent demos surface which specialist agent actually drove the
        # bulk of token usage.
        react_source = f"agent:{self.config.agent_id}"
        try:
            if hasattr(self._llm, "stream_complete"):
                # Pass response_format on the streaming path too — without it,
                # OpenAI's JSON mode is off and the model can drift into
                # prose, which then fails _parse_action_json. Adapters that
                # don't take the kwarg (older custom stubs) get it via
                # ``**kwargs`` and ignore it.
                async for token in self._llm.stream_complete(
                    system=system_text,
                    messages=messages,
                    source=react_source,
                    response_format={"type": "json_object"},
                    **self._reasoning_options(),
                ):
                    accumulated += token
                    if self.config.stream_tokens:
                        yield BusEvent.token_event(self.config.agent_id, token=token)
                response = _normalize_response(accumulated)
                if response is None:
                    response = await self._retry_complete_after_bad_stream(
                        system_text=system_text,
                        messages=messages,
                        react_source=react_source,
                        accumulated=accumulated,
                    )
            else:
                raw = await self._llm.complete(
                    system=system_text,
                    messages=messages,
                    response_format={"type": "json_object"},
                    source=react_source,
                    **self._reasoning_options(),
                )
                response = _normalize_response(raw)
                if response is None:
                    logger.warning(
                        "Agent %s got unparseable response: %r",
                        self.config.agent_id,
                        raw,
                    )
                    self._last_think_error = f"Unparseable response: {str(raw)[:300]}"
        except Exception as e:
            logger.error("Agent %s think failed: %s", self.config.agent_id, e)
            response = None
            self._last_think_error = str(e)
            self._last_think_exc = e
        else:
            self._last_think_exc = None
            if response is not None:
                self._last_think_error = None

        after_usage = self._working_memory.context_usage()
        if self._working_memory.summarization_count > before_summarizations:
            yield BusEvent.memory(
                self.config.agent_id,
                before=before_usage,
                after=after_usage,
                summarizations=self._working_memory.summarization_count,
            )
        llm_usage = getattr(self._llm, "last_usage", None) or {}
        if llm_usage or after_usage != before_usage:
            yield BusEvent.context_usage(
                self.config.agent_id,
                usage=after_usage,
                tokens_in=llm_usage.get("tokens_in"),
                tokens_out=llm_usage.get("tokens_out"),
                cache_read_tokens=llm_usage.get("cache_read_tokens"),
                cache_creation_tokens=llm_usage.get("cache_creation_tokens"),
            )

        yield BusEvent.thought(self.config.agent_id, response=response)

    async def _retry_complete_after_bad_stream(
        self,
        *,
        system_text: str | None,
        messages: list[dict],
        react_source: str,
        accumulated: str,
    ) -> dict | None:
        """Retry once non-streaming when streamed JSON is truncated/malformed."""
        logger.warning(
            "Agent %s stream got unparseable response, retrying non-streaming: %r",
            self.config.agent_id,
            accumulated[:300],
        )
        try:
            raw = await self._llm.complete(
                system=system_text,
                messages=[
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "Your previous reply was not the JSON object asked for "
                            "(incomplete, or written as tool-call markup). Reply with one "
                            "complete JSON object only, no XML or <invoke> tags: "
                            '{"thought": ..., "action": ..., "args": {...}}, or '
                            '{"thought": ..., "actions": [{"tool": ..., "args": {...}}]} '
                            "for parallel calls. Keep `thought` under 25 words."
                        ),
                    },
                ],
                response_format={"type": "json_object"},
                source=react_source,
                **self._reasoning_options(),
            )
            response = _normalize_response(raw)
        except Exception as e:
            logger.error("Agent %s retry after bad stream failed: %s", self.config.agent_id, e)
            response = None
            self._last_think_error = str(e)
        else:
            if response is None:
                self._last_think_error = f"Unparseable stream response: {accumulated[:300]}"
        return response

    def _reasoning_options(self) -> dict[str, ReasoningEffort]:
        if self.config.reasoning_effort is None:
            return {}
        return {"reasoning_effort": self.config.reasoning_effort}

    async def _record_tool_observation(
        self,
        assistant_message: str,
        tool_name: str,
        observation: Any,
    ) -> None:
        """Record one ReAct action and its observation in working memory.

        Takes the already-serialized assistant message rather than the parsed
        response dict, so the bytes written here are the same bytes a
        checkpoint holds. Re-serializing a dict that has been through a JSON
        round-trip can reorder keys, which changes the prompt prefix and
        silently costs a provider-side cache hit on a resumed run.
        """
        await self._working_memory.append("assistant", assistant_message)
        if _is_image_block(observation):
            await self._working_memory.append(
                "user",
                [
                    {"type": "text", "text": f"Observation ({tool_name}):"},
                    observation,
                ],
            )
            return
        obs_text = (
            json.dumps(observation, default=str)
            if not isinstance(observation, str)
            else observation
        )
        obs_text = _format_model_observation(
            obs_text,
            max_chars=self.config.max_observation_chars,
        )
        await self._working_memory.append("user", f"Observation: {obs_text}")

    async def _record_parallel_observations(
        self,
        assistant_message: str,
        combined: list[dict],
        image_blocks: list[tuple[str, Any]],
    ) -> None:
        """Record one parallel ReAct action batch and its observations.

        See :meth:`_record_tool_observation` on why this takes the serialized
        message rather than the response dict.
        """
        await self._working_memory.append("assistant", assistant_message)
        if image_blocks:
            content: list = [
                {
                    "type": "text",
                    "text": "Observations:\n"
                    + _format_model_observation(
                        json.dumps(combined, default=str),
                        max_chars=self.config.max_observation_chars,
                    ),
                }
            ]
            for tool_name_img, img_block in image_blocks:
                content.append({"type": "text", "text": f"\nImage from {tool_name_img}:"})
                content.append(img_block)
            await self._working_memory.append("user", content)
            return
        await self._working_memory.append(
            "user",
            "Observations:\n"
            + _format_model_observation(
                json.dumps(combined, default=str),
                max_chars=self.config.max_observation_chars,
            ),
        )

    # ── Tool Execution ────────────────────────────────────────────────────────

    async def _execute_tool(
        self, name: str, args: dict, *, tool: Any = None, idempotency_key: str | None = None
    ) -> Any:
        """Run one tool call.

        ``tool`` lets the caller pass an instance already resolved for this
        invocation (see :meth:`_tool_for_invocation`); without it the shared
        registered instance is used, which is correct for stateless tools.

        A tool with ``accepts_idempotency_key = True`` also receives
        ``idempotency_key``: the same value on every attempt of this call,
        including after a resume, so it (or the API behind it) can drop repeats.
        """
        if tool is None:
            tool = self._tools.get(name)
        if tool is None:
            return (
                f"Error: tool '{name}' not available. Available tools: {list(self._tools.keys())}"
            )

        # Per-run memoization, gated by both agent opt-in AND tool consent.
        # Tools that have side effects or time-dependent output can veto
        # caching by setting ``cacheable = False`` on the instance. Errors
        # are NOT cached — a transient failure should not poison the rest
        # of the run.
        cache_key: tuple[str, str] | None = None
        if self._tool_cache is not None and getattr(tool, "cacheable", True) is True:
            try:
                cache_key = (name, json.dumps(args, sort_keys=True, default=str))
            except (TypeError, ValueError):
                cache_key = None  # un-serialisable args — silently skip
            if cache_key is not None and cache_key in self._tool_cache:
                return self._tool_cache[cache_key]

        try:
            if idempotency_key and getattr(tool, "accepts_idempotency_key", False) is True:
                result = await tool.execute(**args, idempotency_key=idempotency_key)
            else:
                result = await tool.execute(**args)
        except ParkRun:
            raise  # not a failure: the run parks (harness.parking)
        except Exception as e:
            if self.config.park_on_rate_limit and rate_limited(e) and self._parkable():
                # Refused, so it didn't run: park, and make the call again on wake.
                raise park_for(e, self.config.rate_limit_backoff_seconds) from e
            logger.error("Tool %s failed: %s", name, e)
            return f"Tool error ({name}): {e}"

        if cache_key is not None and self._tool_cache is not None:
            self._tool_cache[cache_key] = result
        return result

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _error_result(self, reason: str, steps: int) -> dict:
        return {
            "agent_id": self.config.agent_id,
            "answer": "",
            "confidence": 0.0,
            "steps": steps,
            "error": reason,
            "metadata": {},
        }

    async def _gate_action(self, state: RunState, action: ActionState):
        """
        Run the HITL approval gate for one action.

        Returns ApprovalResponse if the action is gated, None if not.

        Durability is deliberately *not* a precondition for gating. This used
        to skip the prompt entirely when no checkpoint store was configured,
        which meant a tool the operator had explicitly listed in
        ``hitl_tools`` ran unsupervised. An approval gate must fail closed:
        with no store we still prompt, we just cannot offer crash-resume.
        """
        from harness.hitl import (
            ApprovalRequest,
            ApprovalResponse,
            ask_approver,
            is_allowed,
            remember_allow,
            request_approval,
        )

        # A tool may decide per call (ExecutorTool with command rules): deny refuses
        # without asking anyone, ask prompts even when the tool isn't in hitl_tools.
        decided = _tool_decision(self._tools.get(action.tool), action.args)
        if decided is not None and decided[0] == "deny":
            action.observation = f"Denied by policy: {decided[1]}"
            return ApprovalResponse(approval_id=action.approval_id or "", approved=False)
        policy_asks = decided is not None and decided[0] == "ask"
        if action.tool not in self.config.hitl_tools and not policy_asks:
            return None

        if is_allowed(action.tool, action.args):
            return None  # fast-path: human already allowed this tool/prefix

        action.approval_id = action.approval_id or str(uuid.uuid4())
        # Persist the whole state — every action, with the decisions already
        # made — *before* blocking on the human. A crash at this prompt used
        # to resume knowing about only the last action gated, silently
        # dropping the rest of the batch.
        await self._persist(state)

        req = ApprovalRequest(
            approval_id=action.approval_id,
            run_id=self._resume_key,  # standalone: ckp_id; orchestrated: outer run_id
            agent_id=self.config.agent_id,
            tool=action.tool,
            args=action.args,
            step=state.step,
            timestamp=datetime.now(timezone.utc).isoformat(),
            resume_hint=self._hitl_resume_hint if not self._checkpoint_resume_enabled else None,
            note=f"policy asks: {decided[1]}" if policy_asks else None,
        )
        decision = self._decisions.pop(action.approval_id, None)
        if decision is not None:  # answered while the run was parked
            remember_allow(req, decision)
            return decision
        if self._approver is not None:
            try:
                return await ask_approver(self._approver, req, self._guard)
            except ApprovalDeferred:
                if not self._parkable():
                    logger.warning(
                        "approval for %s deferred in a nested run, which can't park; rejecting",
                        action.tool,
                    )
                    action.observation = (
                        "Rejected: the approval was deferred, and this run can't wait for it"
                    )
                    return ApprovalResponse(approval_id=action.approval_id, approved=False)
                state.parked = {"reason": "approval", "approval": dataclasses.asdict(req)}
                return _DEFERRED
        return await request_approval(req, self._guard)

    async def _inject_human_guidance(self, assistant_message: str, correction: str) -> None:
        """Record a human correction in working memory.

        The caller persists, once the rest of the state reflects the
        correction — this used to write the checkpoint itself, at the step the
        run was leaving rather than the one it was entering.
        """
        await self._working_memory.append("assistant", assistant_message)
        await self._working_memory.append("user", f"Human guidance: {correction}")

    async def _clear_checkpoint(self, run_id: str) -> None:
        if self._checkpoint_store and not (self._log is not None and self.config.keep_history):
            await self._checkpoint_store.delete(self._ckp_id)


# Returned by _gate_action when the approver deferred: the run parks at APPROVE.
_DEFERRED: Any = object()


def _without_memory(state: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in state.items() if k != "memory"}


def parked_result(agent_id: str, payload: dict) -> dict:
    """What ``run`` / ``resume_agent`` return for a run that parked."""
    return {
        "agent_id": agent_id,
        "answer": "",
        "ckp_id": payload.get("ckp_id"),
        "parked": payload.get("parked"),
    }


def _wake_observation(parked: dict, wake: dict | None) -> Any:
    """What a wait call returns when its run resumes."""
    if wake is not None and "event" in wake:
        payload = wake.get("payload")
        if payload is None:
            return f"Event '{wake.get('event')}' arrived."
        return payload if isinstance(payload, str | dict | list) else str(payload)
    until = parked.get("until")
    woke_at = (wake or {}).get("at")  # wake_due's clock, when it woke the run
    now = (
        datetime.fromtimestamp(woke_at, timezone.utc)
        if isinstance(woke_at, int | float)
        else datetime.now(timezone.utc)
    )
    if isinstance(until, int | float):
        due = datetime.fromtimestamp(until, timezone.utc)
        if due <= now:
            return f"Waited until {due.isoformat(timespec='seconds')}; it is now {now.isoformat(timespec='seconds')}."
        return f"Resumed early, at {now.isoformat(timespec='seconds')}, before {due.isoformat(timespec='seconds')}."
    return f"Resumed at {now.isoformat(timespec='seconds')} without the event arriving."


def _tool_decision(tool: Any, args: dict) -> tuple[str, str] | None:
    """A tool's own allow / ask / deny for this call (``tool.decide(args)``), or None for
    tools without one. A decide that fails asks a human rather than letting the call by."""
    decide = getattr(tool, "decide", None)
    if not callable(decide):
        return None
    try:
        return decide(args)
    except Exception as e:  # noqa: BLE001 - any failure here must not skip the gate
        logger.warning("tool %r failed to decide on a call: %s", getattr(tool, "name", tool), e)
        return "ask", f"the tool's policy check failed: {e}"


# ── LLM call shaping (module-level for testability) ──────────────────────────


def _split_system(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """Pull system-role entries out of a messages list and join them.

    Returns ``(system_text, non_system_messages)``. ``system_text`` is the
    concatenation of every ``role == "system"`` entry's ``content``
    (joined with a blank line) or ``None`` when no system entries are
    present.

    Why this exists
    ---------------
    ``BaseAgent`` keeps the system prompt inside ``WorkingMemory`` (as a
    pinned ``role="system"`` entry) so summarisation, token accounting,
    and checkpoint serialisation treat it uniformly with every other
    message. But the two LLM adapter contracts diverge at the wire:

    - **OpenAI** accepts ``role="system"`` entries *inside* the messages
      array — passing ``system=None`` + an inline system entry works.
    - **Anthropic** requires the system prompt as a *top-level* ``system=``
      parameter and ``_build_messages`` silently drops any
      ``role="system"`` entries in the messages list. Passing
      ``system=None`` + an inline system entry causes the entire system
      prompt to be discarded — the model sees only the user turn.

    Splitting at the call boundary picks up any system entries (including
    those that arrived via ``prior_messages`` priors, not just the one
    BaseAgent appended itself), produces one joined system string, and
    leaves the rest as a clean user/assistant transcript. Both adapter
    contracts are then satisfied identically.
    """
    system_parts: list[str] = []
    rest: list[dict] = []
    for m in messages:
        if m.get("role") == "system":
            content = m.get("content", "")
            if isinstance(content, str) and content:
                system_parts.append(content)
            continue
        rest.append(m)
    system_text = "\n\n".join(system_parts) if system_parts else None
    return system_text, rest


# ── Tool observation shaping ─────────────────────────────────────────────────


def _format_model_observation(text: str, *, max_chars: int) -> str:
    """Return the observation text appended to WorkingMemory.

    The raw tool result is still emitted on the event stream before this
    method is involved. This cap only protects the *next* LLM call from
    oversized observations.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return json.dumps(
        {
            "truncated": True,
            "original_chars": len(text),
            "shown_chars": max_chars,
            "omitted_chars": omitted,
            "content": text[:max_chars],
            "note": "Tool observation was capped before the next LLM call.",
        },
        ensure_ascii=False,
    )


# ── Response normalization (module-level for testability) ────────────────────


def _normalize_response(response: Any) -> dict | None:
    if isinstance(response, dict) and "text" not in response:
        return response if _is_valid_react_response(response) else None
    if isinstance(response, dict) and "text" in response:
        text = response["text"].strip()
    elif isinstance(response, str):
        text = response.strip()
    else:
        text = str(response).strip()
    parsed = _parse_action_json(text)
    if _is_valid_react_response(parsed):
        return parsed
    return _salvage_tool_calls(text)


def _salvage_tool_calls(text: str) -> dict | None:
    """Recover tool calls written outside the ReAct object.

    Claude models sometimes slip into tool-call markup and put the calls in it:
    ``<invoke:search><parameter name="actions">[{"tool": "search", "args": {...}}]``.
    The calls are right; only the wrapper is wrong. A list of ``{"tool", "args"}``
    becomes ``actions`` and a lone one becomes ``action``. Unknown tool names are
    caught when they run, like any other call. A list cut off mid-way (a truncated
    stream) is not salvaged in part: the caller retries instead.
    """
    decoder = json.JSONDecoder()
    broken_list = False
    pos = 0
    while True:
        starts = [i for i in (text.find("[", pos), text.find("{", pos)) if i >= 0]
        if not starts:
            return None
        start = min(starts)
        pos = start + 1
        try:
            obj, _ = decoder.raw_decode(text, start)
        except (json.JSONDecodeError, ValueError):
            broken_list = broken_list or text[start] == "["
            continue
        if isinstance(obj, list) and obj and all(_is_tool_call(c) for c in obj):
            actions = [{"tool": c["tool"], "args": c.get("args") or {}} for c in obj]
            logger.info("Recovered %d tool call(s) written outside the ReAct JSON", len(actions))
            return {"thought": "", "actions": actions}
        if not broken_list and _is_tool_call(obj):
            logger.info("Recovered a tool call written outside the ReAct JSON")
            return {"thought": "", "action": obj["tool"], "args": obj.get("args") or {}}
        # anything else: keep scanning, which also looks inside it (a wrapper around the list)


def _is_tool_call(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("tool"), str)
        and bool(obj["tool"].strip())
        and isinstance(obj.get("args", {}), dict)
        and not {"action", "actions"} & obj.keys()
    )


def _is_valid_react_response(response: Any) -> bool:
    if not isinstance(response, dict):
        return False
    action = response.get("action")
    if isinstance(action, str) and action.strip():
        return True
    actions = response.get("actions")
    if isinstance(actions, list) and actions:
        return all(
            isinstance(item, dict)
            and isinstance(item.get("tool"), str)
            and bool(item.get("tool", "").strip())
            for item in actions
        )
    return False


def _is_image_block(obs: Any) -> bool:
    """True when a tool observation is an OpenAI-style image content block."""
    return isinstance(obs, dict) and obs.get("type") in ("image_url", "image")


def _parse_action_json(text: str) -> dict | None:
    """Extract and parse the first parseable JSON object in text.

    Scans forward through every '{' so that a malformed preamble (e.g. a
    thought with an unescaped newline) doesn't block the valid action object
    that follows it.
    """
    text = text.strip()
    if not text:
        return None

    decoder = json.JSONDecoder()
    pos = 0
    while (start := text.find("{", pos)) >= 0:
        try:
            obj, _ = decoder.raw_decode(text, start)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
        pos = start + 1

    return None
