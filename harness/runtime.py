"""
harness/runtime.py — AgentRuntime: single entry point for all agent runs.

harness/tracer.py   — Tracer: records every event in the run.
harness/guardrails.py — BudgetGuard: cost, depth, time limits.
harness/registry.py — AgentRegistry + ToolRegistry.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from harness.utils import parse_llm_json
from orchestrator.planner import Plan

if TYPE_CHECKING:
    from harness.events import BusEvent

logger = logging.getLogger(__name__)

# ── Router prompt ─────────────────────────────────────────────────────────────
# Deliberately minimal — one cheap LLM call, no decomposition.

_ROUTER_SYSTEM = """
You are a routing agent. Select the single best agent to handle the goal.

Available agents:
{agent_descriptions}

Return JSON only:
{{
  "agent_id": "<agent_id from the list above>",
  "rationale": "<one sentence explaining why>"
}}
"""

# ── Complexity classifier prompt ───────────────────────────────────────────────
# One cheap LLM call. Decides whether the goal needs sub-task decomposition.

_CLASSIFIER_SYSTEM = """
You are a task complexity classifier.

Available agents:
{agent_descriptions}

Classify the goal as "simple" or "complex":

  simple  — one agent can handle the goal end-to-end in a single focused run.
            It may call multiple tools, but the steps are naturally sequential
            and don't benefit from splitting into separate subtasks.

  complex — the goal benefits from decomposition: either it needs multiple
            specialist agents working in parallel, or it has distinct phases
            where later steps depend on the structured output of earlier ones
            (e.g. discover → analyse → report).

Return JSON only:
{{
  "complexity": "simple" | "complex",
  "rationale": "<one sentence>"
}}
"""

# ══════════════════════════════════════════════════════════════════════════════
# Tracer
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class TraceEvent:
    event_type: str  # thought | action | task_result | plan | replan | synthesis
    agent_id: str
    payload: Any
    timestamp: float = field(default_factory=time.time)


class Tracer:
    """
    Records every event during a run.

    Hooks: attach side-channel exporters (e.g. OTEL) via add_hook().
    Each hook must implement on_event(event_type, agent_id, payload)
    and optionally on_start_run(run_id, goal) / on_end_run().
    """

    def __init__(self) -> None:
        self._events: list[TraceEvent] = []
        self._hooks: list = []

    def add_hook(self, hook) -> None:
        """Attach an exporter hook (e.g. OTELHook)."""
        self._hooks.append(hook)

    def log(self, event_type: str, agent_id: str, payload: Any) -> None:
        self._events.append(TraceEvent(event_type, agent_id, payload))
        for hook in self._hooks:
            hook.on_event(event_type, agent_id, payload)

    def start_run(self, run_id: str, goal: str) -> None:
        """Signal run start to hooks (e.g. for OTEL root span)."""
        for hook in self._hooks:
            if hasattr(hook, "on_start_run"):
                hook.on_start_run(run_id, goal)

    def end_run(self) -> None:
        """Signal run end to hooks (e.g. to close OTEL root span)."""
        for hook in self._hooks:
            if hasattr(hook, "on_end_run"):
                hook.on_end_run()

    def dump(self) -> list[dict]:
        result = []
        for e in self._events:
            result.append(
                {
                    "event_type": e.event_type,
                    "agent_id": e.agent_id,
                    "payload": e.payload,
                    "timestamp": e.timestamp,
                }
            )
        return result

    def get_agent_trace(self, agent_id: str) -> list[dict]:
        return [
            {"event_type": e.event_type, "payload": e.payload}
            for e in self._events
            if e.agent_id == agent_id
        ]

    def print_trace(self, truncate: int = 300) -> None:
        import json

        for e in self._events:
            payload_str = json.dumps(e.payload, default=str)
            if len(payload_str) > truncate:
                payload_str = payload_str[:truncate] + "…"
            print(f"[{e.event_type.upper():15}] {e.agent_id:20} {payload_str}")


# ══════════════════════════════════════════════════════════════════════════════
# Guardrails
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class GuardrailConfig:
    max_total_cost_usd: float = 2.0
    max_wall_time_seconds: int = 180
    # Token caps default to None (unlimited) so existing callers see no
    # behaviour change. Subscription-auth adapters (claude-code, codex)
    # finally have an enforceable dimension here — no pricing required.
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_replan_count: int = 2  # forwarded to EvalConfig
    confidence_threshold: float = 0.6  # forwarded to EvalConfig


class BudgetGuard:
    """
    Hard budget limits enforced on every check() call.
    Call check() at the start of each ReAct step and each orchestration loop.

    suspend() / resume() pause the wall-time clock (e.g. during HITL waits)
    so human think-time is not counted against the agent's time budget.

    Per-call-site attribution
    -------------------------
    `add_cost` / `add_tokens` accept an optional ``source`` tag (e.g.
    ``"classifier"``, ``"planner"``). When supplied, the value also lands
    in ``breakdown[source]`` alongside the running totals. Untagged spending
    contributes to totals only — useful for the BaseAgent ReAct loop, which
    isn't a single call site.
    """

    def __init__(self, config: GuardrailConfig) -> None:
        self.config = config
        self._cost: float = 0.0
        self._tokens_in: int = 0
        self._tokens_out: int = 0
        self._breakdown: dict[str, dict[str, float]] = {}
        self._start: float = time.time()
        self._suspended_seconds: float = 0.0
        self._suspend_at: float | None = None

    def add_cost(self, usd: float, *, source: str | None = None) -> None:
        self._cost += usd
        if source:
            self._attribute(source)["cost_usd"] += usd

    def add_tokens(
        self,
        tokens_in: int,
        tokens_out: int,
        *,
        source: str | None = None,
    ) -> None:
        self._tokens_in += int(tokens_in)
        self._tokens_out += int(tokens_out)
        if source:
            slot = self._attribute(source)
            slot["tokens_in"] += int(tokens_in)
            slot["tokens_out"] += int(tokens_out)

    def _attribute(self, source: str) -> dict[str, float]:
        return self._breakdown.setdefault(
            source, {"cost_usd": 0.0, "tokens_in": 0, "tokens_out": 0}
        )

    def suspend(self) -> None:
        """Pause the wall-time clock. Safe to call multiple times; only the first has effect."""
        if self._suspend_at is None:
            self._suspend_at = time.time()

    def resume(self) -> None:
        """Resume the wall-time clock after a suspend()."""
        if self._suspend_at is not None:
            self._suspended_seconds += time.time() - self._suspend_at
            self._suspend_at = None

    def check(self) -> None:
        elapsed = time.time() - self._start - self._suspended_seconds
        if self._cost > self.config.max_total_cost_usd:
            raise RuntimeError(
                f"Cost budget exceeded: ${self._cost:.4f} > ${self.config.max_total_cost_usd}"
            )
        if elapsed > self.config.max_wall_time_seconds:
            raise RuntimeError(
                f"Time budget exceeded: {elapsed:.1f}s > {self.config.max_wall_time_seconds}s"
            )
        if (
            self.config.max_input_tokens is not None
            and self._tokens_in > self.config.max_input_tokens
        ):
            raise RuntimeError(
                f"Input token budget exceeded: {self._tokens_in} > {self.config.max_input_tokens}"
            )
        if (
            self.config.max_output_tokens is not None
            and self._tokens_out > self.config.max_output_tokens
        ):
            raise RuntimeError(
                f"Output token budget exceeded: {self._tokens_out} > {self.config.max_output_tokens}"
            )

    @property
    def elapsed(self) -> float:
        return time.time() - self._start - self._suspended_seconds

    @property
    def cost(self) -> float:
        return self._cost

    @property
    def tokens_in(self) -> int:
        return self._tokens_in

    @property
    def tokens_out(self) -> int:
        return self._tokens_out

    @property
    def breakdown(self) -> dict[str, dict[str, float]]:
        """Read-only snapshot of per-source spending.

        Returned as a fresh dict-of-dicts so callers can mutate it freely
        without poisoning the guard's internal state.
        """
        return {source: dict(values) for source, values in self._breakdown.items()}

    def snapshot(self) -> dict[str, Any]:
        """Serialisable view of the guard's state — attached to terminal
        events so streaming consumers can read totals + breakdown without
        ever holding a reference to the guard itself.

        Shape::

            {
                "cost_usd": float,
                "elapsed_seconds": float,
                "tokens_in": int,
                "tokens_out": int,
                "breakdown": {slot: {cost_usd, tokens_in, tokens_out}, ...},
            }
        """
        return {
            "cost_usd": self._cost,
            "elapsed_seconds": self.elapsed,
            "tokens_in": self._tokens_in,
            "tokens_out": self._tokens_out,
            "breakdown": self.breakdown,
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Adopt spending recorded by an earlier run of the same work.

        The inverse of :meth:`snapshot`, for resuming a checkpointed run.
        Without it a resumed run silently starts a fresh budget, so a task
        that crashed after burning $4 of a $5 allowance resumes with the
        whole $5 available again.

        Elapsed time is restored by back-dating ``_start``; the interval the
        process was dead is *not* counted, exactly as a ``suspend()`` window
        is not counted. Wall-time budgets here bound how long the agent
        works, not how long the wall clock ran.

        Caller beware — restoring a budget onto a run that *failed because of
        that budget* re-raises at the same point and makes resume a no-op
        loop. Resume paths must skip the restore (or require a raised
        ``GuardrailConfig``) when the run's recorded failure was the budget.
        """
        self._cost = float(snapshot.get("cost_usd", 0.0))
        self._tokens_in = int(snapshot.get("tokens_in", 0))
        self._tokens_out = int(snapshot.get("tokens_out", 0))
        self._breakdown = {
            source: dict(values) for source, values in (snapshot.get("breakdown") or {}).items()
        }
        self._start = time.time() - float(snapshot.get("elapsed_seconds", 0.0))
        self._suspended_seconds = 0.0
        self._suspend_at = None


# ══════════════════════════════════════════════════════════════════════════════
# Registry
# ══════════════════════════════════════════════════════════════════════════════


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Any] = {}

    def register(self, tool: Any) -> ToolRegistry:
        self._tools[tool.name] = tool
        return self

    def get(self, name: str) -> Any:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not registered. Available: {list(self._tools)}")
        return self._tools[name]

    def get_subset(self, names: list[str]) -> dict[str, Any]:
        return {n: self.get(n) for n in names}

    def all_names(self) -> list[str]:
        return list(self._tools.keys())


class AgentRegistry:
    def __init__(self) -> None:
        from agents.base import AgentConfig

        self._configs: dict[str, AgentConfig] = {}

    def register(self, config: Any) -> AgentRegistry:
        self._configs[config.agent_id] = config
        return self

    def get(self, agent_id: str) -> Any:
        if agent_id not in self._configs:
            raise KeyError(f"Agent '{agent_id}' not registered")
        return self._configs[agent_id]

    def all_ids(self) -> list[str]:
        return list(self._configs.keys())


# ══════════════════════════════════════════════════════════════════════════════
# AgentRuntime — single entry point
# ══════════════════════════════════════════════════════════════════════════════


def _parked(event: Any) -> dict:
    from agents.base import parked_result

    return parked_result(event.agent_id, event.payload)


async def _collect(stream: AsyncIterator[Any]) -> dict:
    """Drain a root run's events into its result: the answer, an error, or parked."""
    from harness.events import EventType

    result: dict = {}
    async for event in stream:
        if event.parent_agent_id:
            continue
        if event.type in (EventType.TASK_DONE, EventType.DONE):
            result = event.payload
        elif event.type == EventType.ERROR:
            result = {"answer": "", "confidence": 0.0, "error": event.error}
        elif event.type == EventType.PARKED:
            result = _parked(event)
    return result


class AgentRuntime:
    """
    Wire up once. Run any goal — streaming or blocking.

    Usage (blocking):
        runtime = AgentRuntime(agent_registry=..., tool_registry=...,
                               memory=..., llm=...)
        result = await runtime.run("investigate worker-07")

    Usage (streaming):
        async for event in runtime.run_stream("investigate worker-07"):
            if event.type == EventType.TOKEN:
                print(event.token, end="", flush=True)
            elif event.type == EventType.DONE:
                print(event.payload["answer"])

    Both paths execute the same code; `run()` is just a drain over `run_stream()`.

    To add a new domain:
        1. Register new tools: tool_registry.register(MyTool())
        2. Register new agents: agent_registry.register(AgentConfig(...))
        3. runtime.run("new domain goal") — orchestrator handles the rest
    """

    def __init__(
        self,
        agent_registry: AgentRegistry,
        tool_registry: ToolRegistry,
        memory: Any,  # MemoryManager
        llm: Any,
        guardrail_config: GuardrailConfig | None = None,
        enable_otel: bool = False,
        annotation_store: Any | None = None,  # InMemoryAnnotationStore or compatible
        checkpoint_store: Any | None = None,  # FileCheckpointStore / RedisCheckpointStore
        steering_source_factory: Any | None = None,  # passed to each spawned BaseAgent
        # Asks a human to approve a gated tool call (``AgentConfig.hitl_tools``):
        # ``async (ApprovalRequest) -> ApprovalResponse``. None → the terminal
        # prompt. Set it when there is no terminal: a web page, a chat app.
        approver: Any | None = None,
        # ── Optional per-call-site LLM overrides ──────────────────────────────
        # Each defaults to ``llm`` when unset. The dispatch classifier and the
        # single-agent router both see only the goal + agent descriptions
        # (~300 tokens) and emit a one-token decision — they're the natural
        # candidates for a cheaper model. The planner and synthesiser produce
        # structured DAGs and final answers and should usually stay on the
        # main model. See README "Smart routing + fallback" for the pattern.
        classifier_llm: Any | None = None,
        router_llm: Any | None = None,
        planner_llm: Any | None = None,
        synthesizer_llm: Any | None = None,
        # ── Parked runs (harness/parking.py) ──────────────────────────────────
        # A run that parks with a wake time this close is held in place: the
        # call that started it waits and continues (0: never hold).
        hold_parked_seconds: float = 300.0,
        # Start a waker for longer waits, and for runs a stopped process left
        # parked, when the first run parks or finds parked runs. No cron needed.
        auto_wake: bool = True,
        # Where a run the waker resumed delivers its result: ``(ckp_id, result)``.
        on_done: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        self._agent_registry = agent_registry
        self._tool_registry = tool_registry
        self._memory = memory
        self._llm = llm
        self._classifier_llm = classifier_llm or llm
        self._router_llm = router_llm or llm
        self._planner_llm = planner_llm or llm
        self._synthesizer_llm = synthesizer_llm or llm
        # ``set_budget`` should reach every distinct LLM instance — if the
        # user injected the same wrapper into multiple slots, dedupe by
        # object identity so we don't call it N times.
        self._budget_targets: list[Any] = []
        for candidate in (llm, classifier_llm, router_llm, planner_llm, synthesizer_llm):
            if candidate is None:
                continue
            if any(candidate is existing for existing in self._budget_targets):
                continue
            self._budget_targets.append(candidate)
        self._guardrail_config = guardrail_config or GuardrailConfig()
        self._enable_otel = enable_otel
        self._annotation_store = annotation_store
        self._steering_source_factory = steering_source_factory
        self._approver = approver
        # Auto-create a FileCheckpointStore if any agent uses hitl_tools or
        # checkpoint_every — zero-dep default, no configuration required.
        if checkpoint_store is None and any(
            getattr(agent_registry.get(aid), "hitl_tools", [])
            or getattr(agent_registry.get(aid), "checkpoint_every", 0) > 0
            for aid in agent_registry.all_ids()
        ):
            from harness.checkpoint import FileCheckpointStore

            checkpoint_store = FileCheckpointStore()
        self._checkpoint_store = checkpoint_store
        # Agent runs this runtime is driving right now, by ckp_id (drain / running).
        self._active: dict[str, Any] = {}
        self._draining = False  # set by drain(): run_waker stops resuming runs
        self._hold_parked_seconds = hold_parked_seconds
        self._auto_wake = auto_wake
        self._on_done = on_done
        # Runs held in place by the call that started them: key -> a future
        # resolved with (wake, decisions) by a signal or answer in this process.
        self._held: dict[str, asyncio.Future[Any]] = {}
        self._waker: asyncio.Task[None] | None = None
        # Set when a run parks, so a sleeping waker looks again (it may be due
        # sooner than whatever the waker was sleeping until).
        self._waker_nudge: asyncio.Event | None = None  # made in the waker's loop
        self._looked_for_parked = False

    def _attach_budget(self, guard: Any) -> None:
        """Wire the per-run budget guard into every distinct LLM instance.

        Duck-typed: adapters that don't implement ``set_budget`` (e.g. a
        bare custom client) are skipped silently.
        """
        for target in self._budget_targets:
            if hasattr(target, "set_budget"):
                target.set_budget(guard)

    def _steering_lifecycle(self):
        """Wrap the dispatch in the steering factory's lifecycle if it has one.

        Factories with shared resources (e.g. a StdinRouter) expose
        `__aenter__/__aexit__`. File-based factories don't. We detect at
        runtime and use nullcontext for the latter so the wrapping is
        always safe.
        """
        import contextlib

        f = self._steering_source_factory
        if f is not None and hasattr(f, "__aenter__") and hasattr(f, "__aexit__"):
            return f
        return contextlib.nullcontext()

    def _make_tracer(self) -> Tracer:
        """Create a fresh Tracer, attaching configured hooks."""
        tracer = Tracer()
        if self._enable_otel:
            from harness.otel import OTELHook

            tracer.add_hook(OTELHook())
        if self._annotation_store is not None:
            from harness.annotation import AnnotationHook

            tracer.add_hook(AnnotationHook(self._annotation_store))
        return tracer

    async def _run_agent_with_tracer(
        self,
        agent_id: str,
        task: str,
        tracer: Tracer,
        run_id: str,
        *,
        guard: BudgetGuard | None = None,
    ):
        """
        Internal: run a single agent using a pre-built tracer.
        The caller is responsible for tracer.start_run() / tracer.end_run().

        ``guard`` lets dispatch / run_routed reuse the guard that already
        captured classifier / router spending, so per-call-site breakdown
        is intact end-to-end. When None, a fresh guard is created (used by
        direct ``run_agent_stream`` callers where there's no preceding
        classifier or router call).
        """
        from agents.base import BaseAgent

        if guard is None:
            guard = BudgetGuard(self._guardrail_config)
            self._attach_budget(guard)

        config = self._agent_registry.get(agent_id)
        agent = BaseAgent(
            config=config,
            tools=self._tool_registry.get_subset(config.allowed_tools),
            memory=self._memory,
            tracer=tracer,
            guard=guard,
            llm=self._llm,
            checkpoint_store=self._checkpoint_store,
            steering_source_factory=self._steering_source_factory,
            approver=self._approver,
        )
        from harness.events import EventType
        from harness.utils import fire

        final_result: dict | None = None
        async for event in self._holding(
            agent._checkpoint_key(run_id),
            self._tracked(agent, run_id, agent.run_stream(task, run_id=run_id)),
        ):
            if event.type == EventType.TASK_DONE:
                final_result = event.payload
            yield event

        # Routed-path durable write — previously the orchestrated path was the
        # only one that called ``write_run_end``, so single-agent dispatches
        # learned nothing. Reconcile applies here too when enabled.
        if final_result is not None:
            fire(
                self._memory.write_run_end(
                    goal=task,
                    agent_results=[final_result],
                    trace=tracer.dump(),
                )
            )

    async def resume_agent(
        self,
        ckp_id: str,
        *,
        decisions: dict[str, Any] | None = None,
        wake: dict[str, Any] | None = None,
    ) -> dict:
        """
        Restore and continue an agent run from a checkpoint.

        Call this after a process crash or Ctrl-C to re-present any pending
        HITL approval prompt and continue the ReAct loop from the saved step.

        ckp_id is the value printed by the HITL banner:  "<run_id>:<agent_id>".
        The banner's --resume flag carries this value verbatim so it can be
        passed directly to maybe_resume() / resume_agent().

        Requires checkpoint_store to have been passed (or auto-created) in AgentRuntime.

        A run that parks again returns ``{"parked": ..., "ckp_id": ...}`` (see
        harness/parking.py). ``decisions`` (approval_id -> ApprovalResponse)
        answers a deferred approval; ``wake`` ({"event", "payload"} or {"at"}) is
        what woke a run parked on a wait. ``answer``, ``signal`` and ``wake_due``
        pass these for you.
        """
        from harness.runstate import RunState, load_state

        if self._checkpoint_store is None:
            raise RuntimeError("resume_agent requires checkpoint_store")
        checkpoint = await self._checkpoint_store.read(ckp_id)
        if checkpoint is None:
            raise KeyError(f"No checkpoint found for ckp_id={ckp_id!r}")
        if not isinstance(load_state(checkpoint), RunState):
            raise ValueError(f"Checkpoint {ckp_id!r} is an orchestration, not an agent run.")
        return await _collect(
            self._holding(ckp_id, self._resume_root(ckp_id, decisions=decisions, wake=wake))
        )

    async def _resume_root(
        self,
        key: str,
        *,
        decisions: dict[str, Any] | None = None,
        wake: dict[str, Any] | None = None,
    ) -> AsyncIterator[BusEvent]:
        """Resume a root run of either kind, handing it what woke it."""
        from harness.runstate import OrchestratorState, load_state

        if self._checkpoint_store is None:
            raise RuntimeError("resuming needs a checkpoint_store")
        checkpoint = await self._checkpoint_store.read(key)
        if checkpoint is None:
            raise KeyError(f"No checkpoint found for key={key!r}")
        state = load_state(checkpoint)
        if isinstance(state, OrchestratorState):
            # The orchestrator ends its own trace inside _execute_plan_stream.
            orchestrator, _tracer, _ = self._build_orchestrator(run_id=key)
            orchestrator._decisions = dict(decisions or {})
            orchestrator._wake = wake
            async for event in self._tracked_key(
                orchestrator, key, orchestrator.resume_stream(state)
            ):
                yield event
            return
        agent, tracer = self._agent_for_state(state)
        agent._decisions = dict(decisions or {})
        agent._wake = wake
        # state.run_id is the outer run_id; _resume_stream recomputes _ckp_id.
        tracer.start_run(state.run_id, state.task)
        try:
            async for event in self._tracked(agent, state.run_id, agent._resume_stream(state)):
                yield event
        finally:
            tracer.end_run()

    async def _holding(self, key: str, stream: AsyncIterator[BusEvent]) -> AsyncIterator[BusEvent]:
        """Pass a root run's events through, and hold a short park in place.

        A run that parks with a wake time within ``hold_parked_seconds`` is
        waited on here and resumed, so the caller's stream goes on to the
        result. The run is parked (lease released, indexed) meanwhile, so if
        this process stops, another resumes it. A signal or answer in this
        process reaches it here. A run that isn't held is left to the waker.
        """
        from harness.events import EventType
        from harness.runlog import RunInUse

        await self._look_for_parked()
        while True:
            parked: dict[str, Any] | None = None
            try:
                async for event in stream:
                    if event.type == EventType.PARKED and not event.parent_agent_id:
                        parked = event.payload.get("parked") or {}
                        key = event.payload.get("ckp_id") or key
                    yield event
            except RunInUse:
                return  # another worker resumed it first: it delivers the result
            if parked is None:
                return
            woken = await self._hold(key, parked)
            if woken is None:
                self._start_waker()
                return
            wake, decisions = woken
            stream = self._resume_root(key, wake=wake, decisions=decisions)

    async def _hold(self, key: str, parked: dict[str, Any]) -> tuple[Any, Any] | None:
        """Wait in place for a parked run's time, or for a signal or answer here.

        Returns (wake, decisions) to resume with, or None when the park isn't
        one to hold: a pause, no wake time, one too far off, or draining.
        """
        until = parked.get("until")
        if (
            self._draining
            or self._hold_parked_seconds <= 0
            or parked.get("reason") == "paused"
            or not isinstance(until, int | float)
            or until - time.time() > self._hold_parked_seconds
        ):
            return None
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._held[key] = future
        try:
            return await asyncio.wait_for(future, timeout=max(until - time.time(), 0.0))
        except asyncio.TimeoutError:  # not the builtin TimeoutError before 3.11
            return ({"at": time.time()}, {})
        finally:
            if self._held.get(key) is future:
                del self._held[key]

    def _hand_to_holder(self, key: str, wake: Any, decisions: dict[str, Any]) -> bool:
        """Give a wake to the call holding ``key`` in this process, if one is."""
        future = self._held.get(key)
        if future is None or future.done():
            return False
        future.set_result((wake, decisions))
        return True

    async def _look_for_parked(self) -> None:
        """Once: if runs are parked already (a stopped process's), start the waker."""
        from harness.parking import supports_parking

        if self._looked_for_parked or not self._auto_wake:
            return
        self._looked_for_parked = True
        store = self._checkpoint_store
        if store is not None and supports_parking(store) and await store.parked():
            self._start_waker()

    def _start_waker(self) -> None:
        from harness.parking import supports_parking

        if not self._auto_wake or self._draining:
            return
        if not supports_parking(self._checkpoint_store):
            return
        if self._waker is None or self._waker.done():
            self._waker = asyncio.get_running_loop().create_task(
                self.run_waker(on_done=self._on_done)
            )
        elif self._waker_nudge is not None:
            self._waker_nudge.set()

    async def aclose(self) -> None:
        """Stop the waker this runtime started (if any). Parked runs stay parked."""
        waker, self._waker = self._waker, None
        if waker is not None:
            waker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await waker

    # ── Parked runs (harness/parking.py) ──────────────────────────────────────

    async def _tracked(
        self, agent: Any, run_id: str, stream: AsyncIterator[BusEvent]
    ) -> AsyncIterator[BusEvent]:
        """Pass a run's events through, listed in ``running()`` while it goes."""
        key_of = getattr(agent, "_checkpoint_key", None)
        key = key_of(run_id) if callable(key_of) else f"{run_id}:{agent.config.agent_id}"
        async for event in self._tracked_key(agent, key, stream):
            yield event

    async def _tracked_key(
        self, runner: Any, key: str, stream: AsyncIterator[BusEvent]
    ) -> AsyncIterator[BusEvent]:
        """``_tracked`` for a run whose key is known (an orchestration's run_id)."""
        agent = runner
        self._active[key] = agent
        try:
            async for event in stream:
                yield event
        finally:
            if self._active.get(key) is agent:
                del self._active[key]

    def running(self) -> list[str]:
        """ckp_ids of the agent runs this runtime is driving right now.

        Single-agent runs (dispatch's simple path, run_agent, run_routed,
        resume_agent); an orchestration's agents aren't listed.
        """
        return list(self._active)

    async def drain(self, timeout: float | None = None) -> list[str]:
        """Pause every run this runtime is driving, and wait for them to stop.

        For a graceful shutdown (a SIGTERM handler, a deploy): each run parks
        at its next phase boundary, so another worker can ``resume_agent`` it.
        A run that can't park (no checkpoint store) runs to its end. Returns
        the ckp_ids that were running; raises ``TimeoutError`` if they haven't
        all stopped within ``timeout`` seconds.
        """
        self._draining = True
        for future in self._held.values():  # held calls return "parked" now
            if not future.done():
                future.set_result(None)
        keys = self.running()
        for key in keys:
            self._active[key].pause()
        deadline = None if timeout is None else time.monotonic() + timeout
        while any(key in self._active for key in keys):
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"still running after {timeout}s: {self.running()}")
            await asyncio.sleep(0.01)
        return keys

    def _parking_store(self) -> Any:
        from harness.parking import supports_parking

        if not supports_parking(self._checkpoint_store):
            raise RuntimeError(
                "this needs a checkpoint store that can park runs "
                "(FileCheckpointStore or PostgresCheckpointStore)"
            )
        return self._checkpoint_store

    async def pause(self, ckp_id: str) -> None:
        """Ask a run to park at its next phase boundary, from any process.

        Returns at once; the run parks when it next checks (after its current
        phase, so a running tool finishes first). ``resume_agent`` continues it.
        """
        await self._parking_store().request_pause(ckp_id)

    async def parked(
        self, *, due_by: float | None = None, event: str | None = None
    ) -> list[dict[str, Any]]:
        """Parked runs, oldest first: each ``{"key", "reason", "at", ...}``."""
        return await self._parking_store().parked(due_by=due_by, event=event)

    async def answer(
        self,
        ckp_id: str,
        approval_id: str,
        *,
        approved: bool,
        correction: str | None = None,
        session_allow: bool = False,
        persistent_allow: bool = False,
    ) -> dict:
        """Answer a deferred approval and resume the run that waits for it.

        ``ckp_id`` is the root's: an approval a sub-agent or plan task asked for
        is answered here too, and reaches the run that asked.
        """
        from harness.hitl import ApprovalResponse
        from harness.parking import parked_approvals

        checkpoint = await self._checkpoint_store.read(ckp_id) if self._checkpoint_store else None
        parked = (checkpoint or {}).get("parked") or {}
        if approval_id not in {a.get("approval_id") for a in parked_approvals(parked)}:
            raise ValueError(f"{ckp_id!r} isn't waiting for approval {approval_id!r}")
        decision = ApprovalResponse(
            approval_id=approval_id,
            approved=approved,
            correction=correction,
            session_allow=session_allow,
            persistent_allow=persistent_allow,
        )
        if self._hand_to_holder(ckp_id, None, {approval_id: decision}):
            return {"ckp_id": ckp_id, "delivered": "to the call holding the run"}
        return await _collect(self._resume_root(ckp_id, decisions={approval_id: decision}))

    async def signal(self, event: str, payload: Any = None) -> dict[str, dict]:
        """Resume every run waiting for ``event``; ``payload`` is what its wait returns.

        Returns each resumed run's result by root ckp_id. A run held in place by
        the call that started it gets the event there (and isn't listed); one
        another worker is already driving is skipped.
        """
        wake = {"event": event, "payload": payload}
        entries = [
            e
            for e in await self._parking_store().parked(event=event)
            if not self._hand_to_holder(e["key"], wake, {})
        ]
        return await self._wake_each(entries, wake)

    async def wake_due(self, now: float | None = None) -> dict[str, dict]:
        """Resume every run whose wait has come due (the waker calls this for you)."""
        now = time.time() if now is None else now
        due = [
            e
            for e in await self._parking_store().parked(due_by=now)
            if isinstance(e.get("until"), int | float)
            and e["until"] <= now
            and e["key"] not in self._held
        ]
        return await self._wake_each(due, {"at": now})

    async def run_waker(
        self,
        interval: float = 15.0,
        *,
        on_done: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        """Resume parked runs as their time comes, until cancelled or drained.

        The runtime starts one itself (``auto_wake``); call this only to run one
        with ``auto_wake=False``. It looks for runs whose ``until`` has passed (a
        wait, a rate limit's Retry-After) at least every ``interval`` seconds,
        and sooner when one is due sooner, and resumes each as its own task, so
        one long run doesn't hold up the rest. Safe on several workers: a run
        one of them resumed is skipped by the others (its lease). ``drain()``
        stops it starting new resumes and pauses the ones it started.

        ``on_done(ckp_id, result)`` gets each resumed run's result, since whoever
        started the run was told "parked" and has moved on: deliver it from there
        (a webhook, a row, a queue). A run that parked again has ``"parked"`` in
        its result. It may be async; its errors are logged.
        """
        waking: dict[str, asyncio.Task[None]] = {}
        nudge = self._waker_nudge = asyncio.Event()

        async def wake(entry: dict[str, Any], now: float) -> None:
            try:
                for key, result in (await self._wake_each([entry], {"at": now})).items():
                    if on_done is not None:
                        delivered = on_done(key, result)
                        if inspect.isawaitable(delivered):
                            await delivered
            except Exception:  # noqa: BLE001 - one run's failure must not stop the waker
                logger.exception("waking parked run %s failed", entry.get("key"))
            finally:
                waking.pop(entry["key"], None)

        while not self._draining:
            now = time.time()
            try:
                entries = await self._parking_store().parked()
            except Exception:  # noqa: BLE001 - a store hiccup: try again next tick
                logger.exception("listing parked runs failed")
                entries = []
            next_due = interval
            for entry in entries:
                until, key = entry.get("until"), entry["key"]
                if not isinstance(until, int | float):
                    continue
                if until > now:
                    next_due = min(next_due, until - now)
                    continue
                if self._draining or key in waking or key in self._active or key in self._held:
                    continue
                waking[key] = asyncio.create_task(wake(entry, now))
            nudge.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(nudge.wait(), timeout=max(next_due, 0.01))

    async def _wake_each(self, entries: list[dict], wake: dict | None) -> dict[str, dict]:
        from harness.runlog import RunInUse

        results: dict[str, dict] = {}
        for entry in entries:
            key = entry["key"]
            try:
                results[key] = await _collect(self._resume_root(key, wake=wake))
            except (RunInUse, KeyError):
                continue  # another worker has it, or it finished meanwhile
        return results

    async def history(self, ckp_id: str) -> list[dict]:
        """Where an agent run has been: ``{seq, at, step, phase}`` per record.

        Needs a store that keeps a log (both built-in stores do). A finished
        run's log is deleted unless its agent sets ``keep_history=True``.
        """
        from harness.runlog import history, supports_log

        if not supports_log(self._checkpoint_store):
            raise RuntimeError("history requires a checkpoint store that keeps a log")
        return history(await self._checkpoint_store.records(ckp_id))

    async def fork(self, ckp_id: str, seq: int | None = None) -> str:
        """Start a new run from the state ``ckp_id`` was in at record ``seq``.

        Returns the new run's ckp_id; pass it to :meth:`resume_agent` to
        continue it. The original log is untouched. Nothing before ``seq`` runs
        again — the record holds every response and observation up to there —
        but a tool call that was in flight at ``seq`` is started afresh under
        the new run, with a new idempotency key.
        """
        from harness.runlog import fork_run, supports_log

        store = self._checkpoint_store
        if not supports_log(store):
            raise RuntimeError("fork requires a checkpoint store that keeps a log")
        records = await store.records(ckp_id)
        if not records:
            raise KeyError(f"No history for ckp_id={ckp_id!r}")
        new_run_id = str(uuid.uuid4())
        # Unscoped, like resume_agent's rebuilt agent, so the fork resumes there.
        new_key = f"{new_run_id}:{records[0]['state']['agent_id']}"
        await fork_run(store, ckp_id, new_key, new_run_id, seq)
        return new_key

    def _agent_for_state(self, state: Any) -> tuple[Any, Any]:
        """Rebuild the agent a stored :class:`RunState` belongs to.

        Shared by ``resume_agent`` and ``resume_stream``, which constructed
        the same agent from the same checkpoint in two places.
        """
        from agents.base import BaseAgent

        config = self._agent_registry.get(state.agent_id)
        guard = BudgetGuard(self._guardrail_config)
        self._attach_budget(guard)
        tracer = self._make_tracer()
        agent = BaseAgent(
            config=config,
            tools=self._tool_registry.get_subset(config.allowed_tools),
            memory=self._memory,
            tracer=tracer,
            guard=guard,
            llm=self._llm,
            checkpoint_store=self._checkpoint_store,
            steering_source_factory=self._steering_source_factory,
            approver=self._approver,
        )
        return agent, tracer

    async def _orchestrated(
        self, orchestrator: Any, stream: AsyncIterator[BusEvent]
    ) -> AsyncIterator[BusEvent]:
        """An orchestration's events, tracked (pause, drain) and holding short parks."""
        key = orchestrator._run_id
        async for event in self._holding(key, self._tracked_key(orchestrator, key, stream)):
            yield event

    async def resume_orchestration(self, run_id: str) -> dict:
        """
        Restore and continue an orchestrated run from an orchestrator checkpoint.

        Skips already-completed tasks (results are injected directly) and
        re-runs or resumes any incomplete tasks from where they left off.

        Requires checkpoint_store to have been passed (or auto-created) in AgentRuntime.
        """
        from harness.runstate import OrchestratorState, load_state

        if self._checkpoint_store is None:
            raise RuntimeError("resume_orchestration requires checkpoint_store")

        checkpoint = await self._checkpoint_store.read(run_id)
        if checkpoint is None:
            raise KeyError(f"No orchestrator checkpoint found for run_id={run_id!r}")

        state = load_state(checkpoint)
        if not isinstance(state, OrchestratorState):
            raise ValueError(f"Checkpoint {run_id!r} is an agent run, not an orchestration.")

        return await _collect(self._holding(run_id, self._resume_root(run_id)))

    async def resume_stream(self, key: str):
        """
        Resume a checkpoint and stream BusEvents — dispatches on the state kind.

        Orchestration → streams up to DONE.
        Agent run     → streams up to TASK_DONE / ERROR.

        Callers iterate this exactly like dispatch_stream / run_stream:
            async for event in runtime.resume_stream(key):
                ...
        """

        if self._checkpoint_store is None:
            raise RuntimeError("resume_stream requires checkpoint_store")

        checkpoint = await self._checkpoint_store.read(key)
        if checkpoint is None:
            raise KeyError(f"No checkpoint found for key={key!r}")

        async for event in self._holding(key, self._resume_root(key)):
            yield event

    async def resume(self, key: str) -> dict:
        """
        Unified resume entry point — dispatches on the stored state kind:
          - orchestration → resume_orchestration
          - agent run     → resume_agent

        Pass the value from --resume directly; no need to know the type upfront.
        """
        from harness.runstate import OrchestratorState, load_state

        if self._checkpoint_store is None:
            raise RuntimeError("resume requires checkpoint_store")

        checkpoint = await self._checkpoint_store.read(key)
        if checkpoint is None:
            raise KeyError(f"No checkpoint found for key={key!r}")

        if isinstance(load_state(checkpoint), OrchestratorState):
            return await self.resume_orchestration(key)
        return await self.resume_agent(key)

    def _build_orchestrator(
        self,
        run_id: str | None = None,
        *,
        guard: BudgetGuard | None = None,
    ):
        """Construct fresh tracer, guard, agents, and orchestrator for one run.

        ``guard`` lets dispatch hand down the guard that already captured
        classifier spending. When None, a fresh guard is created — the
        normal path for direct ``run_stream`` callers.
        """
        from agents.base import BaseAgent
        from orchestrator.planner import EvalConfig, Orchestrator

        tracer = self._make_tracer()
        if guard is None:
            guard = BudgetGuard(self._guardrail_config)
            # Adapters that implement set_budget(guard) (e.g. OpenAILLM) get
            # the fresh per-run guard so they can call add_cost() on every
            # completion. Duck-typed so users can plug in any LLM client
            # that doesn't.
            self._attach_budget(guard)

        # state lives in memory, not agents — instantiate fresh per run
        agents = {
            agent_id: BaseAgent(
                config=self._agent_registry.get(agent_id),
                tools=self._tool_registry.get_subset(
                    self._agent_registry.get(agent_id).allowed_tools
                ),
                memory=self._memory,
                tracer=tracer,
                guard=guard,
                llm=self._llm,
                checkpoint_store=self._checkpoint_store,
                steering_source_factory=self._steering_source_factory,
                approver=self._approver,
            )
            for agent_id in self._agent_registry.all_ids()
        }

        orchestrator = Orchestrator(
            agents=agents,
            memory=self._memory,
            tracer=tracer,
            guard=guard,
            llm=self._llm,
            planner_llm=self._planner_llm,
            synthesizer_llm=self._synthesizer_llm,
            eval_config=EvalConfig(
                confidence_threshold=self._guardrail_config.confidence_threshold,
                max_replan_count=self._guardrail_config.max_replan_count,
            ),
            checkpoint_store=self._checkpoint_store,
            run_id=run_id,
        )
        return orchestrator, tracer, guard

    async def _classify(self, goal: str) -> str:
        """
        Classify goal complexity with one cheap LLM call.
        Returns "simple" or "complex".
        Fast-path: single agent registered → always "simple" (nothing to decompose across).
        """
        if len(self._agent_registry.all_ids()) == 1:
            return "simple"

        agent_descriptions = "\n".join(
            f"  {aid}: {self._agent_registry.get(aid).role}"
            for aid in self._agent_registry.all_ids()
        )
        response = await self._classifier_llm.complete(
            system=_CLASSIFIER_SYSTEM.format(agent_descriptions=agent_descriptions),
            messages=[{"role": "user", "content": f"Goal: {goal}"}],
            response_format={"type": "json_object"},
            source="classifier",
        )
        data = _parse_json_response(response)
        complexity = data.get("complexity", "simple")
        rationale = data.get("rationale", "")
        logger.info("Classifier → %s (%s)", complexity, rationale)
        return complexity if complexity in ("simple", "complex") else "simple"

    async def dispatch_stream(self, goal: str):
        """
        Single entry point for any goal. Classifies complexity then delegates:
          simple  → router picks agent, one ReAct loop (OTEL-traced)
          complex → run_stream (planner decomposes into sub-tasks, has its own trace)

        Auto-resume: when --resume <key> is in sys.argv and a checkpoint store is
        configured, the saved run is transparently restored and streamed — callers
        need no resume-specific handling.

        Steering: if `steering_source_factory` exposes async context manager
        methods (e.g. `stdin_steering_factory()` which owns a shared
        StdinRouter), this method wraps the entire dispatch in that
        lifecycle so callers don't manage the shared resource themselves.
        """
        from harness.events import BusEvent

        async with self._steering_lifecycle():
            if self._checkpoint_store is not None:
                from harness.checkpoint import maybe_resume_key

                resume_key = maybe_resume_key()
                if resume_key:
                    async for event in self.resume_stream(resume_key):
                        yield event
                    return

            # Create the budget guard up-front so the classifier and router
            # LLM calls (which fire before any agent runs) land in the
            # per-call-site breakdown alongside planner / synthesizer / agent
            # spending. Downstream stream methods reuse this same guard.
            guard = BudgetGuard(self._guardrail_config)
            self._attach_budget(guard)

            complexity = await self._classify(goal)
            path = "routed" if complexity == "simple" else "orchestrated"
            yield BusEvent.dispatch("orchestrator", complexity=complexity, path=path)

            if complexity == "simple":
                # Own the full OTEL lifecycle for the simple path so dispatch + route
                # events appear in the same trace as the agent work.
                tracer = self._make_tracer()
                run_id = str(uuid.uuid4())
                tracer.start_run(run_id, goal)
                try:
                    tracer.log("dispatch", "orchestrator", {"complexity": complexity, "path": path})
                    agent_id, rationale = await self.route(goal)
                    logger.info("Router → %s (%s)", agent_id, rationale)
                    tracer.log("route", agent_id, {"agent_id": agent_id, "rationale": rationale})
                    yield BusEvent.route(agent_id, rationale=rationale)
                    async for event in self._run_agent_with_tracer(
                        agent_id, goal, tracer, run_id, guard=guard
                    ):
                        yield event
                finally:
                    tracer.end_run()
            else:
                # Orchestrated path owns its own trace via _build_orchestrator.
                # run_stream re-enters _steering_lifecycle as nullcontext when
                # the factory is already active (idempotent), so no double-start.
                async for event in self.run_stream(goal, guard=guard):
                    yield event

    async def dispatch(self, goal: str) -> dict:
        """Blocking dispatch. Returns TASK_DONE payload for simple goals,
        DONE payload for complex (orchestrated) goals."""
        from harness.events import EventType

        result: dict = {}
        async for event in self.dispatch_stream(goal):
            if event.type in (EventType.TASK_DONE, EventType.DONE):
                result = event.payload
            elif event.type == EventType.ERROR:
                result = {"answer": "", "confidence": 0.0, "error": event.error}
            elif event.type == EventType.PARKED and not event.parent_agent_id:
                result = _parked(event)
        return result

    async def route(self, goal: str) -> tuple[str, str]:
        """
        Pick the best agent for a goal without decomposing into subtasks.

        Fast-path: if only one agent is registered, return it immediately
        without an LLM call.

        Returns (agent_id, rationale).
        """
        all_ids = self._agent_registry.all_ids()

        if len(all_ids) == 1:
            return all_ids[0], "only one agent registered"

        agent_descriptions = "\n".join(
            f"  {aid}: {self._agent_registry.get(aid).role}" for aid in all_ids
        )
        response = await self._router_llm.complete(
            system=_ROUTER_SYSTEM.format(agent_descriptions=agent_descriptions),
            messages=[{"role": "user", "content": f"Goal: {goal}"}],
            response_format={"type": "json_object"},
            source="router",
        )

        data = _parse_json_response(response)
        agent_id = data.get("agent_id", "")
        rationale = data.get("rationale", "")

        if agent_id not in all_ids:
            logger.warning(
                "Router returned unknown agent_id %r — falling back to %r",
                agent_id,
                all_ids[0],
            )
            agent_id = all_ids[0]

        return agent_id, rationale

    async def run_routed_stream(self, goal: str):
        """
        Route to the best agent then run its ReAct loop directly.
        Yields a ROUTE event first, then all agent events.
        Use this instead of run_stream when you have a single-turn goal
        that one agent can handle end-to-end — no task decomposition.
        """
        from harness.events import BusEvent

        async with self._steering_lifecycle():
            tracer = self._make_tracer()
            run_id = str(uuid.uuid4())
            tracer.start_run(run_id, goal)
            # Same hoisting as dispatch_stream — the router call below
            # otherwise fires before the budget guard is attached, dropping
            # source="router" from the breakdown.
            guard = BudgetGuard(self._guardrail_config)
            self._attach_budget(guard)
            try:
                agent_id, rationale = await self.route(goal)
                logger.info("Router → %s (%s)", agent_id, rationale)
                tracer.log("route", agent_id, {"agent_id": agent_id, "rationale": rationale})
                yield BusEvent.route(agent_id, rationale=rationale)
                async for event in self._run_agent_with_tracer(
                    agent_id, goal, tracer, run_id, guard=guard
                ):
                    yield event
            finally:
                tracer.end_run()

    async def run_routed(self, goal: str) -> dict:
        """Blocking routed run. Returns the TASK_DONE payload dict."""
        from harness.events import EventType

        result: dict = {}
        async for event in self.run_routed_stream(goal):
            if event.type == EventType.TASK_DONE:
                result = event.payload
            elif event.type == EventType.ERROR:
                result = {"answer": "", "confidence": 0.0, "error": event.error}
            elif event.type == EventType.PARKED and not event.parent_agent_id:
                result = _parked(event)
        return result

    async def run_agent_stream(self, agent_id: str, task: str):
        """
        Run a single named agent directly, bypassing orchestrator planning.

        Use this when you know exactly which agent should handle the task and
        don't need multi-agent decomposition. The agent runs its ReAct loop and
        yields BusEvents (THOUGHT, TOKEN, ACTION, OBSERVATION, TASK_DONE, ERROR).

        async for event in runtime.run_agent_stream("researcher", "what is 2+2?"):
            ...
        """
        tracer = self._make_tracer()
        run_id = str(uuid.uuid4())
        tracer.start_run(run_id, task)
        try:
            async with self._steering_lifecycle():
                async for event in self._run_agent_with_tracer(agent_id, task, tracer, run_id):
                    yield event
        finally:
            tracer.end_run()

    async def run_agent(self, agent_id: str, task: str) -> dict:
        """Blocking single-agent run. Returns the TASK_DONE payload dict."""
        from harness.events import EventType

        result: dict = {}
        async for event in self.run_agent_stream(agent_id, task):
            if event.type == EventType.TASK_DONE:
                result = event.payload
            elif event.type == EventType.ERROR:
                result = {"answer": "", "confidence": 0.0, "error": event.error}
            elif event.type == EventType.PARKED and not event.parent_agent_id:
                result = _parked(event)
        return result

    async def run(self, goal: str) -> dict:
        from harness.events import EventType

        orchestrator, tracer, guard = self._build_orchestrator()
        result: dict = {}
        async for event in self._orchestrated(orchestrator, orchestrator.run_stream(goal)):
            if event.type == EventType.DONE:
                result = event.payload
            elif event.type == EventType.PARKED and not event.parent_agent_id:
                result = _parked(event)
        result["trace"] = tracer.dump()
        result["budget"] = guard.snapshot()
        return result

    async def run_stream(self, goal: str, *, guard: BudgetGuard | None = None):
        """
        Yield BusEvents as the orchestrator runs. Caller consumes events live
        for UI / partial-result display. The final DONE event's payload is the
        same dict returned by `run()` (minus trace/budget, which are attached
        only in the blocking path).

        Auto-resume: when --resume <key> is in sys.argv and a checkpoint store is
        configured, the saved run is transparently restored and streamed.

        ``guard`` lets dispatch reuse the budget guard that already captured
        classifier-slot spending, so the breakdown remains coherent across
        classify → plan → synth. When None, ``_build_orchestrator`` creates
        a fresh guard — the normal path for direct ``run_stream`` callers.
        """
        async with self._steering_lifecycle():
            if self._checkpoint_store is not None:
                from harness.checkpoint import maybe_resume_key

                resume_key = maybe_resume_key()
                if resume_key:
                    async for event in self.resume_stream(resume_key):
                        yield event
                    return
            orchestrator, _tracer, _guard = self._build_orchestrator(guard=guard)
            async for event in self._orchestrated(orchestrator, orchestrator.run_stream(goal)):
                yield event

    async def run_with_plan_stream(self, plan: Plan, goal: str):
        """Stream a pre-built plan, bypassing the LLM planner entirely.

        Use this for deterministic, repeatable workflows where the task
        decomposition is known upfront (CI pipelines, ETL, scheduled jobs).
        The plan is validated against the registered agents before execution;
        everything downstream — parallel execution, replan-on-failure,
        synthesis, memory writes — is identical to ``run_stream``.

        Args:
            plan: A ``Plan`` instance, e.g.
                  ``Plan([Task("t1", "analyst", "Analyse X"),
                          Task("t2", "reporter", "Report Y", depends_on=["t1"])])``
            goal: Goal text for memory context injection and synthesis prompt.
        """
        async with self._steering_lifecycle():
            orchestrator, _tracer, _guard = self._build_orchestrator()
            async for event in self._orchestrated(
                orchestrator, orchestrator.run_with_plan_stream(plan, goal)
            ):
                yield event

    async def run_with_plan(self, plan: Plan, goal: str) -> dict:
        """Run a pre-built plan and return the DONE payload.

        Blocking version of ``run_with_plan_stream()``.
        """
        from harness.events import EventType

        orchestrator, tracer, guard = self._build_orchestrator()
        result: dict = {}
        async for event in self._orchestrated(
            orchestrator, orchestrator.run_with_plan_stream(plan, goal)
        ):
            if event.type == EventType.DONE:
                result = event.payload
            elif event.type == EventType.PARKED and not event.parent_agent_id:
                result = _parked(event)
        result["trace"] = tracer.dump()
        result["budget"] = guard.snapshot()
        return result


# ── Helpers ───────────────────────────────────────────────────────────────────


_parse_json_response = parse_llm_json
