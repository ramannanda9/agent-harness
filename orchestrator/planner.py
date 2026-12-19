"""
Orchestrator — hybrid planning with replan trigger. Streaming-primary.

Planning style: Hybrid
  - Plan upfront as a static DAG
  - After each agent completes, evaluate result quality
  - Replan trigger: confidence < threshold OR agent failed
  - Replanning is an LLM call — guarded by max_replan_count
  - Replan produces a new DAG from the current state forward

DAG execution:
  - Tasks with no unmet dependencies run in parallel; their event streams
    are fanned-in to the orchestrator's event stream via an asyncio.Queue.
  - Dependency graph is re-evaluated after each batch.
  - Partial failure: failed tasks can be retried, skipped, or trigger replan
    depending on task.on_failure setting.

Synthesizer:
  - After all tasks complete (or max replans hit), synthesizer LLM
    merges all agent results into a final answer.
  - Conflicting agent conclusions are surfaced explicitly.

Public API:
  - run_stream(goal)  — canonical. AsyncGenerator[BusEvent, None]. Live events.
  - run(goal)         — thin drain that returns the final result dict.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from harness.checkpoint import _ResumeHint
from harness.events import BusEvent, EventType
from harness.hitl import stdout_lock as _hitl_stdout_lock
from harness.parking import mark_ended, mark_running
from harness.runstate import OrchestratorState, TaskState, TaskStatus
from harness.utils import fire, parse_llm_json

logger = logging.getLogger(__name__)


# ── Data Structures ───────────────────────────────────────────────────────────


class OnFailure(str, Enum):
    RETRY = "retry"  # retry the task once
    SKIP = "skip"  # skip and continue
    REPLAN = "replan"  # trigger replanning
    ABORT = "abort"  # abort entire run


@dataclass
class Task:
    id: str
    agent_id: str
    instruction: str
    depends_on: list[str] = field(default_factory=list)
    on_failure: OnFailure = OnFailure.REPLAN
    max_retries: int = 1
    _retry_count: int = field(default=0, init=False, repr=False)


@dataclass
class TaskResult:
    task_id: str
    agent_id: str
    answer: str
    confidence: float  # 0.0 – 1.0
    steps: int
    success: bool
    error: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Plan:
    tasks: list[Task]
    rationale: str = ""


# ── Prompts ───────────────────────────────────────────────────────────────────

PLAN_SYSTEM = """
You are a planning agent that decomposes goals into tasks for specialist agents.

Available agents:
{agent_descriptions}

Return a JSON plan with this exact shape:
{{
  "tasks": [
    {{
      "id": "t1",
      "agent_id": "<agent_id from above>",
      "instruction": "<specific, actionable instruction for this agent>",
      "depends_on": [],
      "on_failure": "replan"
    }},
    ...
  ],
  "rationale": "<one sentence explaining the decomposition>"
}}

Rules:
- Use only agent_ids from the available agents list
- Prefer the minimum number of tasks — use a single task if one agent can handle the entire goal
- Only split into multiple tasks when different agents are needed OR when true parallelism provides clear value
- Parallelize tasks that don't depend on each other
- on_failure options: retry | skip | replan | abort
- depends_on: list of task ids that must complete before this task starts
- Keep instructions specific and actionable — not vague
- Return JSON only, no markdown fences
"""

REPLAN_SYSTEM = """
You are a replanning agent. A previous plan partially executed but hit a failure or low-confidence result.

Available agents:
{agent_descriptions}

Completed tasks (do NOT re-run these):
{completed}

Failed/low-confidence task:
{failed_task}

Remaining original tasks (may need revision):
{remaining}

Produce a revised plan for the REMAINING work only. Do not include already-completed tasks.
Return the same JSON shape as the original plan.
Return JSON only, no markdown fences.
"""

SYNTHESIZE_SYSTEM = """
You are a synthesis agent. Multiple specialist agents have completed their work.
Produce a final, coherent answer to the original goal.

If agents produced conflicting conclusions, explicitly note the conflict and reason through it.
If some agents failed, note what is unknown as a result.

Return a JSON object:
{{
  "answer": "<comprehensive final answer>",
  "confidence": <0.0-1.0>,
  "conflicts": ["<conflict description>", ...],
  "unknowns": ["<what we couldn't determine>", ...]
}}
Return JSON only.
"""


# ── Evaluator ─────────────────────────────────────────────────────────────────


@dataclass
class EvalConfig:
    confidence_threshold: float = 0.6  # below this → replan trigger
    max_replan_count: int = 2  # hard limit on replanning iterations


def should_replan(result: TaskResult, config: EvalConfig) -> bool:
    """Replan trigger: task failed OR confidence below threshold."""
    return not result.success or result.confidence < config.confidence_threshold


# ── Orchestrator ──────────────────────────────────────────────────────────────


class Orchestrator:
    """
    Hybrid orchestrator: static DAG planning with replan-on-failure.

    Lifecycle per run (driven by run_stream; run() is just a drain):
      1. plan(goal)              → initial DAG → PLAN event
      2. execute_dag(plan)       → run tasks in dependency order, parallel where possible
                                   forward each agent's events into the orchestrator stream
                                   after each task:
                                     evaluate result, yield TASK_DONE
                                     if replan trigger → replan → yield REPLAN
      3. synthesize(all_results) → yield SYNTHESIS
      4. memory.write_run_end()  → durable memory write
      5. yield DONE with the final result dict
    """

    def __init__(
        self,
        agents: dict[str, Any],  # agent_id → BaseAgent
        memory,  # MemoryManager
        tracer,  # Tracer
        guard,  # BudgetGuard
        llm,
        eval_config: EvalConfig | None = None,
        checkpoint_store: Any | None = None,
        run_id: str | None = None,  # supply on resume to keep the same run_id
        # ── Optional per-call-site LLM overrides ──────────────────────────────
        # ``llm`` remains the default; ``planner_llm`` covers _plan / _replan
        # (which build/repair the DAG and want strong reasoning), and
        # ``synthesizer_llm`` covers _synthesize (which merges agent results).
        # AgentRuntime wires these through from its own slots of the same name.
        planner_llm: Any | None = None,
        synthesizer_llm: Any | None = None,
    ) -> None:
        self._agents = agents
        self._memory = memory
        self._tracer = tracer
        self._guard = guard
        self._llm = llm
        self._planner_llm = planner_llm or llm
        self._synthesizer_llm = synthesizer_llm or llm
        self._eval = eval_config or EvalConfig()
        self._checkpoint_store = checkpoint_store
        self._run_id = run_id or str(uuid.uuid4())
        # Parking (harness/parking.py): the orchestration is the root of its
        # tasks' runs. A task that parks parks it; waking it resumes them.
        self._can_park = True
        self._pause_requested = False
        self._decisions: dict[str, Any] = {}
        self._wake: dict[str, Any] | None = None
        self._parked: dict[str, Any] | None = None
        self._park_tags: dict[str, Any] = {}  # set by AgentRuntime: queue, pipeline
        # Set by AgentRuntime: what it indexes the run under while it runs and
        # once it ends (harness/parking.py).
        self._run_status: dict[str, Any] | None = None

    # ── Parking ────────────────────────────────────────────────────────────────

    def _lease(self) -> Any:
        """Hold the orchestration exclusively while driving it, if the store can."""
        lease = getattr(self._checkpoint_store, "lease", None)
        return lease(self._run_id) if callable(lease) else contextlib.nullcontext()

    async def _record_end(self, event: BusEvent) -> None:
        """The orchestration's answer: index it as ended (harness.parking)."""
        if event.type == EventType.DONE:
            await mark_ended(
                self._checkpoint_store, self._run_id, self._run_status, result=event.payload
            )

    def pause(self) -> None:
        """Park the orchestration: its running tasks park at their next step."""
        self._pause_requested = True

    def _parkable(self) -> bool:
        from harness.runlog import supports_log

        return self._can_park and supports_log(self._checkpoint_store)

    async def _pause_wanted(self) -> bool:
        from harness.parking import supports_parking

        if not self._parkable():
            return False
        if self._pause_requested:
            return True
        store = self._checkpoint_store
        if store is None or not supports_parking(store):
            return False
        return bool(await store.pause_requested(self._run_id))

    async def _park_plan(
        self,
        goal: str,
        plan: Plan,
        tasks: dict[str, TaskState],
        replan_count: int,
        aborted: bool,
        parked_tasks: dict[str, Any],
    ) -> BusEvent:
        """Stop the orchestration: its parked tasks stay RUNNING, to resume."""
        from harness.parking import child_entry, combine_held, supports_parking

        self._pause_requested = False
        if parked_tasks:
            self._parked = combine_held(
                [child_entry(tid, child) for tid, child in parked_tasks.items()]
            )
        else:
            self._parked = {"reason": "paused"}
        self._parked = {**self._parked, **self._park_tags}  # queue, pipeline
        await self._write_orch_checkpoint(goal, plan, tasks, replan_count, aborted)
        store = self._checkpoint_store
        if store is not None and supports_parking(store):
            entry = {**(self._run_status or {}), **self._parked, "agent_id": "orchestrator"}
            await store.park(self._run_id, entry)
        self._tracer.end_run()
        return BusEvent.parked(
            "orchestrator", ckp_id=self._run_id, step=0, phase="act", parked=self._parked
        )

    # ── Streaming entry points ─────────────────────────────────────────────────

    async def run_stream(self, goal: str) -> AsyncGenerator[BusEvent, None]:
        logger.info("Orchestrator run_id=%s goal=%r", self._run_id, goal[:80])
        self._tracer.start_run(self._run_id, goal)

        # ── 1. Plan ────────────────────────────────────────────────────────────
        try:
            plan = await self._plan(goal)
        except PlanValidationError as exc:
            logger.error("Plan validation failed: %s", exc)
            yield BusEvent.error_event("orchestrator", error=str(exc))
            return
        plan_dict = _plan_to_dict(plan)
        self._tracer.log("plan", "orchestrator", {"plan": plan_dict})
        fire(self._memory.write_semantic_fact("orchestrator:last_plan_rationale", plan.rationale))
        fire(
            self._memory.write_semantic_fact(
                "orchestrator:last_plan_agents", [t.agent_id for t in plan.tasks]
            )
        )
        yield BusEvent.plan("orchestrator", plan=plan_dict)

        # ── 2. Execute ─────────────────────────────────────────────────────────
        self._set_agent_resume_keys()
        async with self._lease():  # one driver at a time, as for an agent run
            await self._write_orch_checkpoint(goal, plan, _initial_task_states(plan), 0)
            await mark_running(self._checkpoint_store, self._run_id, self._run_status)
            async with _ResumeHint(self._run_id, self._checkpoint_store, "Orchestration") as hint:
                async for event in self._execute_plan_stream(goal, plan, {}, 0):
                    if (
                        event.type in (EventType.DONE, EventType.PARKED)
                        and not event.parent_agent_id
                    ):
                        hint.done = True
                        await self._record_end(event)
                    yield event

    async def resume_stream(self, state: OrchestratorState) -> AsyncGenerator[BusEvent, None]:
        """Re-enter execution from a saved checkpoint.

        Which tasks still need running comes from their recorded status, not
        from absence in a results map. Those differ: a task that failed and was
        queued for retry has a result *and* still needs running, and the old
        derivation skipped it.
        """
        from harness.parking import supports_parking, wake_meets
        from harness.runlog import RunInUse
        from harness.runstate import load_state

        loaded = state.to_dict() if state.parked is not None else None  # parked: check
        goal = state.goal
        plan = _plan_from_dict(state.plan)
        completed = {tid: _task_result_from_dict(r) for tid, r in state.recorded_results().items()}
        logger.info(
            "Orchestrator resume run_id=%s outstanding=%s",
            self._run_id,
            [tid for tid, ts in state.tasks.items() if ts.status in _OUTSTANDING],
        )
        self._tracer.start_run(self._run_id, goal)

        if state.parked is not None and not wake_meets(state.parked, self._wake, self._decisions):
            self._tracer.end_run()
            yield BusEvent.parked(
                "orchestrator", ckp_id=self._run_id, step=0, phase="act", parked=state.parked
            )
            return

        store = self._checkpoint_store
        async with self._lease():
            # Two resumers (a held call and a waker, two workers) can both read
            # the parked plan before either leases it. Once leased, the stored
            # state must still be the one read: if the run finished or moved on
            # meanwhile, this copy is stale. Step back rather than run it again.
            if store is not None and loaded is not None:
                stored = await store.read(self._run_id)
                if stored is None or load_state(stored).to_dict() != loaded:
                    raise RunInUse(self._run_id)
            if self._run_status is not None:
                await mark_running(store, self._run_id, self._run_status)  # resumed
            elif store is not None and supports_parking(store):
                await store.unpark(self._run_id)

            yield BusEvent.plan("orchestrator", plan=state.plan, resumed=True)

            self._set_agent_resume_keys()
            async with _ResumeHint(self._run_id, self._checkpoint_store, "Orchestration") as hint:
                async for event in self._execute_plan_stream(
                    goal,
                    plan,
                    completed,
                    state.replan_count,
                    task_states=state.tasks,
                    aborted=state.aborted,
                ):
                    if (
                        event.type in (EventType.DONE, EventType.PARKED)
                        and not event.parent_agent_id
                    ):
                        hint.done = True
                        await self._record_end(event)
                    yield event

    async def run_with_plan_stream(self, plan: Plan, goal: str) -> AsyncGenerator[BusEvent, None]:
        """Execute a caller-supplied plan, bypassing the LLM planner entirely.

        The plan is validated against the registered agents before execution.
        An ERROR event is yielded and the stream ends if validation fails.
        Everything downstream — parallel execution, replan-on-failure,
        synthesis, memory writes — is identical to ``run_stream``.
        """
        try:
            validate_plan(plan, set(self._agents.keys()))
        except PlanValidationError as exc:
            logger.error("Pre-built plan validation failed: %s", exc)
            yield BusEvent.error_event("orchestrator", error=str(exc))
            return

        logger.info(
            "Orchestrator run_id=%s pre-built plan (%d tasks)", self._run_id, len(plan.tasks)
        )
        self._tracer.start_run(self._run_id, goal)
        yield BusEvent.plan("orchestrator", plan=_plan_to_dict(plan), pre_built=True)

        self._set_agent_resume_keys()
        async with self._lease():  # one driver at a time, as for an agent run
            await self._write_orch_checkpoint(goal, plan, _initial_task_states(plan), 0)
            await mark_running(self._checkpoint_store, self._run_id, self._run_status)
            async with _ResumeHint(self._run_id, self._checkpoint_store, "Orchestration") as hint:
                async for event in self._execute_plan_stream(goal, plan, {}, 0):
                    if (
                        event.type in (EventType.DONE, EventType.PARKED)
                        and not event.parent_agent_id
                    ):
                        hint.done = True
                        await self._record_end(event)
                    yield event

    def _set_agent_resume_keys(self) -> None:
        """Tell every agent to print --resume <run_id> so humans resume the orchestration."""
        for agent in self._agents.values():
            agent._resume_key = self._run_id

    async def _execute_plan_stream(
        self,
        goal: str,
        plan: Plan,
        completed_init: dict[str, TaskResult],
        replan_count_init: int,
        *,
        task_states: dict[str, TaskState] | None = None,
        aborted: bool = False,
    ) -> AsyncGenerator[BusEvent, None]:
        """Shared execution loop for both run_stream and resume_stream."""
        completed: dict[str, TaskResult] = dict(completed_init)
        tasks: dict[str, TaskState] = dict(task_states or {})
        for t in plan.tasks:
            tasks.setdefault(t.id, TaskState(task_id=t.id, attempt=t._retry_count))
        # Outstanding work is what status says, not what is missing from the
        # results map — a task that failed and is queued for retry is in both.
        pending: list[Task] = [t for t in plan.tasks if tasks[t.id].status in _OUTSTANDING]
        replan_count = replan_count_init
        # Tasks whose agent parked: they stay RUNNING, and the orchestration
        # parks once nothing else can run (harness/parking.py).
        parked_tasks: dict[str, Any] = {}

        while pending and not aborted:
            self._guard.check()
            if await self._pause_wanted():
                yield await self._park_plan(goal, plan, tasks, replan_count, aborted, parked_tasks)
                return
            ready = [t for t in pending if all(dep in completed for dep in t.depends_on)]
            if not ready and parked_tasks:
                break  # the rest wait on a parked task
            if not ready:
                logger.warning(
                    "Dependency deadlock — remaining tasks: %s",
                    [t.id for t in pending],
                )
                break

            # Tasks still marked RUNNING were interrupted by a previous
            # process. Their agent's own checkpoint may still hold where it
            # got to, in which case the task continues instead of restarting.
            resume_states = await self._load_child_states(ready, tasks)

            for t in ready:
                tasks[t.id].status = TaskStatus.RUNNING
                tasks[t.id].instruction = t.instruction
                tasks[t.id].agent_ckp_id = self._child_ckp_id(t)
            await self._write_orch_checkpoint(goal, plan, tasks, replan_count, aborted)

            batch_results: dict[str, TaskResult] = {}
            batch_parked: dict[str, Any] = {}
            async for event in self._run_batch(
                goal,
                ready,
                batch_results,
                completed,
                resume_states=resume_states,
                parked_out=batch_parked,
            ):
                yield event
            parked_tasks.update(batch_parked)

            for t in ready:
                if t in pending:
                    pending.remove(t)
            completed.update(batch_results)
            for tid, result in batch_results.items():
                tasks[tid].status = TaskStatus.DONE if result.success else TaskStatus.FAILED
                tasks[tid].result = _task_result_to_dict(result)
            # Persisted as DONE/FAILED *before* the on_failure decisions below,
            # then again after each one. The previous code folded failures into
            # a "completed" map and checkpointed once, before deciding whether
            # to retry — so a crash in between left a record saying the task
            # was finished and it was never retried.
            await self._write_orch_checkpoint(goal, plan, tasks, replan_count, aborted)

            # Per-task replan / on_failure decisions
            for task in ready:
                result = batch_results.get(task.id)
                if result is None:
                    continue

                self._tracer.log(
                    "task_result",
                    task.agent_id,
                    {
                        "task_id": task.id,
                        "success": result.success,
                        "confidence": result.confidence,
                    },
                )
                yield BusEvent.task_done_task(
                    task.agent_id,
                    task_id=task.id,
                    success=result.success,
                    confidence=result.confidence,
                    answer=result.answer,
                    error=result.error,
                )

                if not should_replan(result, self._eval):
                    continue
                if replan_count >= self._eval.max_replan_count:
                    logger.warning(
                        "Max replans (%d) reached — continuing with low-confidence result",
                        self._eval.max_replan_count,
                    )
                    continue
                if task.on_failure == OnFailure.ABORT:
                    logger.error("Task %s failed with on_failure=abort", task.id)
                    aborted = True
                    # Recorded, so a crash before the checkpoint is deleted
                    # cannot let a resume re-run the task that aborted the run.
                    await self._write_orch_checkpoint(goal, plan, tasks, replan_count, aborted)
                    break
                if task.on_failure == OnFailure.SKIP:
                    logger.info("Task %s skipped (on_failure=skip)", task.id)
                    tasks[task.id].status = TaskStatus.SKIPPED
                    await self._write_orch_checkpoint(goal, plan, tasks, replan_count, aborted)
                    continue
                if task.on_failure == OnFailure.RETRY and task._retry_count < task.max_retries:
                    task._retry_count += 1
                    pending.insert(0, task)
                    tasks[task.id].status = TaskStatus.PENDING
                    tasks[task.id].attempt = task._retry_count
                    await self._write_orch_checkpoint(goal, plan, tasks, replan_count, aborted)
                    logger.info("Retrying task %s (attempt %d)", task.id, task._retry_count)
                    continue

                # REPLAN — rebuild remaining DAG from current state
                try:
                    new_plan = await self._replan(
                        goal=goal,
                        completed=list(completed.values()),
                        failed_result=result,
                        remaining_tasks=pending,
                    )
                except PlanValidationError as exc:
                    logger.warning(
                        "Replan produced an invalid plan (%s) — continuing with existing tasks",
                        exc,
                    )
                    continue
                pending = list(new_plan.tasks)
                replan_count += 1
                # The checkpoint used to keep the *original* plan, so resuming
                # after a replan rebuilt from a DAG the run had abandoned.
                plan = new_plan
                tasks = _reconcile_task_states(tasks, new_plan)
                await self._write_orch_checkpoint(goal, plan, tasks, replan_count, aborted)
                self._tracer.log(
                    "replan",
                    "orchestrator",
                    {
                        "replan_count": replan_count,
                        "trigger_task": task.id,
                        "new_task_count": len(pending),
                    },
                )
                fire(
                    self._memory.write_semantic_fact(
                        "orchestrator:last_replan_trigger",
                        {
                            "task_id": task.id,
                            "error": result.error,
                            "confidence": result.confidence,
                        },
                    )
                )
                fire(
                    self._memory.write_semantic_fact(
                        "orchestrator:last_replan_agents", [t.agent_id for t in new_plan.tasks]
                    )
                )
                yield BusEvent.replan(
                    "orchestrator",
                    replan_count=replan_count,
                    trigger_task=task.id,
                    new_task_count=len(pending),
                )

        if parked_tasks and not aborted:
            yield await self._park_plan(goal, plan, tasks, replan_count, aborted, parked_tasks)
            return

        all_results = list(completed.values())

        # ── Synthesize ─────────────────────────────────────────────────────────
        synthesis = await self._synthesize(goal, all_results)
        self._tracer.log("synthesis", "orchestrator", synthesis)
        yield BusEvent(
            type=EventType.SYNTHESIS,
            agent_id="orchestrator",
            payload=synthesis,
        )

        # ── Run-end memory write ───────────────────────────────────────────────
        await self._memory.write_run_end(
            goal=goal,
            agent_results=[
                {
                    "agent_id": r.agent_id,
                    "answer": r.answer,
                    "confidence": r.confidence,
                    "success": r.success,
                }
                for r in all_results
            ],
            trace=self._tracer.dump(),
        )

        # ── Final DONE — delete orchestrator checkpoint ────────────────────────
        await self._delete_orch_checkpoint()
        self._tracer.end_run()
        yield BusEvent.done(
            "orchestrator",
            payload={
                "run_id": self._run_id,
                "goal": goal,
                "answer": synthesis.get("answer", ""),
                "confidence": synthesis.get("confidence", 0.0),
                "conflicts": synthesis.get("conflicts", []),
                "unknowns": synthesis.get("unknowns", []),
                "replan_count": replan_count,
                # Flat fields preserved for back-compat; ``budget`` is the
                # forward-looking dict carrying tokens + per-call-site
                # breakdown alongside cost/time.
                "cost_usd": self._guard.cost,
                "elapsed_seconds": self._guard.elapsed,
                "budget": self._guard.snapshot(),
                "task_results": [
                    {
                        "task_id": r.task_id,
                        "agent_id": r.agent_id,
                        "success": r.success,
                        "confidence": r.confidence,
                    }
                    for r in all_results
                ],
            },
        )

    # ── Checkpoint helpers ────────────────────────────────────────────────────

    def _child_ckp_id(self, task: Task) -> str:
        """Checkpoint key of the agent running ``task``.

        Task-scoped, because a plan may name the same agent for two tasks and
        an agent-scoped key would have them overwrite each other.
        """
        return f"{self._run_id}:{task.id}:{task.agent_id}"

    async def _load_child_states(
        self, ready: list[Task], tasks: dict[str, TaskState]
    ) -> dict[str, Any]:
        """Load stored agent state for tasks that were interrupted mid-flight.

        Only ``RUNNING`` tasks qualify: that status means a previous process
        started the task and never recorded an outcome. Everything else either
        has not begun or has already finished.

        A missing or unreadable child checkpoint is not an error — the task
        simply restarts, which is what happened for every interrupted task
        before this existed.
        """
        from harness.runstate import RunState, load_state

        if self._checkpoint_store is None:
            return {}

        states: dict[str, Any] = {}
        for task in ready:
            state = tasks.get(task.id)
            if state is None or state.status is not TaskStatus.RUNNING:
                continue
            key = state.agent_ckp_id or self._child_ckp_id(task)
            try:
                stored = await self._checkpoint_store.read(key)
                child = load_state(stored) if stored else None
            except Exception as exc:  # noqa: BLE001 — restarting is always safe
                logger.warning("Ignoring unreadable child checkpoint %s: %s", key, exc)
                continue
            if isinstance(child, RunState) and not child.is_terminal:
                logger.info(
                    "Resuming task %s from agent checkpoint %s (step %d, phase %s)",
                    task.id,
                    key,
                    child.step,
                    child.phase.value,
                )
                states[task.id] = child
        return states

    async def _write_orch_checkpoint(
        self,
        goal: str,
        plan: Plan,
        tasks: dict[str, TaskState],
        replan_count: int,
        aborted: bool = False,
    ) -> None:
        if self._checkpoint_store is None:
            return
        await self._checkpoint_store.write(
            self._run_id,
            OrchestratorState(
                run_id=self._run_id,
                goal=goal,
                plan=_plan_to_dict(plan),
                tasks=dict(tasks),
                replan_count=replan_count,
                aborted=aborted,
                parked=self._parked,
            ).to_dict(),
        )

    async def _delete_orch_checkpoint(self) -> None:
        if self._checkpoint_store:
            await self._checkpoint_store.delete(self._run_id)

    # ── Blocking entry point (thin drain) ─────────────────────────────────────

    async def run(self, goal: str) -> dict:
        result: dict = {}
        async for event in self.run_stream(goal):
            if event.type == EventType.DONE:
                result = event.payload
        return result

    # ── Planning ──────────────────────────────────────────────────────────────

    async def _plan(self, goal: str, context: str = "") -> Plan:
        agent_descriptions = "\n".join(
            f"  {aid}: {getattr(agent, 'role', 'no description')}"
            for aid, agent in self._agents.items()
        )
        prompt = f"Goal: {goal}"

        mem_context = await self._memory.build_context(goal)
        if not mem_context.is_empty():
            prompt += f"\n\nRelevant context from memory:\n{mem_context.render()}"

        if context:
            prompt += f"\n\nAdditional context:\n{context}"

        response = await self._planner_llm.complete(
            system=PLAN_SYSTEM.format(agent_descriptions=agent_descriptions),
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            source="planner",
        )
        plan = _parse_plan(response)
        validate_plan(plan, set(self._agents.keys()))
        return plan

    async def _replan(
        self,
        goal: str,
        completed: list[TaskResult],
        failed_result: TaskResult,
        remaining_tasks: list[Task],
    ) -> Plan:
        agent_descriptions = "\n".join(
            f"  {aid}: {getattr(agent, 'role', 'no description')}"
            for aid, agent in self._agents.items()
        )
        replan_prompt = f"Replan for goal: {goal}"
        mem_context = await self._memory.build_context(goal)
        if not mem_context.is_empty():
            replan_prompt += f"\n\nRelevant context from memory:\n{mem_context.render()}"

        response = await self._planner_llm.complete(
            system=REPLAN_SYSTEM.format(
                agent_descriptions=agent_descriptions,
                completed=json.dumps(
                    [{"task_id": r.task_id, "answer": r.answer} for r in completed],
                    indent=2,
                ),
                failed_task=json.dumps(
                    {
                        "task_id": failed_result.task_id,
                        "answer": failed_result.answer,
                        "confidence": failed_result.confidence,
                        "error": failed_result.error,
                    },
                    indent=2,
                ),
                remaining=json.dumps(
                    [
                        {"id": t.id, "agent_id": t.agent_id, "instruction": t.instruction}
                        for t in remaining_tasks
                    ],
                    indent=2,
                ),
            ),
            messages=[{"role": "user", "content": replan_prompt}],
            response_format={"type": "json_object"},
            source="planner",
        )
        plan = _parse_plan(response)
        validate_plan(plan, set(self._agents.keys()))
        return plan

    # ── Execution: parallel batch with fan-in ─────────────────────────────────

    async def _run_batch(
        self,
        goal: str,
        ready: list[Task],
        results_out: dict[str, TaskResult],
        completed_results: dict[str, TaskResult] | None = None,
        resume_states: dict[str, Any] | None = None,
        parked_out: dict[str, Any] | None = None,
    ) -> AsyncGenerator[BusEvent, None]:
        """
        Run a batch of ready tasks in parallel, forwarding each agent's events
        upstream. When all tasks finish, results_out is populated with one
        TaskResult per task id.

        completed_results is used to inject upstream dependency outputs into
        each task's instruction so the agent has the context it needs.

        resume_states maps task id to stored agent state for tasks that were
        interrupted mid-flight; those continue from where their agent got to
        rather than starting over.
        """
        from harness.parking import ChildParked

        bus: asyncio.Queue = asyncio.Queue()
        DRIVER_DONE = object()

        async def drive(task: Task) -> None:
            registered = self._agents.get(task.agent_id)
            # Each task drives its own copy. A plan may put two independent
            # tasks on one agent, and BaseAgent holds a run's working memory
            # and task on the instance — shared, the second run overwrites the
            # first mid-flight and both return the second task's answer while
            # reporting success.
            agent = registered.clone_for_run(ckp_scope=task.id) if registered else None
            if agent is None:
                await bus.put(
                    (
                        task,
                        TaskResult(
                            task_id=task.id,
                            agent_id=task.agent_id,
                            answer="",
                            confidence=0.0,
                            steps=0,
                            success=False,
                            error=f"Agent '{task.agent_id}' not found in registry",
                        ),
                    )
                )
                await bus.put((task, DRIVER_DONE))
                return

            # Inject upstream dependency results into the instruction
            instruction = task.instruction
            if completed_results and task.depends_on:
                dep_parts = []
                for dep_id in task.depends_on:
                    dep_result = completed_results.get(dep_id)
                    if dep_result is not None and dep_result.answer:
                        dep_parts.append(
                            f"[Result from task {dep_id} "
                            f"(agent: {dep_result.agent_id})]:\n"
                            f"{dep_result.answer}"
                        )
                if dep_parts:
                    instruction = (
                        f"{task.instruction}\n\n"
                        f"--- Context from completed upstream tasks ---\n" + "\n\n".join(dep_parts)
                    )

            # _set_agent_resume_keys ran against the registered instances, so
            # carry the outer run id onto the copy this task actually drives.
            agent._resume_key = registered._resume_key or self._run_id
            # Parks go up, wakes come down: the task's agent parks into the
            # orchestration, and gets what woke it, and the approval answers.
            agent._parent = self
            agent._wake = self._wake
            agent._decisions = self._decisions

            resume_state = (resume_states or {}).get(task.id)
            stream = (
                agent._resume_stream(resume_state)
                if resume_state is not None
                else agent.run_stream(task=instruction, run_id=self._run_id)
            )

            last_done: dict | None = None
            last_error: str | None = None
            last_parked: dict[str, Any] | None = None
            try:
                async for event in stream:
                    if event.type == EventType.PARKED and not event.parent_agent_id:
                        last_parked = event.payload  # the orchestration parks instead
                        continue
                    if event.type == EventType.TASK_DONE:
                        last_done = event.payload
                    elif event.type == EventType.ERROR:
                        last_error = event.error
                    await bus.put((task, event))
            except Exception as e:
                logger.error(
                    "Task %s agent %s crashed: %s",
                    task.id,
                    task.agent_id,
                    e,
                )
                last_error = str(e)

            if last_parked is not None and last_done is None:
                await bus.put(
                    (
                        task,
                        ChildParked(
                            agent_id=task.agent_id,
                            ckp_id=str(last_parked.get("ckp_id") or ""),
                            parked=dict(last_parked.get("parked") or {}),
                        ),
                    )
                )
                await bus.put((task, DRIVER_DONE))
                return

            if last_done is not None:
                result = TaskResult(
                    task_id=task.id,
                    agent_id=task.agent_id,
                    answer=last_done.get("answer", ""),
                    confidence=last_done.get("confidence", 1.0),
                    steps=last_done.get("steps", 0),
                    success=True,
                    metadata=last_done.get("metadata", {}),
                )
            else:
                result = TaskResult(
                    task_id=task.id,
                    agent_id=task.agent_id,
                    answer="",
                    confidence=0.0,
                    steps=0,
                    success=False,
                    error=last_error or "agent stream ended without TASK_DONE",
                )
            if hasattr(self._memory, "write_agent_task_end"):
                try:
                    await self._memory.write_agent_task_end(
                        goal=goal,
                        task_id=task.id,
                        agent_id=task.agent_id,
                        instruction=instruction,
                        result={
                            "answer": result.answer,
                            "confidence": result.confidence,
                            "success": result.success,
                            "error": result.error,
                        },
                    )
                except Exception as e:
                    logger.warning("Per-agent memory write failed for task %s: %s", task.id, e)
            await bus.put((task, result))
            await bus.put((task, DRIVER_DONE))

        drivers = [asyncio.create_task(drive(t)) for t in ready]
        finished = 0
        try:
            while finished < len(ready):
                task, payload = await bus.get()
                if payload is DRIVER_DONE:
                    finished += 1
                elif isinstance(payload, BusEvent):
                    # Skip per-agent TASK_DONE; orchestrator re-emits a richer one
                    # in run_stream after building the TaskResult and applying
                    # replan / on_failure logic.
                    if payload.type != EventType.TASK_DONE:
                        # Wait for any active HITL gate to finish before yielding
                        # so concurrent agent output doesn't interleave with the
                        # approval banner or input prompt.
                        async with _hitl_stdout_lock:
                            pass
                        yield payload
                elif isinstance(payload, TaskResult):
                    results_out[task.id] = payload
                elif parked_out is not None and isinstance(payload, ChildParked):
                    parked_out[task.id] = payload
        finally:
            await asyncio.gather(*drivers, return_exceptions=True)

    # ── Synthesis ─────────────────────────────────────────────────────────────

    async def _synthesize(self, goal: str, results: list[TaskResult]) -> dict:
        results_text = json.dumps(
            [
                {
                    "agent_id": r.agent_id,
                    "answer": r.answer,
                    "confidence": r.confidence,
                    "success": r.success,
                    "error": r.error,
                }
                for r in results
            ],
            indent=2,
        )
        try:
            response = await self._synthesizer_llm.complete(
                system=SYNTHESIZE_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": f"Goal: {goal}\n\nAgent results:\n{results_text}",
                    }
                ],
                response_format={"type": "json_object"},
                source="synthesizer",
            )
            return parse_llm_json(response)
        except Exception as e:
            logger.error("Synthesis failed: %s", e)
            return {
                "answer": "\n".join(r.answer for r in results if r.answer),
                "confidence": 0.5,
                "conflicts": [],
                "unknowns": [f"Synthesis failed: {e}"],
            }


# ── Plan validation ───────────────────────────────────────────────────────────


class PlanValidationError(ValueError):
    """Raised when a plan fails structural validation before execution."""


def validate_plan(plan: Plan, known_agent_ids: set[str]) -> None:
    """Validate *plan* against the set of registered agent ids.

    Checks performed (all errors collected before raising):
      - At least one task
      - No duplicate task ids
      - Every agent_id exists in *known_agent_ids*
      - Every depends_on entry references a known task id
      - No dependency cycles
    """
    errors: list[str] = []

    if not plan.tasks:
        raise PlanValidationError("Plan has no tasks")

    task_ids = [t.id for t in plan.tasks]

    seen: set[str] = set()
    for tid in task_ids:
        if tid in seen:
            errors.append(f"duplicate task id {tid!r}")
        seen.add(tid)

    known_ids = set(task_ids)

    for task in plan.tasks:
        if task.agent_id not in known_agent_ids:
            errors.append(
                f"task {task.id!r} references unknown agent {task.agent_id!r}; "
                f"known: {', '.join(sorted(known_agent_ids))}"
            )
        for dep in task.depends_on:
            if dep not in known_ids:
                errors.append(
                    f"task {task.id!r} depends on unknown task {dep!r}; "
                    f"known task ids: {', '.join(sorted(known_ids))}"
                )

    # Only check for cycles once structure is otherwise valid.
    if not errors:
        cycle = _detect_cycle(plan.tasks)
        if cycle:
            errors.append(f"dependency cycle: {' → '.join(cycle)}")

    if errors:
        raise PlanValidationError(
            f"Plan validation failed ({len(errors)} error(s)):\n"
            + "\n".join(f"  • {e}" for e in errors)
        )


def _detect_cycle(tasks: list[Task]) -> list[str] | None:
    """Return the task ids forming a cycle, or None if the DAG is acyclic."""
    graph = {t.id: list(t.depends_on) for t in tasks}
    # 0=unvisited, 1=in-stack, 2=done
    state: dict[str, int] = {tid: 0 for tid in graph}
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for dep in graph.get(node, []):
            if dep not in state:
                continue
            if state[dep] == 1:
                return stack[stack.index(dep) :]
            if state[dep] == 0:
                result = visit(dep)
                if result is not None:
                    return result
        stack.pop()
        state[node] = 2
        return None

    for tid in list(graph):
        if state[tid] == 0:
            result = visit(tid)
            if result is not None:
                return result
    return None


# ── Helpers ───────────────────────────────────────────────────────────────────


# Statuses that mean "this task still needs to run". Everything else is
# terminal for the current attempt: a retry moves a task back to PENDING
# rather than being represented as a fourth state.
_OUTSTANDING = (TaskStatus.PENDING, TaskStatus.RUNNING)


def _initial_task_states(plan: Plan) -> dict[str, TaskState]:
    """A TaskState per planned task, all outstanding."""
    return {t.id: TaskState(task_id=t.id, attempt=t._retry_count) for t in plan.tasks}


def _reconcile_task_states(tasks: dict[str, TaskState], new_plan: Plan) -> dict[str, TaskState]:
    """Carry task states across a replan.

    A replanned DAG may drop task ids, reuse them with different
    instructions, or introduce new ones. Carrying a status onto an id whose
    instruction changed would claim work was done that nobody did, so a
    reused id whose instruction differs is reset. Dropped ids fall away with
    the plan that named them.
    """
    reconciled: dict[str, TaskState] = {}
    for task in new_plan.tasks:
        previous = tasks.get(task.id)
        if previous is not None and previous.instruction in (None, task.instruction):
            reconciled[task.id] = previous
        else:
            reconciled[task.id] = TaskState(task_id=task.id, attempt=task._retry_count)
    return reconciled


def _parse_plan(response: Any) -> Plan:
    data = parse_llm_json(response)

    tasks = [
        Task(
            id=t.get("id", f"t{i}"),
            agent_id=t["agent_id"],
            instruction=t["instruction"],
            depends_on=t.get("depends_on", []),
            on_failure=OnFailure(t.get("on_failure", "replan")),
            max_retries=int(t.get("max_retries", 1)),
        )
        for i, t in enumerate(data.get("tasks", []))
        if t.get("agent_id") and t.get("instruction")
    ]
    return Plan(tasks=tasks, rationale=data.get("rationale", ""))


def _task_result_to_dict(r: TaskResult) -> dict:
    return {
        "task_id": r.task_id,
        "agent_id": r.agent_id,
        "answer": r.answer,
        "confidence": r.confidence,
        "steps": r.steps,
        "success": r.success,
        "error": r.error,
        "metadata": r.metadata,
    }


def _task_result_from_dict(d: dict) -> TaskResult:
    return TaskResult(
        task_id=d["task_id"],
        agent_id=d["agent_id"],
        answer=d["answer"],
        confidence=d["confidence"],
        steps=d["steps"],
        success=d["success"],
        error=d.get("error"),
        metadata=d.get("metadata", {}),
    )


def _plan_from_dict(d: dict) -> Plan:
    """Restore a Plan from a checkpoint dict (inverse of :func:`_plan_to_dict`).

    Deliberately does *not* route through :func:`_parse_plan`. That function
    decodes untrusted LLM output, so it is forgiving by design: it silently
    drops tasks missing ``agent_id`` or ``instruction`` and re-derives absent
    ids positionally. Applied to a checkpoint those are the wrong semantics —
    a task quietly vanishing from a restored plan, or being renamed by its
    index, corrupts a run rather than tolerating a sloppy model.

    A checkpoint is our own output, so anything malformed here is a bug and
    should say so.
    """
    tasks = []
    for i, t in enumerate(d.get("tasks", [])):
        missing = [k for k in ("id", "agent_id", "instruction") if not t.get(k)]
        if missing:
            raise ValueError(
                f"Checkpointed plan task at index {i} is missing {', '.join(missing)}; "
                "the checkpoint is corrupt and cannot be resumed."
            )
        task = Task(
            id=t["id"],
            agent_id=t["agent_id"],
            instruction=t["instruction"],
            depends_on=t.get("depends_on", []),
            on_failure=OnFailure(t.get("on_failure", "replan")),
            max_retries=int(t.get("max_retries", 1)),
        )
        # ``_retry_count`` is init=False, so it has to be set after construction.
        # Without it a resumed run hands every task a fresh retry budget.
        task._retry_count = int(t.get("retry_count", 0))
        tasks.append(task)
    return Plan(tasks=tasks, rationale=d.get("rationale", ""))


def _plan_to_dict(plan: Plan) -> dict:
    return {
        "rationale": plan.rationale,
        "tasks": [
            {
                "id": t.id,
                "agent_id": t.agent_id,
                "instruction": t.instruction,
                "depends_on": t.depends_on,
                "on_failure": t.on_failure.value,
                "max_retries": t.max_retries,
                "retry_count": t._retry_count,
            }
            for t in plan.tasks
        ],
    }
