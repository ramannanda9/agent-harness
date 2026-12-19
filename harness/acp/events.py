"""Turn harness ``BusEvent``s into Agent Client Protocol ``session/update``s.

One ``EventMapper`` per prompt turn. It keeps the little state the mapping
needs: which tool call id an observation closes, and the message id of the
turn's answer. Everything else is a straight translation, so a client that
speaks ACP (an editor, or the harness's own client) can draw a tool call as
one row that updates in place instead of two blocks of text.

Harness specifics ride in ``_meta["harness"]`` (agent id, parent agent id,
step), which ACP reserves for exactly this. Clients that don't know them
ignore them; the harness client uses them to nest sub-agent work.
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict, deque
from typing import Any, Literal

from acp import schema

from harness.events import BusEvent, EventType

Update = Any  # one of the session/update models in acp.schema
ToolKind = Literal[
    "read", "edit", "delete", "move", "search", "execute", "think", "fetch", "switch_mode", "other"
]

# Observation prefixes the agent loop writes when a call didn't do its job.
_FAILED_PREFIXES = (
    "Tool error (",
    "Error: tool '",
    "Denied by policy:",
    "Tool rejected by human",
    "Not run again after the run stopped",
)

# Tool name words -> ACP tool kind, checked in order. Kinds only choose an icon
# and treatment in the client; "other" is always a valid answer.
_KIND_WORDS: tuple[tuple[ToolKind, tuple[str, ...]], ...] = (
    ("execute", ("shell", "bash", "exec", "run", "command", "terminal", "python")),
    ("edit", ("write", "edit", "patch", "replace", "create", "append")),
    ("delete", ("delete", "remove", "rm")),
    ("move", ("move", "rename", "mv")),
    ("search", ("grep", "glob", "search", "find", "list", "ls", "query")),
    ("fetch", ("fetch", "http", "web", "url", "browse", "download")),
    ("read", ("read", "cat", "view", "open", "get", "load")),
)

_OUTPUT_LIMIT = 4000  # characters of a tool's output sent with its row


def tool_kind(tool: str) -> ToolKind:
    """ACP tool kind for a harness tool name (``shell`` -> ``execute``)."""
    words = [w for w in tool.lower().replace("-", "_").replace("/", "_").split("_") if w]
    for kind, names in _KIND_WORDS:
        if any(word in names for word in words):
            return kind
    return "other"


def tool_title(tool: str, args: dict[str, Any], agent_id: str = "") -> str:
    """One line a person can read: the command for a shell, else the main argument."""
    main = ""
    for key in ("command", "cmd", "path", "file", "url", "query", "pattern", "task"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            main = value.strip().splitlines()[0]
            break
    if not main and args:
        main = json.dumps(args, ensure_ascii=False, default=str)
    if len(main) > 120:
        main = main[:119] + "…"
    title = f"{tool}: {main}" if main else tool
    return f"[{agent_id}] {title}" if agent_id else title


def failed(observation: str) -> bool:
    """True when the observation reports that the call failed or didn't run."""
    return observation.startswith(_FAILED_PREFIXES)


def text_block(text: str) -> schema.TextContentBlock:
    return schema.TextContentBlock(text=text)


def _clip(text: str) -> str:
    if len(text) <= _OUTPUT_LIMIT:
        return text
    half = _OUTPUT_LIMIT // 2
    return f"{text[:half]}\n… {len(text) - _OUTPUT_LIMIT:,} characters elided …\n{text[-half:]}"


def _meta(event: BusEvent, **extra: Any) -> dict[str, Any]:
    harness: dict[str, Any] = {"agent_id": event.agent_id}
    if event.parent_agent_id:
        harness["parent_agent_id"] = event.parent_agent_id
    harness.update({k: v for k, v in extra.items() if v is not None})
    return {"harness": harness}


class EventMapper:
    """Maps one turn's events to ACP updates. ``root`` is the coordinator id."""

    def __init__(self, root: str) -> None:
        self._root = root
        self._open: dict[tuple[str, str, Any], deque[str]] = defaultdict(deque)
        self.answer: str | None = None  # the coordinator's final answer, once seen
        self.error: str | None = None

    def map(self, event: BusEvent) -> list[Update]:
        handler = _HANDLERS.get(event.type)
        return handler(self, event) if handler is not None else []

    def open_call(self, agent_id: str, tool: str, step: Any) -> str | None:
        """Id of the newest row still running for this agent's call, if any."""
        ids = self._open.get((agent_id, tool, step))
        return ids[-1] if ids else None

    def close_open_calls(self) -> list[Update]:
        """Mark calls still running as failed: the turn ended (cancelled) under them."""
        updates: list[Update] = []
        for ids in self._open.values():
            while ids:
                updates.append(schema.ToolCallProgress(tool_call_id=ids.popleft(), status="failed"))
        return updates

    # ── handlers ────────────────────────────────────────────────────────────

    def _is_root(self, event: BusEvent) -> bool:
        return not event.parent_agent_id and event.agent_id == self._root

    def _thought(self, event: BusEvent) -> list[Update]:
        thought = str(event.payload.get("thought") or "").strip()
        if not thought:
            return []
        prefix = "" if self._is_root(event) else f"[{event.agent_id}] "
        return [
            schema.AgentThoughtChunk(
                content=text_block(prefix + thought + "\n"), field_meta=_meta(event)
            )
        ]

    def _action(self, event: BusEvent) -> list[Update]:
        p = event.payload
        tool = str(p.get("tool") or "tool")
        args: dict[str, Any] = p["args"] if isinstance(p.get("args"), dict) else {}
        call_id = f"call_{uuid.uuid4().hex[:12]}"
        self._open[(event.agent_id, tool, p.get("step"))].append(call_id)
        label = "" if self._is_root(event) else event.agent_id
        return [
            schema.ToolCallStart(
                tool_call_id=call_id,
                title=tool_title(tool, args, label),
                name=tool,
                kind=tool_kind(tool),
                status="in_progress",
                raw_input=args,
                field_meta=_meta(event, step=p.get("step")),
            )
        ]

    def _observation(self, event: BusEvent) -> list[Update]:
        p = event.payload
        tool = str(p.get("tool") or "tool")
        ids = self._open.get((event.agent_id, tool, p.get("step")))
        if not ids:
            return []  # an observation with no row (e.g. a resumed run's earlier step)
        call_id = ids.popleft()
        text = str(p.get("observation") or "")
        return [
            schema.ToolCallProgress(
                tool_call_id=call_id,
                status="failed" if failed(text) else "completed",
                content=[schema.ContentToolCallContent(content=text_block(_clip(text)))]
                if text
                else None,
                field_meta=_meta(event, step=p.get("step")),
            )
        ]

    def _plan_proposed(self, event: BusEvent) -> list[Update]:
        raw = event.payload.get("plan")
        plan: dict[str, Any] = raw if isinstance(raw, dict) else {}
        entries = [
            schema.PlanEntry(
                content=str(step.get("intent") or step.get("tool") or "step"),
                priority="medium",
                status="pending",
            )
            for step in plan.get("steps") or []
            if isinstance(step, dict)
        ]
        return [schema.AgentPlanUpdate(entries=entries, field_meta=_meta(event))]

    def _plan(self, event: BusEvent) -> list[Update]:
        plan = event.payload.get("plan")
        tasks = (plan.get("tasks") if isinstance(plan, dict) else None) or []
        entries = [
            schema.PlanEntry(
                content=f"{t.get('agent_id', '')}: {t.get('instruction', '')}".strip(": "),
                priority="medium",
                status="pending",
            )
            for t in tasks
            if isinstance(t, dict)
        ]
        return [schema.AgentPlanUpdate(entries=entries, field_meta=_meta(event))]

    def _context(self, event: BusEvent) -> list[Update]:
        if not self._is_root(event):
            return []
        p = event.payload
        size = int(p.get("max_tokens") or 0)
        if size <= 0:
            return []
        return [
            schema.UsageUpdate(
                used=max(0, int(p.get("tokens") or 0)),
                size=size,
                field_meta=_meta(
                    event,
                    tokens_in=p.get("tokens_in"),
                    tokens_out=p.get("tokens_out"),
                    cache_read_tokens=p.get("cache_read_tokens"),
                ),
            )
        ]

    def _notice(self, severity: str, title: str, event: BusEvent, detail: str = "") -> Update:
        return schema.SessionUpdateNotice(
            severity=severity,
            title=title,
            description=detail or None,
            field_meta=_meta(event),
        )

    def _guidance(self, event: BusEvent) -> list[Update]:
        text = str(event.payload.get("text") or "")
        return [self._notice("info", "Steered", event, text)]

    def _memory(self, event: BusEvent) -> list[Update]:
        before = event.payload.get("before") or {}
        after = event.payload.get("after") or {}
        return [
            self._notice(
                "info",
                "Memory summarized",
                event,
                f"{int(before.get('tokens') or 0):,} -> {int(after.get('tokens') or 0):,} tokens",
            )
        ]

    def _parked(self, event: BusEvent) -> list[Update]:
        parked = event.payload.get("parked") or {}
        return [
            self._notice(
                "warning",
                f"Paused: {parked.get('reason', 'parked')}",
                event,
                f"resume key {event.payload.get('ckp_id')}",
            )
        ]

    def _approval_pending(self, event: BusEvent) -> list[Update]:
        p = event.payload
        task = p.get("task_id")
        args = json.dumps(p.get("args", {}), default=str)
        return [
            self._notice(
                "warning",
                f"Background task {task} waits for approval",
                event,
                f"{p.get('tool')} {args[:200]}\n/tasks approve {task}  |  /tasks deny {task}",
            )
        ]

    def _task_done(self, event: BusEvent) -> list[Update]:
        if not self._is_root(event):
            return []
        answer = str(event.payload.get("answer") or "")
        self.answer = answer
        if not answer:
            return []
        return [schema.AgentMessageChunk(content=text_block(answer), field_meta=_meta(event))]

    def _error(self, event: BusEvent) -> list[Update]:
        error = event.error or "unknown error"
        if self._is_root(event) or event.agent_id == self._root:
            self.error = error
        return [self._notice("error", "Error", event, error)]


_HANDLERS = {
    EventType.THOUGHT: EventMapper._thought,
    EventType.ACTION: EventMapper._action,
    EventType.OBSERVATION: EventMapper._observation,
    EventType.PLAN_PROPOSED: EventMapper._plan_proposed,
    EventType.PLAN: EventMapper._plan,
    EventType.CONTEXT: EventMapper._context,
    EventType.HUMAN_GUIDANCE: EventMapper._guidance,
    EventType.MEMORY: EventMapper._memory,
    EventType.PARKED: EventMapper._parked,
    EventType.APPROVAL_PENDING: EventMapper._approval_pending,
    EventType.TASK_DONE: EventMapper._task_done,
    EventType.ERROR: EventMapper._error,
}
