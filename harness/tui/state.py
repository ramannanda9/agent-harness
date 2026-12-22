"""The client side of an ACP session, as a plain model the terminal UI draws.

``Conversation`` implements the ACP ``Client`` methods an agent calls
(``session_update``, ``request_permission``) and keeps what they say as a
list of items: messages, thoughts, tool rows, plans, notices. Each change is
reported to a listener with the item that changed, so a UI updates one widget
instead of redrawing the screen. Nothing here imports Textual.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

from acp import schema


@dataclass
class Message:
    role: str  # "user" | "agent" | "steer"
    text: str


@dataclass
class Thought:
    text: str
    agent_id: str = ""


@dataclass
class ToolRow:
    tool_call_id: str
    title: str
    kind: str = "other"
    status: str = "pending"
    output: str = ""
    agent_id: str = ""
    parent_agent_id: str = ""


@dataclass
class PlanItem:
    content: str
    status: str


@dataclass
class Plan:
    entries: list[PlanItem]


@dataclass
class Notice:
    severity: str
    title: str
    description: str = ""


@dataclass
class PermissionAsk:
    """A question the agent is waiting on. Answer with :meth:`Conversation.answer`."""

    title: str
    options: list[tuple[str, str, str]]  # (option_id, name, kind)
    detail: str = ""
    tool_call_id: str = ""
    future: asyncio.Future[str | None] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )


Item = Message | Thought | ToolRow | Plan | Notice
Listener = Callable[[str, Any], None]  # (what changed, the item or value)
T = TypeVar("T", Message, Thought, ToolRow, Plan, Notice)


def _text(content: Any) -> str:
    return getattr(content, "text", "") or ""


def _strip_fence(text: str) -> str:
    """A command reply's text, without the ```text block it is sent in."""
    lines = text.strip().splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip("`") == "":
        return "\n".join(lines[1:-1])
    return text.strip()


def _harness_meta(update: Any) -> dict[str, Any]:
    meta = getattr(update, "field_meta", None) or {}
    harness = meta.get("harness") if isinstance(meta, dict) else None
    return harness if isinstance(harness, dict) else {}


class Conversation:
    """One session's transcript and live state, fed by an ACP agent."""

    def __init__(self, listener: Listener | None = None) -> None:
        self.listener: Listener = listener or (lambda what, item: None)
        self.session_id: str = ""
        self.items: list[Item] = []
        self.rows: dict[str, ToolRow] = {}
        self.mode: str = "default"
        self.modes: list[str] = ["default"]
        self.commands: dict[str, str] = {}  # name (without /) -> hint
        self.usage: tuple[int, int] | None = None  # tokens in context, window size
        self.asking: PermissionAsk | None = None
        self._agent_message: Message | None = None  # the answer being streamed
        # A command moved the agent to another session: (that session, its reply).
        self.moved_to: tuple[str, str] | None = None

    # ── what the UI calls ───────────────────────────────────────────────────

    def reset(
        self, session_id: str, *, mode: str = "default", modes: list[str] | None = None
    ) -> None:
        self.session_id = session_id
        self.items.clear()
        self.rows.clear()
        self.mode = mode
        self.modes = modes or [mode]
        self.usage = None
        self._agent_message = None
        self.listener("reset", session_id)

    def add_user(self, text: str, *, steer: bool = False) -> Message:
        message = Message("steer" if steer else "user", text)
        self._agent_message = None
        return self._add(message)

    def add_notice(self, severity: str, title: str, description: str = "") -> Notice:
        return self._add(Notice(severity, title, description))

    def answer(self, option_id: str | None) -> None:
        """Answer the pending permission question (None declines)."""
        ask, self.asking = self.asking, None
        if ask is not None and not ask.future.done():
            ask.future.set_result(option_id)
        self.listener("asking", None)

    def end_turn(self) -> None:
        """The turn ended: the next agent text starts a new message, rows still running stop."""
        self._agent_message = None
        for row in self.rows.values():
            if row.status in ("pending", "in_progress"):
                row.status = "failed"
                self.listener("row", row)
        if self.asking is not None:
            self.answer(None)

    # ── ACP Client methods ──────────────────────────────────────────────────

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        if self.session_id and session_id != self.session_id:
            return  # an update for a session this window no longer shows
        handler = getattr(self, f"_on_{update.session_update}", None)
        if handler is not None:
            handler(update)

    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[Any], **kwargs: Any
    ) -> schema.RequestPermissionResponse:
        detail = ""
        for content in getattr(tool_call, "content", None) or []:
            detail += _text(getattr(content, "content", None))
        ask = PermissionAsk(
            title=tool_call.title or "Allow this?",
            options=[(o.option_id, o.name, o.kind) for o in options],
            detail=detail,
            tool_call_id=tool_call.tool_call_id,
        )
        if self.asking is not None:
            self.answer(None)
        self.asking = ask
        self.listener("asking", ask)
        try:
            chosen = await ask.future
        except asyncio.CancelledError:
            chosen = None
        if chosen is None:
            return schema.RequestPermissionResponse(outcome=schema.DeniedOutcome())
        return schema.RequestPermissionResponse(outcome=schema.AllowedOutcome(option_id=chosen))

    def on_connect(self, conn: Any) -> None:
        pass

    # ── session/update kinds ────────────────────────────────────────────────

    def _add(self, item: T) -> T:
        self.items.append(item)
        self.listener("add", item)
        return item

    def _on_user_message_chunk(self, update: Any) -> None:
        self.add_user(_text(update.content))

    def _on_agent_message_chunk(self, update: Any) -> None:
        text = _text(update.content)
        meta = _harness_meta(update)
        moved = meta.get("session_id") if meta.get("command") else None
        if moved and moved != self.session_id:
            self.moved_to = (moved, _strip_fence(text))
            return
        whole = meta.get("answer")  # the server's last piece carries the full answer
        if self._agent_message is None:
            self._agent_message = self._add(Message("agent", whole if whole is not None else text))
        elif whole is not None:
            self._set_answer(whole)
        elif meta.get("draft_start"):
            self._set_answer(text)  # a new finish replaces one the run didn't accept
        else:
            self._agent_message.text += text
            self.listener("append", (self._agent_message, text))
        if whole is not None:
            self._agent_message = None  # complete: a follow-up turn's answer is a new message

    def _set_answer(self, text: str) -> None:
        message = self._agent_message
        assert message is not None
        if text.startswith(message.text):
            rest = text[len(message.text) :]
            if rest:
                message.text = text
                self.listener("append", (message, rest))
        else:
            message.text = text
            self.listener("replace", message)

    def _on_agent_thought_chunk(self, update: Any) -> None:
        text = _text(update.content).strip()
        meta = _harness_meta(update)
        if text:
            # The server already prefixes a sub-agent's thoughts with its name.
            self._add(
                Thought(text, meta.get("agent_id", "") if meta.get("parent_agent_id") else "")
            )

    def _on_tool_call(self, update: Any) -> None:
        meta = _harness_meta(update)
        row = ToolRow(
            tool_call_id=update.tool_call_id,
            title=update.title,
            kind=update.kind or "other",
            status=update.status or "pending",
            agent_id=meta.get("agent_id", ""),
            parent_agent_id=meta.get("parent_agent_id", ""),
        )
        self.rows[row.tool_call_id] = row
        self._add(row)

    def _on_tool_call_update(self, update: Any) -> None:
        row = self.rows.get(update.tool_call_id)
        if row is None:
            return
        if update.status:
            row.status = update.status
        if update.title:
            row.title = update.title
        for content in update.content or []:
            row.output += _text(getattr(content, "content", None))
        self.listener("row", row)

    def _on_plan(self, update: Any) -> None:
        self._add(Plan([PlanItem(e.content, e.status) for e in update.entries]))

    def _on_notice(self, update: Any) -> None:
        self.add_notice(update.severity, update.title, update.description or "")

    def _on_usage_update(self, update: Any) -> None:
        self.usage = (update.used, update.size)
        self.listener("usage", self.usage)

    def _on_current_mode_update(self, update: Any) -> None:
        self.mode = update.current_mode_id
        self.listener("mode", self.mode)

    def _on_available_commands_update(self, update: Any) -> None:
        self.commands = {
            c.name: (c.input.root.hint if c.input is not None else "")
            for c in update.available_commands
        }
        self.listener("commands", self.commands)
