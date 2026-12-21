"""Terminal client for agents that speak ACP: the harness's own, or any other.

Layout, top to bottom: the conversation (scrolls, sticks to the bottom), a
permission bar when the agent is asking, the input box, a status line.

- ``›`` your messages; ``↳`` a message sent while the agent works (it steers).
- Answers render as markdown as they arrive.
- Each tool call is one row: ``⏺`` running, ``✓`` done, ``✗`` failed. Its
  output is folded under it (click, or ctrl+o for all).
- Thoughts are dim lines (ctrl+t hides them).

Keys: Enter sends, ctrl+j adds a line, ↑/↓ walk history, Tab completes a
slash command, Esc cancels the turn (or declines a question), shift+tab
switches plan mode, ctrl+c quits. When the agent asks, press the option's
number, ``y`` for the first allow, ``n`` to reject.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from typing import Any, cast

import acp
from acp import schema
from rich.markup import escape
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message as TextualMessage
from textual.widgets import Collapsible, Markdown, Static, TextArea

from harness.tui.state import (
    Conversation,
    Message,
    Notice,
    PermissionAsk,
    Plan,
    Thought,
    ToolRow,
)

logger = logging.getLogger(__name__)

Connector = Callable[[Conversation], AbstractAsyncContextManager[Any]]

# Commands this window answers itself: in ACP the client owns which session it shows.
CLIENT_COMMANDS = {
    "new": "Start a new session",
    "switch": "Load an existing session: /switch <id>",
    "end": "Quit",
    "quit": "Quit",
}

_ICONS = {"pending": "○", "in_progress": "⏺", "completed": "✓", "failed": "✗"}
_PLAN_MARKS = {"pending": "☐", "in_progress": "◐", "completed": "☑"}
_SEVERITY = {"info": "cyan", "warning": "yellow", "error": "red"}


def _tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.3g}M"
    if n >= 1_000:
        return f"{n / 1_000:.3g}k"
    return str(n)


def context_label(used: int, size: int) -> str:
    """``context 4.2k / 1M (0.4%)``: counts, so a large window never reads 0%."""
    share = 100 * used / size
    percent = f"{share:.1f}%" if share < 10 else f"{share:.0f}%"
    return f"context {_tokens(used)} / {_tokens(size)} ({percent})"


def spawn(command: list[str], cwd: str | None = None, log: str | None = None) -> Connector:
    """Connector that starts the agent as a subprocess, as an editor would.

    The agent gets this process's whole environment (API keys, AH_PROVIDER, …):
    it is your own command, run as a shell would run it. The ACP SDK alone
    passes only HOME, PATH and a few others. Its stderr (warnings, tracebacks,
    stray prints) goes to ``log``, a file in the temp directory by default.
    """
    log_path = log or os.path.join(tempfile.gettempdir(), "agent-harness-tui.log")

    @contextlib.asynccontextmanager
    async def connect(conversation: Conversation) -> AsyncIterator[Any]:
        with open(log_path, "ab") as quiet:
            async with acp.spawn_agent_process(
                cast(acp.Client, conversation),
                command[0],
                *command[1:],
                cwd=cwd,
                env=dict(os.environ),
                transport_kwargs={"stderr": quiet},
            ) as (conn, _process):
                yield conn

    connect.log_path = log_path  # type: ignore[attr-defined]
    return connect


# ── widgets ──────────────────────────────────────────────────────────────────


class ToolRowView(Collapsible):
    """One tool call: icon, title, and its output folded underneath."""

    def __init__(self, row: ToolRow) -> None:
        self.row = row
        self.output = Static("", classes="output", markup=False)
        super().__init__(
            self.output,
            title=self._label(),
            collapsed=True,
            collapsed_symbol="▸",
            expanded_symbol="▾",
            classes="tool",
        )
        self.refresh_row()

    def _label(self) -> str:
        return f"{_ICONS.get(self.row.status, '○')} {self.row.title}"

    def refresh_row(self) -> None:
        self.title = self._label()
        self.set_class(self.row.status == "failed", "failed")
        self.set_class(self.row.status == "completed", "done")
        self.set_class(bool(self.row.parent_agent_id), "nested")
        self.output.update(self.row.output or "(no output)")


class PromptInput(TextArea):
    """Enter sends; ctrl+j adds a line; ↑/↓ history; Tab completes /commands."""

    class Submitted(TextualMessage):
        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(soft_wrap=True, show_line_numbers=False, **kwargs)
        self.sent: list[str] = []
        self._back = 0  # how far back in history; 0 = the draft
        self._draft = ""
        self.complete: Callable[[str], str | None] = lambda text: None
        self.intercept: Callable[[events.Key], bool] = lambda event: False

    async def _on_key(self, event: events.Key) -> None:
        if self.intercept(event):
            event.prevent_default()
            event.stop()
            return
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            text = self.text.strip()
            if text:
                self.sent.append(text)
                self._back = 0
                self.clear()
                self.post_message(self.Submitted(text))
            return
        if event.key == "ctrl+j":
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        if event.key == "tab":
            event.prevent_default()
            event.stop()
            done = self.complete(self.text)
            if done is not None:
                self.load_text(done)
                self.move_cursor(self.document.end)
            return
        if event.key in ("up", "down") and self._walk_history(event.key):
            event.prevent_default()
            event.stop()
            return
        await super()._on_key(event)

    def _walk_history(self, key: str) -> bool:
        row = self.cursor_location[0]
        last_row = self.document.line_count - 1
        if key == "up" and (row != 0 or self._back >= len(self.sent)):
            return False
        if key == "down" and (row != last_row or self._back == 0):
            return False
        if self._back == 0:
            self._draft = self.text
        self._back += 1 if key == "up" else -1
        self.load_text(self.sent[-self._back] if self._back else self._draft)
        self.move_cursor(self.document.end)
        return True


class HarnessTui(App[None]):
    TITLE = "agent-harness"
    CSS = """
    Screen { layout: vertical; }
    #log { height: 1fr; padding: 0 1; }
    .user { color: $text; text-style: bold; margin-top: 1; }
    .steer { color: $text-muted; text-style: italic; }
    .thought { color: $text-muted; text-style: italic; }
    .hide-thoughts .thought { display: none; }
    Markdown { margin: 1 0 0 0; padding: 0; }
    .tool { border: none; padding: 0; margin: 0; background: transparent; }
    .tool.nested { margin-left: 2; }
    .tool > Contents { padding: 0 0 0 3; }
    .tool.done CollapsibleTitle { color: $success; }
    .tool.failed CollapsibleTitle { color: $error; }
    .output { color: $text-muted; }
    .plan { margin: 1 0 0 0; }
    #ask { display: none; border: round $warning; padding: 0 1; height: auto; }
    #ask.open { display: block; }
    #input { height: auto; max-height: 8; min-height: 3; border: round $primary; }
    #status { height: 1; color: $text-muted; padding: 0 1; }
    """

    BINDINGS = [
        Binding("escape", "escape", "cancel", show=False, priority=True),
        Binding("shift+tab", "toggle_mode", "plan mode", show=False, priority=True),
        Binding("ctrl+o", "toggle_rows", "expand tools", show=False),
        Binding("ctrl+t", "toggle_thoughts", "thoughts", show=False),
        Binding("ctrl+c", "quit", "quit", show=False, priority=True),
    ]

    def __init__(
        self, connect: Connector, *, session_id: str | None = None, cwd: str | None = None
    ) -> None:
        super().__init__()
        self._connect = connect
        self._resume = session_id
        self._cwd = cwd or os.getcwd()
        self.conversation = Conversation(self._changed)
        self.conn: Any = None
        self.ready = asyncio.Event()
        self.turn: asyncio.Task[Any] | None = None
        self._working = False
        self._started = 0.0
        self._changes: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._views: dict[int, Any] = {}
        self._drawn: dict[int, str] = {}  # the text each message view shows
        self._disconnect = asyncio.Event()
        self._background: set[asyncio.Task[Any]] = set()

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")
        with Vertical(id="ask"):
            yield Static(id="ask-title", markup=False)
            yield Static(id="ask-options")
        yield PromptInput(id="input")
        yield Static(id="status")

    async def on_mount(self) -> None:
        self.query_one("#log", VerticalScroll).anchor()
        prompt = self.query_one(PromptInput)
        prompt.complete = self._complete
        prompt.intercept = self._answer_key
        prompt.focus()
        self.run_worker(self._apply_changes(), exclusive=False, group="ui")
        self.run_worker(self._session(), exclusive=False, group="session")
        self.set_interval(0.5, self._refresh_status)
        self._refresh_status()

    # ── connection ──────────────────────────────────────────────────────────

    async def _session(self) -> None:
        try:
            async with self._connect(self.conversation) as conn:
                self.conn = conn
                await conn.initialize(
                    protocol_version=acp.PROTOCOL_VERSION,
                    harness={"session_commands": True},  # we follow /switch, /new, /delete
                )
                await self._new()
                if self._resume:  # the agent's own /switch: opens it, or starts it by that name
                    await self._prompt(f"/switch {self._resume}")
                self.ready.set()
                await self._disconnect.wait()
        except Exception as exc:  # noqa: BLE001 — show it; the window stays readable
            log = getattr(self._connect, "log_path", None)
            detail = f"{exc}" + (f" — the agent's output is in {log}" if log else "")
            self.conversation.add_notice("error", "Agent connection failed", detail)
        finally:
            self.conn = None

    async def _new(self) -> None:
        response = await self.conn.new_session(cwd=self._cwd)
        self._show_session(response.session_id, response.modes)

    async def _follow(self, moved: tuple[str, str]) -> None:
        """A command (/switch, /new, /delete) left the agent in another session: show it."""
        session_id, reply = moved
        try:
            await self._load(session_id)
        except acp.RequestError:  # nothing saved in it yet: an empty session
            self.conversation.reset(session_id)
        if reply:
            self.conversation.add_notice("info", reply)

    async def _load(self, session_id: str) -> None:
        self.conversation.reset(session_id)
        response = await self.conn.load_session(cwd=self._cwd, session_id=session_id)
        modes = getattr(response, "modes", None) if response is not None else None
        if modes is not None:
            self.conversation.mode = modes.current_mode_id
            self.conversation.modes = [m.id for m in modes.available_modes]

    def _show_session(self, session_id: str, modes: Any) -> None:
        if modes is not None:
            self.conversation.reset(
                session_id,
                mode=modes.current_mode_id,
                modes=[m.id for m in modes.available_modes],
            )
        else:
            self.conversation.reset(session_id)

    # ── sending ─────────────────────────────────────────────────────────────

    async def on_prompt_input_submitted(self, message: PromptInput.Submitted) -> None:
        await self.send(message.text)

    async def send(self, text: str) -> None:
        if text.startswith("/") and await self._client_command(text):
            return
        if self.conn is None:
            self.conversation.add_notice("warning", "Not connected yet")
            return
        if self.busy and text.startswith("/"):
            self.conversation.add_notice(
                "warning", f"{text.split()[0]} runs between turns", "Wait, or press Esc to cancel."
            )
            return
        if self.busy:
            # The agent reads it before its next step instead of after the turn.
            self.conversation.add_user(text, steer=True)
            self._spawn(
                self.conn.prompt(session_id=self.conversation.session_id, prompt=_blocks(text))
            )
            return
        self.conversation.add_user(text)
        self._working = True  # before the task runs, so a second Enter steers instead
        self._started = time.monotonic()
        self.turn = asyncio.create_task(self._prompt(text))

    @property
    def busy(self) -> bool:
        return self._working

    async def _prompt(self, text: str) -> None:
        try:
            response = await self.conn.prompt(
                session_id=self.conversation.session_id, prompt=_blocks(text)
            )
            if response.stop_reason == "cancelled":
                self.conversation.add_notice("warning", "Cancelled")
            moved = self.conversation.moved_to
            if moved is not None:
                self.conversation.moved_to = None
                await self._follow(moved)
        except Exception as exc:  # noqa: BLE001
            self.conversation.add_notice("error", "The turn failed", str(exc))
        finally:
            self._working = False
            self.conversation.end_turn()
            self._refresh_status()

    async def _client_command(self, text: str) -> bool:
        name = text[1:].partition(" ")[0].lower()
        if name in ("end", "quit"):
            self.exit()
            return True
        return False  # every other command is the agent's, /switch and /new included

    def _complete(self, text: str) -> str | None:
        if not text.startswith("/") or " " in text:
            return None
        typed = text[1:].lower()
        names = sorted(set(self.conversation.commands) | set(CLIENT_COMMANDS))
        matches = [n for n in names if n.startswith(typed)]
        if not matches:
            return None
        if len(matches) == 1:
            return f"/{matches[0]} "
        prefix = os.path.commonprefix(matches)
        if len(prefix) == len(typed):
            self.notify("  ".join(f"/{m}" for m in matches), timeout=4)
        return f"/{prefix}"

    # ── actions ─────────────────────────────────────────────────────────────

    async def action_escape(self) -> None:
        if self.conversation.asking is not None:
            self.conversation.answer(None)
        elif self.busy and self.conn is not None:
            await self.conn.cancel(session_id=self.conversation.session_id)

    async def action_toggle_mode(self) -> None:
        if self.conn is None or "plan" not in self.conversation.modes:
            return
        mode = "default" if self.conversation.mode == "plan" else "plan"
        await self.conn.set_session_mode(session_id=self.conversation.session_id, mode_id=mode)
        self.conversation.mode = mode
        self._refresh_status()

    def action_toggle_rows(self) -> None:
        rows = list(self.query(ToolRowView))
        expand = any(r.collapsed for r in rows)
        for row in rows:
            row.collapsed = not expand

    def action_toggle_thoughts(self) -> None:
        self.query_one("#log").toggle_class("hide-thoughts")

    async def on_key(self, event: events.Key) -> None:
        if self._answer_key(event):
            event.prevent_default()
            event.stop()

    def _answer_key(self, event: events.Key) -> bool:
        """While the agent asks: a number picks that option, y allows, n rejects."""
        ask = self.conversation.asking
        if ask is None:
            return False
        chosen: str | None = None
        if event.character and event.character.isdigit():
            index = int(event.character) - 1
            if 0 <= index < len(ask.options):
                chosen = ask.options[index][0]
        elif event.character in ("y", "Y"):
            chosen = next((o[0] for o in ask.options if o[2].startswith("allow")), None)
        elif event.character in ("n", "N"):
            chosen = next((o[0] for o in ask.options if o[2].startswith("reject")), None)
        if chosen is None:
            return False
        self.conversation.answer(chosen)
        return True

    async def action_quit(self) -> None:
        self._disconnect.set()
        self.exit()

    # ── drawing ─────────────────────────────────────────────────────────────

    async def _catch_up(self, message: Message) -> None:
        """Bring a message's view to its current text.

        Changes are drawn after they happen, so the text may have moved on
        (a view mounted late already has it): draw only what the view lacks.
        """
        view = self._views.get(id(message))
        if not isinstance(view, Markdown):
            return
        drawn, text = self._drawn.get(id(message), ""), message.text
        if text == drawn:
            return
        self._drawn[id(message)] = text
        if text.startswith(drawn):
            await view.append(text[len(drawn) :])
        else:
            await view.update(text)

    def _changed(self, what: str, item: Any) -> None:
        self._changes.put_nowait((what, item))
        if what in ("usage", "mode"):
            self._refresh_status()

    async def settle(self) -> None:
        """Wait until every change so far is on screen (for tests)."""
        await self._changes.join()

    async def _apply_changes(self) -> None:
        log = self.query_one("#log", VerticalScroll)
        while True:
            what, item = await self._changes.get()
            try:
                await self._apply(log, what, item)
            except Exception:  # noqa: BLE001 — one bad update must not stop drawing
                logger.exception("could not draw %s", what)
            finally:
                self._changes.task_done()

    async def _apply(self, log: VerticalScroll, what: str, item: Any) -> None:
        if what == "reset":
            await log.remove_children()
            self._views.clear()
            self._drawn.clear()
        elif what == "add":
            view = _view_for(item)
            self._views[id(item)] = view
            if isinstance(view, Markdown):
                self._drawn[id(item)] = item.text
            await log.mount(view)
        elif what in ("append", "replace"):
            await self._catch_up(item[0] if what == "append" else item)
        elif what == "row":
            view = self._views.get(id(item))
            if isinstance(view, ToolRowView):
                view.refresh_row()
        elif what == "asking":
            self._show_ask(item)

    def _show_ask(self, ask: PermissionAsk | None) -> None:
        bar = self.query_one("#ask")
        bar.set_class(ask is not None, "open")
        if ask is None:
            return
        title = ask.title + (f"\n{ask.detail}" if ask.detail else "")
        self.query_one("#ask-title", Static).update(title)
        options = "   ".join(
            f"[b]{i}[/b] {escape(name)}" for i, (_, name, _) in enumerate(ask.options, start=1)
        )
        self.query_one("#ask-options", Static).update(f"{options}   [dim]esc declines[/dim]")

    def _refresh_status(self) -> None:
        with contextlib.suppress(Exception):
            c = self.conversation
            parts = [f"session {c.session_id[:8]}" if c.session_id else "connecting…"]
            parts.append(f"{c.mode} mode" + (" (shift+tab)" if "plan" in c.modes else ""))
            if c.usage and c.usage[1]:
                parts.append(context_label(*c.usage))
            if self.busy:
                parts.append(f"working {time.monotonic() - self._started:.0f}s · esc cancels")
            self.query_one("#status", Static).update(" · ".join(parts))

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)


def _view_for(item: Any) -> Any:
    if isinstance(item, Message):
        if item.role == "agent":
            return Markdown(item.text)
        mark = "↳" if item.role == "steer" else "›"
        return Static(f"{mark} {item.text}", classes=item.role, markup=False)
    if isinstance(item, Thought):
        who = f"[{item.agent_id}] " if item.agent_id else ""
        return Static(f"∴ {who}{item.text}", classes="thought", markup=False)
    if isinstance(item, ToolRow):
        return ToolRowView(item)
    if isinstance(item, Plan):
        lines = [f"{_PLAN_MARKS.get(e.status, '☐')} {escape(e.content)}" for e in item.entries]
        return Static("[b]Plan[/b]\n" + "\n".join(lines), classes="plan")
    if isinstance(item, Notice):
        color = _SEVERITY.get(item.severity, "white")
        body = f"[{color}]● {escape(item.title)}[/{color}]"
        if item.description:
            body += f" [dim]{escape(item.description)}[/dim]"
        return Static(body, classes="notice")
    return Static(escape(str(item)))


def _blocks(text: str) -> list[schema.TextContentBlock]:
    return [schema.TextContentBlock(text=text)]
