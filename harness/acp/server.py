"""Serve a ``PersistentAgent`` over the Agent Client Protocol.

The agent runs as a process that speaks JSON-RPC on stdio; the client (an
editor such as Zed, or the harness's own terminal client) starts it, sends
prompts, and draws what comes back. Nothing about the agent changes: a
prompt is one ``PersistentAgent.chat`` turn, its events become
``session/update`` notifications (see ``harness.acp.events``), and approvals
the terminal used to ask become ``session/request_permission`` requests.

What maps to what:

- ``session/new`` / ``session/load`` / ``session/list`` -> the session store.
  Loading replays the stored transcript as message chunks.
- ``session/prompt`` -> one chat turn. A prompt that starts with a slash
  command runs the command instead. A prompt that arrives while a turn is
  running in the same session steers that turn (``PersistentAgent.steer``)
  and answers when the turn ends. Steering that came too late for the turn to
  read runs as a follow-up turn; cancelling discards it.
- ``session/cancel`` -> the turn's task is cancelled, as Esc does in the
  terminal: nothing from the cancelled turn is written to the session.
- modes ``default`` / ``plan`` -> plan mode off / on.
- ``_harness/steer`` (extension) -> steer explicitly, answered at once.

One turn runs at a time across sessions: a ``PersistentAgent`` drives one
coordinator, so a prompt for another session waits for the running turn.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.metadata
import logging
import os
import re
import uuid
from typing import Any, Literal

import acp
from acp import schema

from harness.acp.events import EventMapper, text_block, tool_kind, tool_title
from harness.agent_tree import iter_agents
from harness.hitl import ApprovalRequest, ApprovalResponse, PlanApprovalResponse
from harness.persistent import PersistentAgent
from harness.persistent_controls import PersistentCommandHandler, slash_command_specs

logger = logging.getLogger(__name__)

StopReason = Literal["end_turn", "max_tokens", "max_turn_requests", "refusal", "cancelled"]

# Commands that move between sessions belong to the client's own session
# controls in ACP (the client names the session on every request).
_CLIENT_OWNED_COMMANDS = frozenset({"/switch", "/new", "/delete", "/end"})

_MODES = (
    schema.SessionMode(id="default", name="Default", description="Run each turn directly"),
    schema.SessionMode(
        id="plan", name="Plan", description="Propose a plan and wait for approval first"
    ),
)

# Permission option ids, and what each means to the harness approver.
_ALLOW_ONCE, _ALLOW_SESSION, _ALLOW_ALWAYS, _REJECT = "allow", "allow_session", "always", "reject"
_PLAN_APPROVE, _PLAN_REJECT = "approve_plan", "reject_plan"


class HarnessAcpAgent:
    """An ACP agent backed by a ``PersistentAgent``. Serve it with :func:`serve`."""

    def __init__(
        self, app: PersistentAgent, *, name: str = "agent-harness", stream_answer: bool = True
    ) -> None:
        """``stream_answer`` turns on the coordinator's ``stream_tokens``, so the
        answer reaches the client as it is written; pass False to send it whole
        when the turn ends. Token events go only to this server's mapper."""
        if stream_answer:
            app._coordinator.config.stream_tokens = True
        self._app = app
        self._name = name
        self._conn: Any = None
        self._commands = PersistentCommandHandler(app)
        self._cwd: dict[str, str] = {}
        self._turns: dict[str, asyncio.Task[StopReason]] = {}
        self._turn_lock = asyncio.Lock()
        self._active: tuple[str, EventMapper] | None = None  # session + mapper of the running turn
        self._background: set[asyncio.Task[Any]] = set()
        self._session_commands = False
        self._install_approvers()

    # ── connection ──────────────────────────────────────────────────────────

    def on_connect(self, conn: Any) -> None:
        self._conn = conn

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any = None,
        client_info: Any = None,
        **kwargs: Any,
    ) -> schema.InitializeResponse:
        # A client that follows _meta.harness.session_id (the harness's own)
        # gets the real /switch, /new and /delete; others use their session UI.
        self._session_commands = bool((kwargs.get("harness") or {}).get("session_commands"))
        return schema.InitializeResponse(
            protocol_version=min(protocol_version, acp.PROTOCOL_VERSION),
            agent_capabilities=schema.AgentCapabilities(
                load_session=True,
                session_capabilities=schema.SessionCapabilities(
                    list=schema.SessionListCapabilities()
                ),
            ),
            agent_info=schema.Implementation(name=self._name, version=_version()),
        )

    async def authenticate(self, method_id: str, **kwargs: Any) -> None:
        return None  # credentials come from the agent's own environment

    # ── sessions ────────────────────────────────────────────────────────────

    async def new_session(self, cwd: str, **kwargs: Any) -> schema.NewSessionResponse:
        session_id = uuid.uuid4().hex
        self._cwd[session_id] = cwd
        self._after_response(self._announce, session_id)
        # Nothing is saved until the first prompt: opening a window shouldn't leave an
        # empty session behind. A new session starts with plan mode off.
        return schema.NewSessionResponse(session_id=session_id, modes=_modes_state(plan=False))

    async def load_session(
        self, cwd: str, session_id: str, **kwargs: Any
    ) -> schema.LoadSessionResponse:
        if not await self._exists(session_id):
            raise acp.RequestError.invalid_params({"sessionId": f"no session {session_id}"})
        self._cwd[session_id] = cwd
        state = await self._app.session_state(session_id)
        for message in state.messages:
            chunk = schema.UserMessageChunk if message.role == "user" else schema.AgentMessageChunk
            await self._send(session_id, chunk(content=text_block(message.content)))
        self._after_response(self._announce, session_id)
        return schema.LoadSessionResponse(modes=await self._modes(session_id))

    async def list_sessions(
        self, cwd: str | None = None, cursor: str | None = None, **kwargs: Any
    ) -> schema.ListSessionsResponse:
        sessions = []
        for state in await self._app.list_sessions():
            first = next((m.content for m in state.messages if m.role == "user"), "")
            title = first.strip().splitlines()[0][:80] if first.strip() else None
            sessions.append(
                schema.SessionInfo(
                    session_id=state.session_id,
                    cwd=self._cwd.get(state.session_id, cwd or os.getcwd()),
                    title=title,
                    updated_at=state.updated_at,
                )
            )
        return schema.ListSessionsResponse(sessions=sessions)

    async def set_session_mode(self, session_id: str, mode_id: str, **kwargs: Any) -> None:
        if mode_id not in {m.id for m in _MODES}:
            raise acp.RequestError.invalid_params({"modeId": f"unknown mode {mode_id}"})
        await self._app.set_plan_mode(session_id, mode_id == "plan")
        await self._send(session_id, schema.CurrentModeUpdate(current_mode_id=mode_id))

    # ── turns ───────────────────────────────────────────────────────────────

    async def prompt(
        self, session_id: str, prompt: list[Any], **kwargs: Any
    ) -> schema.PromptResponse:
        text = _prompt_text(prompt)
        running = self._turns.get(session_id)
        if running is not None and not running.done():
            if text.startswith("/"):  # a command, not guidance for the model
                await self._send(
                    session_id,
                    schema.SessionUpdateNotice(
                        severity="warning",
                        title=f"{text.split()[0]} runs between turns",
                        description="Wait for this turn, or cancel it first.",
                    ),
                )
                return schema.PromptResponse(stop_reason="end_turn")
            # Typed while the turn runs: guide it rather than queue behind it.
            self._app.steer(text)
            return schema.PromptResponse(stop_reason=await _outcome(running))
        if text.startswith("/") and await self._run_command(session_id, text):
            return schema.PromptResponse(stop_reason="end_turn")
        async with self._turn_lock:
            task = asyncio.create_task(self._run_turn(session_id, text))
            self._turns[session_id] = task
            try:
                return schema.PromptResponse(stop_reason=await _outcome(task))
            finally:
                # Every session shares one steering queue: leave nothing for the next.
                self._app.take_steering()
                if self._turns.get(session_id) is task:
                    del self._turns[session_id]

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        task = self._turns.get(session_id)
        if task is not None and not task.done():
            task.cancel()

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "harness/steer":
            session_id = str(params.get("sessionId") or "")
            text = str(params.get("text") or "").strip()
            running = self._turns.get(session_id)
            if not text or running is None or running.done():
                return {"steered": False}
            self._app.steer(text)
            return {"steered": True}
        raise acp.RequestError.method_not_found(f"_{method}")

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        return None

    async def _run_turn(self, session_id: str, text: str) -> StopReason:
        await self._chat(session_id, text)
        # Steering sent during the last step was never read: answer it now.
        while unread := self._app.take_steering():
            text = "\n\n".join(unread)
            await self._send(
                session_id,
                schema.SessionUpdateNotice(severity="info", title="Following up", description=text),
            )
            await self._chat(session_id, text)
        return "end_turn"

    async def _chat(self, session_id: str, text: str) -> None:
        mapper = EventMapper(self._app._coordinator.config.agent_id)
        self._active = (session_id, mapper)
        try:
            async for event in self._app.chat(text, session_id=session_id):
                for update in mapper.map(event):
                    await self._send(session_id, update)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                for update in mapper.close_open_calls():
                    await self._send(session_id, update)
            raise
        finally:
            self._active = None

    async def _run_command(self, session_id: str, text: str) -> bool:
        command = text.split(maxsplit=1)[0].lower()
        now = session_id
        if command in self._client_owned():
            reply = f"{command} is handled by your client's session controls here."
        else:
            result = await self._commands.handle(text, session_id=session_id)
            if not result.handled:
                return False
            reply, now = result.text, result.session_id or session_id
        if reply or now != session_id:
            # session_id: the session the command left you in (/switch, /new, /delete).
            await self._send(
                session_id,
                schema.AgentMessageChunk(
                    content=text_block(_as_plain_text(reply)),
                    field_meta={"harness": {"command": command, "session_id": now}},
                ),
            )
        if command == "/plan":
            mode = "plan" if await self._app.plan_mode_enabled(session_id) else "default"
            await self._send(session_id, schema.CurrentModeUpdate(current_mode_id=mode))
        return True

    # ── approvals ───────────────────────────────────────────────────────────

    def _install_approvers(self) -> None:
        """Ask the client for approvals no agent has an approver for yet."""
        for agent in iter_agents(self._app._coordinator):
            if getattr(agent, "_approver", "absent") is None:
                agent._approver = self._approve
        if self._app.plan_approver is None:
            self._app.plan_approver = self._approve_plan

    async def _approve(self, req: ApprovalRequest) -> ApprovalResponse:
        no = ApprovalResponse(approval_id=req.approval_id, approved=False)
        if self._active is None:
            return no  # no client turn to ask in
        session_id, mapper = self._active
        call_id = (
            mapper.open_call(req.agent_id, req.tool, req.step) or f"approval_{req.approval_id}"
        )
        root = req.agent_id == self._app._coordinator.config.agent_id
        tool_call = schema.ToolCallUpdate(
            tool_call_id=call_id,
            title=tool_title(req.tool, req.args, "" if root else req.agent_id),
            kind=tool_kind(req.tool),
            status="pending",
            raw_input=req.args,
            content=[schema.ContentToolCallContent(content=text_block(req.note))]
            if req.note
            else None,
        )
        options = [
            schema.PermissionOption(option_id=_ALLOW_ONCE, name="Allow once", kind="allow_once"),
            schema.PermissionOption(
                option_id=_ALLOW_SESSION, name="Allow for this session", kind="allow_always"
            ),
            schema.PermissionOption(
                option_id=_ALLOW_ALWAYS, name="Always allow (saved)", kind="allow_always"
            ),
            schema.PermissionOption(option_id=_REJECT, name="Reject", kind="reject_once"),
        ]
        chosen = await self._ask(session_id, tool_call, options)
        return ApprovalResponse(
            approval_id=req.approval_id,
            approved=chosen in {_ALLOW_ONCE, _ALLOW_SESSION, _ALLOW_ALWAYS},
            session_allow=chosen == _ALLOW_SESSION,
            persistent_allow=chosen == _ALLOW_ALWAYS,
        )

    async def _approve_plan(self, plan: dict[str, Any], revision: int) -> PlanApprovalResponse:
        if self._active is None:
            return PlanApprovalResponse(approved=False)
        session_id, _ = self._active
        steps = len(plan.get("steps") or [])
        title = f"Run this plan? {plan.get('summary') or ''}".strip()
        tool_call = schema.ToolCallUpdate(
            tool_call_id=f"plan_{uuid.uuid4().hex[:12]}",
            title=title,
            kind="switch_mode",
            status="pending",
            content=[
                schema.ContentToolCallContent(
                    content=text_block(
                        f"{steps} step{'s' if steps != 1 else ''}, revision {revision}"
                    )
                )
            ],
        )
        options = [
            schema.PermissionOption(
                option_id=_PLAN_APPROVE, name="Run the plan", kind="allow_once"
            ),
            schema.PermissionOption(option_id=_PLAN_REJECT, name="Reject", kind="reject_once"),
        ]
        chosen = await self._ask(session_id, tool_call, options)
        return PlanApprovalResponse(approved=chosen == _PLAN_APPROVE)

    async def _ask(self, session_id: str, tool_call: Any, options: list[Any]) -> str | None:
        response = await self._conn.request_permission(
            session_id=session_id, tool_call=tool_call, options=options
        )
        outcome = response.outcome
        return getattr(outcome, "option_id", None) if outcome.outcome == "selected" else None

    # ── helpers ─────────────────────────────────────────────────────────────

    async def _send(self, session_id: str, update: Any) -> None:
        await self._conn.session_update(session_id=session_id, update=update)

    def _client_owned(self) -> frozenset[str]:
        return frozenset({"/end"}) if self._session_commands else _CLIENT_OWNED_COMMANDS

    async def _exists(self, session_id: str) -> bool:
        return await self._app.session_exists(session_id)

    async def _modes(self, session_id: str) -> schema.SessionModeState:
        return _modes_state(plan=await self._app.plan_mode_enabled(session_id))

    async def _announce(self, session_id: str) -> None:
        """Tell the client which slash commands this agent takes."""
        commands = [
            schema.AvailableCommand(
                name=spec.name.lstrip("/"),
                description=spec.description,
                input=schema.AvailableCommandInput(
                    root=schema.UnstructuredCommandInput(hint=spec.arg_hint)
                )
                if spec.arg_hint
                else None,
            )
            for spec in slash_command_specs()
            if spec.name not in self._client_owned()
        ]
        await self._send(session_id, schema.AvailableCommandsUpdate(available_commands=commands))

    def _after_response(self, send: Any, session_id: str) -> None:
        """Send once the response that names the session has gone out."""

        async def later() -> None:
            await asyncio.sleep(0.05)
            try:
                await send(session_id)
            except Exception:  # noqa: BLE001 — a lost announcement isn't worth a crash
                logger.debug("announcement failed", exc_info=True)

        task = asyncio.create_task(later())
        self._background.add(task)
        task.add_done_callback(self._background.discard)


def _as_plain_text(reply: str) -> str:
    """A command's reply is plain text with aligned columns; clients draw
    messages as Markdown, which would join its lines. Several lines go out
    as a text block, with a fence longer than any backtick run inside."""
    reply = reply.rstrip()
    if "\n" not in reply:
        return reply
    longest = max((len(run) for run in re.findall(r"`+", reply)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{reply}\n{fence}"


def _version() -> str:
    try:
        return importlib.metadata.version("react-agent-harness")
    except importlib.metadata.PackageNotFoundError:
        return "0+unknown"


async def _outcome(task: asyncio.Task[StopReason]) -> StopReason:
    """The stop reason of a turn: ``cancelled`` if it was cancelled."""
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if task.cancelled():
            return "cancelled"
        raise


def _prompt_text(blocks: list[Any]) -> str:
    """The prompt as text: text blocks as is, resources by their text or link."""
    parts: list[str] = []
    for block in blocks:
        kind = getattr(block, "type", None)
        if kind == "text":
            parts.append(block.text)
        elif kind == "resource_link":
            parts.append(f"[{getattr(block, 'name', '') or block.uri}]({block.uri})")
        elif kind == "resource":
            resource = block.resource
            text = getattr(resource, "text", None)
            uri = getattr(resource, "uri", "")
            parts.append(f"{uri}:\n{text}" if text is not None else uri)
    return "\n\n".join(p for p in parts if p).strip()


def _modes_state(*, plan: bool) -> schema.SessionModeState:
    return schema.SessionModeState(
        current_mode_id="plan" if plan else "default", available_modes=list(_MODES)
    )
