"""The ACP server, driven by a real ACP client over a socket pair.

Each test starts ``HarnessAcpAgent`` on one end of a socket pair and an
``acp`` client connection on the other, so requests, notifications and
permission round trips go through the protocol exactly as an editor's would.
"""

from __future__ import annotations

import asyncio
import json
import socket
from collections.abc import AsyncIterator
from typing import Any

import pytest

acp = pytest.importorskip("acp")
from acp import schema  # noqa: E402

from agents.base import AgentConfig, BaseAgent  # noqa: E402
from harness.acp.events import EventMapper, failed, tool_kind, tool_title  # noqa: E402
from harness.acp.server import HarnessAcpAgent  # noqa: E402
from harness.events import BusEvent, EventType  # noqa: E402
from harness.hitl import _session_allowed  # noqa: E402
from harness.persistent import (  # noqa: E402
    InMemorySessionStore,
    PersistentAgent,
    PersistentAgentConfig,
)
from harness.runtime import BudgetGuard, GuardrailConfig, Tracer  # noqa: E402
from memory.manager import MemoryManager  # noqa: E402
from memory.stores import InMemoryEpisodicStore, InMemorySemanticStore  # noqa: E402

FINISH = {"thought": "done", "action": "finish", "answer": "All done.", "confidence": 0.9}


def call(tool: str, **args: Any) -> dict:
    return {"thought": f"use {tool}", "action": tool, "args": args}


class ScriptedLLM:
    """Returns queued ReAct responses, then finishes. ``gate`` holds a step open."""

    input_token_budget = 10_000
    last_usage = None

    def __init__(self, *responses: dict, planner: list[dict] | None = None) -> None:
        self.responses = list(responses)
        self.planner = list(planner or [])
        self.gate: asyncio.Event | None = None
        self.react_calls: list[list[dict]] = []

    async def complete(self, system: Any, messages: Any, **kwargs: Any) -> dict:
        source = kwargs.get("source") or ""
        if source == "planner":
            return self.planner.pop(0)
        if not source.startswith("agent:"):
            return {"text": ""}
        self.react_calls.append(list(messages))
        if self.gate is not None and len(self.react_calls) == 2:
            await self.gate.wait()
        return self.responses.pop(0) if self.responses else FINISH


class StreamingLLM(ScriptedLLM):
    """Streams each ReAct response as its JSON text, a few characters at a time."""

    async def stream_complete(self, system: Any, messages: Any, **kwargs: Any):
        response = await self.complete(system, messages, **kwargs)
        text = json.dumps(response)
        for i in range(0, len(text), 3):
            yield text[i : i + 3]


class Shell:
    name = "shell"
    description = "run a command"

    def __init__(self) -> None:
        self.ran: list[str] = []

    async def execute(self, command: str = "") -> str:
        self.ran.append(command)
        return f"ran {command}"


def make_app(
    llm: ScriptedLLM, shell: Shell | None = None, *, gated: bool = True
) -> PersistentAgent:
    memory = MemoryManager(
        semantic_store=InMemorySemanticStore(),
        episodic_store=InMemoryEpisodicStore(),
        llm=llm,
    )
    shell = shell or Shell()
    coordinator = BaseAgent(
        config=AgentConfig(
            agent_id="coordinator",
            role="test coordinator",
            system_prompt="You coordinate.",
            allowed_tools=["shell"],
            hitl_tools=["shell"] if gated else [],
            max_steps=4,
            stream_tokens=False,  # the server turns it on
        ),
        tools={"shell": shell},
        memory=memory,
        tracer=Tracer(),
        guard=BudgetGuard(GuardrailConfig(max_total_cost_usd=10.0)),
        llm=llm,
    )
    return PersistentAgent(
        coordinator=coordinator,
        session_store=InMemorySessionStore(),
        memory=memory,
        llm=llm,
        config=PersistentAgentConfig(async_reconcile_every_turns=0),
    )


class Client:
    """Records updates; answers permission requests from a script of option ids."""

    def __init__(self, answers: list[str | None] | None = None) -> None:
        self.updates: list[tuple[str, Any]] = []
        self.answers = list(answers or [])
        self.asked: list[tuple[Any, list[str]]] = []
        self.asking = asyncio.Event()
        self.hold: asyncio.Event | None = None

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.updates.append((session_id, update))

    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[Any], **kwargs: Any
    ) -> schema.RequestPermissionResponse:
        self.asked.append((tool_call, [o.option_id for o in options]))
        self.asking.set()
        if self.hold is not None:
            await self.hold.wait()
        answer = self.answers.pop(0) if self.answers else None
        if answer is None:
            return schema.RequestPermissionResponse(outcome=schema.DeniedOutcome())
        return schema.RequestPermissionResponse(outcome=schema.AllowedOutcome(option_id=answer))

    def on_connect(self, conn: Any) -> None:
        pass

    def of(self, kind: str) -> list[Any]:
        return [u for _, u in self.updates if u.session_update == kind]


@pytest.fixture(autouse=True)
def _clear_session_allows():
    _session_allowed.clear()
    yield
    _session_allowed.clear()


async def connect(app: PersistentAgent, client: Client) -> AsyncIterator[Any]:
    left, right = socket.socketpair()
    agent_reader, agent_writer = await asyncio.open_connection(sock=left)
    client_reader, client_writer = await asyncio.open_connection(sock=right)
    server = asyncio.create_task(
        acp.run_agent(HarnessAcpAgent(app), input_stream=agent_writer, output_stream=agent_reader)
    )
    conn = acp.connect_to_agent(client, client_writer, client_reader)
    await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
    try:
        yield conn
    finally:
        await conn.close()
        server.cancel()
        await asyncio.gather(server, return_exceptions=True)
        client_writer.close()


@pytest.fixture
def wire():
    """``async with wire(app, client) as conn`` — a connected client."""
    import contextlib

    return contextlib.asynccontextmanager(connect)


def text(blocks: str) -> list[schema.TextContentBlock]:
    return [schema.TextContentBlock(text=blocks)]


# ── mapping ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tool", "kind"),
    [
        ("shell", "execute"),
        ("file_read", "read"),
        ("grep", "search"),
        ("http_fetch", "fetch"),
        ("write_file", "edit"),
        ("delegate_research", "other"),
    ],
)
def test_tool_kind_from_name(tool, kind):
    assert tool_kind(tool) == kind


def test_title_shows_the_command_and_who_ran_it():
    assert tool_title("shell", {"command": "ls -la\npwd"}) == "shell: ls -la"
    assert tool_title("shell", {"command": "ls"}, "researcher") == "[researcher] shell: ls"


def test_failed_observations_are_recognised():
    assert failed("Tool error (shell): boom")
    assert failed("Denied by policy: rm")
    assert not failed("ran ls")


def test_an_observation_closes_the_row_its_action_opened():
    mapper = EventMapper("coordinator")
    [start] = mapper.map(
        BusEvent.action("coordinator", step=1, tool="shell", args={"command": "ls"})
    )
    [done] = mapper.map(
        BusEvent.observation("coordinator", step=1, tool="shell", observation="ran ls")
    )
    assert start.session_update == "tool_call"
    assert start.status == "in_progress"
    assert done.tool_call_id == start.tool_call_id
    assert done.status == "completed"
    assert done.content[0].content.text == "ran ls"


def test_sub_agent_work_is_labelled_and_its_answer_is_not_the_turns():
    mapper = EventMapper("coordinator")
    child = {"agent_id": "researcher", "parent_agent_id": "coordinator"}
    [start] = mapper.map(
        BusEvent(
            type=EventType.ACTION,
            payload={"step": 1, "tool": "shell", "args": {"command": "ls"}},
            **child,
        )
    )
    assert start.title == "[researcher] shell: ls"
    assert start.field_meta["harness"]["parent_agent_id"] == "coordinator"
    assert (
        mapper.map(BusEvent(type=EventType.TASK_DONE, payload={"answer": "inner"}, **child)) == []
    )
    assert mapper.answer is None


def test_long_output_is_clipped_in_the_middle():
    mapper = EventMapper("coordinator")
    mapper.map(BusEvent.action("coordinator", step=1, tool="shell", args={}))
    big = "a" * 3000 + "b" * 3000
    [done] = mapper.map(BusEvent.observation("coordinator", step=1, tool="shell", observation=big))
    shown = done.content[0].content.text
    assert shown.startswith("a") and shown.endswith("b") and "elided" in shown


# ── protocol ─────────────────────────────────────────────────────────────────


async def test_a_turn_streams_thoughts_tool_rows_and_the_answer(wire):
    shell = Shell()
    app = make_app(ScriptedLLM(call("shell", command="ls")), shell, gated=False)
    client = Client()
    async with wire(app, client) as conn:
        session = await conn.new_session(cwd="/tmp")
        response = await conn.prompt(session_id=session.session_id, prompt=text("list files"))

    assert response.stop_reason == "end_turn"
    assert shell.ran == ["ls"]
    [start] = client.of("tool_call")
    [done] = client.of("tool_call_update")
    assert (start.kind, start.title) == ("execute", "shell: ls")
    assert done.tool_call_id == start.tool_call_id and done.status == "completed"
    assert client.of("agent_thought_chunk")
    [answer] = client.of("agent_message_chunk")
    assert answer.content.text == "All done."
    state = await app.session_state(session.session_id)
    assert state.turn_count == 1


@pytest.mark.parametrize(
    ("answer", "ran", "remembered"),
    [
        ("allow", True, False),
        ("allow_session", True, True),
        ("reject", False, False),
        (None, False, False),
    ],
)
async def test_approvals_are_asked_of_the_client(wire, answer, ran, remembered):
    shell = Shell()
    app = make_app(ScriptedLLM(call("shell", command="ls")), shell)
    client = Client([answer])
    async with wire(app, client) as conn:
        session = await conn.new_session(cwd="/tmp")
        await conn.prompt(session_id=session.session_id, prompt=text("list files"))

    [(tool_call, options)] = client.asked
    [start] = client.of("tool_call")
    assert tool_call.tool_call_id == start.tool_call_id, "the request points at the row shown"
    assert options == ["allow", "allow_session", "always", "reject"]
    assert bool(shell.ran) is ran
    assert (("shell", "ls") in _session_allowed) is remembered
    [done] = client.of("tool_call_update")
    assert done.status == ("completed" if ran else "failed")


async def test_cancel_ends_the_turn_and_writes_nothing(wire):
    app = make_app(ScriptedLLM(call("shell", command="ls")))
    client = Client(["allow"])
    client.hold = asyncio.Event()
    async with wire(app, client) as conn:
        session = await conn.new_session(cwd="/tmp")
        turn = asyncio.create_task(
            conn.prompt(session_id=session.session_id, prompt=text("list files"))
        )
        await client.asking.wait()
        await conn.cancel(session_id=session.session_id)
        response = await asyncio.wait_for(turn, 5)
        client.hold.set()

    assert response.stop_reason == "cancelled"
    assert (await app.session_state(session.session_id)).turn_count == 0
    assert client.of("tool_call_update")[-1].status == "failed"


async def test_a_prompt_during_a_turn_steers_it(wire):
    # Steering is read before the next step, so the held step must not be the last.
    llm = ScriptedLLM(call("shell", command="ls"), call("shell", command="pwd"))
    llm.gate = asyncio.Event()
    app = make_app(llm, gated=False)
    client = Client()
    async with wire(app, client) as conn:
        session = await conn.new_session(cwd="/tmp")
        first = asyncio.create_task(
            conn.prompt(session_id=session.session_id, prompt=text("list files"))
        )
        while len(llm.react_calls) < 2:
            await asyncio.sleep(0.01)
        second = asyncio.create_task(
            conn.prompt(session_id=session.session_id, prompt=text("only hidden files"))
        )
        await asyncio.sleep(0.05)
        llm.gate.set()
        replies = await asyncio.wait_for(asyncio.gather(first, second), 5)

    assert [r.stop_reason for r in replies] == ["end_turn", "end_turn"]
    assert (await app.session_state(session.session_id)).turn_count == 1, "one turn, steered"
    assert any("only hidden files" in str(m) for m in llm.react_calls[-1])
    assert any(n.title == "Steered" for n in client.of("notice"))


async def _steer_during_the_last_step(conn, llm, session_id):
    """Start a turn, hold its final step open, and send steering into it."""
    turn = asyncio.create_task(conn.prompt(session_id=session_id, prompt=text("list files")))
    while len(llm.react_calls) < 2:
        await asyncio.sleep(0.01)
    late = asyncio.create_task(conn.prompt(session_id=session_id, prompt=text("only hidden files")))
    await asyncio.sleep(0.05)
    return turn, late


async def test_steering_too_late_to_be_read_runs_as_a_follow_up(wire):
    llm = ScriptedLLM(call("shell", command="ls"))
    llm.gate = asyncio.Event()
    app = make_app(llm, gated=False)
    client = Client()
    async with wire(app, client) as conn:
        a = (await conn.new_session(cwd="/tmp")).session_id
        b = (await conn.new_session(cwd="/tmp")).session_id
        turn, late = await _steer_during_the_last_step(conn, llm, a)
        llm.gate.set()
        replies = await asyncio.wait_for(asyncio.gather(turn, late), 5)
        answered = len(llm.react_calls)
        await asyncio.wait_for(conn.prompt(session_id=b, prompt=text("hello")), 5)

    assert [r.stop_reason for r in replies] == ["end_turn", "end_turn"]
    assert "only hidden files" in str(llm.react_calls[answered - 1])
    assert (await app.session_state(a)).turn_count == 2, "the turn and its follow-up"
    assert any(n.title == "Following up" for n in client.of("notice"))
    assert "only hidden files" not in str(llm.react_calls[answered:]), "leaked to session b"


async def test_cancelling_discards_steering_not_yet_read(wire):
    llm = ScriptedLLM(call("shell", command="ls"))
    llm.gate = asyncio.Event()
    app = make_app(llm, gated=False)
    async with wire(app, Client()) as conn:
        a = (await conn.new_session(cwd="/tmp")).session_id
        b = (await conn.new_session(cwd="/tmp")).session_id
        turn, late = await _steer_during_the_last_step(conn, llm, a)
        await conn.cancel(session_id=a)
        replies = await asyncio.wait_for(asyncio.gather(turn, late), 5)
        answered = len(llm.react_calls)
        for session_id in (b, a):
            await asyncio.wait_for(conn.prompt(session_id=session_id, prompt=text("hello")), 5)

    assert [r.stop_reason for r in replies] == ["cancelled", "cancelled"]
    assert len(llm.react_calls) == answered + 2
    assert "only hidden files" not in str(llm.react_calls[answered:])


async def test_steer_extension(wire):
    # Steering is read before the next step, so the held step must not be the last.
    llm = ScriptedLLM(call("shell", command="ls"), call("shell", command="pwd"))
    llm.gate = asyncio.Event()
    app = make_app(llm, gated=False)
    client = Client()
    async with wire(app, client) as conn:
        session = await conn.new_session(cwd="/tmp")
        idle = await conn.ext_method(
            "harness/steer", {"sessionId": session.session_id, "text": "x"}
        )
        turn = asyncio.create_task(
            conn.prompt(session_id=session.session_id, prompt=text("list files"))
        )
        while len(llm.react_calls) < 2:
            await asyncio.sleep(0.01)
        busy = await conn.ext_method(
            "harness/steer", {"sessionId": session.session_id, "text": "be brief"}
        )
        llm.gate.set()
        await asyncio.wait_for(turn, 5)

    assert idle == {"steered": False}
    assert busy == {"steered": True}
    assert any("be brief" in str(m) for m in llm.react_calls[-1])


async def test_slash_commands_run_and_session_switching_belongs_to_the_client(wire):
    app = make_app(ScriptedLLM())
    client = Client()
    async with wire(app, client) as conn:
        session = await conn.new_session(cwd="/tmp")
        await conn.prompt(session_id=session.session_id, prompt=text("/plan on"))
        await conn.prompt(session_id=session.session_id, prompt=text("/switch other"))
        await asyncio.sleep(0.1)  # the command list follows the new_session response

    replies = [u.content.text for u in client.of("agent_message_chunk")]
    assert await app.plan_mode_enabled(session.session_id)
    assert client.of("current_mode_update")[-1].current_mode_id == "plan"
    assert "session controls" in replies[-1]
    [commands] = client.of("available_commands_update")
    names = {c.name for c in commands.available_commands}
    assert {"plan", "tasks", "model"} <= names
    assert not names & {"switch", "new", "delete", "end"}
    assert (await app.session_state(session.session_id)).turn_count == 0


async def test_modes_toggle_plan_mode(wire):
    app = make_app(ScriptedLLM())
    client = Client()
    async with wire(app, client) as conn:
        session = await conn.new_session(cwd="/tmp")
        assert session.modes.current_mode_id == "default"
        await conn.set_session_mode(session_id=session.session_id, mode_id="plan")
        assert await app.plan_mode_enabled(session.session_id)
        with pytest.raises(acp.RequestError):
            await conn.set_session_mode(session_id=session.session_id, mode_id="yolo")


async def test_plan_mode_asks_the_client_to_approve_the_plan(wire):
    plan = {"summary": "Say hi", "steps": [{"step": 1, "intent": "Greet", "tool": None}]}
    for answer, runs in (("approve_plan", True), ("reject_plan", False)):
        app = make_app(ScriptedLLM(planner=[plan]))
        client = Client([answer])
        async with wire(app, client) as conn:
            session = await conn.new_session(cwd="/tmp")
            await conn.set_session_mode(session_id=session.session_id, mode_id="plan")
            await conn.prompt(session_id=session.session_id, prompt=text("say hi"))

        [(tool_call, options)] = client.asked
        assert options == ["approve_plan", "reject_plan"]
        assert "Say hi" in tool_call.title
        [entries] = client.of("plan")
        assert [e.content for e in entries.entries] == ["Greet"]
        assert bool(client.of("agent_message_chunk")) is runs


async def test_sessions_list_and_load_replays_the_transcript(wire):
    app = make_app(ScriptedLLM(), gated=False)
    client = Client()
    async with wire(app, client) as conn:
        session = await conn.new_session(cwd="/work")
        await conn.prompt(session_id=session.session_id, prompt=text("hello there"))
        listed = await conn.list_sessions()
        client.updates.clear()
        await conn.load_session(cwd="/work", session_id=session.session_id)
        with pytest.raises(acp.RequestError):
            await conn.load_session(cwd="/work", session_id="missing")

    [info] = listed.sessions
    assert (info.session_id, info.cwd, info.title) == (session.session_id, "/work", "hello there")
    replay = [
        (u.session_update, u.content.text) for _, u in client.updates if hasattr(u, "content")
    ]
    assert replay[:2] == [
        ("user_message_chunk", "hello there"),
        ("agent_message_chunk", "All done."),
    ]


async def test_opening_a_session_saves_nothing_until_a_prompt(wire):
    app = make_app(ScriptedLLM(), gated=False)
    async with wire(app, Client()) as conn:
        session = await conn.new_session(cwd="/work")
        await asyncio.sleep(0.1)  # the commands announcement has gone out too
        assert (await conn.list_sessions()).sessions == []
        with pytest.raises(acp.RequestError):
            await conn.load_session(cwd="/work", session_id=session.session_id)
        await conn.prompt(session_id=session.session_id, prompt=text("hello"))
        [info] = (await conn.list_sessions()).sessions
    assert info.session_id == session.session_id


async def test_an_agent_with_its_own_approver_keeps_it():
    async def mine(req):  # pragma: no cover — never asked here
        raise AssertionError

    app = make_app(ScriptedLLM())
    app._coordinator._approver = mine
    HarnessAcpAgent(app)
    assert app._coordinator._approver is mine
    assert app.plan_approver is not None


async def test_served_on_stdio_with_tools_printing_to_stdout(tmp_path):
    """``python -m harness.acp`` as an editor would start it: stray output goes to stderr."""
    import os
    import sys

    client = Client()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": repo}
    stderr = (tmp_path / "stderr").open("wb")
    async with acp.spawn_agent_process(
        client,
        sys.executable,
        "-m",
        "harness.acp",
        "tests.acp_wiring:build",
        env=env,
        cwd=repo,
        transport_kwargs={"stderr": stderr},
    ) as (conn, _proc):
        init = await asyncio.wait_for(conn.initialize(protocol_version=acp.PROTOCOL_VERSION), 30)
        session = await conn.new_session(cwd=str(tmp_path))
        response = await asyncio.wait_for(
            conn.prompt(session_id=session.session_id, prompt=text("list files")), 30
        )

    assert init.agent_info.name == "agent-harness"
    assert init.agent_capabilities.load_session
    assert response.stop_reason == "end_turn"
    [done] = client.of("tool_call_update")
    assert done.content[0].content.text == "ran ls"
    stderr.close()
    errors = (tmp_path / "stderr").read_text()
    for line in ("stray print from a tool", "stray write", "stray fd write"):
        assert line in errors, f"{line!r} should have gone to stderr, not the protocol"


async def test_the_answer_streams_as_it_is_written(wire):
    answer = 'Two "quoted" lines:\nfirst \u00e9\nsecond 😀'
    llm = StreamingLLM(
        call("shell", command="ls"), {**FINISH, "thought": "wrap up", "answer": answer}
    )
    client = Client()
    async with wire(make_app(llm, gated=False), client) as conn:
        session = await conn.new_session(cwd="/tmp")
        result = await conn.prompt(session_id=session.session_id, prompt=text("go"))
    assert result.stop_reason == "end_turn"
    kinds = [type(u).__name__ for _, u in client.updates]
    chunks = [u for _, u in client.updates if isinstance(u, schema.AgentMessageChunk)]
    assert len(chunks) > 3  # pieces, not one message
    assert "".join(c.content.text for c in chunks) == answer  # shown once, whole
    assert chunks[0].field_meta["harness"]["draft_start"] is True
    assert chunks[-1].field_meta["harness"]["answer"] == answer
    # The finish step's thought goes out ahead of the answer, and only once.
    thoughts = [
        u.content.text for _, u in client.updates if isinstance(u, schema.AgentThoughtChunk)
    ]
    assert thoughts.count("wrap up\n") == 1
    assert kinds.index("AgentThoughtChunk", kinds.index("ToolCallProgress")) < kinds.index(
        "AgentMessageChunk"
    )


async def test_tool_steps_stream_nothing(wire):
    llm = StreamingLLM(call("shell", command="ls"))
    client = Client()
    async with wire(make_app(llm, gated=False), client) as conn:
        session = await conn.new_session(cwd="/tmp")
        await conn.prompt(session_id=session.session_id, prompt=text("go"))
    chunks = [u for _, u in client.updates if isinstance(u, schema.AgentMessageChunk)]
    assert "".join(c.content.text for c in chunks) == FINISH["answer"]
    assert not any('"action"' in c.content.text for c in chunks)


def _stream(mapper: EventMapper, agent_id: str, response: dict) -> list[Any]:
    text = json.dumps(response)
    updates: list[Any] = []
    for i in range(0, len(text), 4):
        updates += mapper.map(BusEvent.token_event(agent_id, token=text[i : i + 4]))
    return updates


def _messages(updates: list[Any]) -> list[Any]:
    return [u for u in updates if isinstance(u, schema.AgentMessageChunk)]


def test_only_a_finish_step_streams_its_answer():
    mapper = EventMapper("coordinator")
    not_finish = {"thought": "t", "action": "shell", "answer": "not yet"}
    assert _messages(_stream(mapper, "coordinator", not_finish)) == []


def test_a_sub_agent_finishing_streams_nothing():
    mapper = EventMapper("coordinator")
    assert _stream(mapper, "researcher", {**FINISH, "answer": "found it"}) == []


def test_a_new_step_starts_a_new_draft():
    mapper = EventMapper("coordinator")
    first = _messages(_stream(mapper, "coordinator", {**FINISH, "answer": "first try"}))
    mapper.map(BusEvent(type=EventType.CONTEXT, agent_id="coordinator", payload={}))
    second = _messages(_stream(mapper, "coordinator", {**FINISH, "answer": "second"}))
    assert first[0].field_meta["harness"]["draft_start"] is True
    assert second[0].field_meta["harness"]["draft_start"] is True
    assert "".join(c.content.text for c in second) == "second"


@pytest.mark.parametrize("stream_answer", [True, False])
def test_the_server_turns_on_answer_streaming_unless_told_not_to(stream_answer):
    app = make_app(ScriptedLLM())
    HarnessAcpAgent(app, stream_answer=stream_answer)
    assert app._coordinator.config.stream_tokens is stream_answer


def test_a_multi_line_command_reply_keeps_its_lines():
    from harness.acp.server import _as_plain_text

    assert _as_plain_text("one line\n") == "one line"
    assert _as_plain_text("/help  show this\n/new   start") == (
        "```text\n/help  show this\n/new   start\n```"
    )
    # A fence inside the reply can't close the block early.
    assert _as_plain_text("a\n```x```").startswith("````text\n")


async def test_help_arrives_as_a_text_block(wire):
    client = Client()
    async with wire(make_app(ScriptedLLM()), client) as conn:
        session = await conn.new_session(cwd="/tmp")
        await conn.prompt(session_id=session.session_id, prompt=text("/help"))
    [reply] = [u for _, u in client.updates if isinstance(u, schema.AgentMessageChunk)]
    assert reply.content.text.startswith("```text\n") and reply.content.text.endswith("\n```")
    assert reply.field_meta["harness"]["command"] == "/help"


async def test_a_client_that_follows_sessions_gets_the_real_switch(wire):
    client = Client()
    async with wire(make_app(ScriptedLLM()), client) as conn:
        await conn.initialize(protocol_version=1, harness={"session_commands": True})
        session = await conn.new_session(cwd="/tmp")
        await asyncio.sleep(0.2)  # the command list follows the response
        await conn.prompt(session_id=session.session_id, prompt=text("/switch daily"))
    [reply] = [u for _, u in client.updates if isinstance(u, schema.AgentMessageChunk)]
    assert reply.field_meta["harness"] == {"command": "/switch", "session_id": "daily"}
    assert "created session: daily" in reply.content.text
    announced = [u for _, u in client.updates if isinstance(u, schema.AvailableCommandsUpdate)]
    assert announced and "switch" in {c.name for c in announced[-1].available_commands}


async def test_other_clients_keep_their_own_session_controls(wire):
    client = Client()
    async with wire(make_app(ScriptedLLM()), client) as conn:
        await conn.initialize(protocol_version=1)
        session = await conn.new_session(cwd="/tmp")
        await conn.prompt(session_id=session.session_id, prompt=text("/switch daily"))
    [reply] = [u for _, u in client.updates if isinstance(u, schema.AgentMessageChunk)]
    assert "handled by your client" in reply.content.text
    assert reply.field_meta["harness"]["session_id"] == session.session_id


async def test_a_command_during_a_turn_is_not_steering(wire):
    llm = ScriptedLLM(call("shell", command="ls"), call("shell", command="pwd"))
    llm.gate = asyncio.Event()
    client = Client()
    async with wire(make_app(llm, gated=False), client) as conn:
        session = await conn.new_session(cwd="/tmp")
        first = asyncio.create_task(conn.prompt(session_id=session.session_id, prompt=text("go")))
        while len(llm.react_calls) < 2:
            await asyncio.sleep(0.01)
        reply = await conn.prompt(session_id=session.session_id, prompt=text("/usage"))
        llm.gate.set()
        await asyncio.wait_for(first, 5)
    assert reply.stop_reason == "end_turn"
    assert any("runs between turns" in n.title for n in client.of("notice"))
    assert not any("/usage" in str(m) for m in llm.react_calls[-1])
    assert not any(n.title == "Steered" for n in client.of("notice"))
