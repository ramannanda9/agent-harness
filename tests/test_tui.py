"""The terminal client, headless, against the real ACP server in-process."""

from __future__ import annotations

import asyncio
import contextlib
import socket
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

acp = pytest.importorskip("acp")
pytest.importorskip("textual")
from acp import schema  # noqa: E402
from textual.widgets import Markdown, Static  # noqa: E402

from harness.acp.server import HarnessAcpAgent  # noqa: E402
from harness.persistent import PersistentAgent  # noqa: E402
from harness.tui.app import HarnessTui, PromptInput, ToolRowView  # noqa: E402
from harness.tui.state import Conversation, Message, ToolRow  # noqa: E402
from tests.test_acp_server import (  # noqa: E402, F401
    ScriptedLLM,
    Shell,
    _clear_session_allows,
    call,
    make_app,
)


def in_process(app: PersistentAgent):
    @contextlib.asynccontextmanager
    async def connect(conversation: Conversation) -> AsyncIterator[Any]:
        left, right = socket.socketpair()
        agent_reader, agent_writer = await asyncio.open_connection(sock=left)
        client_reader, client_writer = await asyncio.open_connection(sock=right)
        server = asyncio.create_task(
            acp.run_agent(
                HarnessAcpAgent(app), input_stream=agent_writer, output_stream=agent_reader
            )
        )
        conn = acp.connect_to_agent(conversation, client_writer, client_reader)
        try:
            yield conn
        finally:
            await conn.close()
            server.cancel()
            await asyncio.gather(server, return_exceptions=True)
            client_writer.close()

    return connect


async def until(pilot: Any, ready: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not ready():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("timed out waiting for the UI")
        await pilot.pause(0.02)
    await pilot.app.settle()
    await pilot.pause()


async def type_and_send(pilot: Any, text: str) -> None:
    box = pilot.app.query_one(PromptInput)
    box.load_text(text)
    box.move_cursor(box.document.end)
    await pilot.press("enter")


async def finish_turn(pilot: Any) -> None:
    await until(pilot, lambda: pilot.app.turn is not None and pilot.app.turn.done())


def texts(app: HarnessTui, cls: str) -> list[str]:
    return [str(w.render()) for w in app.query(f".{cls}")]


def rows(app: HarnessTui) -> list[ToolRowView]:
    return list(app.query(ToolRowView))


# ── model ────────────────────────────────────────────────────────────────────


async def test_answer_chunks_stream_into_one_message():
    seen: list[str] = []
    conversation = Conversation(lambda what, item: seen.append(what))
    conversation.reset("s")
    for part in ("Hel", "lo"):
        await conversation.session_update(
            "s", schema.AgentMessageChunk(content=schema.TextContentBlock(text=part))
        )
    [message] = conversation.items
    assert message == Message("agent", "Hello")
    assert seen == ["reset", "add", "append"]


async def test_a_row_updates_in_place_and_stops_when_the_turn_ends():
    conversation = Conversation()
    conversation.reset("s")
    await conversation.session_update(
        "s", schema.ToolCallStart(tool_call_id="c1", title="shell: ls", status="in_progress")
    )
    await conversation.session_update(
        "s",
        schema.ToolCallProgress(
            tool_call_id="c1",
            content=[schema.ContentToolCallContent(content=schema.TextContentBlock(text="a.txt"))],
        ),
    )
    [row] = conversation.items
    assert isinstance(row, ToolRow) and row.output == "a.txt" and row.status == "in_progress"
    conversation.end_turn()
    assert row.status == "failed"


async def test_updates_for_another_session_are_ignored():
    conversation = Conversation()
    conversation.reset("mine")
    await conversation.session_update(
        "other", schema.AgentMessageChunk(content=schema.TextContentBlock(text="x"))
    )
    assert conversation.items == []


# ── the app ──────────────────────────────────────────────────────────────────


async def test_a_turn_shows_the_question_a_tool_row_and_the_answer():
    shell = Shell()
    app = HarnessTui(
        in_process(make_app(ScriptedLLM(call("shell", command="ls")), shell, gated=False))
    )
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "list files")
        await finish_turn(pilot)

        assert texts(app, "user") == ["› list files"]
        [row] = rows(app)
        assert row.title.startswith("✓ shell: ls")
        assert row.collapsed
        [answer] = app.query(Markdown)
        assert "All done." in answer.source
        assert shell.ran == ["ls"]


async def test_approval_bar_answers_with_a_number():
    shell = Shell()
    app = HarnessTui(in_process(make_app(ScriptedLLM(call("shell", command="rm x")), shell)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "clean up")
        await until(pilot, lambda: app.query_one("#ask").has_class("open"))

        options = str(app.query_one("#ask-options", Static).render())
        assert "1 Allow once" in options and "4 Reject" in options
        await pilot.press("4")
        await finish_turn(pilot)

        assert not app.query_one("#ask").has_class("open")
        assert shell.ran == []
        assert rows(app)[0].title.startswith("✗")
        assert app.query_one(PromptInput).text == "", "the answer key is not typed into the box"


async def test_escape_declines_a_question_then_cancels_a_turn():
    llm = ScriptedLLM(call("shell", command="ls"), call("shell", command="pwd"))
    app = HarnessTui(in_process(make_app(llm)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "look around")
        await until(pilot, lambda: app.conversation.asking is not None)
        await pilot.press("escape")  # declines: the turn goes on to its next step
        await until(pilot, lambda: app.conversation.asking is not None)
        app.conversation.asking = None  # leave the second question unanswered
        await pilot.press("escape")  # nothing asked now: cancels the turn
        await finish_turn(pilot)

        notices = texts(app, "notice")
        assert any("Cancelled" in n for n in notices)


async def test_shift_tab_switches_plan_mode():
    agent = make_app(ScriptedLLM())
    app = HarnessTui(in_process(agent))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await pilot.press("shift+tab")
        await until(pilot, lambda: app.conversation.mode == "plan")
        assert await agent.plan_mode_enabled(app.conversation.session_id)
        assert "plan mode" in str(app.query_one("#status", Static).render())


async def test_a_message_sent_while_working_steers_the_turn():
    llm = ScriptedLLM(call("shell", command="ls"), call("shell", command="pwd"))
    llm.gate = asyncio.Event()
    app = HarnessTui(in_process(make_app(llm, gated=False)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "look around")
        await until(pilot, lambda: len(llm.react_calls) >= 2)
        await type_and_send(pilot, "skip hidden files")
        await pilot.pause(0.1)
        llm.gate.set()
        await finish_turn(pilot)
        await until(pilot, lambda: any("Steered" in n for n in texts(app, "notice")))

        assert texts(app, "steer") == ["↳ skip hidden files"]
        assert any("skip hidden files" in str(m) for m in llm.react_calls[-1])


async def test_tab_completes_commands_and_arrows_walk_history():
    app = HarnessTui(in_process(make_app(ScriptedLLM())))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await until(pilot, lambda: "plan" in app.conversation.commands)
        box = app.query_one(PromptInput)
        box.load_text("/pl")
        box.move_cursor(box.document.end)
        await pilot.press("tab")
        assert box.text == "/plan "
        box.load_text("/sw")
        await pilot.press("tab")
        assert box.text == "/switch ", "client commands complete too"

        await type_and_send(pilot, "/plan on")
        await until(pilot, lambda: app.conversation.mode == "plan")
        await pilot.press("up")
        assert box.text == "/plan on"
        await pilot.press("down")
        assert box.text == ""


async def test_new_and_switch_change_the_session_shown():
    agent = make_app(ScriptedLLM(), gated=False)
    app = HarnessTui(in_process(agent))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "remember the blue door")
        await finish_turn(pilot)
        first = app.conversation.session_id

        await type_and_send(pilot, "/new")
        await until(pilot, lambda: app.conversation.session_id != first)
        assert texts(app, "user") == []

        await type_and_send(pilot, f"/switch {first}")
        await until(pilot, lambda: texts(app, "user") == ["› remember the blue door"])
        assert app.conversation.session_id == first
        assert "All done." in app.query(Markdown).last().source


async def test_ctrl_o_expands_tool_output():
    app = HarnessTui(in_process(make_app(ScriptedLLM(call("shell", command="ls")), gated=False)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "list files")
        await finish_turn(pilot)
        await pilot.press("ctrl+o")
        [row] = rows(app)
        assert not row.collapsed
        assert "ran ls" in str(row.output.render())


async def test_only_sub_agent_thoughts_are_labelled():
    conversation = Conversation()
    conversation.reset("s")
    for meta in (
        {"agent_id": "coordinator"},
        {"agent_id": "researcher", "parent_agent_id": "coordinator"},
    ):
        await conversation.session_update(
            "s",
            schema.AgentThoughtChunk(
                content=schema.TextContentBlock(text="hmm"), field_meta={"harness": meta}
            ),
        )
    assert [t.agent_id for t in conversation.items] == ["", "researcher"]


async def test_status_shows_work_only_while_a_turn_runs():
    llm = ScriptedLLM(call("shell", command="ls"))
    llm.gate = asyncio.Event()
    llm.responses.append(call("shell", command="pwd"))
    app = HarnessTui(in_process(make_app(llm, gated=False)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "look around")
        await until(pilot, lambda: len(llm.react_calls) >= 2)
        app._refresh_status()
        assert "working" in str(app.query_one("#status", Static).render())
        llm.gate.set()
        await finish_turn(pilot)
        assert "working" not in str(app.query_one("#status", Static).render())


async def test_spawned_agent_subprocess(tmp_path):
    """The real path: the window starts ``python -m harness.acp`` and talks over stdio."""
    import os
    import sys

    from harness.tui.app import spawn

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # -m finds tests/ from here
    app = HarnessTui(
        spawn([sys.executable, "-m", "harness.acp", "tests.acp_wiring:build"], cwd=repo),
        cwd=str(tmp_path),
    )
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set, timeout=30)
        await type_and_send(pilot, "list files")
        await until(pilot, lambda: app.turn is not None and app.turn.done(), timeout=30)
        [row] = rows(app)
        assert row.title.startswith("✓ shell: ls")
        assert "ran ls" in row.row.output


async def test_the_spawned_agent_gets_the_environment(tmp_path, monkeypatch):
    """AH_PROVIDER=... python -m harness.tui ... must reach the agent process."""
    import os
    import sys

    from harness.tui.app import spawn

    monkeypatch.setenv("AH_PROVIDER", "claude-code")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app = HarnessTui(
        spawn([sys.executable, "-m", "harness.acp", "tests.acp_wiring:build_from_env"], cwd=repo),
        cwd=str(tmp_path),
    )
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set, timeout=30)
        await type_and_send(pilot, "which provider?")
        await until(pilot, lambda: app.turn is not None and app.turn.done(), timeout=30)
        assert "provider=claude-code" in app.query(Markdown).last().source


async def test_an_agent_that_fails_to_start_points_at_its_log(tmp_path):
    import sys

    from harness.tui.app import spawn

    log = tmp_path / "agent.log"
    app = HarnessTui(
        spawn([sys.executable, "-m", "harness.acp", "no_such_module:build"], log=str(log)),
        cwd=str(tmp_path),
    )
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, lambda: any("failed" in n for n in texts(app, "notice")), timeout=30)
        assert str(log) in " ".join(texts(app, "notice"))
    assert "No module named 'no_such_module'" in log.read_text()


def test_context_label_never_rounds_a_large_window_to_zero():
    from harness.tui.app import context_label

    assert context_label(4_200, 1_000_000) == "context 4.2k / 1M (0.4%)"
    assert context_label(150_000, 200_000) == "context 150k / 200k (75%)"
    assert context_label(900, 8_000) == "context 900 / 8k (11%)"


async def _chunk(conversation, text, **harness):
    await conversation.session_update(
        "s",
        schema.AgentMessageChunk(
            content=schema.TextContentBlock(text=text), field_meta={"harness": harness}
        ),
    )


async def test_a_streamed_answer_grows_and_a_new_finish_replaces_it():
    seen = []
    conversation = Conversation(lambda what, item: seen.append(what))
    conversation.reset("s")
    await _chunk(conversation, "Draft", draft_start=True)
    await _chunk(conversation, " one")
    [message] = conversation.items
    assert message.text == "Draft one"
    await _chunk(conversation, "Better", draft_start=True)  # the run didn't accept that finish
    assert message.text == "Better" and seen[-1] == "replace"
    await _chunk(conversation, " answer", answer="Better answer.")  # last piece: the whole answer
    assert message.text == "Better answer."
    assert conversation.items == [message]


async def test_the_window_streams_the_answer_into_one_message():
    from tests.test_acp_server import FINISH, StreamingLLM

    answer = "# Result\n\nSome **bold** text and `code`."
    app = HarnessTui(in_process(make_app(StreamingLLM({**FINISH, "answer": answer}), gated=False)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "go")
        await finish_turn(pilot)
        [message] = [i for i in app.conversation.items if getattr(i, "role", "") == "agent"]
        assert message.text == answer
        assert app.query(Markdown).last().source == answer


async def test_a_follow_up_answer_does_not_replace_the_first():
    from tests.test_acp_server import FINISH, StreamingLLM

    llm = StreamingLLM(
        call("shell", command="ls"),
        {**FINISH, "answer": "All files."},
        {**FINISH, "answer": "Hidden files."},
    )
    llm.gate = asyncio.Event()  # holds the last step, too late for steering to be read
    app = HarnessTui(in_process(make_app(llm, gated=False)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "list files")
        await until(pilot, lambda: len(llm.react_calls) == 2)
        await type_and_send(pilot, "only hidden ones")
        await pilot.pause(0.05)
        llm.gate.set()
        await finish_turn(pilot)
        answers = [i.text for i in app.conversation.items if getattr(i, "role", "") == "agent"]
        assert answers == ["All files.", "Hidden files."]
        assert [m.source for m in app.query(Markdown)] == answers


async def test_help_shows_one_command_per_line():
    app = HarnessTui(in_process(make_app(ScriptedLLM(), gated=False)))
    async with app.run_test(size=(100, 50)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "/help")
        await finish_turn(pilot)
        await app.settle()
        await pilot.pause()
        shown = app.query(Markdown).last()
        lines = [ln for ln in str(shown.query_one("MarkdownFence").code).splitlines() if ln.strip()]
        assert len(lines) > 3


async def test_switch_to_a_name_starts_that_session_and_comes_back_to_it():
    app = HarnessTui(in_process(make_app(ScriptedLLM(), gated=False)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        first = app.conversation.session_id
        await type_and_send(pilot, "/switch daily")
        await until(pilot, lambda: app.conversation.session_id == "daily")
        assert "created session: daily" in " ".join(texts(app, "notice"))
        await type_and_send(pilot, "standup notes")
        await finish_turn(pilot)

        await type_and_send(pilot, "/new")
        await until(pilot, lambda: app.conversation.session_id not in ("daily", first))
        await type_and_send(pilot, "/switch daily")  # exists now: opens it, doesn't make another
        await until(pilot, lambda: texts(app, "user") == ["› standup notes"])
        assert app.conversation.session_id == "daily"


async def test_a_switch_without_a_name_keeps_the_window():
    app = HarnessTui(in_process(make_app(ScriptedLLM(), gated=False)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        before = app.conversation.session_id
        await type_and_send(pilot, "/switch")  # no name: the agent's usage, same session
        await finish_turn(pilot)
        assert "usage: /switch" in app.query(Markdown).last().source
        assert app.conversation.session_id == before


async def test_session_flag_opens_or_starts_a_named_session():
    app = HarnessTui(in_process(make_app(ScriptedLLM(), gated=False)), session_id="daily")
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        assert app.conversation.session_id == "daily"


async def test_a_command_waits_for_the_turn_instead_of_steering_it():
    llm = ScriptedLLM(call("shell", command="ls"))
    llm.gate = asyncio.Event()
    llm.responses.append(call("shell", command="pwd"))
    app = HarnessTui(in_process(make_app(llm, gated=False)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "look around")
        await until(pilot, lambda: len(llm.react_calls) >= 2)
        await type_and_send(pilot, "/switch daily")
        assert any("runs between turns" in n for n in texts(app, "notice"))
        assert texts(app, "steer") == [], "not shown as guidance, not sent"
        llm.gate.set()
        await finish_turn(pilot)
        assert app.conversation.session_id != "daily"
        assert not any("/switch" in str(m) for m in llm.react_calls[-1])


async def test_delete_the_current_session_moves_to_default():
    app = HarnessTui(in_process(make_app(ScriptedLLM(), gated=False)))
    async with app.run_test(size=(100, 40)) as pilot:
        await until(pilot, app.ready.is_set)
        await type_and_send(pilot, "/switch scratch")
        await until(pilot, lambda: app.conversation.session_id == "scratch")
        await type_and_send(pilot, "note")
        await finish_turn(pilot)
        await type_and_send(pilot, "/delete confirm")
        await until(pilot, lambda: app.conversation.session_id == "default")
        assert "deleted session scratch" in " ".join(texts(app, "notice"))
