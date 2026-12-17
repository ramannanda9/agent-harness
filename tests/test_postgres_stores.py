"""Postgres checkpoint and session stores, against a real database.

Skipped unless AH_TEST_POSTGRES_DSN points at a Postgres the tests may write
to, e.g. ``docker run -e POSTGRES_PASSWORD=test -p 55432:5432 postgres:16`` and
``AH_TEST_POSTGRES_DSN=postgresql://postgres:test@localhost:55432/postgres``.
"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest

DSN = os.environ.get("AH_TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="AH_TEST_POSTGRES_DSN not set")
psycopg = pytest.importorskip("psycopg") if DSN else None

from harness.persistent import SessionMessage  # noqa: E402
from harness.postgres import (  # noqa: E402
    SCHEMA_VERSION,
    PostgresCheckpointStore,
    PostgresSessionStore,
)
from harness.runlog import RunInUse, RunLog  # noqa: E402
from tests.test_crash_resume import (  # noqa: E402
    World,
    _state,
    clean_run,
    drain,
    make_agent,
)


def key() -> str:
    """A fresh key per test, so tests never see each other's rows."""
    return f"t-{uuid.uuid4().hex[:10]}"


@pytest.fixture
async def ckp():
    store = PostgresCheckpointStore(DSN, lease_seconds=1.5)
    yield store
    await store.close()


@pytest.fixture
async def sessions():
    store = PostgresSessionStore(DSN)
    yield store
    await store.close()


# ── Checkpoints and the run log ──────────────────────────────────────────────


async def test_the_log_folds_back_and_delete_clears_it(ckp):
    k = key()
    log = RunLog(ckp, k)
    await log.write(_state(0, [{"role": "user", "content": "a"}]))
    await log.write(_state(1, [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]))
    state = await ckp.read(k)
    assert state["step"] == 1
    assert [m["content"] for m in state["memory"]["messages"]] == ["a", "b"]
    assert len(await ckp.records(k)) == 2
    await ckp.delete(k)
    assert await ckp.read(k) is None and await ckp.records(k) == []


async def test_a_snapshot_replaces_the_log(ckp):
    k = key()
    await RunLog(ckp, k).write(_state(0, []))
    await ckp.write(k, {"kind": "orchestrator", "run_id": k})
    assert await ckp.read(k) == {"kind": "orchestrator", "run_id": k}
    assert await ckp.records(k) == []


async def test_a_nul_in_a_tool_result_round_trips(ckp):
    k = key()
    await ckp.append(k, {"seq": 0, "memory": {"append": [{"content": "bin\x00ary"}]}})
    assert (await ckp.records(k))[0]["memory"]["append"][0]["content"] == "bin\x00ary"


async def test_a_run_survives_the_process_that_wrote_it(ckp):
    """Another store, as on another host, resumes where the first left off."""
    k = key()
    await RunLog(ckp, k).write(_state(3, [{"role": "user", "content": "x"}]))
    other = PostgresCheckpointStore(DSN)
    try:
        assert (await other.read(k))["step"] == 3
    finally:
        await other.close()


async def test_an_agent_run_end_to_end(ckp):
    world = World()
    result = await make_agent(ckp, world).run("pay", run_id=key())
    assert result["answer"] == "ok"
    assert sorted(world.charges.values()) == [5, 7]


async def test_a_crashed_run_resumes_from_postgres_like_a_clean_one(ckp):
    from tests.test_crash_resume import Crash, load_state

    clean, clean_memory, _, _ = await clean_run()

    class Dying(PostgresCheckpointStore):
        appended = 0

        async def append(self, run_id, record):
            await super().append(run_id, record)
            Dying.appended += 1
            if Dying.appended == 6:
                raise Crash

    run_id = key()
    dying, world = Dying(DSN), World()
    try:
        with pytest.raises(Crash):
            await make_agent(dying, world).run("pay", run_id=run_id)
    finally:
        await dying.close()
    await asyncio.sleep(0.01)  # calls already in flight finish, as on a real server
    agent = make_agent(ckp, world)
    state = load_state(await ckp.read(f"{run_id}:payer"))
    result = await drain(agent._resume_stream(state))
    assert result["answer"] == clean["answer"]
    assert agent._working_memory.get_messages() == clean_memory
    assert sorted(world.charges.values()) == [5, 7]


# ── Leases ───────────────────────────────────────────────────────────────────


async def test_a_lease_is_exclusive_across_stores_and_released(ckp):
    k, other = key(), PostgresCheckpointStore(DSN)
    try:
        async with ckp.lease(k):
            with pytest.raises(RunInUse):
                async with other.lease(k):
                    pass
        async with other.lease(k):  # released on exit
            pass
    finally:
        await other.close()


async def test_a_live_lease_is_renewed_past_its_lifetime(ckp):
    k = key()
    async with ckp.lease(k):
        await asyncio.sleep(2.5)  # longer than lease_seconds=1.5
        with pytest.raises(RunInUse):
            async with ckp.lease(k):
                pass


async def test_a_dead_owners_lease_lapses(ckp):
    k = key()
    async with ckp._tx() as conn:  # an owner that died without releasing
        await conn.execute(
            "INSERT INTO ah_leases (key, owner, expires_at) VALUES (%s, 'gone', now() - interval '1 s')",
            (k,),
        )
    async with ckp.lease(k):
        pass


async def test_purge_drops_only_old_runs(ckp):
    old, fresh = key(), key()
    await ckp.write(old, {"run_id": old})
    await ckp.append(fresh, {"seq": 0})
    async with ckp._tx() as conn:
        await conn.execute(
            "UPDATE ah_checkpoints SET updated_at = now() - interval '9 days' WHERE key = %s",
            (old,),
        )
    assert await ckp.purge(days=7) >= 1
    assert await ckp.read(old) is None
    assert await ckp.records(fresh) == [{"seq": 0}]


async def test_a_newer_schema_is_refused():
    store = PostgresCheckpointStore(DSN)
    try:
        await store.read(key())  # creates the tables
        async with store._tx() as conn:
            await conn.execute("INSERT INTO ah_schema (version) VALUES (%s)", (SCHEMA_VERSION + 1,))
        fresh = PostgresCheckpointStore(DSN)
        try:
            with pytest.raises(RuntimeError, match="Upgrade"):
                await fresh.read(key())
        finally:
            await fresh.close()
    finally:
        async with store._tx() as conn:
            await conn.execute("DELETE FROM ah_schema WHERE version > %s", (SCHEMA_VERSION,))
        await store.close()


# ── Sessions ─────────────────────────────────────────────────────────────────


async def test_sessions_persist_across_stores(sessions):
    s = key()
    await sessions.append_messages(
        s,
        [
            SessionMessage(role="user", content="hello"),
            SessionMessage(role="assistant", content="hi"),
        ],
    )
    other = PostgresSessionStore(DSN)
    try:
        state = await other.load(s)
    finally:
        await other.close()
    assert state.turn_count == 1
    assert [m.content for m in state.messages] == ["hello", "hi"]


async def test_sessions_list_count_clear_and_delete(sessions):
    a, b = key(), key()
    await sessions.append_messages(a, [SessionMessage(role="user", content="q")])
    await sessions.append_messages(b, [SessionMessage(role="user", content="q")])
    assert {a, b} <= {s.session_id for s in await sessions.list_sessions()}
    assert [s.session_id for s in await sessions.list_sessions(query=a.upper())] == [a]
    assert await sessions.exists(a) and not await sessions.exists(key())

    used = await sessions.record_usage(
        a, tokens_in=12, tokens_out=5, usage={"breakdown": {"agent:a": {"tokens_in": 12}}}
    )
    used = await sessions.record_usage(a, tokens_in=3, tokens_out=1, usage={})
    assert (used.tokens_in_total, used.tokens_out_total) == (15, 6)
    assert (used.last_run_tokens_in, used.last_run_tokens_out, used.last_usage) == (3, 1, {})

    await sessions.update_summary(a, "so far")
    await sessions.mark_reconciled(a, 4)
    marked = await sessions.mark_compacted(a, 5)
    assert (marked.summary, marked.last_reconcile_turn, marked.last_compact_turn) == (
        "so far",
        4,
        5,
    )

    cleared = await sessions.clear(a)
    assert cleared.messages == [] and cleared.summary == "" and cleared.turn_count == 0
    assert cleared.tokens_in_total == 0 and cleared.last_usage == {}
    assert await sessions.delete(a) is True
    assert await sessions.delete(a) is False
    assert not await sessions.exists(a)


async def test_trim_keeps_the_newest_messages(sessions):
    s = key()
    await sessions.append_messages(
        s, [SessionMessage(role="user", content=str(n)) for n in range(5)]
    )
    assert [m.content for m in (await sessions.trim_messages(s, 2)).messages] == ["3", "4"]
    assert (await sessions.trim_messages(s, 0)).messages == []


async def test_model_overrides_and_plan_mode(sessions):
    s = key()
    await sessions.set_model_override(s, "coordinator", "fast")
    state = await sessions.set_model_override(s, "researcher", "deep")
    assert state.model_overrides == {"coordinator": "fast", "researcher": "deep"}
    state = await sessions.set_model_override(s, "coordinator", None)
    assert state.model_overrides == {"researcher": "deep"}
    assert (await sessions.set_plan_mode(s, True)).plan_mode_enabled is True


async def test_structured_content_round_trips(sessions):
    s = key()
    content = [{"type": "text", "text": "look"}, {"type": "image", "url": "x"}]
    state = await sessions.append_messages(s, [SessionMessage(role="user", content=content)])
    assert state.messages[0].content == content


async def test_workers_appending_at_once_lose_no_turns(sessions):
    s = key()
    others = [PostgresSessionStore(DSN) for _ in range(4)]
    try:
        await asyncio.gather(
            *(
                store.append_messages(s, [SessionMessage(role="user", content=f"{i}-{n}")])
                for i, store in enumerate(others)
                for n in range(5)
            )
        )
    finally:
        for store in others:
            await store.close()
    state = await sessions.load(s)
    assert state.turn_count == 20 and len(state.messages) == 20


async def test_a_shared_pool_serves_both_stores():
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(DSN, open=False)
    await pool.open()
    try:
        ckp, sessions = PostgresCheckpointStore(pool=pool), PostgresSessionStore(pool=pool)
        k = key()
        await ckp.write(k, {"ok": True})
        await sessions.append_messages(k, [SessionMessage(role="user", content="q")])
        await ckp.close()  # not its pool: left open
        await sessions.close()
        assert await ckp.read(k) == {"ok": True}
    finally:
        await pool.close()


def test_a_dsn_or_pool_is_required(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValueError, match="DATABASE_URL"):
        PostgresCheckpointStore()
