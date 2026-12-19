"""
harness/postgres.py — Postgres-backed checkpoint and session stores.

The durable, shared backend: run logs, leases and chat sessions in one database
that every process and host can reach, kept until you delete them. The local
defaults (``FileCheckpointStore``, ``SQLiteSessionStore``) stay the defaults;
this is for runs that must survive a restart on another machine, or several
workers serving the same sessions.

    PostgresCheckpointStore — read / write / delete, append / records, lease
    PostgresSessionStore    — the ``SessionStore`` protocol

Both take a DSN (or ``DATABASE_URL``) or a shared ``psycopg_pool`` pool, and
create their tables on first use. Install with ``pip install
react-agent-harness[postgres]``.

Records, snapshots and messages are stored as JSON text, not ``jsonb``: a tool
result can carry a NUL character, which ``jsonb`` refuses, and nothing queries
inside them. Leases are rows with an expiry on the database's clock, so hosts
whose clocks disagree still agree on who holds a run.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

from harness.parking import parked_events
from harness.persistent import SessionMessage, SessionState, _now
from harness.runlog import RunInUse, fold

# Bump when a table changes incompatibly; _ensure_schema refuses a database a
# newer version of the harness has already migrated. New tables don't need it.
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ah_schema (
    version INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ah_checkpoints (
    key TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS ah_run_log (
    id BIGSERIAL PRIMARY KEY,
    key TEXT NOT NULL,
    record TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ah_run_log_key ON ah_run_log (key, id);
CREATE TABLE IF NOT EXISTS ah_leases (
    key TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS ah_parked (
    key TEXT PRIMARY KEY,
    info TEXT NOT NULL,
    until DOUBLE PRECISION,
    event TEXT,
    at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ah_parked_until ON ah_parked (until) WHERE until IS NOT NULL;
CREATE INDEX IF NOT EXISTS ah_parked_event ON ah_parked (event) WHERE event IS NOT NULL;
-- Every event a parked root (or a run below it) waits for.
ALTER TABLE ah_parked ADD COLUMN IF NOT EXISTS events TEXT[];
-- Which runtime's runs these are (AgentRuntime(queue=)): a worker reads only its own.
ALTER TABLE ah_parked ADD COLUMN IF NOT EXISTS queue TEXT NOT NULL DEFAULT 'default';
CREATE INDEX IF NOT EXISTS ah_parked_queue_until ON ah_parked (queue, until);
-- Why the run is indexed: a park reason, or running / done / failed (NULL: parked).
ALTER TABLE ah_parked ADD COLUMN IF NOT EXISTS reason TEXT;
CREATE TABLE IF NOT EXISTS ah_pause_requests (
    key TEXT PRIMARY KEY,
    at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS ah_sessions (
    session_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL DEFAULT '',
    turn_count INTEGER NOT NULL DEFAULT 0,
    last_reconcile_turn INTEGER NOT NULL DEFAULT 0,
    last_compact_turn INTEGER NOT NULL DEFAULT 0,
    tokens_in_total BIGINT NOT NULL DEFAULT 0,
    tokens_out_total BIGINT NOT NULL DEFAULT 0,
    last_run_tokens_in BIGINT NOT NULL DEFAULT 0,
    last_run_tokens_out BIGINT NOT NULL DEFAULT 0,
    last_usage TEXT NOT NULL DEFAULT '{}',
    model_overrides JSONB NOT NULL DEFAULT '{}',
    plan_mode_enabled BOOLEAN NOT NULL DEFAULT false,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ah_session_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES ah_sessions (session_id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ah_session_messages_session ON ah_session_messages (session_id, id);
CREATE TABLE IF NOT EXISTS ah_background_tasks (
    task_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    data TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ah_background_tasks_session ON ah_background_tasks (session_id);
"""

# Any constant works: it only keeps two processes from creating the tables at
# once, which Postgres's CREATE ... IF NOT EXISTS does not do on its own.
_SCHEMA_LOCK = 0x61685F73636D  # "ah_scm"


def _dumps(value: Any) -> str:
    return json.dumps(value, default=str, separators=(",", ":"))


class _Postgres:
    """A connection pool, opened on first use, and the tables it needs."""

    def __init__(self, dsn: str | None, pool: Any | None) -> None:
        if pool is None and not (dsn or os.environ.get("DATABASE_URL")):
            raise ValueError("pass a dsn or a pool, or set DATABASE_URL")
        self._dsn = dsn or os.environ.get("DATABASE_URL")
        self._pool = pool
        self._owns_pool = pool is None
        self._ready = False
        self._lock = asyncio.Lock()

    async def _open(self) -> Any:
        async with self._lock:
            if self._pool is None:
                try:
                    from psycopg_pool import AsyncConnectionPool
                except ImportError as exc:  # pragma: no cover — import guard
                    raise ImportError(
                        "Postgres stores need psycopg: pip install react-agent-harness[postgres]"
                    ) from exc
                pool = AsyncConnectionPool(self._dsn, open=False)
                await pool.open()
                self._pool = pool
            if not self._ready:
                await _ensure_schema(self._pool)
                self._ready = True
            return self._pool

    @contextlib.asynccontextmanager
    async def _tx(self) -> AsyncIterator[Any]:
        """A connection in a transaction: committed on exit, rolled back on error."""
        pool = self._pool if self._ready else await self._open()
        async with pool.connection() as conn, conn.transaction():
            yield conn

    async def close(self) -> None:
        """Close the pool, if this store opened it."""
        if self._owns_pool and self._pool is not None:
            await self._pool.close()
            self._pool = None
            self._ready = False


async def _ensure_schema(pool: Any) -> None:
    async with pool.connection() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SCHEMA_LOCK,))
        await conn.execute(_SCHEMA)
        row = await (await conn.execute("SELECT max(version) FROM ah_schema")).fetchone()
        version = row[0] if row else None
        if version is None:
            await conn.execute("INSERT INTO ah_schema (version) VALUES (%s)", (SCHEMA_VERSION,))
        elif version > SCHEMA_VERSION:
            raise RuntimeError(
                f"the database has agent-harness schema {version}; this version knows "
                f"{SCHEMA_VERSION}. Upgrade react-agent-harness."
            )


class PostgresCheckpointStore(_Postgres):
    """
    Checkpoint store backed by Postgres: run logs, snapshots and leases.

    Nothing expires: a finished run's log is deleted by the agent (unless it
    keeps history), and ``purge`` clears what was left behind.

    Usage:
        store = PostgresCheckpointStore("postgresql://localhost/agents")
        runtime = AgentRuntime(..., checkpoint_store=store)
    """

    def __init__(
        self,
        dsn: str | None = None,
        *,
        pool: Any | None = None,
        lease_seconds: float = 30,
    ) -> None:
        super().__init__(dsn, pool)
        self._lease_seconds = lease_seconds

    async def write(self, run_id: str, data: dict) -> None:
        """Replace the stored state with a snapshot (and drop any log)."""
        async with self._tx() as conn:
            await conn.execute(
                """
                INSERT INTO ah_checkpoints (key, data, updated_at) VALUES (%s, %s, now())
                ON CONFLICT (key) DO UPDATE SET data = EXCLUDED.data, updated_at = now()
                """,
                (run_id, _dumps(data)),
            )
            await conn.execute("DELETE FROM ah_run_log WHERE key = %s", (run_id,))

    async def append(self, run_id: str, record: dict) -> None:
        async with self._tx() as conn:
            await conn.execute(
                "INSERT INTO ah_run_log (key, record) VALUES (%s, %s)", (run_id, _dumps(record))
            )

    async def records(self, run_id: str) -> list[dict]:
        async with self._tx() as conn:
            cur = await conn.execute(
                "SELECT record FROM ah_run_log WHERE key = %s ORDER BY id", (run_id,)
            )
            return [json.loads(r[0]) for r in await cur.fetchall()]

    async def read(self, run_id: str) -> dict | None:
        """The latest state: the log folded, else the snapshot."""
        records = await self.records(run_id)
        if records:
            return fold(records)
        async with self._tx() as conn:
            cur = await conn.execute("SELECT data FROM ah_checkpoints WHERE key = %s", (run_id,))
            row = await cur.fetchone()
        return json.loads(row[0]) if row else None

    async def delete(self, run_id: str) -> None:
        async with self._tx() as conn:
            for table in ("ah_checkpoints", "ah_run_log", "ah_parked", "ah_pause_requests"):
                await conn.execute(f"DELETE FROM {table} WHERE key = %s", (run_id,))

    # ── Parked runs (harness/parking.py) ──────────────────────────────────────

    async def park(self, run_id: str, info: dict) -> None:
        """Index a parked run (and drop any pause request: it's been honoured)."""
        until = info.get("until")
        async with self._tx() as conn:
            await conn.execute(
                """
                INSERT INTO ah_parked (key, info, until, event, events, queue, reason, at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, now())
                ON CONFLICT (key) DO UPDATE SET info = EXCLUDED.info, until = EXCLUDED.until,
                    event = EXCLUDED.event, events = EXCLUDED.events, queue = EXCLUDED.queue,
                    reason = EXCLUDED.reason, at = now()
                """,
                (
                    run_id,
                    _dumps(info),
                    float(until) if isinstance(until, int | float) else None,
                    info.get("event"),
                    parked_events(info) or None,
                    str(info.get("queue") or "default"),
                    info.get("reason"),
                ),
            )
            await conn.execute("DELETE FROM ah_pause_requests WHERE key = %s", (run_id,))

    async def unpark(self, run_id: str) -> None:
        async with self._tx() as conn:
            await conn.execute("DELETE FROM ah_parked WHERE key = %s", (run_id,))
            await conn.execute("DELETE FROM ah_pause_requests WHERE key = %s", (run_id,))

    async def parked(
        self,
        *,
        due_by: float | None = None,
        event: str | None = None,
        queue: str | None = None,
        include_running: bool = False,
    ) -> list[dict]:
        """Parked runs, oldest first: all, or those due by a time or waiting for an
        event; only one queue's (``AgentRuntime(queue=)``) when given. With
        ``include_running``, runs indexed as running too (crashed, or live)."""
        async with self._tx() as conn:
            cur = await conn.execute(
                """
                SELECT key, info, extract(epoch FROM at) FROM ah_parked
                WHERE (%s::text IS NULL OR queue = %s::text)
                  AND (reason IS NULL OR reason NOT IN ('done', 'failed'))
                  AND (%s OR reason IS DISTINCT FROM 'running')
                  AND ((%s::float8 IS NULL AND %s::text IS NULL)
                   OR until <= %s::float8 OR event = %s::text OR %s::text = ANY(events))
                ORDER BY at
                """,
                (queue, queue, include_running, due_by, event, due_by, event, event),
            )
            rows = await cur.fetchall()
        return [{**json.loads(info), "key": key, "at": float(at)} for key, info, at in rows]

    async def entry(self, run_id: str) -> dict[str, Any] | None:
        """A run's index entry, whatever its reason (parked, running, done, failed)."""
        async with self._tx() as conn:
            cur = await conn.execute(
                "SELECT info, extract(epoch FROM at) FROM ah_parked WHERE key = %s", (run_id,)
            )
            row = await cur.fetchone()
        return {**json.loads(row[0]), "key": run_id, "at": float(row[1])} if row else None

    @property
    def lease_seconds(self) -> float:
        """How long a dead owner's lease outlives it."""
        return self._lease_seconds

    async def request_pause(self, run_id: str) -> None:
        async with self._tx() as conn:
            await conn.execute(
                "INSERT INTO ah_pause_requests (key) VALUES (%s) ON CONFLICT DO NOTHING", (run_id,)
            )

    async def pause_requested(self, run_id: str) -> bool:
        async with self._tx() as conn:
            cur = await conn.execute("SELECT 1 FROM ah_pause_requests WHERE key = %s", (run_id,))
            return await cur.fetchone() is not None

    @contextlib.asynccontextmanager
    async def lease(self, run_id: str) -> AsyncIterator[None]:
        """Hold the run exclusively while driving it, across processes and hosts.

        A row with an expiry, renewed at a third of its lifetime while the run
        is live and deleted on exit. An owner that dies stops renewing; once
        the row has expired the next ``lease`` takes it over.
        """
        owner = uuid.uuid4().hex
        seconds = self._lease_seconds
        async with self._tx() as conn:
            cur = await conn.execute(
                """
                INSERT INTO ah_leases (key, owner, expires_at)
                VALUES (%s, %s, now() + make_interval(secs => %s))
                ON CONFLICT (key) DO UPDATE
                    SET owner = EXCLUDED.owner, expires_at = EXCLUDED.expires_at
                    WHERE ah_leases.expires_at < now()
                RETURNING owner
                """,
                (run_id, owner, seconds),
            )
            if await cur.fetchone() is None:
                raise RunInUse(run_id)

        async def renew() -> None:
            while True:
                await asyncio.sleep(seconds / 3)
                async with self._tx() as conn:
                    cur = await conn.execute(
                        """
                        UPDATE ah_leases SET expires_at = now() + make_interval(secs => %s)
                        WHERE key = %s AND owner = %s
                        """,
                        (seconds, run_id, owner),
                    )
                    if cur.rowcount == 0:
                        return  # taken over after we stopped renewing in time

        renewer = asyncio.create_task(renew())
        try:
            yield
        finally:
            renewer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await renewer
            async with self._tx() as conn:
                await conn.execute(
                    "DELETE FROM ah_leases WHERE key = %s AND owner = %s", (run_id, owner)
                )

    async def purge(self, days: float = 7) -> int:
        """Delete snapshots and logs untouched for ``days``. Returns rows removed.

        A parked or running run is kept however old: it's waiting, or crashed
        and not yet recovered. A finished run's kept result goes with them.
        """
        async with self._tx() as conn:
            gone = 0
            for sql in (
                """
                DELETE FROM ah_parked WHERE reason IN ('done', 'failed')
                    AND at < now() - %s * interval '1 day'
                """,
                """
                DELETE FROM ah_checkpoints WHERE updated_at < now() - %s * interval '1 day'
                    AND key NOT IN (SELECT key FROM ah_parked)
                """,
                """
                DELETE FROM ah_run_log WHERE key IN (
                    SELECT key FROM ah_run_log GROUP BY key
                    HAVING max(created_at) < now() - %s * interval '1 day'
                ) AND key NOT IN (SELECT key FROM ah_parked)
                """,
                "DELETE FROM ah_leases WHERE expires_at < now() - %s * interval '1 day'",
                "DELETE FROM ah_pause_requests WHERE at < now() - %s * interval '1 day'",
            ):
                gone += (await conn.execute(sql, (days,))).rowcount
            return gone


_SESSION_COLUMNS = """
    session_id, summary, turn_count, last_reconcile_turn, last_compact_turn,
    tokens_in_total, tokens_out_total, last_run_tokens_in, last_run_tokens_out,
    last_usage, model_overrides, plan_mode_enabled, updated_at
"""


class PostgresSessionStore(_Postgres):
    """Durable chat sessions shared by every process that reaches the database.

    Each method runs in one transaction, and counters and overrides change in
    SQL rather than read-modify-write, so two workers on the same session
    never lose each other's update.

    Usage:
        store = PostgresSessionStore("postgresql://localhost/agents")
        app = PersistentAgent(coordinator=..., session_store=store, ...)
    """

    def __init__(self, dsn: str | None = None, *, pool: Any | None = None) -> None:
        super().__init__(dsn, pool)

    async def load(self, session_id: str) -> SessionState:
        return await self._change(session_id)

    async def exists(self, session_id: str) -> bool:
        async with self._tx() as conn:
            cur = await conn.execute(
                "SELECT 1 FROM ah_sessions WHERE session_id = %s", (session_id,)
            )
            return await cur.fetchone() is not None

    async def list_sessions(self, *, query: str | None = None) -> list[SessionState]:
        async with self._tx() as conn:
            cur = await conn.execute(
                """
                SELECT session_id FROM ah_sessions
                WHERE %s::text IS NULL OR strpos(lower(session_id), %s::text) > 0
                ORDER BY updated_at DESC, session_id ASC
                """,
                (query.lower() if query else None,) * 2,
            )
            ids = [r[0] for r in await cur.fetchall()]
            return [await self._load(conn, sid) for sid in ids]

    async def append_messages(
        self, session_id: str, messages: Sequence[SessionMessage]
    ) -> SessionState:
        async def insert(conn: Any) -> None:
            async with conn.cursor() as cur:
                await cur.executemany(
                    """
                    INSERT INTO ah_session_messages (session_id, role, content, created_at)
                    VALUES (%s, %s, %s, %s)
                    """,
                    [(session_id, m.role, _dumps(m.content), m.created_at) for m in messages],
                )

        user_turns = sum(1 for m in messages if m.role == "user")
        return await self._change(
            session_id, "turn_count = turn_count + %s", (user_turns,), before=insert
        )

    async def update_summary(self, session_id: str, summary: str) -> SessionState:
        return await self._change(session_id, "summary = %s", (summary,))

    async def trim_messages(self, session_id: str, keep_last: int) -> SessionState:
        async def trim(conn: Any) -> None:
            await conn.execute(
                """
                DELETE FROM ah_session_messages WHERE session_id = %s AND id NOT IN (
                    SELECT id FROM ah_session_messages WHERE session_id = %s
                    ORDER BY id DESC LIMIT %s
                )
                """,
                (session_id, session_id, max(keep_last, 0)),
            )

        return await self._change(session_id, before=trim)

    async def mark_reconciled(self, session_id: str, turn_count: int) -> SessionState:
        return await self._change(session_id, "last_reconcile_turn = %s", (turn_count,))

    async def mark_compacted(self, session_id: str, turn_count: int) -> SessionState:
        return await self._change(session_id, "last_compact_turn = %s", (turn_count,))

    async def record_usage(
        self,
        session_id: str,
        *,
        tokens_in: int,
        tokens_out: int,
        usage: dict[str, Any],
    ) -> SessionState:
        return await self._change(
            session_id,
            """
            tokens_in_total = tokens_in_total + %s, tokens_out_total = tokens_out_total + %s,
            last_run_tokens_in = %s, last_run_tokens_out = %s, last_usage = %s
            """,
            (int(tokens_in), int(tokens_out), int(tokens_in), int(tokens_out), _dumps(usage)),
        )

    async def clear(self, session_id: str) -> SessionState:
        async def wipe(conn: Any) -> None:
            await conn.execute(
                "DELETE FROM ah_session_messages WHERE session_id = %s", (session_id,)
            )

        return await self._change(
            session_id,
            """
            summary = '', turn_count = 0, last_reconcile_turn = 0, last_compact_turn = 0,
            tokens_in_total = 0, tokens_out_total = 0, last_run_tokens_in = 0,
            last_run_tokens_out = 0, last_usage = '{}'
            """,
            before=wipe,
        )

    async def delete(self, session_id: str) -> bool:
        async with self._tx() as conn:
            await conn.execute(
                "DELETE FROM ah_background_tasks WHERE session_id = %s", (session_id,)
            )
            cur = await conn.execute("DELETE FROM ah_sessions WHERE session_id = %s", (session_id,))
            return cur.rowcount > 0

    # Background task records (harness/background_tasks.py).
    async def save_background_task(self, task: dict[str, Any]) -> None:
        async with self._tx() as conn:
            await conn.execute(
                """
                INSERT INTO ah_background_tasks (task_id, session_id, data, updated_at)
                VALUES (%s, %s, %s, now())
                ON CONFLICT (task_id) DO UPDATE SET data = EXCLUDED.data, updated_at = now()
                """,
                (task["task_id"], task["session_id"], _dumps(task)),
            )

    async def load_background_task(self, task_id: str) -> dict[str, Any] | None:
        async with self._tx() as conn:
            cur = await conn.execute(
                "SELECT data FROM ah_background_tasks WHERE task_id = %s", (task_id,)
            )
            row = await cur.fetchone()
        return json.loads(row[0]) if row else None

    async def list_background_tasks(self, session_id: str | None = None) -> list[dict[str, Any]]:
        async with self._tx() as conn:
            cur = await conn.execute(
                "SELECT data FROM ah_background_tasks WHERE %s::text IS NULL OR session_id = %s",
                (session_id, session_id),
            )
            return [json.loads(r[0]) for r in await cur.fetchall()]

    async def set_plan_mode(self, session_id: str, enabled: bool) -> SessionState:
        return await self._change(session_id, "plan_mode_enabled = %s", (bool(enabled),))

    async def set_model_override(
        self, session_id: str, agent_id: str, model_name: str | None
    ) -> SessionState:
        if model_name:
            return await self._change(
                session_id,
                "model_overrides = model_overrides || jsonb_build_object(%s::text, %s::text)",
                (agent_id, model_name),
            )
        return await self._change(
            session_id, "model_overrides = model_overrides - %s::text", (agent_id,)
        )

    async def _change(
        self,
        session_id: str,
        assignments: str = "",
        params: Sequence[Any] = (),
        *,
        before: Any = None,
    ) -> SessionState:
        """Create the session if needed, apply a change, and return the new state."""
        async with self._tx() as conn:
            await conn.execute(
                """
                INSERT INTO ah_sessions (session_id, updated_at) VALUES (%s, %s)
                ON CONFLICT (session_id) DO NOTHING
                """,
                (session_id, _now()),
            )
            if before is not None:
                await before(conn)
            if assignments or before is not None:
                sets = f"{assignments}, updated_at = %s" if assignments else "updated_at = %s"
                await conn.execute(
                    f"UPDATE ah_sessions SET {sets} WHERE session_id = %s",
                    (*params, _now(), session_id),
                )
            return await self._load(conn, session_id)

    async def _load(self, conn: Any, session_id: str) -> SessionState:
        cur = await conn.execute(
            f"SELECT {_SESSION_COLUMNS} FROM ah_sessions WHERE session_id = %s", (session_id,)
        )
        row = await cur.fetchone()
        cur = await conn.execute(
            """
            SELECT role, content, created_at FROM ah_session_messages
            WHERE session_id = %s ORDER BY id
            """,
            (session_id,),
        )
        messages = [
            SessionMessage(role=role, content=json.loads(content), created_at=created_at)
            for role, content, created_at in await cur.fetchall()
        ]
        return SessionState(
            session_id=row[0],
            summary=row[1],
            messages=messages,
            turn_count=row[2],
            last_reconcile_turn=row[3],
            last_compact_turn=row[4],
            tokens_in_total=row[5],
            tokens_out_total=row[6],
            last_run_tokens_in=row[7],
            last_run_tokens_out=row[8],
            last_usage=json.loads(row[9]),
            model_overrides=dict(row[10]),
            plan_mode_enabled=bool(row[11]),
            updated_at=row[12],
        )
