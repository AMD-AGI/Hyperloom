# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tables of a session's ``storage/coordinator.db``, and the refusal of a database another release wrote."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import cache

DDL = [
    # leases — lane ownership. Composite PK (lane, holder_id).
    """
    CREATE TABLE IF NOT EXISTS leases (
        lane          TEXT    NOT NULL,
        holder_id     TEXT    NOT NULL,
        task_id       TEXT    NOT NULL,
        action        TEXT    NOT NULL,
        pid           INTEGER NOT NULL,
        owner_scope   TEXT    NOT NULL DEFAULT '',
        expires_at    TEXT    NOT NULL,
        PRIMARY KEY (lane, holder_id)
    )
    """,
    # lane_capacity — per-lane concurrency cap
    """
    CREATE TABLE IF NOT EXISTS lane_capacity (
        lane     TEXT PRIMARY KEY,
        capacity INTEGER NOT NULL
    )
    """,
    # events — A2A message bus
    """
    CREATE TABLE IF NOT EXISTS events (
        seq           INTEGER PRIMARY KEY AUTOINCREMENT,
        msg_id        TEXT    NOT NULL UNIQUE,
        from_agent    TEXT    NOT NULL,
        to_agent      TEXT    NOT NULL,
        topic         TEXT    NOT NULL,
        in_reply_to   TEXT,
        payload       TEXT    NOT NULL,
        ts            TEXT    NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_events_to_agent ON events(to_agent, seq)",
    "CREATE INDEX IF NOT EXISTS idx_events_topic ON events(topic, seq)",
    # cursors — idempotent message processing
    """
    CREATE TABLE IF NOT EXISTS cursors (
        agent              TEXT PRIMARY KEY,
        last_processed_seq INTEGER NOT NULL
    )
    """,
    # tasks — DelegatedTask state machine
    """
    CREATE TABLE IF NOT EXISTS tasks (
        task_id          TEXT PRIMARY KEY,
        kind             TEXT NOT NULL,
        state            TEXT NOT NULL CHECK (state IN
                           ('queued','running','succeeded','failed',
                            'cancelled')),
        params           TEXT NOT NULL,
        idempotency_key  TEXT NOT NULL UNIQUE,
        requires_lanes   TEXT NOT NULL DEFAULT '[]',
        lease_ttl_sec    INTEGER NOT NULL DEFAULT 0,
        history          TEXT NOT NULL DEFAULT '[]',
        created_at       TEXT NOT NULL,
        updated_at       TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_tasks_state ON tasks(state, updated_at)",
    # gpu_leases — specialist GPU pool (separate from serving lanes)
    """
    CREATE TABLE IF NOT EXISTS gpu_leases (
        gpu_id    INTEGER PRIMARY KEY,
        holder_id TEXT    NOT NULL,
        task_id   TEXT    NOT NULL
    )
    """,
    # bringup_rounds — the durable mutex deciding whether another round may
    # start. Only explicit settlement ends exclusion; timestamps describe budgets.
    """
    CREATE TABLE IF NOT EXISTS bringup_rounds (
        round_id             TEXT    PRIMARY KEY,
        state                TEXT    NOT NULL CHECK (state IN ('open','settled')),
        outcome              TEXT    NOT NULL DEFAULT '',
        holder_task_id       TEXT    NOT NULL,
        fence                INTEGER NOT NULL DEFAULT 1,
        opened_unix          REAL    NOT NULL,
        renewed_unix         REAL    NOT NULL,
        expires_unix         REAL    NOT NULL,
        settled_unix         REAL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_bringup_rounds_state ON bringup_rounds(state, opened_unix)",
    # round_events — append-only audit trail. Every attempt lands here with
    # its outcome, evidence and request id, applied or rejected.
    """
    CREATE TABLE IF NOT EXISTS round_events (
        event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
        round_id      TEXT    NOT NULL,
        request_id    TEXT    NOT NULL,
        op            TEXT    NOT NULL,
        result        TEXT    NOT NULL CHECK (result IN ('applied','rejected','duplicate')),
        outcome       TEXT    NOT NULL DEFAULT '',
        fence         INTEGER NOT NULL DEFAULT 0,
        actor_task_id TEXT    NOT NULL DEFAULT '',
        reason        TEXT    NOT NULL DEFAULT '',
        evidence      TEXT    NOT NULL DEFAULT '{}',
        recorded_unix REAL    NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_round_events_round ON round_events(round_id, event_id)",
]


class DatabaseFromAnotherRelease(RuntimeError):
    """The database holds tables this release does not create, or creates with other columns."""


def _layout(conn: sqlite3.Connection) -> dict[str, tuple[tuple[object, ...], ...]]:
    """Each table of ``conn`` with its columns as SQLite describes them (name, type, NOT NULL, default, key rank)."""
    tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    return {
        table: tuple(tuple(column)[1:] for column in conn.execute(f'PRAGMA table_info("{table}")'))
        for table in tables
        if not table.startswith("sqlite_")
    }


@cache
def _declared_layout() -> dict[str, tuple[tuple[object, ...], ...]]:
    with closing(sqlite3.connect(":memory:")) as scratch:
        for stmt in DDL:
            scratch.execute(stmt)
        return _layout(scratch)


def refuse_other_layout(conn: sqlite3.Connection) -> None:
    """Refuse a database some other release wrote, before anything is read from it or written to it.

    A session is resumed only by the release that wrote it, and nothing migrates a database: a table created with
    other columns keeps them under ``CREATE TABLE IF NOT EXISTS``, and the first write that names a column it lacks,
    or omits one it requires, fails long after the session was admitted. The layout is compared with the one
    :data:`DDL` creates, so a change to a table needs no version to be raised beside it.

    Raises:
        DatabaseFromAnotherRelease: Naming the first table that differs.
    """
    declared = _declared_layout()
    for table, columns in sorted(_layout(conn).items()):
        if table not in declared:
            difference = "this release has no such table"
        elif columns != declared[table]:
            ours, theirs = ({column[0] for column in found} for found in (declared[table], columns))
            names = sorted(ours ^ theirs)
            difference = f"columns {', '.join(map(str, names))} differ" if names else "its column definitions differ"
        else:
            continue
        raise DatabaseFromAnotherRelease(
            f"coordinator.db was written by another Hyperloom release (table {table}: {difference}). A session is "
            "resumed only by the release that wrote it: finish it under that release, or start a new session."
        )
