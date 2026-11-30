# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tables of a session's ``storage/coordinator.db``, and the refusal of a database another release wrote."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import cache
from typing import NamedTuple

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
    """The database does not hold exactly the tables this release creates."""


class _Table(NamedTuple):
    columns: tuple[str, ...]
    definition: str


def _layout(conn: sqlite3.Connection) -> dict[str, _Table]:
    """Each table of ``conn`` with its column names and its ``CREATE TABLE`` statement as SQLite keeps it."""
    rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    return {
        name: _Table(
            tuple(column[1] for column in conn.execute(f'PRAGMA table_info("{name}")')), " ".join(str(sql).split())
        )
        for name, sql in rows.fetchall()
    }


@cache
def _declared_layout() -> dict[str, _Table]:
    with closing(sqlite3.connect(":memory:")) as scratch:
        for stmt in DDL:
            scratch.execute(stmt)
        return _layout(scratch)


def _difference(table: str, found: _Table | None, declared: _Table | None) -> str:
    if declared is None:
        return f"table {table}: this release has no such table"
    if found is None:
        return f"table {table} is missing"
    names = sorted(set(found.columns) ^ set(declared.columns))
    return f"table {table}: " + (f"columns {', '.join(names)} differ" if names else "its definition differs")


def refuse_other_layout(conn: sqlite3.Connection) -> None:
    """Refuse a database some other release wrote, before anything is read from it or written to it.

    A session is resumed only by the release that wrote it, and nothing migrates a database: a table created another
    way keeps its shape under ``CREATE TABLE IF NOT EXISTS``, and the first write its columns or constraints do not
    take fails long after the session was admitted. Each table's statement is compared with the one :data:`DDL`
    creates, so a change to a table needs no version to be raised beside it. A database with no table yet is new.

    Raises:
        DatabaseFromAnotherRelease: Naming the first table that differs.
    """
    found, declared = _layout(conn), _declared_layout()
    for table in sorted(set(found) | set(declared) if found else ()):
        if found.get(table) != declared.get(table):
            raise DatabaseFromAnotherRelease(
                f"coordinator.db was written by another Hyperloom release ({_difference(table, found.get(table), declared.get(table))}). "
                "A session is resumed only by the release that wrote it: finish it under that release, or start a new "
                "session."
            )
