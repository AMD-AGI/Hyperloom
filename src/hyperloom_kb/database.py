# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The database behind an Experience KB: its identity, schemas, record index, and state.

A service keeps it in one SQLite file in its home. Every table is keyed by the KB it belongs to. Each transaction
takes the file's write lock when it begins, so a write takes the next position of its KB after every write before it
committed, and a reader paging by position never passes one still to commit.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 2
#: The SQLite file a service keeps under its home.
# Not main's kb.sqlite3, whose tables of the same names hold another shape: a home from main keeps that file unread.
SQLITE_FILE = "database.sqlite3"
# Tables version 1 kept for push and pull, and for the KB each write came from; version 2 has none of them.
_DROPPED_IN_V2 = (
    "writes",
    "sync_cursors",
    "sync_pulled",
    "sync_held_back",
    "sync_identities",
    "sync_on_global",
    "sync_pulls_in_progress",
    "sync_pulled_states",
)
# Bounds one wait on a busy file, so one that does not free up fails instead of hanging.
_SQLITE_BUSY_SECONDS = 30

_DDL = """
CREATE TABLE kbs (
    kb_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    last_sequence BIGINT NOT NULL DEFAULT 0
);
CREATE TABLE schemas (
    kb_id TEXT NOT NULL REFERENCES kbs,
    schema_ref TEXT NOT NULL,
    declaration TEXT NOT NULL,
    version BIGINT NOT NULL DEFAULT 0,
    registered_at TEXT NOT NULL,
    PRIMARY KEY (kb_id, schema_ref)
);
CREATE TABLE experiences (
    kb_id TEXT NOT NULL,
    experience_id TEXT NOT NULL,
    schema_ref TEXT NOT NULL,
    sequence BIGINT NOT NULL,
    content_hash TEXT NOT NULL,
    bytes BIGINT NOT NULL,
    stored_at TEXT NOT NULL,
    PRIMARY KEY (kb_id, experience_id),
    UNIQUE (kb_id, sequence),
    FOREIGN KEY (kb_id, schema_ref) REFERENCES schemas
);
CREATE INDEX experiences_by_schema ON experiences (kb_id, schema_ref, sequence);
CREATE TABLE files (
    kb_id TEXT NOT NULL REFERENCES kbs,
    sha256 TEXT NOT NULL,
    bytes BIGINT NOT NULL,
    stored_at TEXT NOT NULL,
    PRIMARY KEY (kb_id, sha256)
);
CREATE TABLE outside (
    kb_id TEXT NOT NULL,
    schema_ref TEXT NOT NULL,
    experience_id TEXT NOT NULL,
    PRIMARY KEY (kb_id, schema_ref, experience_id)
);
CREATE TABLE exclusions (
    kb_id TEXT NOT NULL,
    schema_ref TEXT NOT NULL,
    experience_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    excluded_at TEXT NOT NULL,
    PRIMARY KEY (kb_id, schema_ref, experience_id)
);
CREATE TABLE exclusion_history (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    kb_id TEXT NOT NULL,
    schema_ref TEXT NOT NULL,
    experience_id TEXT NOT NULL,
    action TEXT NOT NULL,
    reason TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE INDEX exclusion_history_by_schema ON exclusion_history (kb_id, schema_ref, experience_id);
CREATE TABLE labels (
    kb_id TEXT NOT NULL,
    label_id TEXT NOT NULL,
    schema_ref TEXT NOT NULL,
    name TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    digest TEXT NOT NULL,
    PRIMARY KEY (kb_id, label_id)
);
CREATE TABLE label_members (
    kb_id TEXT NOT NULL,
    label_id TEXT NOT NULL,
    experience_id TEXT NOT NULL,
    PRIMARY KEY (kb_id, label_id, experience_id)
);
CREATE TABLE label_exclusions (
    kb_id TEXT NOT NULL,
    label_id TEXT NOT NULL,
    experience_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    excluded_at TEXT NOT NULL,
    PRIMARY KEY (kb_id, label_id, experience_id)
);
CREATE TABLE current_labels (
    kb_id TEXT NOT NULL,
    schema_ref TEXT NOT NULL,
    label_id TEXT NOT NULL,
    PRIMARY KEY (kb_id, schema_ref)
)
"""


class DatabaseError(RuntimeError):
    """Raised when the database cannot serve this service, such as one holding several KBs it cannot choose from."""


class Database:
    """The database in one SQLite file, migrated to this code's tables when it opens.

    Readers in other connections keep reading while one transaction writes.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect(_SQLITE_BUSY_SECONDS) as connection:
                connection.execute("PRAGMA journal_mode=WAL")
            self._migrate()
        except (OSError, sqlite3.Error) as exc:
            raise DatabaseError(f"cannot open the Experience KB database {self.path}: {exc}") from exc

    @contextmanager
    def _connect(self, timeout: float) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=timeout, isolation_level=None, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self, *, timeout: float | None = None) -> Iterator[sqlite3.Connection]:
        """One transaction, committed when its block finishes and rolled back when it raises; ``timeout`` bounds the
        wait for the file's write lock."""

        with self._connect(_SQLITE_BUSY_SECONDS if timeout is None else timeout) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")

    def _migrate(self) -> None:
        with self.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS kb_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            row = connection.execute("SELECT COALESCE(MAX(version), 0) AS version FROM kb_migrations").fetchone()
            applied = int(row["version"]) if row else 0
            if applied > SCHEMA_VERSION:
                raise DatabaseError(
                    f"the database is at schema version {applied}, newer than this code's {SCHEMA_VERSION}"
                )
            if applied == SCHEMA_VERSION:
                return
            if applied < 1:
                for statement in _DDL.split(";"):
                    if statement.strip():
                        connection.execute(statement)
            for table in _DROPPED_IN_V2 if applied == 1 else ():
                connection.execute(f"DROP TABLE IF EXISTS {table}")
            connection.execute(
                "INSERT INTO kb_migrations(version, applied_at) VALUES (?, ?)", (SCHEMA_VERSION, utc_now())
            )

    def resolve_kb(self) -> str:
        """The KB this database serves: its one KB, or a new one."""

        with self.transaction() as connection:
            rows = connection.execute("SELECT kb_id FROM kbs ORDER BY created_at, kb_id").fetchall()
            if len(rows) > 1:
                raise DatabaseError(
                    f"the database holds {len(rows)} Experience KBs; serving one of several is not supported yet"
                )
            if rows:
                return str(rows[0]["kb_id"])
            kb_id = f"kb-{uuid.uuid4().hex}"
            connection.execute("INSERT INTO kbs(kb_id, created_at) VALUES (?, ?)", (kb_id, utc_now()))
            return kb_id

    def answers(self, timeout: float) -> bool:
        """Whether the database answers a query within ``timeout`` seconds."""

        try:
            with self._connect(timeout) as connection:
                connection.execute("SELECT 1 FROM kbs LIMIT 1")
        except sqlite3.Error:
            return False
        return True

    def size_bytes(self) -> int:
        return sum(
            path.stat().st_size for path in (self.path, self.path.with_name(f"{self.path.name}-wal")) if path.exists()
        )


def open_database(home: Path) -> Database:
    """The database a service of ``home`` keeps."""

    return Database(Path(home) / SQLITE_FILE)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


__all__ = [
    "SCHEMA_VERSION",
    "SQLITE_FILE",
    "Database",
    "DatabaseError",
    "open_database",
    "utc_now",
]
