# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read-only resume admission for retained execution ownership."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest

from hyperloom.inference_optimizer.session.coordinator_db import DDL, DatabaseFromAnotherRelease
from hyperloom.inference_optimizer.session.paths import db_path_for
from hyperloom.inference_optimizer.session.resume_guard import ResumeBlocked, ensure_resume_safe
from hyperloom.orchestrator.state.task_registry import TaskSpec
from ._lease_helpers import lane_holders


def test_real_coordinator_database_path_is_checked_before_resume(tmp_path):
    path = _database(tmp_path)
    _lease(path)
    before = path.read_bytes()

    with pytest.raises(ResumeBlocked, match="holder-1"):
        ensure_resume_safe(tmp_path, owner_scope="local")

    assert path.read_bytes() == before


def _database(tmp_path, before=()):
    path = db_path_for(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        for statement in (*before, *DDL):
            db.execute(statement)
    return path


_RECORDED_AT = "2026-01-01T00:00:00+00:00"


def _execute(path, sql, values=()):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(sql, values)


def _task(path, *, state="running", evidence=None, task_id="task-1"):
    history = [] if evidence is None else [{"from": "running", "to": state, "evidence": evidence}]
    _execute(
        path,
        "INSERT INTO tasks (task_id, kind, state, params, idempotency_key, requires_lanes, history, created_at,"
        " updated_at) VALUES (?, 'baseline', ?, ?, ?, ?, ?, ?, ?)",
        (
            task_id,
            state,
            '{"api_key": "never-print-this-secret"}',
            task_id,
            '["benchmark_lane"]',
            json.dumps(history),
            _RECORDED_AT,
            _RECORDED_AT,
        ),
    )


_INSERT_LEASE = (
    "INSERT INTO leases (lane, holder_id, task_id, action, pid, owner_scope, expires_at) "
    f"VALUES (?, ?, ?, 'baseline', ?, ?, '{_RECORDED_AT}')"
)


def _lease(path, lane="benchmark_lane", holder="holder-1", *, task="task-1", pid=123, scope=""):
    _execute(path, _INSERT_LEASE, (lane, holder, task, pid, scope))


def _open_round(path, holder_task="task-1"):
    _execute(
        path,
        "INSERT INTO bringup_rounds (round_id, state, holder_task_id, opened_unix, renewed_unix, expires_unix) "
        "VALUES ('round-1', 'open', ?, 1, 1, 2)",
        (holder_task,),
    )


def _gpu_lease(path, gpu_id=0, holder="worker-0", *, task="task-1"):
    _execute(path, "INSERT INTO gpu_leases (gpu_id, holder_id, task_id) VALUES (?, ?, ?)", (gpu_id, holder, task))


@pytest.mark.parametrize("scope", ["", "foreign-boot:pidns"])
def test_unknown_lease_scope_blocks_without_mutating_database(tmp_path, scope):
    path = _database(tmp_path)
    _task(path)
    _lease(path, scope=scope)
    before = path.read_bytes()

    with pytest.raises(ResumeBlocked) as exc:
        ensure_resume_safe(tmp_path, owner_scope="this-boot:pidns")

    message = str(exc.value)
    assert "task-1" in message and "benchmark_lane" in message and "holder-1" in message
    assert "never-print-this-secret" not in message
    assert "force" not in message.lower()
    assert path.read_bytes() == before


def test_matching_scope_is_left_for_existing_reaper(tmp_path):
    path = _database(tmp_path)
    _task(path)
    _lease(path, scope="local")
    before = path.read_bytes()

    ensure_resume_safe(tmp_path, owner_scope="local")

    assert path.read_bytes() == before


def test_absent_database_is_not_created(tmp_path):
    ensure_resume_safe(tmp_path, owner_scope="local")
    assert not db_path_for(tmp_path).exists()
    assert not db_path_for(tmp_path).parent.exists()


@pytest.mark.parametrize("schema", [True, False], ids=["empty", "no-schema"])
def test_empty_database_has_no_unknown_execution(tmp_path, schema):
    if schema:
        path = _database(tmp_path)
    else:
        path = db_path_for(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    before = path.read_bytes()
    ensure_resume_safe(tmp_path, owner_scope="local")
    assert path.read_bytes() == before


def test_running_task_without_lease_is_not_proof_of_exit(tmp_path):
    path = _database(tmp_path)
    _task(path)
    before = path.read_bytes()

    with pytest.raises(ResumeBlocked, match="task-1") as exc:
        ensure_resume_safe(tmp_path, owner_scope="local")

    assert "benchmark_lane" in str(exc.value)
    assert path.read_bytes() == before


@pytest.mark.parametrize("with_lease", [False, True])
def test_unobserved_terminal_holder_keeps_open_round_blocked(tmp_path, with_lease):
    path = _database(tmp_path)
    _task(path, state="cancelled", evidence={"reason": "cancelled_in_flight"})
    _open_round(path)
    if with_lease:
        _lease(path, scope="local")
    before = path.read_bytes()

    with pytest.raises(ResumeBlocked) as exc:
        ensure_resume_safe(tmp_path, owner_scope="local")

    message = str(exc.value)
    assert "task-1" in message and "bringup_round" in message and "round-1" in message
    assert path.read_bytes() == before


@pytest.mark.parametrize("state", ["succeeded", "failed", "cancelled", "queued"])
def test_completed_or_unstarted_holder_without_resources_can_resume(tmp_path, state):
    path = _database(tmp_path)
    _task(path, state=state, evidence={"reason": "completed"})
    _open_round(path)

    ensure_resume_safe(tmp_path, owner_scope="local")


@pytest.mark.parametrize("state", ["succeeded", "failed", "cancelled"])
@pytest.mark.parametrize("appended", [False, True], ids=["transition", "terminal-race"])
@pytest.mark.parametrize("confirmed", [False, True], ids=["unconfirmed", "confirmed"])
def test_open_round_uses_latest_cleanup_outcome(tmp_path, state, appended, confirmed):
    path = _database(tmp_path)
    evidence = {
        "outcome": {"state": "succeeded", "result": {"status": "ok"}},
        "cleanup_confirmed": confirmed,
    }
    prior_evidence = {"reason": "cancelled_in_flight" if confirmed else "completed"}
    _task(path, state=state, evidence=prior_evidence if appended else evidence)
    if appended:
        with closing(sqlite3.connect(path)) as db, db:
            history = json.loads(db.execute("SELECT history FROM tasks").fetchone()[0])
            history.append({"ts": "2026-09-18T00:00:00Z", "evidence": evidence})
            history.append({"progress": {"message": "completion recorded"}})
            db.execute("UPDATE tasks SET history=?", (json.dumps(history),))
    _open_round(path)
    before = path.read_bytes()

    if confirmed:
        ensure_resume_safe(tmp_path, owner_scope="local")
    else:
        with pytest.raises(ResumeBlocked, match="cleanup"):
            ensure_resume_safe(tmp_path, owner_scope="local")
    assert path.read_bytes() == before


def test_open_round_without_holder_record_is_blocked(tmp_path):
    path = _database(tmp_path)
    _open_round(path, holder_task="missing-task")
    with pytest.raises(ResumeBlocked, match="missing-task"):
        ensure_resume_safe(tmp_path, owner_scope="local")


def test_gpu_lease_does_not_infer_worker_exit_from_coordinator_scope(tmp_path):
    path = _database(tmp_path)
    _task(path)
    _lease(path, "gpu_research_lane", "coord-1", scope="local")
    _gpu_lease(path, 7, "worker-1")
    before = path.read_bytes()

    with pytest.raises(ResumeBlocked) as exc:
        ensure_resume_safe(tmp_path, owner_scope="local")

    assert "gpu_id='7'" in str(exc.value) and "worker-1" in str(exc.value)
    assert path.read_bytes() == before


@pytest.mark.parametrize("pid", [0, -1, "invalid"])
def test_unobservable_pid_cannot_use_matching_scope(tmp_path, pid):
    path = _database(tmp_path)
    _lease(path, pid=pid, scope="local")
    with pytest.raises(ResumeBlocked, match="holder-1"):
        ensure_resume_safe(tmp_path, owner_scope="local")


def test_missing_local_scope_does_not_match_unknown_lease(tmp_path):
    path = _database(tmp_path)
    _lease(path)
    with pytest.raises(ResumeBlocked):
        ensure_resume_safe(tmp_path, owner_scope="")


def test_diagnostics_are_bounded_and_escape_control_characters(tmp_path):
    path = _database(tmp_path)
    for index in range(50):
        _lease(path, holder=f"holder-{index}\n" + "x" * 2000, task=f"task-{index}", scope="foreign")
    with pytest.raises(ResumeBlocked) as exc:
        ensure_resume_safe(tmp_path, owner_scope="local")
    message = str(exc.value)
    assert len(message) < 6000
    assert "additional" in message
    assert "x" * 100 not in message


def test_corrupt_database_fails_closed_without_sqlite_details(tmp_path):
    path = db_path_for(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not a database")
    with pytest.raises(ResumeBlocked, match="cannot inspect"):
        ensure_resume_safe(tmp_path, owner_scope="local")
    assert path.read_bytes() == b"not a database"


_LEASES_WITH_ACQUIRED_AT = (
    "CREATE TABLE leases (lane TEXT NOT NULL, holder_id TEXT NOT NULL, task_id TEXT NOT NULL, action TEXT NOT NULL,"
    " pid INTEGER NOT NULL, owner_scope TEXT NOT NULL DEFAULT '', acquired_at TEXT NOT NULL, expires_at TEXT NOT NULL,"
    " PRIMARY KEY (lane, holder_id))"
)
_SCHEMA_VERSION = "CREATE TABLE schema_version (version INTEGER)"
_OF_ANOTHER_RELEASE = pytest.mark.parametrize(
    "statement,named",
    [(_LEASES_WITH_ACQUIRED_AT, ["table leases", "acquired_at"]), (_SCHEMA_VERSION, ["table schema_version"])],
    ids=["leases-with-another-column", "table-this-release-lacks"],
)


def _tables(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall()


@_OF_ANOTHER_RELEASE
def test_database_of_another_release_blocks_resume_naming_what_differs_and_is_left_unchanged(
    tmp_path, statement, named
):
    path = _database(tmp_path, before=[statement])
    before = path.read_bytes()

    with pytest.raises(ResumeBlocked, match="another Hyperloom release") as exc:
        ensure_resume_safe(tmp_path, owner_scope="local")

    assert all(name in str(exc.value) for name in named)
    assert path.read_bytes() == before


@_OF_ANOTHER_RELEASE
def test_connection_refuses_database_of_another_release_and_writes_nothing_to_it(tmp_path, statement, named):
    from hyperloom.orchestrator.bus.storage.connection import SqliteConnection

    path = _database(tmp_path, before=[statement])
    before, tables = path.read_bytes(), _tables(path)

    with pytest.raises(DatabaseFromAnotherRelease) as exc:
        SqliteConnection(path)

    assert all(name in str(exc.value) for name in named)
    assert path.read_bytes() == before
    assert _tables(path) == tables
    assert sorted(entry.name for entry in path.parent.iterdir()) == [path.name]


@pytest.mark.parametrize("state", ["queued", "succeeded", "failed"])
def test_current_schema_round_holder_without_unknown_execution_is_allowed(tmp_path, state):
    from hyperloom.orchestrator.bus.storage.schema import ensure_schema

    path = db_path_for(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        ensure_schema(db)
        db.execute(
            "INSERT INTO tasks (task_id, kind, state, params, idempotency_key, history, created_at, updated_at) "
            "VALUES ('task-1', 'baseline', ?, '{}', 'key-1', ?, '2026-01-01', '2026-01-01')",
            (state, json.dumps([{"to": state, "evidence": {"reason": "completed"}}])),
        )
        db.execute(
            "INSERT INTO bringup_rounds (round_id, state, holder_task_id, opened_unix, renewed_unix, expires_unix) "
            "VALUES ('round-1', 'open', 'task-1', 1, 1, 2)"
        )
    before = path.read_bytes()
    ensure_resume_safe(tmp_path, owner_scope="local")
    assert path.read_bytes() == before


@pytest.mark.asyncio
async def test_matching_scope_dead_holder_reaches_existing_reaper(tmp_path, monkeypatch):
    from hyperloom.orchestrator.bus import resource_lock
    from hyperloom.orchestrator.bus.storage.connection import SqliteConnection
    from hyperloom.orchestrator.bus.storage.schema import ensure_schema
    from hyperloom.orchestrator.state.task_registry import TaskRegistry

    monkeypatch.setattr(resource_lock, "local_owner_scope", lambda: "local")
    db = SqliteConnection(db_path_for(tmp_path))
    try:
        ensure_schema(db.raw)
        tasks = TaskRegistry(db)
        leases = resource_lock.SqliteLeaseBackend(db)
        await tasks.create_or_return_existing(
            TaskSpec(kind="baseline", params={}, idempotency_key="task-1", task_id="task-1")
        )
        await tasks.transition("task-1", "running")
        await leases.acquire_many(
            ["benchmark_lane"], holder_id="holder-1", task_id="task-1", action="baseline", ttl_sec=1
        )
        monkeypatch.setattr(resource_lock.SqliteLeaseBackend, "_pid_alive", staticmethod(lambda pid: False))

        ensure_resume_safe(tmp_path, owner_scope="local")

        assert (await tasks.get("task-1")).state == "running"
        assert await tasks.reclaim_dead_running() == ["task-1"]
        assert await leases.reap_dead_holders()
        assert (await tasks.get("task-1")).state == "failed"
        assert await lane_holders(leases) == {}
    finally:
        db.close()


@pytest.mark.asyncio
async def test_current_handoff_to_unstarted_holder_remains_resumable(tmp_path):
    from hyperloom.orchestrator.bus.storage.connection import SqliteConnection
    from hyperloom.orchestrator.bus.storage.schema import ensure_schema
    from hyperloom.orchestrator.state.round_store import RoundStore
    from hyperloom.orchestrator.state.task_registry import TaskRegistry

    path = db_path_for(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = SqliteConnection(path)
    try:
        ensure_schema(db.raw)
        tasks = TaskRegistry(db)
        rounds = RoundStore(db)
        for task_id in ("first", "next"):
            await tasks.create_or_return_existing(
                TaskSpec(kind="baseline", params={}, idempotency_key=task_id, task_id=task_id)
            )
        opened = await rounds.open("round-1", now_unix=1, holder_task_id="first", lease_sec=1)
        assert opened.ok
        await tasks.transition("first", "running")
        await tasks.transition("first", "succeeded", evidence={"reason": "completed"})
        handed_off = await rounds.handoff(
            await rounds.get("round-1"),
            now_unix=2,
            new_holder_task_id="next",
            lease_sec=1,
        )
        assert handed_off.ok
    finally:
        db.close()
    before = path.read_bytes()
    ensure_resume_safe(tmp_path, owner_scope="local")
    assert path.read_bytes() == before


def test_gpu_zero_diagnostic_keeps_actual_resource_id(tmp_path):
    path = _database(tmp_path)
    _gpu_lease(path, task="task-0")
    with pytest.raises(ResumeBlocked) as exc:
        ensure_resume_safe(tmp_path, owner_scope="local")
    assert "gpu_id='0'" in str(exc.value)


def test_unicode_diagnostics_stay_bounded(tmp_path):
    path = _database(tmp_path)
    for index in range(30):
        _lease(path, "☃" * 200, "☃" * 200 + str(index), task=f"task-{index}")
    with pytest.raises(ResumeBlocked) as exc:
        ensure_resume_safe(tmp_path, owner_scope="local")
    assert len(str(exc.value)) < 6000


@pytest.mark.parametrize("with_round", [False, True])
def test_terminal_without_history_is_not_completion_proof_for_open_round(tmp_path, with_round):
    path = _database(tmp_path)
    _task(path, state="cancelled")
    if with_round:
        _open_round(path)
        with pytest.raises(ResumeBlocked, match="task-1"):
            ensure_resume_safe(tmp_path, owner_scope="local")
    else:
        ensure_resume_safe(tmp_path, owner_scope="local")


@pytest.mark.parametrize("evidence_kind", ["missing", "null", "malformed", "empty"])
@pytest.mark.parametrize("with_round", [False, True])
def test_terminal_evidence_must_be_recorded_for_open_round(tmp_path, evidence_kind, with_round):
    path = _database(tmp_path)
    _task(path, state="cancelled")
    transition = {"from": "running", "to": "cancelled"}
    if evidence_kind != "missing":
        transition["evidence"] = {"null": None, "malformed": [], "empty": {}}[evidence_kind]
    _execute(path, "UPDATE tasks SET history=?", (json.dumps([transition]),))
    if with_round:
        _open_round(path)
    before = path.read_bytes()

    if with_round and evidence_kind != "empty":
        with pytest.raises(ResumeBlocked, match="task-1"):
            ensure_resume_safe(tmp_path, owner_scope="local")
    else:
        ensure_resume_safe(tmp_path, owner_scope="local")
    assert path.read_bytes() == before


def test_wal_ownership_is_seen_without_changing_database_or_history(tmp_path):
    path = _database(tmp_path)
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute(_INSERT_LEASE, ("benchmark_lane", "holder-1", "task-1", 123, "foreign"))
        writer.commit()
        before = path.read_bytes()
        wal_path = path.with_name(path.name + "-wal")
        before_wal = wal_path.read_bytes()
        with pytest.raises(ResumeBlocked, match="holder-1"):
            ensure_resume_safe(tmp_path, owner_scope="local")
        assert path.read_bytes() == before
        assert wal_path.read_bytes() == before_wal
