# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The coordinator database of a session that holds a credential stays in the session directory, owner-only.

A resume by the same account in a new container finds it there and recovers what the stopped leg left. A database or
side file there that is not this account's own regular file is refused before SQLite opens it, so the credential the
bus stores is never written into a file another account of the group made or can read."""

from __future__ import annotations

import os
import stat
import sys
import types
from pathlib import Path

import pytest

import hyperloom.cli as hyperloom_cli
from hyperloom.inference_optimizer.protocol.intent import Intent, IntentType
from hyperloom.inference_optimizer.session.paths import db_path_for
from hyperloom.orchestrator.bus.storage import connection as bus_connection
from hyperloom.orchestrator.bus.storage.connection import DatabaseNotPrivate, SqliteConnection
from hyperloom.orchestrator.loop._promote_outcome import IntegrateRecoveryIncomplete
from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.state.shared_state import SharedState
from hyperloom.orchestrator.state.task_registry import TaskSpec
from hyperloom.orchestrator.tests.mock_backend import MockBackend, ScriptedPlan

from ._booked_results import record_outcome

_SECRET = "hf_live_value_123"
_PRIVATE = 0o600
_KEPT = {
    "status": "kept",
    "specialist_task_id": "spec-kept",
    "output_throughput": 123.0,
    "source_phase": "FRAMEWORK_AGENT",
    "domain": "serving_specialist",
    "provenance": "specialist:serving_specialist",
    "framework_agent_authoring": True,
    "source_manifest": "/session/optimization_stack/src/spec-kept/manifest.json",
    "target_files": ["vllm/model.py"],
}


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def _coordinator(session: Path) -> Coordinator:
    plan = ScriptedPlan(
        turns=[], default_intent=Intent(type=IntentType.SEND_MESSAGE, payload={"topic": "observation", "body_md": "ok"})
    )
    return Coordinator(session, backends={"orchestration": MockBackend(plan, name="orchestration")})


def _container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """A container's own temporary directory."""
    path = tmp_path / name
    path.mkdir(mode=0o700)
    monkeypatch.setenv("TMPDIR", str(path))


def _credential_state(session: Path) -> None:
    state = SharedState()
    state.operator_extra_env = {"HF_TOKEN": _SECRET}
    state.save(session)


async def _lost_with_an_integrate_window_open(session: Path) -> None:
    """A credential leg that ran dies with an integrate window open: the KEEP on the task row, nothing on the stack."""
    _credential_state(session)
    coord = _coordinator(session)
    coord.shared_state.tick = 3
    task, _ = await coord.tasks.create_or_return_existing(
        TaskSpec(kind="integrate_patch", params={}, idempotency_key="ti-kept", task_id="ti-kept")
    )
    await record_outcome(coord, task.task_id, _KEPT)
    coord.shared_state.pending_integrate = {
        "task_id": "ti-kept",
        "specialist_task_id": "spec-kept",
        "recovery": {"phase": "accepted"},
    }
    coord.shared_state.save(session)
    coord.db.raw.close()


@pytest.mark.asyncio
async def test_a_resume_in_a_new_container_finds_the_database_in_the_session_and_recovers_what_the_leg_left(
    session_dir, tmp_path, monkeypatch
):
    _container(tmp_path, monkeypatch, "container-1")
    await _lost_with_an_integrate_window_open(session_dir)
    database = db_path_for(session_dir)
    assert database == session_dir / "storage" / "coordinator.db"
    assert _mode(database) == _PRIVATE

    _container(tmp_path, monkeypatch, "container-2")  # the preempted run starts again on a new pod
    coord = _coordinator(session_dir)
    try:
        report = await coord.writeback._resume_consistency_pass()
    except IntegrateRecoveryIncomplete as exc:  # pragma: no cover - the failure this test exists to catch
        pytest.fail(f"the resume did not find the stopped leg's database: {exc}")
    finally:
        coord.db.raw.close()
    assert sorted(fix["kind"] for fix in report["fixes"]) == [
        "queued_resume_stack_rebench",
        "replayed_pending_integrate",
    ]
    assert len(coord.shared_state.optimization_stack or []) == 1


@pytest.mark.parametrize("journal_mode", ["WAL", "DELETE"])
def test_the_database_and_its_side_files_are_owner_only_in_the_session(tmp_path, journal_mode):
    database = tmp_path / "storage" / "coordinator.db"
    connection = SqliteConnection(database, journal_mode=journal_mode, file_mode=_PRIVATE)
    try:
        connection.raw.execute("BEGIN IMMEDIATE")
        connection.raw.execute("CREATE TABLE leftover (value TEXT)")
        connection.raw.execute("INSERT INTO leftover VALUES (?)", (_SECRET,))
        files = sorted(database.parent.iterdir())
        assert files[0] == database and all(path.name.startswith("coordinator.db") for path in files)
        assert {_mode(path) for path in files} == {_PRIVATE}
        connection.raw.execute("COMMIT")
    finally:
        connection.raw.close()


def _no_sqlite(monkeypatch) -> None:
    monkeypatch.setattr(
        bus_connection.sqlite3, "connect", lambda *args, **kwargs: pytest.fail("SQLite was opened on a refused file")
    )


def _another_accounts(monkeypatch) -> None:
    """Every file present is seen as another account's."""
    monkeypatch.setattr(bus_connection, "_this_account", lambda: os.geteuid() + 1)


def test_a_database_another_account_made_is_refused_for_a_credential_and_used_without_one(tmp_path, monkeypatch):
    database = tmp_path / "storage" / "coordinator.db"
    SqliteConnection(database, file_mode=0o664).raw.close()
    _another_accounts(monkeypatch)
    SqliteConnection(database, file_mode=0o664).raw.close()  # no credential: the group shares it
    before = _mode(database)
    _no_sqlite(monkeypatch)
    with pytest.raises(DatabaseNotPrivate) as raised:
        SqliteConnection(database, file_mode=_PRIVATE)
    assert str(raised.value).startswith(f"{database} (owner ")
    assert "is not a regular file of this account's" in str(raised.value)
    assert _mode(database) == before, "nothing was narrowed or written"


@pytest.mark.parametrize("suffix", ["", "-wal", "-journal"])
def test_a_link_planted_as_the_database_or_a_side_file_is_refused_for_a_credential(tmp_path, monkeypatch, suffix):
    database = tmp_path / "storage" / "coordinator.db"
    database.parent.mkdir()
    if suffix:
        SqliteConnection(database, file_mode=_PRIVATE).raw.close()
    target = tmp_path / "elsewhere"
    target.write_text("")
    target.chmod(0o644)
    database.with_name(database.name + suffix).symlink_to(target)
    _no_sqlite(monkeypatch)
    with pytest.raises(DatabaseNotPrivate):
        SqliteConnection(database, file_mode=_PRIVATE)
    assert target.read_text() == "" and _mode(target) == 0o644


def test_the_refusal_from_deep_in_a_run_is_one_line_and_exit_code_2_at_the_entry(session_dir, monkeypatch, capsys):
    """``hyperloom optimize`` ends a refusal the coordinator raises when it opens the database as one line, exit 2."""
    _credential_state(session_dir)
    SqliteConnection(db_path_for(session_dir), file_mode=0o664).raw.close()  # a credential-free leg's database
    _another_accounts(monkeypatch)

    def run(argv):
        Coordinator(session_dir, backends={"orchestration": object()})
        return 0

    monkeypatch.setitem(sys.modules, "database_probe", types.SimpleNamespace(main=run))
    monkeypatch.setitem(hyperloom_cli._COMMANDS, "optimize", ("database_probe", (), "stand-in for the optimizer"))
    assert hyperloom_cli.main(["optimize"]) == 2
    seen = capsys.readouterr()
    lines = seen.err.strip().splitlines()
    assert seen.out == "" and len(lines) == 1
    assert lines[0].startswith(f"ERROR: {db_path_for(session_dir)} (owner ") and "start a new session" in lines[0]
