# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read-only resume admission."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

from hyperloom.common.owner_scope import same_environment
from hyperloom.common.session_files import pins_hold_credentials
from hyperloom_common.shared_storage import ownership

from .coordinator_db import DatabaseFromAnotherRelease, refuse_other_layout
from .optimization_journal import journal_path
from .paths import ENV_LEDGER_DIR, SESSION_FILES, db_path_for, ledger_mark_path, private_db_exists, shared_db_path_for


class ResumeBlocked(RuntimeError):
    """Persisted ownership cannot be reconciled in this execution scope."""


def _tables(db: sqlite3.Connection) -> set[str]:
    return {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _label(value: object) -> str:
    text = "unknown" if value is None or value == "" else str(value)
    label = ascii(text[:80])
    return label if len(label) <= 82 else label[:78] + "...'"


def _terminal_uncertainty(state: str, history_json: str) -> str:
    if state not in {"succeeded", "failed", "cancelled"}:
        return ""
    history = json.loads(history_json)
    if not isinstance(history, list):
        return "unreadable terminal execution evidence"
    for entry in reversed(history):
        if not isinstance(entry, dict):
            continue
        evidence = entry.get("evidence")
        if isinstance(evidence, dict) and isinstance(evidence.get("outcome"), dict):
            if evidence.get("cleanup_confirmed") is False:
                return "physical cleanup is unconfirmed"
            if evidence.get("cleanup_confirmed") is True:
                return ""
        if entry.get("to") != state:
            continue
        if not isinstance(evidence, dict):
            return "unreadable terminal execution evidence"
        if evidence.get("reason") == "cancelled_in_flight":
            return "cancelled_in_flight is not proof of execution exit"
        return ""
    return "no recorded terminal execution transition"


@dataclass
class _Diagnostics:
    """The records that block a resume, capped at the first 20.

    The cap is the concept: an operator needs to see what is holding the
    session, not every row of it, and the tail is reported as a count.
    """

    lines: list[str] = field(default_factory=list)
    total: int = 0

    def blocked(self, task: object, lane: object, holder: object, reason: str) -> None:
        self.total += 1
        if len(self.lines) < 20:
            self.lines.append(f"task={_label(task)} lane={_label(lane)} holder={_label(holder)}: {reason}")

    def report(self) -> list[str]:
        if self.total > len(self.lines):
            self.lines.append(f"{self.total - len(self.lines)} additional ownership records omitted")
        return self.lines


def _scan_leases(db: sqlite3.Connection, owner_scope: str, found: _Diagnostics) -> set[str]:
    """Judge the execution leases; return the locally owned tasks."""
    local_tasks: set[str] = set()
    for row in db.execute("SELECT lane, holder_id, task_id, pid, owner_scope FROM leases"):
        try:
            pid = int(row["pid"] or 0)
        except (TypeError, ValueError):
            pid = 0
        if same_environment(row["owner_scope"], owner_scope) and pid > 0:
            local_tasks.add(row["task_id"])
            continue
        found.blocked(row["task_id"], row["lane"], row["holder_id"], "execution owner scope or PID is unobservable")
    return local_tasks


def _scan_gpu_leases(db: sqlite3.Connection, found: _Diagnostics) -> None:
    """A held GPU lease means a worker's exit was never proven."""
    for row in db.execute("SELECT gpu_id, holder_id, task_id FROM gpu_leases"):
        found.blocked(
            row["task_id"],
            "unknown",
            row["holder_id"],
            f"gpu_leases gpu_id={_label(row['gpu_id'])}: worker exit is unproven",
        )


def _scan_tasks(db: sqlite3.Connection, local_tasks: set[str]) -> tuple[dict, dict]:
    """Every task record, and the ones whose running execution nothing here owns."""
    tasks: dict = {}
    uncertainties: dict = {}
    for row in db.execute("SELECT task_id, state, requires_lanes, history FROM tasks"):
        tasks[row["task_id"]] = row
        if row["state"] == "running" and row["task_id"] not in local_tasks:
            uncertainties[row["task_id"]] = "running execution has no observable local owner"
    return tasks, uncertainties


def _scan_open_rounds(db: sqlite3.Connection, tasks: dict, uncertainties: dict, found: _Diagnostics) -> None:
    """Judge each OPEN bring-up round against its holder."""
    for row in db.execute("SELECT round_id, holder_task_id FROM bringup_rounds WHERE state='open'"):
        task_id = row["holder_task_id"]
        if task_id not in tasks:
            found.blocked(task_id, "bringup_round", row["round_id"], "OPEN round has no holder execution record")
            continue
        task = tasks[task_id]
        reason = uncertainties.get(task_id) or _terminal_uncertainty(task["state"], task["history"])
        if reason:
            found.blocked(task_id, "bringup_round", row["round_id"], reason)


def _inspect(db: sqlite3.Connection, owner_scope: str) -> list[str]:
    # A database left before its schema was created records no execution.
    if not _tables(db):
        return []
    found = _Diagnostics()
    local_tasks = _scan_leases(db, owner_scope, found)
    _scan_gpu_leases(db, found)
    tasks, uncertainties = _scan_tasks(db, local_tasks)
    _scan_open_rounds(db, tasks, uncertainties, found)

    for task_id, reason in uncertainties.items():
        lanes = json.loads(tasks[task_id]["requires_lanes"])
        if not isinstance(lanes, list):
            lanes = []
        found.blocked(task_id, ",".join(str(lane)[:80] for lane in lanes[:3]) or "unknown", "unknown", reason)
    return found.report()


def _other_scopes(db: sqlite3.Connection, owner_scope: str) -> list[str]:
    """Name up to five recorded execution scopes other than ``owner_scope``, for a blocked resume."""
    rows = db.execute(
        "SELECT DISTINCT owner_scope FROM leases WHERE owner_scope NOT IN ('', ?) ORDER BY owner_scope LIMIT 5",
        (owner_scope,),
    )
    scopes = [_label(row[0]) for row in rows]
    return ["other owner scopes: " + " ".join(scopes)] if scopes else []


def _require_readable(session_dir: Path) -> None:
    """Refuse, naming the file, a session file this account cannot read.

    ``state.json`` and ``manifest.json`` are owner-only while the operator's ``--extra-env`` or ``--server-args`` hold a
    credential, and the optimization journal while a recorded decision does: another account of the group is refused
    here, not handed it. The database is read too. A journal that cannot be read is never replaced by a fresh one (that
    would lose its history).
    """
    for path in (*(session_dir / name for name in SESSION_FILES), journal_path(session_dir), db_path_for(session_dir)):
        try:
            with path.open("rb"):
                pass
        except FileNotFoundError:
            continue  # said by the checks that need the file
        except PermissionError as exc:
            raise ResumeBlocked(
                f"cannot read {path}{ownership(path)}. A session that holds a credential keeps its state, manifest "
                "and optimization journal where only the account that made it can read them: resume it as that "
                "account, or start a new session."
            ) from exc


def _session_has_run(state: Mapping[str, Any]) -> bool:
    """Whether the session did anything in an earlier leg: a tick counted, an integrate window left open, or a stack."""
    return bool(int(state.get("tick") or 0) or state.get("pending_integrate") or state.get("optimization_stack"))


def require_own_ledger(session_dir: Path, state: Mapping[str, Any]) -> None:
    """Refuse the resume of a credential session that has run before when there is no coordinator database for this
    account to inspect: not its own ledger (it is below the container's ``TMPDIR`` unless ``HYPERLOOM_LEDGER_DIR`` keeps
    it, so a new container has none, and another account's is its own). The earlier legs' leases and tasks cannot be
    read, so work they left running (remote workers or orphan servers) would go unseen, which the guard exists to
    prevent.

    A session is a credential session when the pins hold a credential now, or an earlier leg held one and ran on a ledger
    outside the session directory (it left :func:`~.paths.ledger_mark_path`). A database in the session directory stands in
    for the ledger only for a session no such leg ran: its earlier legs ran without a credential, and that database is
    theirs; where an earlier leg did, the database in the session directory is stale (or was put there), and its leases are
    not those of the legs that matter.

    ``state`` is a mapping with the fields of ``state.json`` (the pins, ``tick``, ``pending_integrate``,
    ``optimization_stack``).

    Raises:
        ResumeBlocked: Naming ``HYPERLOOM_LEDGER_DIR``.
    """
    moved = ledger_mark_path(session_dir).is_file()
    if not (pins_hold_credentials(state) or moved) or not _session_has_run(state):
        return
    if private_db_exists(session_dir) or (not moved and shared_db_path_for(session_dir).exists()):
        return
    raise ResumeBlocked(
        "this session holds a credential and has run before, and this account has no coordinator database for it "
        "(its database is in the TMPDIR of the container, or the account, that ran it): the leases and tasks of the "
        "earlier legs cannot be inspected, so work they left running would go unseen. "
        f"Set {ENV_LEDGER_DIR} to a persistent private directory of this account's that holds that database, or "
        "give up resuming and start a new session."
    )


def recorded_state(session_dir: Path) -> Mapping[str, Any]:
    """The fields of ``state.json`` as recorded; empty when there is none (``_require_readable`` has said so when it
    exists and cannot be read)."""
    try:
        recorded = json.loads((session_dir / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return recorded if isinstance(recorded, dict) else {}


def ensure_resume_safe(session_dir: Path, *, owner_scope: str) -> None:
    """Reject unobservable residual work without migrating or repairing the DB.

    Observable local owners are left to the coordinator's existing reaper. An
    empty ledger does not prove a recorded running or cancelled execution exited.
    """
    _require_readable(session_dir)
    require_own_ledger(session_dir, recorded_state(session_dir))
    path = db_path_for(session_dir)
    try:
        if not path.exists():
            return
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            refuse_other_layout(db)
            diagnostics = _inspect(db, owner_scope)
            if diagnostics:
                diagnostics += _other_scopes(db, owner_scope)
    except DatabaseFromAnotherRelease as exc:
        raise ResumeBlocked(str(exc)) from exc
    except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
        raise ResumeBlocked(
            "cannot inspect persisted execution ownership read-only; resume is blocked. "
            "Keep the session unchanged and inspect it in its original execution environment."
        ) from exc
    if diagnostics:
        raise ResumeBlocked(
            "resume blocked: prior execution exit cannot be established in this environment.\n  "
            + "\n  ".join(diagnostics)
            + "\nNo ownership was cleared. Inspect and finish cleanup in the original execution environment "
            "before retrying; do not start replacement work on the same resources."
        )


def confirmed_stopped_scope(history: object) -> str | None:
    """Read back the operator confirmation recorded in a task's history, when it is the task's last outcome.

    Returns:
        ``None`` unless the latest recorded outcome is an operator confirmation
        that the task's execution stopped and its cleanup is complete; otherwise
        the owner scope confirmed gone with it, or ``""`` when the confirmation
        named this one task rather than a whole vanished execution environment.
    """
    for entry in reversed(history if isinstance(history, list) else []):
        evidence = entry.get("evidence") if isinstance(entry, dict) else None
        if not isinstance(evidence, dict) or not isinstance(evidence.get("outcome"), dict):
            continue
        if evidence.get("reason") != "operator_confirmed_stopped" or evidence.get("cleanup_confirmed") is not True:
            return None
        return str(evidence.get("confirmed_scope_gone") or "")
    return None
