# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a host reads of a session: the heartbeat, the KEEP snapshots, the end, a role's exit, the review and the latest
checkpoint.

A part of the reference client (``arbor.host``), which gives every name here back: import from there. Like the
rest of the client it needs the Python standard library alone and imports nothing of Arbor's outside this folder.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .names import (
    BY_CODE,
    CAMPAIGN_ENDS,
    CHECKPOINTS,
    CHECKPOINT_LATEST,
    CRASH,
    EXIT_ALIAS,
    EXIT_CODES,
    EXIT_RECORD,
    HEARTBEAT,
    HEARTBEAT_S,
    KEEP_FILE,
    KEEP_FILES,
    KEEP_SCHEMA,
    LATEST,
    OUTBOX,
    REFUSED_ALIAS,
    REFUSED_RECORD,
    REVIEW_DOC,
    REVIEW_RECORD,
    REVIEW_STATUSES,
    ROLE_EXIT,
    ROLE_NEXT,
    STATE,
    UNRECORDED,
    _REFUSED,
    _UTF8,
)


def _epoch(text) -> float | None:
    try:
        return float(calendar.timegm(time.strptime(str(text), "%Y-%m-%dT%H:%M:%SZ")))
    except (TypeError, ValueError):
        return None


# ── liveness ──────────────────────────────────────────────────────────────────


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _read_json(path: Path) -> dict | None:
    try:
        doc = json.loads(Path(path).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def heartbeat(session, now: float | None = None, *, alive: bool | None = None) -> dict | None:
    """heartbeat.json, with ``age_s`` (since the thread wrote it), ``loop_age_s`` (since the loop did), ``alive`` and
    ``stuck``: the phase watchdog's phase, or a live run past its ``phase_deadline``. ``alive``, when the caller does
    not know it: a heartbeat written in the last two ``HEARTBEAT_S`` by a run that has not ended. None without one."""
    beat = _read_json(Path(session) / HEARTBEAT)
    if beat is None:
        return None
    now = time.time() if now is None else now
    out = dict(beat)
    epoch, loop, deadline = beat.get("epoch"), beat.get("loop_epoch"), beat.get("phase_deadline")
    out["age_s"] = round(now - epoch, 1) if _number(epoch) else None
    out["loop_age_s"] = round(now - loop, 1) if _number(loop) else None
    if alive is None:
        alive = out["age_s"] is not None and out["age_s"] <= 2 * HEARTBEAT_S and beat.get("phase") != "exit"
    out["alive"] = bool(alive)
    out["stuck"] = beat.get("phase") == "stuck" or bool(alive and _number(deadline) and now > deadline)
    return out


# ── results ───────────────────────────────────────────────────────────────────


def _sha256(path: Path) -> str:
    found = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            found.update(block)
    return found.hexdigest()


def _chain_problems(k: dict, before: dict | None, root, outbox: str) -> list[str]:
    """What is wrong with a snapshot's place in the chain: its schema and number, a chain that breaks before it,
    a ``parent`` that is not the commit of the snapshot ``before``, a ``root`` that is not the chain's."""
    problems = []
    where = Path(k["dir"])
    if "schema" in k and k.get("schema") != KEEP_SCHEMA:
        problems.append(f"schema {k.get('schema')!r}, not {KEEP_SCHEMA}")
    if "number" in k and k.get("number") != int(where.name):
        problems.append(f"number {k.get('number')} in {where.name}")
    if before is None and k.get("previous") is not None and "schema" in k:
        problems.append(f"the chain breaks: its previous, {k['previous']:04d}, is not in {outbox}/")
    if before is not None and "commit" in before and "parent" in k:
        noted = k.get("parent") == k.get("root") and bool(k.get("notes"))
        if k.get("parent") != before.get("commit") and not noted:
            problems.append(
                f"parent {str(k.get('parent'))[:12]} is not {before['number']:04d}'s commit "
                f"{str(before.get('commit'))[:12]}"
            )
    if before is None and k.get("previous") is None and "parent" in k and k.get("parent") != k.get("root"):
        problems.append("the first snapshot's parent is not its root")
    if "root" in k and k.get("root") != root:
        problems.append(f"root {str(k.get('root'))[:12]} is not the chain's, {str(root)[:12]}")
    return problems


def _file_problems(k: dict, since: int) -> list[str]:
    """What is wrong with a snapshot's files: one of a snapshot's own that is missing, and, for a snapshot
    numbered after ``since``, a table that is missing or whose bytes are not its sha256."""
    problems = []
    where = Path(k["dir"])
    if "schema" in k:
        problems += [f"{name} is missing" for name in KEEP_FILES if not (where / name).is_file()]
    if k.get("number", 0) > since:
        for var, table in (k.get("tables") or {}).items():
            rel = table.get("file") if isinstance(table, dict) else None
            if not rel:
                continue
            path = where / rel
            if not path.is_file():
                problems.append(f"table {var}: {rel} is missing")
            elif table.get("sha256") and _sha256(path) != table["sha256"]:
                problems.append(f"table {var}: {rel} is not the bytes its sha256 names")
    return problems


def keeps(session, since: int = 0, *, outbox: str = OUTBOX) -> list[dict]:
    """The KEEP snapshots numbered after ``since``, oldest first: each keep.json (arbor.keep/1) with ``dir``, and what
    reading the chain found, from ``keeps/LATEST`` back through each ``previous`` to the first:

    - ``problems``: what is wrong with it: a broken chain (its ``parent`` is not the commit of the snapshot before, its
      ``root`` not the chain's), a file missing, a table whose bytes are not its sha256;
    - ``gap``: snapshots before it failed to be written (their changes are in its change.patch);
    - ``complete``: no problem, and nothing ``left_out`` (files too large for its patches).

    A snapshot with ``retracts`` takes an earlier KEEP back. ``outbox``: the config's ``component.outbox``."""
    base = Path(session) / outbox
    try:
        latest = (base / LATEST).read_text(encoding=_UTF8).strip()
    except OSError:
        return []
    if not latest.isdigit():
        return []
    # The chain is read here, in this frame: a snapshot's keep.json is what the outbox hands a host, and its
    # reading stays no deeper than it ran.
    chain: list[dict] = []
    number, seen = int(latest), set()
    while number is not None and number not in seen:
        seen.add(number)
        where = base / f"{number:04d}"
        doc = _read_json(where / KEEP_FILE)
        if doc is None:
            chain.append(
                {
                    "number": number,
                    "dir": str(where),
                    "problems": [f"{where.name}/{KEEP_FILE} is missing or cannot be read"],
                }
            )
            break
        chain.append({**doc, "dir": str(where)})
        previous = doc.get("previous")
        number = previous if isinstance(previous, int) and not isinstance(previous, bool) else None
    chain.reverse()
    root = next((k.get("root") for k in chain if k.get("root")), None)
    for i, k in enumerate(chain):
        before = chain[i - 1] if i else None
        problems = [*(k.get("problems") or []), *_chain_problems(k, before, root, outbox), *_file_problems(k, since)]
        number = k.get("number", int(Path(k["dir"]).name))
        k["problems"] = problems
        k["gap"] = number - (before.get("number", 0) if before else 0) > 1
        k["complete"] = not problems and not k.get("left_out")
    return [k for k in chain if k.get("number", int(Path(k["dir"]).name)) > since]


# ── the end ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ExitInfo:
    """How a command ended, as the contract's exit table classes it.

    - ``end``: the exit record's reason, or for an end without a record ``stuck``, ``lease_held``, ``roll_config``,
      ``refused`` or ``crash``;
    - ``code``: the code the process exited with (the record's, when the caller did not see the process);
    - ``outcome``: finished, handed_over, broken, needs_person, resumable, paused or refused;
    - ``resumable``: whether the same command, started again, continues the session;
    - ``reason``, ``detail``: the exit record's; ``reasons``: a refusal's; ``record``: the file read, or None;
    - ``handoff``: this job's hand-off time, when the host gave one. After a run that ended ``handed_off``, read
      the exit record before the next job starts: the next start replaces it."""

    end: str
    code: int | None
    outcome: str | None
    resumable: bool | None
    reason: str | None = None
    detail: str = ""
    reasons: tuple[str, ...] = field(default=())
    record: str | None = None
    cause: str = ""
    by: str = ""
    another_node: bool = False
    clearable: bool | None = None
    handoff: str | None = None
    intake: dict | None = None

    @property
    def campaign_ended(self) -> bool:
        """Whether the campaign itself has ended (finished, broken, needs_person; a record written before 2.3, which
        has no outcome)."""
        if self.outcome is None:
            return self.reason is not None
        return self.outcome in CAMPAIGN_ENDS

    def host(self, doc: dict) -> str | None:
        """What a host should do, from the contract ``doc``'s exit table."""
        row = next((r for r in doc.get("exit") or [] if r.get("end") == self.end), None)
        return row.get("host") if row else None

    def as_dict(self) -> dict:
        return {
            "end": self.end,
            "code": self.code,
            "outcome": self.outcome,
            "resumable": self.resumable,
            "reason": self.reason,
            "detail": self.detail,
            "reasons": list(self.reasons),
            "record": self.record,
            "campaign_ended": self.campaign_ended,
            "cause": self.cause,
            "by": self.by,
            "another_node": self.another_node,
            "clearable": self.clearable,
            "handoff": self.handoff,
            "intake": self.intake,
        }


#: The records that say how a command ended: what ``found`` takes stock of at a launch.
END_FILES = (EXIT_RECORD, EXIT_ALIAS, REFUSED_RECORD, REFUSED_ALIAS, ROLE_EXIT)


def _digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _found(session) -> dict[str, str]:
    """The end records the session holds now, each by the sha256 of its bytes: taken at a command's launch, they are
    what that command did not write. A command's own record is told from them by its content, not by its time: the
    wall clock can step back (NTP, a WSL2 host), and a record then says a time before its command's start."""
    return {name: d for name in END_FILES if (d := _digest(Path(session) / name)) is not None}


def _before(written: float, since: float) -> bool:
    """Whether a record written at ``written`` (whole seconds) is an earlier command's than one started at ``since``,
    by the clock (for a caller that took no stock at the launch, ``found``)."""
    return written < int(since) - 1


def _stale(session: Path, name: str, written: float | None, since: float | None, found: dict | None) -> bool:
    """Whether the record ``name`` is an earlier command's: one ``found`` at the launch, as it was then; or, without
    ``found``, one whose own time ``written`` (``_epoch`` of the key that says when it was written) is before
    ``since`` (``_before``)."""
    if found is not None:
        return found.get(name) is not None and found.get(name) == _digest(session / name)
    return since is not None and written is not None and _before(written, since)


def _fresh(
    session: Path, names: tuple[str, ...], since: float | None, found: dict | None = None
) -> tuple[dict | None, str | None]:
    """The first of ``names`` the session has, unless it is an earlier command's (``_stale``)."""
    for name in names:
        doc = _read_json(session / name)
        if doc is None:
            continue
        if _stale(session, name, _epoch(doc.get("ts")), since, found):
            return None, None
        return doc, name
    return None, None


def end(session, code: int | None = None, *, since: float | None = None, found: dict | None = None) -> ExitInfo | None:
    """How the session's last command ended: its exit record, read with ``code``, the code the process exited with,
    when the caller saw it. A record an earlier command left is not read as its: ``found``, the records the session
    held at its launch (``Run`` takes them), tells them by content; else ``since``, when it started, by the clock.
    None when nothing says yet (no code, no record)."""
    session = Path(session)
    if code in UNRECORDED:
        name, outcome, resumable = UNRECORDED[code]
        return ExitInfo(name, code, outcome, resumable, detail=f"exit {code}: no record is written for this end")
    rec, rec_name = _fresh(session, (EXIT_RECORD, EXIT_ALIAS), since, found)
    refused, refused_name = _fresh(session, (REFUSED_RECORD, REFUSED_ALIAS), since, found)
    if code == EXIT_CODES["refused"] or (code is None and refused is not None and rec is None):
        reasons = tuple(str(r) for r in (refused or {}).get("reasons") or [])
        return ExitInfo(
            _REFUSED,
            EXIT_CODES["refused"] if code is None else code,
            _REFUSED,
            False,
            detail="; ".join(reasons) or "the start was refused (its stderr says why)",
            reasons=reasons,
            record=refused_name,
        )
    if rec is not None:
        reason = rec.get("reason")
        return ExitInfo(
            str(reason),
            rec.get("code") if code is None else code,
            rec.get("outcome"),
            rec.get("resumable"),
            reason=reason,
            detail=str(rec.get("detail") or ""),
            record=rec_name,
            cause=str(rec.get("cause") or ""),
            by=str(rec.get("by") or ""),
            another_node=rec.get("another_node") is True,
            clearable=rec["clearable"] if isinstance(rec.get("clearable"), bool) else None,
            handoff=rec["handoff"] if isinstance(rec.get("handoff"), str) else None,
            intake=rec["intake"] if isinstance(rec.get("intake"), dict) else None,
        )
    if code is None:
        return None
    name, outcome, resumable = BY_CODE.get(code, CRASH)
    return ExitInfo(name, code, outcome, resumable, detail=f"exit {code} and no exit record")


@dataclass(frozen=True)
class RoleExit:
    """How a master or worker command ended its side (``role_exit.json``, arbor.role_exit/3).

    - ``side``: master or worker;
    - ``outcome``: ordered (the master wrote a work order), reported (a worker wrote its report) or ended (the
      campaign ended);
    - ``path``: the record it wrote, the work order or the report, or None;
    - ``reason``, ``detail``: the run's own, when the run itself ended;
    - ``next``: the command a launcher starts next, ``worker`` or ``master``, or None."""

    side: str | None
    outcome: str | None
    path: str | None = None
    reason: str | None = None
    detail: str = ""

    @property
    def next(self) -> str | None:
        return ROLE_NEXT.get((self.side, self.outcome))

    def as_dict(self) -> dict:
        return {
            "side": self.side,
            "outcome": self.outcome,
            "path": self.path,
            "reason": self.reason,
            "detail": self.detail,
            "next": self.next,
        }


def role_exit(session, *, since: float | None = None, found: dict | None = None) -> RoleExit | None:
    """How the session's last master or worker command ended its side. The record an earlier command left is not read
    as its: ``found``, the records at its launch, tells it by content; else ``since``, when the command started, by
    the clock, and a record whose ``written_at`` does not read cannot be told from an earlier one, and is not taken
    either. None when the session has none (``arbor run`` in one process hands over inside it), or it does not read.
    A key a newer Arbor adds is ignored."""
    doc = _read_json(Path(session) / ROLE_EXIT)
    if doc is None:
        return None
    if found is None and since is not None and _epoch(doc.get("written_at")) is None:
        return None
    if _stale(Path(session), ROLE_EXIT, _epoch(doc.get("written_at")), since, found):
        return None

    def text(key: str) -> str | None:
        return doc[key] if isinstance(doc.get(key), str) else None

    return RoleExit(text("side"), text("outcome"), text("path"), text("reason"), text("detail") or "")


@dataclass(frozen=True)
class Review:
    """A session's review gate (``review.json``, arbor.review/1, and ``REVIEW.md``).

    - ``status``: pending, approved, rejected, host (the host reviewed) or skipped (a switch turned the gate off);
    - ``pending``: a person's decision is still awaited. ``host`` and ``skipped`` mean none will come, which is not
      the same as no record yet (the session has not reached its gate: ``review`` gives None);
    - ``document``: the path of REVIEW.md, the document to show the person, when the session has it;
    - ``requested_at``, ``decided_at``: ISO 8601 UTC; ``by``: who decided, or what passed the gate; ``note``: the
      reviewer's; ``changed``: the reviewed files edited between the request and the approval."""

    status: str | None
    document: str | None = None
    requested_at: str | None = None
    decided_at: str | None = None
    by: str | None = None
    note: str = ""
    changed: tuple[str, ...] = field(default=())

    @property
    def pending(self) -> bool:
        return self.status == REVIEW_STATUSES[0]

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "pending": self.pending,
            "document": self.document,
            "requested_at": self.requested_at,
            "decided_at": self.decided_at,
            "by": self.by,
            "note": self.note,
            "changed": list(self.changed),
        }


def review(session) -> Review | None:
    """The session's review gate. None when the session has not reached it (no record), or the record does not read.
    A key a newer Arbor adds is ignored, and a value of another type reads as absent."""
    session = Path(session)
    doc = _read_json(session / REVIEW_RECORD)
    if doc is None:
        return None

    def text(key: str) -> str | None:
        return doc[key] if isinstance(doc.get(key), str) else None

    changed = doc.get("changed")
    document = session / REVIEW_DOC
    return Review(
        text("status"),
        str(document) if document.is_file() else None,
        text("requested_at_iso"),
        text("decided_at_iso"),
        text("by"),
        text("note") or "",
        tuple(c for c in changed if isinstance(c, str)) if isinstance(changed, list) else (),
    )


@dataclass(frozen=True)
class Checkpoint:
    """A session's latest checkpoint (``checkpoints/NNNN.json``, arbor.checkpoint/2), as a launcher checks it before
    it continues a campaign from it on another node.

    - ``iteration``: the pass it was written after; ``id``, ``at``: the manifest's own (a later write at the same
      iteration, a round end or a pause, replaces it); ``session_format``: what ``arbor restore`` and a start refuse
      on; ``reason``: why it was written, when it says (a pause's);
    - ``has_tree``: it holds the served tree. With ``tree_error`` it does not, and cannot be restored (the tree was
      not captured). Without one, the campaign had no workspace when it was written, which is no fault;
    - ``current``: its iteration is the session's own. False means: do not continue from it by yourself."""

    iteration: int | None
    id: str | None = None
    at: str | None = None
    session_format: int | None = None
    has_tree: bool = False
    tree_error: str | None = None
    reason: str | None = None
    current: bool = False
    file: str | None = None

    def as_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "id": self.id,
            "at": self.at,
            "session_format": self.session_format,
            "has_tree": self.has_tree,
            "tree_error": self.tree_error,
            "reason": self.reason,
            "current": self.current,
            "file": self.file,
        }


def _whole(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def checkpoint(session) -> Checkpoint | None:
    """The session's latest checkpoint: the one ``checkpoints/LATEST`` names, else the highest numbered manifest, as
    Arbor itself falls back. None when the session has none that reads. It verifies nothing: ``python3 -m arbor
    checkpoint verify`` rechecks every object, and ``restore`` does before it touches a workspace."""
    session = Path(session)
    base = session / CHECKPOINTS
    number = None
    try:
        number = int((base / CHECKPOINT_LATEST).read_text(encoding=_UTF8).strip())
    except (OSError, ValueError):
        found = sorted(int(p.stem) for p in base.glob("[0-9]*.json") if p.stem.isdigit()) if base.is_dir() else []
        number = found[-1] if found else None
    if number is None:
        return None
    file = base / f"{number:04d}.json"
    doc = _read_json(file)
    if doc is None:
        return None

    def text(key: str) -> str | None:
        return doc[key] if isinstance(doc.get(key), str) else None

    iteration = _whole(doc.get("iteration"))
    state = _read_json(session / STATE) or {}
    return Checkpoint(
        iteration,
        text("id"),
        text("at"),
        _whole(doc.get("session_format")),
        isinstance(doc.get("tree"), dict),
        text("tree_error"),
        text("reason"),
        iteration is not None and iteration == _whole(state.get("iteration")),
        str(file),
    )
