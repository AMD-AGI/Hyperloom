# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``arbor.host``: the client side of Arbor's host interface (``arbor.host/2``), in the standard library alone.

A launcher or a host (a scheduler, a cluster job, a host that runs Arbor as one of its components) imports it, and
nothing of Arbor's outside this folder is loaded; the folder copied alone works the same, given the checkout
(``arbor=``). It reads and writes what the contract says a host reads and writes (``python3 -m arbor interface
--json``, docs/interface.md), and runs Arbor's own commands for the rest:

- **before a run:** ``contract``, the contract of the Arbor at hand; ``check``, what a start would meet (``arbor
  check``), with the flags the launch takes;
- **the run:** ``launch`` checks, then starts a command, and gives a ``Run``; ``attach`` gives one for a session another
  process started;
- **while it runs:** ``Run.events`` and ``Run.follow``, the journal by ``seq``; ``Run.heartbeat``, with ``stuck``;
  ``Run.send``, a message and its answer; ``Run.status``, ``arbor status``;
- **its results:** ``Run.keeps``, the KEEP snapshots, each checked against the one before back to the root;
- **its end:** ``Run.end``, an ``ExitInfo``: the end, its code, its outcome and whether the same command continues;
  ``Run.role_exit``, a ``RoleExit``: which side a master or worker command was, the record it wrote, and the command
  a launcher starts next;
- **the review gate:** ``Run.review``, a ``Review``: whether a new session waits for a person's decision, the document
  to show them, and how it was decided. The decision itself is a message: ``Run.send("review", ...)``;
- **a campaign over several jobs:** ``ExitInfo.handoff``, this start's hand-off time when its host gave one;
  ``checkpoint``, the latest checkpoint as a launcher must check it before it continues from it (``current``,
  ``has_tree``); ``restore``, which lays it into the workspace on the next node (``arbor restore``).

The functions on a session's directory (``events``, ``answer``, ``wait_answer``, ``send``, ``heartbeat``, ``keeps``,
``end``, ``role_exit``, ``review``, ``checkpoint``) do the same without a ``Run``.

It speaks ``SPEAKS``. The names it reads (the record files, the exit codes, the outcomes, the message kinds) are the
contract's, and Arbor's tests hold them to it. Against an older Arbor of the same major version, what came after its
minor is missing: ``arbor check`` and ``arbor status`` came with 2.7, ``seq`` with 2.6, the inbox with 2.5, the exit
record in both modes with 2.3.

Importing it takes back what the user's own ``~/.arbor/settings.env`` set in this process, when nothing else of Arbor's
is loaded, and a launch never passes those values on: the Arbor it starts reads its settings itself, and a run under a
host forgets the user's (arbor/__init__.py).
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# The library names the module bound that the entry's own code does not use, bound as before:
# every name the module had, it still has, and a test reaches a library through it.
import calendar as calendar
import hashlib as hashlib
import uuid as uuid
from dataclasses import field as field

# Every name of every part, given back by an import: `.<name>` is the part's own object.
from .names import (
    _REFUSED as _REFUSED,
    _RESUMABLE as _RESUMABLE,
    _UTF8 as _UTF8,
    EXIT_RECORD as EXIT_RECORD,
    EXIT_ALIAS as EXIT_ALIAS,
    REFUSED_RECORD as REFUSED_RECORD,
    REFUSED_ALIAS as REFUSED_ALIAS,
    ROLE_EXIT as ROLE_EXIT,
    ROLE_NEXT as ROLE_NEXT,
    REVIEW_RECORD as REVIEW_RECORD,
    REVIEW_DOC as REVIEW_DOC,
    CHECKPOINTS as CHECKPOINTS,
    CHECKPOINT_LATEST as CHECKPOINT_LATEST,
    STATE as STATE,
    REVIEW_STATUSES as REVIEW_STATUSES,
    HEARTBEAT as HEARTBEAT,
    JOURNAL as JOURNAL,
    INBOX as INBOX,
    DONE as DONE,
    OUTBOX as OUTBOX,
    LATEST as LATEST,
    KEEP_FILE as KEEP_FILE,
    KEEP_FILES as KEEP_FILES,
    MESSAGE_SCHEMA as MESSAGE_SCHEMA,
    KEEP_SCHEMA as KEEP_SCHEMA,
    KINDS as KINDS,
    FINAL as FINAL,
    CAMPAIGN_ENDS as CAMPAIGN_ENDS,
    EXIT_CODES as EXIT_CODES,
    UNRECORDED as UNRECORDED,
    BY_CODE as BY_CODE,
    CRASH as CRASH,
    HEARTBEAT_S as HEARTBEAT_S,
    _by_keyword as _by_keyword,
)
from .messages import (
    _Journal as _Journal,
    events as events,
    last_seq as last_seq,
    _is_message as _is_message,
    answer as answer,
    wait_answer as wait_answer,
    _iso as _iso,
    _safe as _safe,
    _write as _write,
    _Sending as _Sending,
    send as send,
    Sent as Sent,
)
from .records import (
    _epoch as _epoch,
    _number as _number,
    _read_json as _read_json,
    heartbeat as heartbeat,
    _sha256 as _sha256,
    _chain_problems as _chain_problems,
    _file_problems as _file_problems,
    keeps as keeps,
    ExitInfo as ExitInfo,
    END_FILES as END_FILES,
    _digest as _digest,
    _found as _found,
    _before as _before,
    _stale as _stale,
    _fresh as _fresh,
    end as end,
    RoleExit as RoleExit,
    role_exit as role_exit,
    Review as Review,
    review as review,
    Checkpoint as Checkpoint,
    _whole as _whole,
    checkpoint as checkpoint,
)


_COMMAND_TIMEOUT_S = 300
_STATUS_COMMAND = "status"
_QUERY_TIMEOUT_S = 120
_CONFIG_FLAG = "--config"
_DOSSIER_KEEP = "keep"

#: The contract this client speaks: (major, minor).
SPEAKS: tuple[int, int] = (2, 95)
#: The flags of ``arbor run`` that ``arbor check`` takes, each with whether it takes a value.
CHECK_FLAGS = {
    "--allow-pack-results": False,
    "--review-gate": False,
    "--no-review-gate": False,
    "--opt-objective": True,
    "--skill-conflicts": True,
    "--split": True,
}

#: What the client does, one line each (the contract's ``client``).
FUNCTIONS: dict[str, str] = {
    "contract": "the contract of the Arbor at hand (`python3 -m arbor interface --json`); another major version is "
    "refused",
    "check": "what a start would meet (`arbor check`, with the launch's own flags): arbor.check/1",
    "launch": "check, then start `arbor run` (or master, worker) on a config: a Run; Refused, and nothing started, "
    "when the check refuses",
    "attach": "a Run for a session another process started",
    "Run.events": "the journal's entries after a seq, each with its seq",
    "Run.follow": "the entries as they come: until the launched process has ended, or for an attached run its `end`",
    "Run.send": "a message into the inbox, then its answer, a `message` event: applied, refused or expired (pending "
    "while it waits for its moment)",
    "Run.heartbeat": "heartbeat.json with age_s, loop_age_s, alive, and stuck: the watchdog's phase, or a live run "
    "past its phase_deadline",
    "Run.keeps": "the KEEP snapshots after a number, oldest first, each checked against the one before, back to the "
    "root: problems, gap, complete",
    "Run.status": "`arbor status`: where the session is, one object (arbor.status/1)",
    "Run.terminate": "SIGTERM to the launched process: the hard stop, the iteration in flight booked NOT MEASURED",
    "Run.end": "how the command ended, once it has: an ExitInfo (end, code, outcome, resumable, reason, detail)",
    "Run.role_exit": "how a master or worker command ended its side, once it has: a RoleExit (side, outcome, path, "
    "next)",
    "Run.review": "the session's review gate: a Review (status, pending, document, requested_at, decided_at, by, "
    "note, changed), or None before the session reaches it",
    "Run.checkpoint": "the session's latest checkpoint: a Checkpoint (iteration, id, at, session_format, has_tree, "
    "tree_error, reason, current), or None when it has none that reads",
    "events": "a session's journal entries after a seq, without a Run",
    "answer": "the last answer to a message, by its id",
    "wait_answer": "the answer that settles a message (applied, refused, expired), waited for",
    "send": "a message into a session's inbox, its answer not waited for",
    "heartbeat": "a session's heartbeat, as Run.heartbeat reads it",
    "keeps": "a session's KEEP snapshots, as Run.keeps reads them",
    "end": "how a session's last command ended, read with its exit code when the caller saw it",
    "role_exit": "how a session's last master or worker command ended its side (role_exit.json), without a Run",
    "review": "a session's review gate (review.json and REVIEW.md), without a Run",
    "checkpoint": "a session's latest checkpoint, as a launcher checks it before it continues from it",
    "restore": "`arbor restore --config C --checkpoint REF --json`: lay a checkpoint into the config's workspace, on "
    "any node: a Restored (code, ok, done, refused). A refusal is an answer, never an error",
    "status": "`arbor status` of a session, or of a config's",
    "slots": "`arbor slots plan|base|prepare|addition` for a launcher that deals: the verb's answer, or `{error, key}` when "
    "it refuses. A refusal is an answer, never an error",
    "deal": "`python3 -m arbor.roles deal`: the next order for a free slot written to a file, and the deal line "
    "(arbor.deal/3), always: its `order` is null when nothing was dealt, and `free`, `held`, `settled` and "
    "`exhausted` say whether to wait for workers or end the round",
}

#: What the client adds to what it reads (the contract's ``client.adds``).
ADDS: dict[str, dict[str, str]] = {
    "heartbeat": {
        "age_s": "seconds since the thread wrote it",
        "loop_age_s": "seconds since the loop itself wrote it",
        "alive": "the process runs: as the caller knows it, else a heartbeat written in the last two heartbeat_s by a "
        "run that has not ended",
        "stuck": "the phase watchdog's phase, or a live run past its phase_deadline",
    },
    "keeps": {
        "dir": "the snapshot's directory",
        "problems": "what is wrong with it: a broken chain, a file missing, a table whose bytes are not its sha256",
        "gap": "snapshots before it failed to be written; their changes are in its change.patch",
        "complete": "no problem, and nothing left_out",
    },
    "end": {
        "end": "the exit record's reason; for an end without one, its name in the exit table: stuck, lease_held, "
        "roll_config, refused or crash",
        "code": "the code the process exited with, else the record's",
        "outcome": "the end's outcome",
        "resumable": "whether the same command, started again, continues",
        "reason": "the exit record's reason",
        "detail": "the record's detail",
        "reasons": "a refusal's reasons",
        "record": "the file read, or null",
        "campaign_ended": "the campaign itself has ended: finished, broken or needs_person",
        "cause": 'what ended a run that stopped itself, or ""',
        "by": 'whose fault that is, or ""',
        "another_node": "true when the run aborted because of its node: the same command continues on another",
        "clearable": "on an aborted end: true when a `clear` message would be accepted (a person puts the cause "
        "right, sends it, starts the same command), false when the stop has its own way back; null "
        "on any other end",
        "handoff": "the exit record's handoff: this start's hand-off time, when its host gave one, else null",
        "intake": "the exit record's intake: {round, deliveries} when a dealt round's intake is pending (give the "
        "master the same deliveries file at the next start, before dealing), else null",
    },
    "checkpoint": {
        "file": "the manifest read: checkpoints/NNNN.json",
        "has_tree": "the checkpoint holds the served tree: its `tree` is not null",
        "current": "its iteration is the session's own (session.json): false means do not continue from it by "
        "yourself, not an error (a pass's checkpoint failed to write, or the run was killed before it)",
    },
    "role_exit": {
        "next": "the command a launcher starts next: `worker` (with `--order` and the record's path) after a master "
        "that ordered, `master` after a worker that reported, null when the campaign ended"
    },
    "review": {
        "pending": "a person's decision is still awaited: the status is `pending`",
        "document": "the path of REVIEW.md, the document to show them, when the session has it",
        "requested_at": "the record's requested_at_iso",
        "decided_at": "the record's decided_at_iso",
    },
}


class HostError(RuntimeError):
    """An Arbor command that could not answer, or an Arbor this client does not speak to."""


class Refused(HostError):
    """``launch``'s check refused the start: nothing was started. ``doc`` is the check (arbor.check/1)."""

    def __init__(self, doc: dict):
        self.doc = doc
        self.reasons = list(doc.get("refused") or [])
        super().__init__("a start would be refused: " + "; ".join(self.reasons))


# ── this process, and the Arbor it runs ───────────────────────────────────────

#: The package this client is a part of (``arbor``, or whatever a tree names it); empty for a folder copied alone.
_ARBOR = __name__.rpartition(".")[0]


def _forget_user_settings() -> None:
    """Undo what importing the package read from the user's own settings file, when nothing else of Arbor's is loaded
    here: this process launches Arbor, it is not Arbor."""
    package = sys.modules.get(_ARBOR)
    if package is None or not hasattr(package, "forget_user_settings"):
        return
    if any(
        name.startswith(f"{_ARBOR}.") and name != __name__ and not name.startswith(f"{__name__}.")
        for name in sys.modules
    ):
        return
    package.forget_user_settings()


_forget_user_settings()


def _where(arbor=None, python=None) -> tuple[Path, str, str]:
    """The Arbor checkout, its package's name and the Python that runs it: this file's own checkout unless ``arbor``
    names one."""
    if arbor is None:
        here = Path(__file__).resolve().parent.parent
        if not (here / "__main__.py").is_file() or not (here / "interface.py").is_file():
            raise HostError("this copy of arbor.host is not in an Arbor checkout: pass arbor=<the checkout>")
        return here.parent, here.name, python or sys.executable
    root = Path(arbor).resolve()
    found = [
        p.name
        for p in ([root / "arbor"] + sorted(root.iterdir() if root.is_dir() else []))
        if (p / "__main__.py").is_file() and (p / "interface.py").is_file()
    ]
    if not found:
        raise HostError(f"no Arbor package under {root}")
    return root, found[0], python or sys.executable


def _user_settings() -> dict[str, str]:
    package = sys.modules.get(_ARBOR)
    return dict(getattr(package, "_FROM_USER_FILE", None) or {})


def _child_env(env: dict | None, root: Path) -> dict[str, str]:
    """The environment of an Arbor command: this one's, without what the user's own settings file set here, with the
    checkout first on PYTHONPATH, then ``env`` (a value of None removes the key)."""
    out = dict(os.environ)
    for key, value in _user_settings().items():
        if out.get(key) == value:
            del out[key]
    rest = [p for p in out.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(root)]
    out["PYTHONPATH"] = os.pathsep.join([str(root), *rest])
    for key, value in (env or {}).items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = str(value)
    return out


@dataclass(frozen=True)
class _Started:
    """How one of the engine's commands is started, which is also what ``check`` takes by keyword alone: the
    checkout (``arbor``) and the interpreter (``python``) to run, what the command's environment adds to this
    one's (``env``), and its time in seconds (``timeout``)."""

    arbor: object = None
    python: object = None
    env: object = None
    timeout: float = _COMMAND_TIMEOUT_S


def _run(args: list[str], how: _Started | None = None, sub: str = "") -> subprocess.CompletedProcess:
    """``python3 -m arbor <args>`` from the checkout, started as ``how`` says; ``sub``: a module of the package to
    run instead (``.roles``)."""
    how = _Started() if how is None else how
    root, package, py = _where(how.arbor, how.python)
    try:
        return subprocess.run(
            [py, "-m", package + sub, *args],
            cwd=str(root),
            env=_child_env(how.env, root),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=how.timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HostError(f"{package}{sub} {args[0]}: {exc}") from exc


def _last_json(text: str) -> dict | None:
    for line in reversed(text.strip().splitlines()):
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        if isinstance(doc, dict):
            return doc
    return None


# ── before a run ──────────────────────────────────────────────────────────────

_CONTRACTS: dict[tuple[str, str], dict] = {}


def contract(arbor=None, python=None, *, fresh: bool = False) -> dict:
    """The contract of the Arbor at ``arbor`` (``interface --json``), read once per checkout and Python. HostError for
    one of another major version than ``SPEAKS``'s."""
    root, _package, py = _where(arbor, python)
    key = (str(root), py)
    if fresh or key not in _CONTRACTS:
        r = _run(["interface", "--json"], _Started(arbor, python, timeout=_QUERY_TIMEOUT_S))
        try:
            doc = json.loads(r.stdout)
        except ValueError:
            doc = None
        if r.returncode != 0 or not isinstance(doc, dict):
            raise HostError(f"interface --json (exit {r.returncode}): {(r.stderr or r.stdout)[-500:]}")
        said = str(doc.get("interface", ""))
        found = re.fullmatch(r"arbor\.host/(\d+)\.(\d+)", said)
        if found is None or int(found.group(1)) != SPEAKS[0]:
            raise HostError(f"this client speaks arbor.host/{SPEAKS[0]}.N, the Arbor at {root} {said or 'none'}")
        _CONTRACTS[key] = doc
    return _CONTRACTS[key]


def check_args(args) -> list[str]:
    """The launch arguments ``arbor check`` takes (``CHECK_FLAGS``), in order, with their values."""
    out: list[str] = []
    args = list(args)
    i = 0
    while i < len(args):
        flag, _, value = str(args[i]).partition("=")
        if flag in CHECK_FLAGS:
            if not CHECK_FLAGS[flag]:
                out.append(flag)
            elif value:
                out.append(f"{flag}={value}")
            elif i + 1 < len(args):
                out += [flag, str(args[i + 1])]
                i += 1
        i += 1
    return out


def check(config, args=(), **how) -> dict:
    """What a start of ``config`` with the launch arguments ``args`` would meet: ``arbor check``'s answer
    (arbor.check/1): ``ok``, ``refused``, ``warnings``, ``waits``, ``held_by``, ``session``, ``mode``. It writes
    nothing in the session.

    By keyword alone: ``arbor``, ``python``, ``env`` and ``timeout`` (``_Started``)."""
    how = _by_keyword("check", _Started, how)
    r = _run(["check", _CONFIG_FLAG, str(Path(config).resolve()), *check_args(args)], how)
    doc = _last_json(r.stdout)
    if r.returncode not in (0, 2) or doc is None:
        raise HostError(f"check (exit {r.returncode}) gave no answer: {(r.stderr or r.stdout)[-500:]}")
    return doc


def _tail_json(text: str) -> dict | None:
    """The JSON object a command printed last, over one line or several (``arbor restore --json`` indents its)."""
    lines = (text or "").splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].lstrip().startswith("{"):
            try:
                doc = json.loads("\n".join(lines[i:]))
            except ValueError:
                continue
            return doc if isinstance(doc, dict) else None
    return None


#: ``restore``'s ``dossier``, and what ``Restored.dossier`` answers.
DOSSIER_CHOICES = (_DOSSIER_KEEP, "checkpoint")
DOSSIER_STATES = ("same", "written", "kept", "replaced")


@dataclass(frozen=True)
class Restored:
    """What ``arbor restore`` answered: ``code``, its exit code; ``ok``, it laid the checkpoint in (or the workspace
    was at it already); ``done``, what it did, as the command prints it with ``--json``; ``refused``, why not, in the
    command's own words (exit 2: another image's tree, a workspace that is neither at its root nor at the checkpoint,
    a checkpoint with no tree); ``dossier``, what became of the dossier (``DOSSIER_STATES``)."""

    code: int
    ok: bool
    done: dict | None = None
    refused: str = ""

    @property
    def dossier(self) -> str | None:
        """The restore's ``dossier_state``: ``same`` (the checkout's is the checkpoint's), ``written`` (the checkout
        had none), ``kept`` (the checkout's differs and was left: this campaign goes on with another dossier than it
        was handed over with) or ``replaced`` (the checkpoint's is in its place, the checkout's moved aside). None
        when the checkpoint holds no dossier, or the command is one that does not say."""
        state = (self.done or {}).get("dossier_state")
        return state if state in DOSSIER_STATES else None


@dataclass(frozen=True)
class _Restoring(_Started):
    """What ``restore`` takes by keyword alone: the start's four (its time an hour), the ``checkpoint`` to lay (a
    name or a number) and what becomes of a ``dossier`` that differs."""

    timeout: float = 3600
    checkpoint: str | int = "latest"
    dossier: str = _DOSSIER_KEEP


def restore(config, **how) -> Restored:
    """``python3 -m arbor restore --config <config> --checkpoint <checkpoint> --json``: lay a checkpoint of the
    config's session into its workspace, on any node. A refusal is an answer (``Restored.refused``), never an error:
    a launcher that gets one does not continue by itself. Never forced: this client does not restore onto another
    image's tree.

    ``dossier``: ``"keep"`` (the default) leaves a dossier in the checkout that differs from the checkpoint's as it
    is; ``"checkpoint"`` (``--dossier checkpoint``) puts the checkpoint's in its place and moves the checkout's
    aside. It writes into the checkout, so pass it only for the campaign you are continuing: another campaign that
    reads that dossier from the same checkout sees it change. ``Restored.dossier`` says what happened.

    By keyword alone: ``checkpoint``, ``dossier``, ``arbor``, ``python``, ``env`` and ``timeout`` (``_Restoring``)."""
    how = _by_keyword("restore", _Restoring, how)
    checkpoint, dossier = how.checkpoint, how.dossier
    if dossier not in DOSSIER_CHOICES:
        raise ValueError(f"dossier must be one of {', '.join(DOSSIER_CHOICES)}: {dossier!r}")
    r = _run(
        ["restore", _CONFIG_FLAG, str(Path(config).resolve()), "--checkpoint", str(checkpoint), "--json"]
        + ([] if dossier == _DOSSIER_KEEP else ["--dossier", dossier]),
        how,
    )
    if r.returncode == 0:
        return Restored(0, True, _tail_json(r.stdout))
    said = [line.strip() for line in (r.stderr or r.stdout or "").splitlines() if line.strip()]
    return Restored(r.returncode, False, None, said[-1][:500] if said else f"arbor restore exited {r.returncode}")


# ── a run ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _Running:
    """What ``Run`` takes by keyword alone: the command's ``config``, its process (``proc``), when it ``started``,
    the journal's last entry before it (``since_seq``), what its check answered (``checked``), its ``argv``, the
    checkout and the interpreter (``arbor``, ``python``), its ``log``, and the end records ``found`` at the
    launch."""

    config: str | None = None
    proc: subprocess.Popen | None = None
    started: float | None = None
    since_seq: int = 0
    checked: dict | None = None
    argv: list | None = None
    arbor: object = None
    python: object = None
    log: object = None
    found: dict | None = None


class Run:
    """One Arbor command on a session: launched here (``launch``: ``proc`` is its process) or attached to
    (``attach``). By keyword alone: the names of ``_Running``."""

    def __init__(self, session, **how):
        how = _by_keyword("Run.__init__", _Running, how)
        self.session = Path(session)
        self.config, self.proc, self.started, self.since_seq = how.config, how.proc, how.started, how.since_seq
        self.found = how.found  # the end records at the launch (``_found``): not this command's
        self.checked, self.argv = how.checked, how.argv
        self._arbor, self._python, self._log = how.arbor, how.python, how.log
        self._journal = _Journal(self.session)

    def __repr__(self) -> str:
        return f"Run({str(self.session)!r}, pid={self.pid}, running={self.running()})"

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    def running(self) -> bool | None:
        """Whether the launched process still runs; None for an attached run (``status`` says)."""
        return self.proc.poll() is None if self.proc is not None else None

    def wait(self, timeout: float | None = None) -> int | None:
        """The launched process's exit code, waited for up to ``timeout`` seconds; None if it still runs."""
        if self.proc is None:
            return None
        try:
            code = self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            return None
        if self._log is not None:
            self._log.close()
            self._log = None
        return code

    def terminate(self) -> bool:
        """SIGTERM to the launched process, Arbor's hard stop (the contract's ``timing.sigterm_exit_s`` bounds its way
        out); False when there is nothing to signal."""
        if self.proc is None or self.proc.poll() is not None:
            return False
        self.proc.send_signal(signal.SIGTERM)
        return True

    def events(self, since_seq: int | None = None) -> list[dict]:
        """The journal's entries after ``since_seq`` (the launch's by default: this command's), each with ``seq``."""
        return self._journal.read(self.since_seq if since_seq is None else since_seq)

    def follow(self, since_seq: int | None = None, poll_s: float = 1.0, timeout: float | None = None) -> Iterator[dict]:
        """The entries as they come, until the launched process has ended and its last entry is read; for an attached
        run, until an ``end`` event. ``timeout``: give up after so many seconds."""
        seq = self.since_seq if since_seq is None else since_seq
        t_end = None if timeout is None else time.monotonic() + timeout
        while True:
            gone = self.proc is not None and self.proc.poll() is not None
            for entry in self.events(seq):
                seq = entry["seq"]
                yield entry
                if self.proc is None and entry.get("kind") == "event" and entry.get("name") == "end":
                    return
            if gone or (t_end is not None and time.monotonic() >= t_end):
                return
            time.sleep(poll_s)

    def send(self, kind: str, body: dict | None = None, *, wait_s: float = 60.0, poll_s: float = 0.5, **kw) -> Sent:
        """``send``, then its answer, waited for up to ``wait_s`` seconds (0: not waited for)."""
        start = self._journal.lines
        msg = send(self.session, kind, body, **kw)
        sent = Sent(msg)
        if wait_s > 0:
            sent.answer = wait_answer(self.session, msg["id"], wait_s, poll_s, since_seq=start)
        return sent

    def answer(self, msg_id: str) -> dict | None:
        return answer(self.session, msg_id)

    def heartbeat(self, now: float | None = None) -> dict | None:
        return heartbeat(self.session, now, alive=self.running())

    def keeps(self, since: int = 0, *, outbox: str = OUTBOX) -> list[dict]:
        return keeps(self.session, since, outbox=outbox)

    def status(self, timeout: float = _QUERY_TIMEOUT_S) -> dict | None:
        """``arbor status`` of the session (arbor.status/1); None when there is no session yet."""
        return status(self.session, arbor=self._arbor, python=self._python, timeout=timeout)

    def role_exit(self) -> RoleExit | None:
        """How a master or worker command ended its side; None while the launched process runs, and when the command
        wrote none (it crashed, or it was not one of the two)."""
        if self.proc is not None and self.proc.poll() is None:
            return None
        return role_exit(self.session, since=self.started, found=self.found)

    def review(self) -> Review | None:
        """The session's review gate; None before the session reaches it."""
        return review(self.session)

    def checkpoint(self) -> Checkpoint | None:
        """The session's latest checkpoint; None when it has none that reads."""
        return checkpoint(self.session)

    def end(self) -> ExitInfo | None:
        """How the command ended; None while the launched process runs, or, attached, while nothing says yet."""
        if self.proc is not None:
            code = self.proc.poll()
            if code is None:
                return None
            self.wait(0)
            return end(self.session, code, since=self.started, found=self.found)
        return end(self.session)


def attach(session, *, arbor=None, python=None) -> Run:
    """A Run for a session another process started (no process here: ``end`` reads its records alone)."""
    return Run(session, since_seq=0, arbor=arbor, python=python)


def status(session=None, *, config=None, arbor=None, python=None, timeout: float = _QUERY_TIMEOUT_S) -> dict | None:
    """``arbor status`` (arbor.status/1) of ``session`` (or of ``config``'s); None when there is no session."""
    args = (
        [_STATUS_COMMAND, "--session", str(session)]
        if session is not None
        else [_STATUS_COMMAND, _CONFIG_FLAG, str(Path(config).resolve())]
    )
    r = _run(args, _Started(arbor, python, timeout=timeout))
    if r.returncode == 2:
        return None
    doc = _last_json(r.stdout)
    if r.returncode != 0 or doc is None:
        raise HostError(f"status (exit {r.returncode}): {(r.stderr or r.stdout)[-500:]}")
    return doc


SLOTS_VERBS = ("plan", "base", "prepare", "addition", "carry")


@dataclass(frozen=True)
class _Slotting(_Started):
    """What ``slots`` takes by keyword alone: the start's four (its time ten minutes), and what each verb is told:
    the ``round``, the ``slot``, a dealt order's file (``order``) or its id (``order_id``), the worker's
    ``deadline``, and whether the slot's last order's work is dropped (``drop_last``)."""

    timeout: float = 600
    round: int | None = None  # the contract's word for a round, a keyword a host passes
    slot: str | None = None
    order: object = None
    order_id: str | None = None
    deadline: str | None = None
    drop_last: bool = False


def slots(verb: str, config, **how) -> dict:
    """``arbor slots <verb> --config <config>``, for a launcher that deals its master's map to workers in slots.

    - ``plan``: the campaign's slots, the order size and the integration's reserve (arbor.slots_plan/3). Reads only.
    - ``base`` (``round``): the master's tree exported for the round's workers (arbor.slots_base/3).
    - ``prepare`` (``round``, ``slot``, ``order``: a dealt order's file, ``deadline``: ISO 8601 or ``"none"``): the
      slot's workspace RESET to the round's base, the worker's config and order written (arbor.slots_prepared/3).
      Refused while nobody took the slot's last order's addition, unless ``drop_last`` says its work is dropped.
    - ``addition`` (``round``, ``slot``, ``order_id``: the dealt order's id, as ``prepare`` answered it): what the
      slot's worker kept, written under the session for the master (arbor.slots_addition/3); its ``addition`` is
      None when the worker kept nothing. It changes no workspace.
    - ``carry`` (``round``, ``slot``, ``order_id``), after ``prepare`` and before the worker starts: the FACT and
      DEAD_END records earlier workers wrote on the order's directions, laid into the order's own session ledger,
      each marked ``carried_from`` (arbor.slots_carried/3). It changes no workspace and no other session.

    ``env``: as for ``launch``: what the command's environment adds to this one's. A config written outside the
    checkout (a launcher's derived one, in the session) needs ``ARBOR_ROOT`` there, or its pack is not found.

    The verb's answer; or ``{"error", "key"}`` when it refuses (exit 2): a refusal is an answer, never an error.
    HostError when the command printed neither.

    By keyword alone: ``round``, ``slot``, ``order``, ``order_id``, ``deadline``, ``drop_last``, ``env``, ``arbor``,
    ``python`` and ``timeout`` (``_Slotting``)."""
    how = _by_keyword("slots", _Slotting, how)
    order, order_id = how.order, how.order_id
    if verb not in SLOTS_VERBS:
        raise HostError(f"slots: {verb!r} is not one of {', '.join(SLOTS_VERBS)}")
    if (verb == "addition" and order is not None) or (verb == "prepare" and order_id is not None):
        raise HostError(
            "slots: `prepare` takes order= (the dealt order's file) and `addition` takes order_id= (its id)"
        )
    args = ["slots", verb, _CONFIG_FLAG, str(Path(config).resolve())]
    for flag, value in (
        ("--round", how.round),
        ("--slot", how.slot),
        ("--order", order),
        ("--order-id", order_id),
        ("--deadline", how.deadline),
    ):
        if value is not None:
            args += [flag, str(value)]
    if how.drop_last:
        args.append("--drop-last")
    r = _run(args, how)
    doc = _last_json(r.stdout)
    if doc is None or r.returncode not in (0, EXIT_CODES["refused"]) or (r.returncode != 0) != ("error" in doc):
        raise HostError(f"slots {verb} (exit {r.returncode}): {(r.stderr or r.stdout)[-500:]}")
    return doc


@dataclass(frozen=True)
class _Dealing(_Started):
    """What ``deal`` takes by keyword alone: the start's four (a query's time), the ``reports`` that settled
    directions, the directions running workers hold (``held``), and an order's ``size``."""

    timeout: float = _QUERY_TIMEOUT_S
    reports: object = ()
    held: object = ()
    size: int | None = None


def deal(order, out, **how) -> dict | None:
    """``python3 -m arbor.roles deal --order <order> --out <out>``: the next work order for a free slot, a few of
    the open directions of the master's ``order`` that no report in ``reports`` settled and no running worker holds
    (``held``: direction ids). ``size``: the directions an order takes (``slots("plan")``'s ``size``).

    The deal line (arbor.deal/3), always. With an order dealt it is written to ``out`` and the line's ``order``
    names it. With nothing dealt ``order`` is None, and the line still says where every direction stands
    (``free``, ``held``, ``settled``, ``exhausted``): whether workers hold the rest, or the round is over.

    By keyword alone: ``reports``, ``held``, ``size``, ``env``, ``arbor``, ``python`` and ``timeout`` (``_Dealing``)."""
    how = _by_keyword("deal", _Dealing, how)
    args = ["deal", "--order", str(order), "--out", str(out)]
    for path in how.reports:
        args += ["--report", str(path)]
    for did in how.held:
        args += ["--held", str(did)]
    if how.size is not None:
        args += ["--size", str(int(how.size))]
    r = _run(args, how, sub=".roles")
    line = _last_json(r.stdout)
    if r.returncode != 0 or line is None:
        raise HostError(f"deal (exit {r.returncode}): {(r.stderr or r.stdout)[-500:]}")
    return line


@dataclass(frozen=True)
class _Launching:
    """What ``launch`` takes by keyword alone: the ``command`` to start, the checkout and the interpreter
    (``arbor``, ``python``), what its environment adds (``env``), its ``log``, whether it is checked first
    (``precheck``), the ``session`` when the check does not name it, and whether it runs in a session of its own
    (``new_session``)."""

    command: str = "run"
    arbor: object = None
    python: object = None
    env: object = None
    log: object = None
    precheck: bool = True
    session: object = None
    new_session: bool = True


def launch(config, args=(), **how) -> Run:
    """Start ``python3 -m arbor <command> --config <config> <args>`` from the checkout, and give its ``Run``.

    - ``precheck``: ``check`` first, with ``args``; Refused when it refuses, and nothing is started. The session is the
      check's, unless ``session`` names it (needed without the check, and for a worker started by ``--order``).
    - ``env``: this process's environment, then these keys (None removes one): the GPU masks, the model gateway's
      variables. What the user's own settings file set here is never passed on.
    - ``log``: a file the command's output is appended to; else it is dropped.
    - ``new_session``: the command in a session of its own, so a signal to this process's group does not reach it;
      the host stops it with ``Run.send("stop")`` or ``Run.terminate()``.

    By keyword alone: ``command``, ``arbor``, ``python``, ``env``, ``log``, ``precheck``, ``session`` and
    ``new_session`` (``_Launching``)."""
    how = _by_keyword("launch", _Launching, how)
    arbor, python, env, session = how.arbor, how.python, how.env, how.session
    config = str(Path(config).resolve()) if config is not None else None
    checked = None
    if how.precheck:
        if config is None:
            raise HostError("a check needs the config: pass precheck=False and session=")
        checked = check(config, args, arbor=arbor, python=python, env=env)
        if not checked.get("ok"):
            raise Refused(checked)
        session = session or checked.get("session")
    if not session:
        raise HostError("launch needs the session: precheck=True reads it from the config, or pass session=")
    root, package, py = _where(arbor, python)
    argv = [py, "-m", package, how.command, *([_CONFIG_FLAG, config] if config else []), *map(str, args)]
    session = Path(session)
    since = last_seq(session)
    found = _found(session)
    out = open(how.log, "ab") if how.log else None  # closed by Run.wait
    started = time.time()
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(root),
            env=_child_env(env, root),
            stdin=subprocess.DEVNULL,
            stdout=out if out is not None else subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=how.new_session,
        )
    except OSError as exc:
        if out is not None:
            out.close()
        raise HostError(f"could not start {' '.join(argv[:4])}: {exc}") from exc
    return Run(
        session,
        config=config,
        proc=proc,
        started=started,
        since_seq=since,
        checked=checked,
        argv=argv,
        arbor=arbor,
        python=python,
        log=out,
        found=found,
    )
