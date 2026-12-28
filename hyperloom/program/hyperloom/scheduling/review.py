# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A person's review of the session's agent map, before the agent branches open.

With the review on (the default; ``run --no-review-gate`` turns it off), a session with component agents waits once
their map is made, before it splits the map and before their branches open, holding no lease for it, and writes two
files in its ``MB-review`` directory (:func:`request`): ``review.json``, the review's state (``pending``), and
``REVIEW.md``, what the person reads: the map's directions, the dossier, and the commands. The person may edit the map
file and the dossier where they lie, then decides with ``hyperloom review --session DIR approve|reject``
(:func:`decide`). That needs no running session: the file on the session's storage is the whole protocol, so a person
on a login node can decide for a session on a GPU node. The decision is who decided, when and why, and what the files
were then where that machine reads them all at the session's paths; it may see them under other paths or not at all.

The session polls the file (:func:`wait`). Once a person decided, it names in ``review.json`` every file the review
changed, reading them at its own paths. Approved, it reads the map and the dossier again from disk, so the edits are
what its branches get. A map ``--agent-directions`` gives is reviewed before EXPLORE: the session pauses, the pause
does not count against ``--max-hours`` (EXPLORE ends that much later), and a rejection ends the session with
``review_rejected``. The map a mapping branch makes, the dossier pass's or one generated from the root's shares, is
reviewed in EXPLORE, where only that branch waits: the other branches go on, the clock runs, and a rejection opens no
share branch. That page has a clock: when EXPLORE ends, and by when a decision still leaves each share the time a
component agent needs for one iteration; ``show`` says how long is left. A run that ends while that branch waits leaves
the request: the mapping branch of the run that takes the session up hands the same map out (:mod:`.made_map`) and reads
the decision taken meanwhile (:func:`standing`), and a request still pending then gets a page and a clock of that run
(:func:`renew`).

A session that stops after its map (``--stop-after-map``) does not pause: its stop is the review point, and its map is
reviewed offline, then given to a second run (``--agent-directions``, ``--agent-dossier``).

In any run that takes a session up, a decision stands (:func:`standing`) while the map and the dossier are what the
session read when it first took that decision, or, while no run has read it, what they were when the person decided; a
file changed since is asked about again.

A session that runs in legs does not pause: a leg does not wait for a person. In a leg that is told its time, the
session asks for the review before EXPLORE and is handed over at once, holding nothing (:class:`ReviewAwaited`); its
next leg reads the decision (:func:`standing`).
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import shlex
import sys
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hyperloom_common.shared_storage import make_shared_dirs, write_shared_text
from hyperloom.session.layout import REVIEW_DIR

REVIEW_FILE = "review.json"
REVIEW_PAGE = "REVIEW.md"
PENDING, APPROVED, REJECTED = "pending", "approved", "rejected"
#: How often the session reads the review's state while it waits.
POLL_SECONDS = 15.0
#: The ``PRELUDE`` decisions of the review, as the lifecycle records them.
REVIEW_REQUESTED = "review requested"
REVIEW_APPROVED = "review approved"
REVIEW_REJECTED = "review rejected"
REVIEW_SKIPPED = "review skipped (--no-review-gate)"
REVIEW_AWAITED = "review awaited: the session is handed over, and its next leg reads the decision"
#: What made the map the review shows.
MADE_BY_USER = "given by --agent-directions"
#: The command a person decides with, its actions, and its exit code when there is nothing to show or to decide.
COMMAND = "hyperloom review"
SHOW, APPROVE, REJECT = "show", "approve", "reject"
DONE = {APPROVE: APPROVED, REJECT: REJECTED}
EXIT_REFUSED = 2
ENCODING = "utf-8"
ISO = "%Y-%m-%dT%H:%M:%SZ"
#: The key of ``review.json`` for what the map and the dossier were when the review was asked for, by path.
REQUESTED_DIGESTS = "requested_digests"
#: The key of ``review.json`` under which the first run that takes a decision keeps what the map and the dossier
#: were then, by path; ``None`` until a run has.
READ_DIGESTS = "read_digests"
#: The key under which :func:`decide` keeps what they were when the person decided; ``None`` where that machine does
#: not read them all at the session's paths.
DECIDED_DIGESTS = "decided_digests"
#: What stands for the digest of a file that cannot be read.
UNREADABLE = "unreadable"
#: What ``REVIEW.md`` says before and after the commands: for a review that pauses the session, before EXPLORE, and for
#: one in EXPLORE, where the clock runs (:func:`_clock`).
PAUSED = (
    "The session paused once its component agents' map was made, before it splits the map and before any agent branch",
    "opens; it holds no cards.",
)
PAUSED_DECIDED = (
    "Approved, the session reads the map and the dossier again and opens its branches on them; rejected, it ends",
    "(`review_rejected`) and opens none. The pause does not count against --max-hours.",
)
#: The same, for a session that runs in legs: it does not wait for the person.
HANDED_OVER = (
    "The session runs in legs, and a leg does not wait for a person: once its component agents' map was made, before",
    "it splits the map and before any agent branch opens, it handed itself over (`review_awaited`). It holds no cards",
    "and no node.",
)
HANDED_OVER_DECIDED = (
    "Decide before the session's next leg starts (`hyperloom run --resume`): approved, that leg reads the map and",
    "the dossier again and opens its branches on them; rejected, it ends the session (`review_rejected`). A leg that",
    "finds no decision hands the session over again. The time between legs does not count against --max-hours. A leg",
    "on another node measures the baseline again first: the root's tests, and up to two of a merged head.",
    "",
    "Give that leg the time the agents need, or it opens no branch for them and says so: from EXPLORE's start in the",
    "leg to its end there (the session's own, or the leg's hand-off if that is sooner), an agent needs",
    "--agent-share-minutes after about three minutes of start-up, and its cutoff falls two of the session's longest",
    "tests before that end.",
)
RUNNING = (
    "A mapping branch made the component agents' map. **The session does not pause for this review:** its other",
    "branches go on, and EXPLORE ends when it would have.",
)
RUNNING_DECIDED = (
    "Approved, the session reads the map and the dossier again and opens one share branch per component agent on them;",
    "rejected, it opens none and goes on.",
)
LATER = "A later decision is read by the run that takes the session up (`hyperloom run --resume`)."


class ReviewRejected(Exception):
    """A person rejected the session's agent map; the message is who and why."""


class ReviewAwaited(Exception):
    """No person has decided on the session's agent map, and the leg the session runs in does not wait for one: the
    session is handed over, and its next leg reads the decision. The message names the page to read."""


@dataclass(frozen=True)
class Reviewed:
    """What a review shows: the map file and the dossier (either may be ``None``), and what made the map. A review
    in EXPLORE, which does not pause the session, has a clock: when EXPLORE ends, and the time after which a decision
    leaves the shares too little to run (``open_by``, ``None`` when they open whatever the time); ``explore_end`` is
    ``None`` for a review that pauses the session. ``in_leg`` is whether the session runs in a leg that is told its
    time, and so is handed over at the review instead of pausing."""

    map_file: Path | None
    dossier: Path | None
    made_by: str
    explore_end: float | None = None
    open_by: float | None = None
    in_leg: bool = False


def _iso(now: float) -> str:
    return datetime.fromtimestamp(now, tz=timezone.utc).strftime(ISO)


def _epoch(iso: object) -> float | None:
    try:
        return datetime.strptime(str(iso), ISO).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def digests(map_file: Path | None, dossier: Path | None) -> dict[str, str]:
    """The sha256 of the map file and of every file of the dossier, by path; a file that cannot be read is
    ``unreadable``."""

    files = [] if map_file is None else [map_file]
    if dossier is not None and dossier.is_dir():
        files += sorted(path for path in dossier.rglob("*") if path.is_file())
    found = {}
    for path in files:
        try:
            found[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            found[str(path)] = UNREADABLE
    return found


def directions(map_file: Path | None) -> list[Mapping[str, Any]]:
    """The directions of an agent map file (``{"directions": [...]}`` or a list), ``[]`` when it cannot be read."""

    if map_file is None:
        return []
    try:
        document = json.loads(map_file.read_text(encoding=ENCODING))
    except (OSError, ValueError):
        return []
    listed = document.get("directions", []) if isinstance(document, Mapping) else document
    return [entry for entry in listed if isinstance(entry, Mapping)] if isinstance(listed, list) else []


def request(directory: Path, session: Path, shown: Reviewed, now: float) -> dict[str, Any]:
    """Ask for a review of what ``shown`` names, for the session in ``session``: write ``REVIEW.md`` and a pending
    ``review.json`` in ``directory``; the state written."""

    make_shared_dirs(directory)
    write_shared_text(directory / REVIEW_PAGE, _page(session, shown, now))
    state = {
        "status": PENDING,
        "requested_at_iso": _iso(now),
        **_times(shown),
        "decided_at_iso": None,
        "by": None,
        "note": "",
        "map": _text(shown.map_file),
        "dossier": _text(shown.dossier),
        "made_by": shown.made_by,
        REQUESTED_DIGESTS: digests(shown.map_file, shown.dossier),
        "changed": [],
        READ_DIGESTS: None,
        DECIDED_DIGESTS: None,
    }
    _save(directory, state)
    return state


def renew(directory: Path, session: Path, shown: Reviewed, now: float) -> dict[str, Any] | None:
    """Ask anew for the pending review an earlier run asked for what ``shown`` names, with a page and a clock of this
    run; the state written, or ``None`` when no such review is pending. When it was first asked and what the files
    were then stay, so a file a person edited since is still named as changed. A decision the person takes meanwhile
    is kept: the state is read again once the page is written, and only the clock of a pending one is set."""

    state = load(directory)
    if state is None or not _shows(state, shown) or state.get("status") != PENDING:
        return None
    write_shared_text(directory / REVIEW_PAGE, _page(session, shown, now))
    state = load(directory) or state
    if state.get("status") == PENDING:
        state.update(_times(shown))
        _save(directory, state)
    return state


def _times(shown: Reviewed) -> dict[str, str | None]:
    """The clock of a review as ``review.json`` keeps it."""

    return {
        "explore_end_iso": None if shown.explore_end is None else _iso(shown.explore_end),
        "open_by_iso": None if shown.open_by is None else _iso(shown.open_by),
    }


def _shows(state: Mapping[str, Any], shown: Reviewed) -> bool:
    """Whether ``state`` is the review of the map and the dossier ``shown`` names, whatever became of the files."""

    asked = {"map": _text(shown.map_file), "dossier": _text(shown.dossier), "made_by": shown.made_by}
    return all(state.get(key) == value for key, value in asked.items())


def load(directory: Path) -> dict[str, Any] | None:
    """The review's state in ``directory``; ``None`` when there is none or it cannot be read."""

    try:
        state = json.loads((directory / REVIEW_FILE).read_text(encoding=ENCODING))
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def asked_for(directory: Path, map_file: Path) -> bool:
    """Whether the review in ``directory`` was asked for ``map_file``, which is still there."""

    state = load(directory)
    return state is not None and state.get("map") == str(map_file) and map_file.is_file()


def standing(directory: Path, shown: Reviewed) -> dict[str, Any] | None:
    """The review an earlier run of the session asked for what ``shown`` names, while it still stands: pending, with
    the map and the dossier as they were when it was asked for, which its page shows; or decided, with them as the
    session read them when it first took the decision, or, not read by any run yet, as they were when the person
    decided. A decision no run has read, given on a machine that does not read the files, stands for the files as
    they are. ``None`` when there is none, when it shows something else, or when a file changed since: the review
    is then asked for again."""

    state = load(directory)
    if state is None or not _shows(state, shown):
        return None
    if state.get("status") == PENDING:
        held = state.get(REQUESTED_DIGESTS)
    else:
        held = state.get(DECIDED_DIGESTS) if state.get(READ_DIGESTS) is None else state[READ_DIGESTS]
    return state if held is None or held == digests(shown.map_file, shown.dossier) else None


async def wait(directory: Path, sleep: Callable[[float], Awaitable[None]]) -> dict[str, Any]:
    """Wait, reading ``directory``'s state every :data:`POLL_SECONDS`, until a person decided; the decided state, with
    the files the review changed (``changed``), as the session reads them at the paths it asked about, written back.
    The first run that takes a decision also keeps what the files were then (:data:`READ_DIGESTS`), which a later
    run holds the decision to (:func:`standing`)."""

    while True:
        state = load(directory)
        if state is not None and state.get("status") in (APPROVED, REJECTED):
            if state.get(READ_DIGESTS) is None:
                state["changed"] = _changed(state)
                state[READ_DIGESTS] = digests(_path(state.get("map")), _path(state.get("dossier")))
                _save(directory, state)
            return state
        await sleep(POLL_SECONDS)


def _text(path: Path | None) -> str | None:
    return None if path is None else str(path)


def _path(text: object) -> Path | None:
    return None if text is None else Path(str(text))


def _digests_here(map_file: Path | None, dossier: Path | None) -> dict[str, str] | None:
    """:func:`digests`, or ``None`` where this machine does not read the map and the dossier at these paths."""

    found = digests(map_file, dossier)
    unseen = dossier is not None and not dossier.is_dir()
    return None if unseen or UNREADABLE in found.values() else found


def _save(directory: Path, state: Mapping[str, Any]) -> None:
    """Write ``review.json`` through the writers a shared run's other records use (group-writable, ``664``, below
    shared storage), so an account other than the one that wrote it can still replace it."""
    write_shared_text(directory / REVIEW_FILE, json.dumps(state, indent=2, sort_keys=True))


def _changed(state: Mapping[str, Any]) -> list[str]:
    """The files of the review ``state`` whose digest is not what it was when the review was asked for."""

    map_file, dossier = _path(state.get("map")), _path(state.get("dossier"))
    before, after = state.get(REQUESTED_DIGESTS) or {}, digests(map_file, dossier)
    return sorted(path for path in set(before) | set(after) if before.get(path) != after.get(path))


def decide(directory: Path, approve: bool, by: str | None, note: str, now: float) -> list[str]:
    """Record a person's approval (``approve``) or rejection of the pending review in ``directory``, by ``by`` (the
    login name when ``None``), with ``note``, and what the files are now, where this machine reads them
    (:data:`DECIDED_DIGESTS`); ``[]`` when recorded, else why it was not. Which files the review changed is the
    session's to say (:func:`wait`)."""

    state = load(directory)
    if state is None:
        return [f"no review is pending in {directory}"]
    if state.get("status") != PENDING:
        return [f"the review is already {state.get('status')}"]
    state.update(status=APPROVED if approve else REJECTED, decided_at_iso=_iso(now), by=by or _login(), note=note)
    state[DECIDED_DIGESTS] = _digests_here(_path(state.get("map")), _path(state.get("dossier")))
    _save(directory, state)
    return []


def show(directory: Path) -> str | None:
    """``REVIEW.md`` and the review's state, as the ``show`` command prints them now, with the time left to decide
    while a review in EXPLORE is pending; ``None`` when there is no review."""

    state = load(directory)
    if state is None:
        return None
    try:
        page = (directory / REVIEW_PAGE).read_text(encoding=ENCODING)
    except OSError:
        page = ""
    decided = f" by {state.get('by')} at {state.get('decided_at_iso')}" if state.get("by") else ""
    return f"{page}\nStatus: {state.get('status')}{decided}\n{_time_left(state, time.time())}"


def _time_left(state: Mapping[str, Any], now: float) -> str:
    open_by = _epoch(state.get("open_by_iso"))
    if state.get("status") != PENDING or open_by is None:
        return ""
    if now < open_by:
        return f"Now {_iso(now)}: {(open_by - now) / 60:.0f} min left to decide, until {_iso(open_by)}\n"
    return f"Now {_iso(now)}: past {_iso(open_by)}; no share branch opens in this run. {LATER}\n"


def _login() -> str:
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return os.environ.get("USER", "")


def _page(session: Path, shown: Reviewed, now: float) -> str:
    map_file, dossier, made_by = shown.map_file, shown.dossier, shown.made_by
    listed = directions(map_file)
    rows = [
        f"| `{entry.get('id', '')}` | {entry.get('status', '')} | {str(entry.get('title') or '').replace('|', '/')} |"
        for entry in listed
    ]
    parts = sorted(path.name for path in dossier.iterdir()) if dossier is not None and dossier.is_dir() else []
    mapped = f"`{map_file}` ({made_by})" if map_file is not None else "none was made: each component agent maps its own"
    paused = shown.explore_end is None
    before, after = (HANDED_OVER, HANDED_OVER_DECIDED) if shown.in_leg else (PAUSED, PAUSED_DECIDED)
    lines = [
        f"# Review before the agent branches open: {session.name}",
        "",
        *(before if paused else RUNNING),
        "Read the map and the dossier below, edit either where it lies if you wish, then:",
        "",
        f'    {_command(session, APPROVE)} --note "..."',
        f'    {_command(session, REJECT)} --note "..."',
        "",
        *(after if paused else RUNNING_DECIDED),
        *([] if paused else _clock(session, shown, now)),
        "",
        f"- **Map:** {mapped}",
        f"- **Dossier:** `{dossier}`: {', '.join(parts)}" if parts else "- **Dossier:** none",
        "",
        f"## The map's directions ({len(listed)})",
        "",
        "| id | status | title |",
        "| --- | --- | --- |",
        *rows,
        "",
    ]
    return "\n".join(lines)


def _clock(session: Path, shown: Reviewed, now: float) -> list[str]:
    open_by, by = shown.open_by, []
    if open_by is not None:
        by = [
            f"- **Decide by about:** {_iso(open_by)}, {(open_by - now) / 60:.0f} min after it was asked. After that",
            "  the shares would start with less than one iteration of a component agent needs, and none would open in",
            f"  this run. {LATER}",
        ]
    return [
        "",
        "## The clock",
        "",
        f"- **Asked:** {_iso(now)}",
        *by,
        f"- **EXPLORE ends:** {_iso(shown.explore_end or now)}, whenever you decide.",
        f"- **Time left now:** `{_command(session, SHOW)}`",
    ]


def _command(session: Path, action: str) -> str:
    return f"{COMMAND} --session {shlex.quote(str(session))} {action}"


def add_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """The ``review`` command: show a session's review, or approve or reject its agent map."""

    parser = commands.add_parser("review", help="Show a session's review of its agent map, or approve or reject it.")
    parser.add_argument("action", choices=(SHOW, APPROVE, REJECT))
    parser.add_argument("--session", type=Path, required=True, help="The session's directory, as this machine sees it.")
    parser.add_argument("--note", default="", help="Why, for the record.")
    parser.add_argument("--by", default=None, help="Who decides (default: the login name).")


def main(args: argparse.Namespace) -> int:
    """Carry out the ``review`` action ``args`` name: 0 when done, :data:`EXIT_REFUSED` when there is no review to
    show or none pending to decide on."""

    directory = args.session / REVIEW_DIR
    if args.action == SHOW:
        shown = show(directory)
        if shown is None:
            print(f"no review in {directory}", file=sys.stderr)
            return EXIT_REFUSED
        print(shown, end="")
        return 0
    refused = decide(directory, args.action == APPROVE, args.by, args.note, time.time())
    if refused:
        print(f"not {DONE[args.action]}: {'; '.join(refused)}", file=sys.stderr)
        return EXIT_REFUSED
    state = load(directory) or {}
    print(f"{DONE[args.action]} by {state.get('by')}; the session names the files changed once it reads the decision")
    return 0


__all__ = [
    "APPROVE",
    "APPROVED",
    "MADE_BY_USER",
    "PENDING",
    "POLL_SECONDS",
    "REJECTED",
    "REVIEW_APPROVED",
    "REVIEW_AWAITED",
    "REVIEW_FILE",
    "REVIEW_PAGE",
    "REVIEW_REJECTED",
    "REVIEW_REQUESTED",
    "REVIEW_SKIPPED",
    "ReviewRejected",
    "Reviewed",
    "add_parser",
    "asked_for",
    "decide",
    "digests",
    "directions",
    "load",
    "main",
    "renew",
    "request",
    "show",
    "wait",
]
