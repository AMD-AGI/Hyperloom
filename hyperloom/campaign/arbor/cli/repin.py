# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``python3 -m arbor repin (--session D | --config C) [--files F ...] --reason TEXT`` (``arbor.host`` 2.13): pin a
session's validators again, to the content they have now.

A campaign pins its pack's protected validator files when it starts (``validator_digests`` in session.json), and every
gate checks that none has moved (arbor/measure/integrity.py): a moved one makes every iteration NOT MEASURED, whatever
the candidate. When the new content is the one the campaign should be judged by (a bench script fixed on purpose),
a person pins it again here, saying why.

- **It shows** each pinned file that moved: its diff when the session kept the pinned content (``<session>/pins/``,
  kept from the start and at each repin), else the old and new digests. ``--show`` shows and changes nothing (exit 1
  when something moved).
- **It refuses** (exit 2) while a driver holds the session, without a reason, for a file that is not pinned, and for
  a pinned file that is gone: restore that one.
- **Where it reads:** in the config's container, as the gate does. A campaign that goes from job to job has no
  container between two jobs, and a run that is stopped is often between two: when the container does not answer,
  the pinned files are read on this host, at the same paths, and the output (with what docker said) and the ledger
  say so. That is the content the campaign reads where the container mounts them at those paths, which shared
  storage does. A file that is not at its path here is refused, with what to do, not called gone. A wrong host copy
  does not pass: the next gate reads in the container and finds it moved again, at the cost of one iteration. A
  config that names no container is read here, with nothing said.
- **A run that still beats is not stopped.** From a machine that does not see the container, the session's lock on
  shared storage would be the only thing between this command and a driver running elsewhere, and a filesystem
  may refuse locks. So when the files are read on the host, a heartbeat written in the last two intervals by a run
  that has not ended refuses the command.
- **Which config:** with ``--session``, the one its last command ran. For a campaign the launcher runs that is the
  launcher's copy in the session (``<session>/launcher/config.json``). Its packs are found as the launcher found
  them (``_root_of``): from the campaign's own config, which the launcher's record names, never from a ``packs/``
  that happens to sit above the session. ``ARBOR_ROOT`` wins, as for every command; the checkout this code is in
  is the last resort, and the output says when it is used.
- **It records:** the new digests in session.json; the reason as a FACT in the ledger, which the agent reads; and a
  ``repin`` event in the journal, with the files, their old and new digests and the reason.
- **It lets the run go on:** an ABORTED.md that a moved validator wrote is set aside once every pinned file matches
  again, and the unmeasured streak starts again, so the same command continues the session. Any other ABORTED.md
  stays. A file a person restored instead needs no repin: the next start finds every pin matching and sets the stop
  aside itself (``clear_restored``).

``--files`` pins only those (a path as pinned, or its end); the others stay moved, and the run stays stopped.
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_COMMAND = "repin"
_UTF8 = "utf-8"
_REPLACE = "replace"
_ABORTED_FILE = "ABORTED.md"
_SESSION_FILE = "session.json"

#: Where a session keeps the content of its pinned files, each named by its sha256: what a later repin diffs against.
PINS = "pins"
#: A pinned file larger than this is not kept (its digests are still shown).
KEEP_BYTES = 1 << 20
ABSENT = "<absent>"
#: What marks an ABORTED.md as a moved validator's: the stop a moved validator writes, and the unmeasured streak's
#: message when its last reason was the integrity check.
ABORT_MARKS = ("a pinned validator file changed", "validator integrity check failed")
EVENT = _COMMAND


@dataclass(frozen=True)
class Moved:
    """One pinned file whose content is not the pinned one: its path, the pinned digest (``old``) and the digest now
    (``new``, ``ABSENT`` for a file that could not be read). One row of what ``moved`` returns."""

    path: str
    old: str
    new: str


@dataclass(frozen=True)
class Asked:
    """What a repin is asked: why the new content is the one to judge by (``reason``), which of the moved files
    (``files``: only those; None: every one), and who pins (``by``)."""

    reason: str
    files: Any = None
    by: str | None = None


@dataclass(frozen=True)
class Run:
    """How a repin is run. ``fire(event, **fields)`` journals the ``repin`` event (the session's events, with its
    callbacks; the journal alone without it). ``now``: the time it is booked at (the clock's without it).
    ``unanswered``: the campaign's container, when it did not answer and this host is read in its place: a file
    that is not here is then not known to be gone, and the ledger says where the content was read."""

    fire: Any = None
    now: float | None = None
    unanswered: str | None = None


#: A repin with no callbacks, booked at the clock's time, read in the campaign's own container.
PLAIN = Run()


@dataclass(frozen=True)
class _Read:
    """Where the command reads the pinned files: the container, or this host in its place when the container did
    not answer (``unanswered`` then names the container)."""

    container: str
    unanswered: str | None = None


def _answers(container: str) -> str | None:
    """Why no command runs where the validators live, or None when one does: always here (the host), else in a
    container that takes one. A campaign that goes from job to job leaves its container behind with each job, so a
    stopped session read between two has none; a machine with no docker has none either, and neither has one that
    is not the container's node. What docker said (its last line), or the error, is the reason: a person must be
    able to tell a container that is gone from a daemon that refused."""
    import subprocess

    from arbor.execute.workspace import HOST, run_in

    if container == HOST:
        return None
    try:
        r = run_in(container, ["true"], capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "docker did not answer in 60 s"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"docker could not be run: {exc}"[:300]
    if r.returncode == 0:
        return None
    said = r.stderr or b""
    said = said.decode(_UTF8, _REPLACE) if isinstance(said, bytes) else str(said)
    last = next((line.strip() for line in reversed(said.splitlines()) if line.strip()), "")
    return (last or f"docker exec exited {r.returncode}")[:300]


def _read(container: str, path: str) -> bytes | None:
    """A file's bytes where the validators live (the container, or here for the host); None when it is not there."""
    from arbor.execute.workspace import run_in

    r = run_in(container, ["cat", path], capture_output=True, timeout=120)
    return r.stdout if r.returncode == 0 else None


def digests_now(container: str, paths) -> dict[str, str]:
    """Each path's sha256 now; ``ABSENT`` for one that is gone."""
    import hashlib

    out = {}
    for path in paths:
        data = _read(container, path)
        out[path] = ABSENT if data is None else hashlib.sha256(data).hexdigest()
    return out


def keep(session_dir, container: str, digests: dict[str, str]) -> list[str]:
    """Keep the content of the pinned files ``digests`` names (path: sha256) under ``<session>/pins/``, each as its
    digest; the digests kept. A file that is gone, has other content by now, or is over KEEP_BYTES is not kept."""
    import hashlib

    d = Path(session_dir) / PINS
    kept = []
    for path, digest in digests.items():
        if digest == ABSENT or (d / digest).is_file():
            continue
        data = _read(container, path)
        if data is None or len(data) > KEEP_BYTES or hashlib.sha256(data).hexdigest() != digest:
            continue
        d.mkdir(parents=True, exist_ok=True)
        (d / digest).write_bytes(data)
        kept.append(digest)
    return kept


def _text(data: bytes | None) -> list[str] | None:
    try:
        return None if data is None else data.decode(_UTF8).splitlines(keepends=True)
    except UnicodeDecodeError:
        return None


def show(session_dir, container: str, file: Moved, gone: str = "the file is gone") -> str:
    """One moved file, for a person: its diff when the pinned content was kept and both are text, else its digests.
    ``gone``: what a file that could not be read is called."""
    path, old, new = file.path, file.old, file.new
    head = f"{path}: pinned {old[:12]}, now {new[:12] if new != ABSENT else ABSENT}"
    kept = Path(session_dir) / PINS / old
    before = _text(kept.read_bytes()) if kept.is_file() else None
    after = _text(_read(container, path)) if new != ABSENT else None
    if before is None or after is None:
        why = gone if new == ABSENT else "the pinned content was not kept, or is not text"
        return f"{head}\n  ({why}: no diff)"
    diff = "".join(difflib.unified_diff(before, after, f"pinned {old[:12]}", f"now {new[:12]}"))
    return f"{head}\n{diff}" if diff else head


def moved(session_dir, container: str) -> dict[str, tuple[str, str]]:
    """The session's pinned files whose content is not the pinned one: path: (pinned digest, digest now)."""
    from arbor.state import CampaignState

    pinned = CampaignState.load(Path(session_dir) / _SESSION_FILE).validator_digests
    now = digests_now(container, pinned)
    return {p: (pinned[p], now[p]) for p in pinned if now[p] != pinned[p]}


def _select(found: dict, files) -> tuple[dict, list[str]]:
    """``found`` cut to ``files`` (a path as pinned, or its end); and the names that match no moved file."""
    if not files:
        return dict(found), []
    picked, unknown = {}, []
    for name in files:
        hits = [p for p in found if p == name or p.endswith("/" + name.lstrip("/"))]
        if not hits:
            unknown.append(name)
        picked.update((p, found[p]) for p in hits)
    return picked, unknown


def _set_aside(session_dir: Path, now: float) -> str | None:
    """A moved validator's ABORTED.md, set aside; its new name, or None when there is none or it is another's."""
    aborted = session_dir / _ABORTED_FILE
    try:
        text = aborted.read_text(encoding=_UTF8, errors=_REPLACE)
    except OSError:
        return None
    if not any(mark in text for mark in ABORT_MARKS):
        return None
    aside = session_dir / f"ABORTED-repin-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(now))}.md"
    aborted.rename(aside)
    return aside.name


def clear_restored(session_dir, container: str, now: float | None = None) -> str | None:
    """At a start: a moved validator's ABORTED.md set aside when every pinned file matches again (a person restored
    it), and the unmeasured streak started again, as after a repin; the stop's new name. None, and nothing touched,
    when there is no such stop or a file is still moved (or cannot be read): the run then ends again at once."""
    from arbor.state import CampaignState

    session_dir = Path(session_dir)
    try:
        text = (session_dir / _ABORTED_FILE).read_text(encoding=_UTF8, errors=_REPLACE)
    except OSError:
        return None
    if not any(mark in text for mark in ABORT_MARKS):
        return None
    try:
        if moved(session_dir, container):
            return None
    except Exception:  # pins that cannot be read are not known to match
        log.debug("the pinned files were not read to clear a restore's stop", exc_info=True)
        return None
    aside = _set_aside(session_dir, time.time() if now is None else now)
    if aside:
        state_path = session_dir / _SESSION_FILE
        state = CampaignState.load(state_path)
        state.invalid_streak = 0
        state.save(state_path)
    return aside


def repin(session_dir, container: str, asked: Asked, run: Run = PLAIN) -> dict:
    """Pin the session's moved validators (``asked.files``: only those) to their content now; what was done:
    ``{files: {path: [old, new]}, left: [...], set_aside, refused: [...]}``. The caller holds the session lock.
    ``asked`` and ``run`` say what their fields mean; with ``run.unanswered``, ``container`` is this host in the
    campaign's container's place."""
    from arbor import lifecycle
    from arbor.knowledge import ledger
    from arbor.state import CampaignState

    reason, files, by = asked.reason, asked.files, asked.by
    fire, now, unanswered = run.fire, run.now, run.unanswered
    session_dir = Path(session_dir)
    now = time.time() if now is None else now
    state_path = session_dir / _SESSION_FILE
    state = CampaignState.load(state_path)
    out = {"files": {}, "left": [], "set_aside": None, "refused": []}
    if not state.validator_digests:
        out["refused"].append("this session pins no validator: nothing to pin again")
        return out
    found = moved(session_dir, container)
    picked, unknown = _select(found, files)
    out["refused"] += [
        f"{name} is not a pinned file that moved (moved: {', '.join(found) or 'none'})" for name in unknown
    ]
    out["refused"] += [_absent(path, unanswered) for path, (_old, new) in picked.items() if new == ABSENT]
    if out["refused"] or not picked:
        return out
    for path, (_old, new) in picked.items():
        state.validator_digests[path] = new
    out["files"] = {path: [old, new] for path, (old, new) in picked.items()}
    out["left"] = sorted(set(found) - set(picked))
    if not out["left"]:
        out["set_aside"] = _set_aside(session_dir, now)
        if out["set_aside"]:
            state.invalid_streak = 0  # as after a model that could not be reached: the streak starts again
    state.save(state_path)
    keep(session_dir, container, {path: new for path, (_old, new) in picked.items()})
    names = ", ".join(f"{path} ({old[:12]} -> {new[:12]})" for path, (old, new) in picked.items())
    if unanswered:
        names += f"; read on the host, at the same paths: the container {unanswered} did not answer"
    ledger.append(
        ledger.ledger_path(session_dir),
        ledger.Finding(
            id=f"repin-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(now))}",
            type="FACT",
            status="closed",
            claim=f"The pinned validators were pinned again by {by or 'a person'}: {reason}. From here on the gate "
            f"judges with their new content, so a number measured before may not compare with one after.",
            evidence=names,
            instrument="arbor repin",
            iteration=state.iteration,
            ts=now,
        ),
    )
    fields = {"files": out["files"], "reason": reason, "by": by, "left": out["left"], "set_aside": out["set_aside"]}
    if fire is not None:
        fire(EVENT, **fields)
    else:
        lifecycle.record(session_dir, "event", EVENT, iteration=state.iteration, **fields)
    return out


def _absent(path: str, unanswered: str | None) -> str:
    """Why a pinned file that could not be read is not pinned again."""
    if not unanswered:
        return f"{path} is gone: restore it; a file that is not there cannot be pinned"
    return (
        f"{path} is not at that path on this host, and the container {unanswered} does not answer: that does "
        f"not say the file is gone. Pin again where it can be read: with the container running, or on a "
        f"machine that has the file at that path"
    )


def _launched_from(session_dir: Path) -> str | None:
    """The campaign's own config, when the launcher runs the session (``<session>/launcher/launcher.json`` names it)
    and the file is still there: the one a person names, and continues with. None otherwise."""
    from arbor import launcher

    try:
        doc = json.loads((Path(session_dir) / launcher.DIR / launcher.RECORD).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    own = doc.get("config") if isinstance(doc, dict) else None
    return str(own) if own and Path(str(own)).is_file() else None


def _packs_above(path: Path) -> Path | None:
    """The nearest directory above ``path`` that has ``packs/`` (as arbor/launcher/prepare.py ``arbor_root`` and
    every command's own search walk), or None."""
    here = path if path.is_dir() else path.parent
    for _ in range(10):
        if (here / "packs").is_dir():
            return here
        if here.parent == here:
            break
        here = here.parent
    return None


def _root_of(config_path: Path, session_dir: Path | None) -> tuple[Path, str | None]:
    """The Arbor root whose packs the config's campaign uses, and a sentence when it is only the last resort.

    - ``ARBOR_ROOT``, when it names a directory with ``packs/``, as for every command.
    - For the launcher's copy of a config (``<session>/launcher/config.json``): as the launcher found it, from
      the campaign's own config that the launcher's record names (arbor/launcher/prepare.py ``arbor_root``). Not
      from above the copy: a ``packs/`` above the session directory is one the launcher never used, and a pack of
      the same name there would load in the campaign's place without a word.
    - Else the nearest directory above the config that has ``packs/``.
    - Else the checkout this code is in, which may not be the one the campaign was launched from: said."""
    import os

    from arbor import launcher

    env = os.environ.get("ARBOR_ROOT")
    if env and (Path(env) / "packs").is_dir():
        return Path(env), None
    if session_dir is None and config_path.parent.name == launcher.DIR:
        session_dir = config_path.parent.parent
    copy = (
        session_dir is not None
        and config_path.resolve() == (Path(session_dir) / launcher.DIR / launcher.CONFIG).resolve()
    )
    own = _launched_from(session_dir) if copy else None
    found = _packs_above(Path(own) if own else config_path)
    if found is not None:
        return found, None
    here = Path(__file__).resolve().parents[2]
    return here, (
        f"no `packs/` is above {own or config_path}, so the campaign's pack is read from the checkout "
        f"this command runs in, {here}. If the campaign was launched from another, name it: "
        f"ARBOR_ROOT=<that checkout>"
    )


def _config_of(session_dir: Path) -> str | None:
    """The config the session's last command ran (its invocation record), or None."""
    from arbor.cli import payload

    try:
        doc = json.loads((session_dir / payload.RECORD).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    config = (doc.get("params") or {}).get("config") if isinstance(doc, dict) else None
    return str(config) if config and Path(str(config)).is_file() else None


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m arbor repin", description="Pin a session's validators again, to the content they have now."
    )
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--session", help="the session directory (its config is read from its invocation record)")
    where.add_argument("--config", help="the campaign config whose session it is")
    p.add_argument("--files", nargs="+", metavar="F", help="pin only these (a path as pinned, or its end)")
    p.add_argument("--reason", help="why the new content is the one to judge by; required to pin")
    p.add_argument("--by", help="who pins (default: the user)")
    p.add_argument("--show", action="store_true", help="show what moved and change nothing: exit 1 when something did")
    return p


def _refuse(why: str) -> int:
    """Say why the command does not go on; its exit code."""
    print(f"[arbor] repin: {why}", file=sys.stderr, flush=True)
    return 2


def _other_session(args, session: Path, config_path: str) -> str | None:
    """Why the config's session is not the one to act on (not the one named, or not there); None when it is."""
    if args.session and Path(args.session).resolve() != session.resolve():
        return f"{config_path} runs {session}, not {args.session}"
    if not (session / _SESSION_FILE).is_file():
        return f"no session at {session}"
    return None


def _read_where(container: str, silent: str | None, beat: dict | None) -> tuple[_Read | None, str]:
    """Where the pinned files are read; or None and why the command must not go on. ``silent``: why no command
    runs in ``container`` (None when one does); ``beat``: the session's heartbeat, read when none does."""
    from arbor import host
    from arbor.execute.workspace import HOST

    if not silent:
        return _Read(container), ""
    # From a machine that does not see the container, the session's lock is all that stands between this
    # command and a driver running elsewhere, and a filesystem may refuse locks: a run that still beats is not
    # stopped.
    if beat and beat.get("alive"):
        return None, (
            f"the container {container} does not answer here ({silent}), and a run of this session "
            f"wrote its heartbeat {beat.get('age_s')} s ago: it has not ended, and may run on "
            f"another machine. Stop it first; a run that was killed stops beating, and counts as "
            f"stopped {2 * host.HEARTBEAT_S} s after its last beat"
        )
    print(
        f"[arbor] repin: the container {container} does not answer ({silent}), so the pinned files are read "
        f"on this host, at the same paths. A job that ended takes its container with it, and then this is "
        f"the content the campaign reads, where the container mounts the files at those paths. Where it "
        f"does not, pin again with the container running"
    )
    return _Read(HOST, unanswered=container), ""


def _said(args, done: dict, session: Path, config_path: str) -> int:
    """What a repin did, said to the person; the command's exit code."""
    for why in done["refused"]:
        _refuse(why)
    if done["refused"]:
        return 2
    from arbor.cli import payload

    payload.steered(session, args, "repin")
    print(f"[arbor] repin: pinned again: {', '.join(done['files'])} ({args.reason.strip()})")
    if done["left"]:
        print(f"[arbor] repin: still moved, and the run stays stopped: {', '.join(done['left'])}")
    elif done["set_aside"]:
        # The command a person continues with takes the campaign's own config, not the launcher's copy of it.
        print(
            f"[arbor] repin: ABORTED.md is now {done['set_aside']}, and the unmeasured streak starts again; "
            f"continue with: python3 -m arbor run --config {_launched_from(session) or config_path}"
        )
    elif (session / _ABORTED_FILE).is_file():
        print("[arbor] repin: ABORTED.md is not a moved validator's and stays: the run stays stopped")
    return 0


def _shown(args, session: Path, read: _Read, found: dict) -> int | None:
    """Show each moved file to the person. The command's exit code when it ends here (nothing moved, ``--show``,
    or no reason given), None when it goes on to pin."""
    for path, (old, new) in found.items():
        print(
            show(
                session,
                read.container,
                Moved(path, old, new),
                gone="the file is not at that path on this host" if read.unanswered else "the file is gone",
            )
        )
    if not found:
        print(f"[arbor] repin: every pinned file of {session} has its pinned content")
        return 0
    if args.show:
        return 1
    if not (args.reason or "").strip():
        return _refuse("--reason is required to pin: it goes into the ledger, where the agent reads it")
    return None


def main(argv: list[str] | None = None) -> int:
    import getpass

    from arbor import checkpoints, host, lifecycle, triggers
    from arbor.execute.workspace import HOST
    from arbor.pack import load_campaign

    args = parser().parse_args(argv)
    config_path = args.config or _config_of(Path(args.session))
    if not config_path:
        return _refuse(
            f"{args.session} does not say which config it runs (no invocation record): name it with --config"
        )
    try:
        config_path = str(Path(config_path).resolve())
        found_root, last_resort = _root_of(Path(config_path), Path(args.session) if args.session else None)
        if last_resort:
            print(f"[arbor] repin: {last_resort}")
        arbor_root = str(found_root)
        campaign = load_campaign(config_path, arbor_root)
    except Exception as exc:  # a config that does not load names no container
        log.debug("the config did not load for a repin", exc_info=True)
        return _refuse(f"{config_path} does not load: {exc}")
    session = Path(campaign.session_root)
    why = _other_session(args, session, config_path)
    if why:
        return _refuse(why)
    # A config that names no container keeps its validators where Arbor runs: read here, with nothing to say.
    container = campaign.config.get("docker_container", "") or HOST
    silent = _answers(container)
    read, why = _read_where(container, silent, host.heartbeat(session) if silent else None)
    if read is None:
        return _refuse(why)
    container, unanswered = read.container, read.unanswered
    try:
        found = moved(session, container)
    except Exception as exc:  # a container that is not there, say
        log.debug("the pinned files were not read in the container", exc_info=True)
        return _refuse(f"the pinned files could not be read in {container or 'the container'}: {exc}")
    ended = _shown(args, session, read, found)
    if ended is not None:
        return ended
    by = args.by or getpass.getuser()
    try:
        with checkpoints.exclusive(session, _COMMAND):
            scene = lifecycle.Scene(campaign, session, arbor_root, config_path)
            done = repin(
                session,
                container,
                Asked(args.reason.strip(), args.files, by),
                Run(
                    fire=lambda event, **fields: triggers.fire(scene, event, None, budget_s=0, **fields),
                    unanswered=unanswered,
                ),
            )
    except checkpoints.Refused as exc:
        return _refuse(str(exc))
    return _said(args, done, session, config_path)


if __name__ == "__main__":
    sys.exit(main())
