# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A campaign over several jobs.

Where a job may run only a few hours, a campaign goes from job to job. Each job runs ``hyperloom optimize`` with its
own hand-off time in the environment: the first with the campaign's command line, each later one with
``--resume-from``. The session is on storage every job reads. The served tree is not: a new job's container has it
as installed.

- **This job's hand-off time** is ``$HYPERLOOM_JOB_MINUTES`` (minutes from this start) or ``$HYPERLOOM_JOB_UNTIL``
  (a time). The engine starts no iteration that would end after it, saves a checkpoint, and ends; ``hyperloom
  optimize`` then exits 75, which says: handed over, carry it on in the next job.
- **The next job's command** may be given as ``$HYPERLOOM_JOB_SUCCESSOR``. The engine runs it once, when three
  quarters of this job have passed, so the next job is queued and provisioned when this one ends.
- **A resume on a tree that is as installed** lays the campaign's tree in before anything runs on it. When the last
  job handed over, the engine does that at its start, from the checkpoint it was handed. When the last job ended
  another way, or was killed, the front door asks the engine to lay the session's latest checkpoint in, and starts it
  after. When the last job still runs towards its hand-off time, the resume waits for it.

What the last job did is read from the engine's own records in the session: its launcher's record, a hand-over
that waits, and the heartbeat a running command writes.

``lay_in`` is the same for a reader of a session (a reading, a sweep) that runs in another container than the
campaign's: the campaign's tree, laid into the tree as installed, before the reader serves from it.

**The campaign's time is the time it runs.** The engine counts a campaign's time from its first start, by the
clock, so the wait for a next job, or a day between a stop and a resume, would be spent time. Hyperloom 1.x sums
the time of each leg, and so does a resume here (``time_flags``): it reads how long the campaign has run from
the engine's record of its launches, and gives the engine what is left, counted from now.
"""

from __future__ import annotations

import calendar
import json
import math
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, engine, session, tree

ENV_MINUTES = "HYPERLOOM_JOB_MINUTES"
ENV_UNTIL = "HYPERLOOM_JOB_UNTIL"
ENV_SUCCESSOR = "HYPERLOOM_JOB_SUCCESSOR"

#: The engine's records in its session.
LAUNCHER, RECORD, HANDOVER = "launcher", "launcher.json", "handover.json"
HEARTBEAT = "heartbeat.json"
CHECKPOINTS, LATEST, LANDED = "checkpoints", "LATEST", "landed.patch"
#: Where the engine keeps the commit of the tree the campaign last kept.
KEPT = "kept.json"
#: Where the engine keeps the time of the campaign's first start.
CLOCK = "component.json"

#: What the last job of a campaign did, as a resume finds it.
HANDED_OVER = "handed over"  # a hand-over waits: the engine lays its checkpoint in at its start
RUNNING = "running"  # it has not ended, and something of it wrote the session lately
GONE = "gone"  # it has not ended, and nothing of it wrote the session for GONE_S: it was killed
ENDED = "ended"  # it ended another way, or the session has no record of a job

#: How often a resume looks for the hand-over of a job that still runs, and how long past that job's hand-off time
#: it goes on looking, in seconds.
POLL_S, PAST_S = 20.0, 1800.0
#: How long a job that has not ended may be silent before it is taken for killed, in seconds: three of the
#: intervals at which a running command writes the session's heartbeat.
GONE_S = 900.0


def flags(environ: Mapping[str, str], now: float | None = None) -> list[str]:
    """The engine's flags for this job's hand-off time and its successor, from the environment; none when the
    environment names no hand-off time. Minutes count from ``now``, this process's start, and go to the engine as a
    time: a resume may wait for the last job before it starts the engine, and the job's end does not move."""
    minutes, until, successor = (environ.get(name, "").strip() for name in (ENV_MINUTES, ENV_UNTIL, ENV_SUCCESSOR))
    if minutes and until:
        raise Refused(f"${ENV_MINUTES} and ${ENV_UNTIL} both give this job's hand-off time: set one of them")
    out: list[str] = []
    if minutes:
        try:
            value = float(minutes)
        except ValueError:
            value = math.nan
        if not (math.isfinite(value) and value > 0):
            raise Refused(f"${ENV_MINUTES}={minutes} is not a number of minutes above zero")
        out += ["--until", str(int((time.time() if now is None else now) + value * 60))]
    if until:
        out += ["--until", until]
    if successor:
        if not out:
            raise Refused(f"${ENV_SUCCESSOR} needs this job's hand-off time: ${ENV_MINUTES} or ${ENV_UNTIL}")
        out += ["--successor", successor]
    return out


def as_a_time(environ: Mapping[str, str], job: Sequence[str]) -> Mapping[str, str]:
    """The environment for what this command starts after the engine: this job's hand-off time as a time
    (``$HYPERLOOM_JOB_UNTIL``), where the environment gave it as minutes. ``job`` is what ``flags`` made of the
    environment at this command's start. Minutes count from a process's own start, so a step started hours
    into the job (the accuracy check, the sweep) would count them again from there, and run past the job's
    end. An environment that names a time, or no hand-off time, is given back as it is."""
    if not environ.get(ENV_MINUTES, "").strip() or "--until" not in job:
        return environ
    out = {name: value for name, value in environ.items() if name != ENV_MINUTES}
    out[ENV_UNTIL] = job[list(job).index("--until") + 1]
    return out


def _json(path: Path) -> dict[str, Any] | None:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def _last_launch(engine_session: Path) -> dict[str, Any] | None:
    """The last launch in the engine's launcher's record, or ``None`` when the session has none that reads."""
    launches = (_json(engine_session / LAUNCHER / RECORD) or {}).get("launches")
    last = launches[-1] if isinstance(launches, list) and launches else None
    return last if isinstance(last, dict) else None


def _epoch(stamp: Any) -> float | None:
    """A time of the engine's record (``2026-01-31T12:00:00Z``) as epoch seconds; ``None`` when it is not one."""
    try:
        return float(calendar.timegm(time.strptime(str(stamp), "%Y-%m-%dT%H:%M:%SZ")))
    except ValueError:
        return None


def waits(engine_session: Path) -> bool:
    """Whether a hand-over waits in the session: its file is there, or the last launch's record says it handed
    over and no launch has taken that hand-over yet (a hand-over taken is set aside under the launch's number)."""
    launcher = engine_session / LAUNCHER
    if (launcher / HANDOVER).exists():
        return True
    last = _last_launch(engine_session)
    if last is None or not last.get("ended") or not isinstance(last.get("handed_over"), dict):
        return False
    try:
        number = int(last.get("n") or 0)
    except (TypeError, ValueError):
        return False
    return not (launcher / f"handover-{number:04d}.json").exists()


def silent_s(engine_session: Path, now: float) -> float | None:
    """For how many seconds nothing has written the session's heartbeat or its launcher's record; ``None`` when the
    session has neither."""
    stamps: list[float] = []
    epoch = (_json(engine_session / HEARTBEAT) or {}).get("epoch")
    if isinstance(epoch, (int, float)) and not isinstance(epoch, bool):
        stamps.append(float(epoch))
    try:
        stamps.append((engine_session / LAUNCHER / RECORD).stat().st_mtime)
    except OSError:
        pass
    return now - max(stamps) if stamps else None


def state(engine_session: Path, now: float | None = None) -> str:
    """What the campaign's last job did: ``HANDED_OVER``, ``RUNNING``, ``GONE`` or ``ENDED``."""
    if waits(engine_session):
        return HANDED_OVER
    last = _last_launch(engine_session)
    if last is None or last.get("ended"):
        return ENDED
    silent = silent_s(engine_session, time.time() if now is None else now)
    return GONE if silent is None or silent > GONE_S else RUNNING


def wait(
    engine_session: Path,
    say: Callable[[str], None],
    *,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """What the campaign's last job did, waited for while that job still runs towards its hand-off time:
    ``HANDED_OVER``, ``GONE`` or ``ENDED``. Refuses a job that still runs and hands nothing over: one with no
    hand-off time, or one that is still running ``PAST_S`` after it."""
    found = state(engine_session, clock())
    if found != RUNNING:
        return found
    last = _last_launch(engine_session) or {}
    until = _epoch(last.get("until")) if last.get("until") else None
    if until is None:
        raise Refused(
            "this session's campaign still runs, in another job or another process, and that run has no hand-off "
            "time: it hands nothing over",
            "resume the session when that run has ended",
        )
    say(f"the campaign's last job still runs and hands over at {last['until']}: waiting for its hand-over")
    while True:
        found = state(engine_session, clock())
        if found != RUNNING:
            return found
        if clock() > until + PAST_S:
            raise Refused(
                f"the campaign's last job was to hand over at {last['until']} and has neither handed over nor ended "
                f"{PAST_S / 60:.0f} minutes after it",
                "look at that job, then resume the session",
            )
        sleep(POLL_S)


def kept_commit(engine_session: Path) -> str:
    """The commit of the served tree the campaign last kept, as the engine records it; "" for a campaign that
    never started."""
    commit = (_json(engine_session / KEPT) or {}).get("workspace")
    return commit.strip() if isinstance(commit, str) else ""


def not_the_kept_tree(session_dir: Path | str, workspace: Path | str) -> str:
    """Why the served tree at ``workspace`` is not the one this session's campaign last kept; "" when it is, and
    when the session names no kept commit. For a reader of a session: one container may hold one framework tree
    and several sessions, and the tree is then the last campaign's, whichever session is read.

    The trees are compared, not the commits: after a change that was not kept the engine puts the kept tree
    back with a commit of its own. A tree whose repository does not have the kept commit is another campaign's.
    Not for a tree a lay-in has just made: laid in from a checkpoint's patches, its commits are new ones."""
    commit = kept_commit(Path(session_dir) / session.ENGINE_DIR)
    if not commit:
        return ""

    def tree_of(what: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(workspace), "rev-parse", "--verify", "--quiet", f"{what}^{{tree}}"],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        return done.stdout.strip() if done.returncode == 0 else ""

    kept_tree, here = tree_of(commit), tree_of("HEAD")
    if not kept_tree:
        return (
            f"{workspace} does not have the commit this session's campaign last kept ({commit[:12]}): "
            "the tree here is another campaign's, or was made again"
        )
    if here != kept_tree:
        return (
            f"{workspace} is not the tree this session's campaign last kept ({commit[:12]}): "
            "another campaign has run on it since, or it was changed"
        )
    return ""


def first_start(engine_session: Path) -> float | None:
    """When the campaign first started, epoch seconds; ``None`` for one that never did."""
    first = (_json(engine_session / CLOCK) or {}).get("first_start")
    return float(first) if isinstance(first, (int, float)) and not isinstance(first, bool) else None


def ran_s(engine_session: Path) -> float:
    """For how many seconds the campaign has run: the engine's launches, each from its start to its end. A launch
    with no end (it was killed, or it runs) counts to the last word of it in the session's heartbeat."""
    launches = (_json(engine_session / LAUNCHER / RECORD) or {}).get("launches")
    beat = (_json(engine_session / HEARTBEAT) or {}).get("epoch")
    last = float(beat) if isinstance(beat, (int, float)) and not isinstance(beat, bool) else None
    total = 0.0
    for launch in launches if isinstance(launches, list) else []:
        started = _epoch(launch.get("started")) if isinstance(launch, dict) else None
        if started is None:
            continue
        ended = _epoch(launch.get("ended")) if launch.get("ended") else last
        total += max(0.0, (ended if ended is not None else started) - started)
    return total


def time_flags(engine_session: Path, budget_s: float, now: float | None = None) -> tuple[list[str], float, float]:
    """The engine's flag for the campaign's time at a resume, and with it how long the campaign has run and how
    long it has left, in seconds. The engine counts its deadline from the campaign's first start: the flag gives
    it the time from then to now, and what is left of ``budget_s`` after that. No flag for a campaign that never
    started: its config's own time stands."""
    first = first_start(engine_session)
    ran = ran_s(engine_session)
    left = max(0.0, budget_s - ran)
    if first is None:
        return [], ran, left
    now = time.time() if now is None else now
    return ["--minutes", f"{(max(0.0, now - first) + left) / 60.0:.2f}"], ran, left


def kept(engine_session: Path) -> bool:
    """Whether the campaign left a tree to lay in: a checkpoint, or the patch of what it last kept."""
    return (engine_session / CHECKPOINTS / LATEST).exists() or (engine_session / LANDED).is_file()


#: What became of a tree that was as installed while the session's campaign has run.
THERE = "there"  # the tree is a repository already: the campaign's commits are where it ran
LAID_IN = "laid in"  # the session's latest checkpoint was laid into it
THE_ENGINE_S = "the engine's"  # a hand-over waits: the engine lays its checkpoint in at its start
AS_INSTALLED = "as installed"  # the campaign has no checkpoint yet, or never ran: the tree is the one it begins on


def lay(
    engine_session: Path,
    workspace: Path,
    environ: Mapping[str, str],
    say: Callable[[str], None],
    restore: Callable[[], int],
    *,
    starts_the_engine: bool,
) -> str:
    """Lay the campaign's tree into ``workspace``, a tree as installed, for a session whose campaign has run.
    ``restore`` runs the engine's restore of the session's latest checkpoint and returns its exit code.

    A caller that starts the engine next waits for a last job that still runs towards its hand-off time, and
    leaves a hand-over to the engine. Any other caller is refused while the campaign runs, and has the latest
    checkpoint laid in also when a hand-over waits: the hand-over stays for the next job. A restore that is
    refused leaves the tree as it was found."""
    found = wait(engine_session, say) if starts_the_engine else state(engine_session)
    if found == RUNNING:
        raise Refused(
            "this session's campaign still runs: its tree is laid in here once it has ended or handed over",
        )
    tree.make_repository(workspace, environ, owed=True)
    say(f"{workspace} is as installed: the campaign ran in another container. Made it a git repository again")
    if found == HANDED_OVER and starts_the_engine:
        # The repository stays marked until the engine has laid the tree in (the caller takes the mark off when
        # ``tree.laid_in``): an engine killed between its fetch of the campaign's commits and its reset would
        # else leave a repository that looks finished on the tree as installed.
        say("the last job handed the campaign over: the engine lays the tree of that hand-over in at its start")
        return THE_ENGINE_S
    if found == GONE:
        say("the campaign's last job has no end in its record and has written nothing for a quarter of an hour: "
            "it was killed, and handed nothing over")  # fmt: skip
    if not kept(engine_session):
        tree.settle(workspace)
        say("the campaign has no checkpoint yet: its tree is the tree as installed")
        return AS_INSTALLED
    code = restore()
    if code != 0:
        tree.unmake(workspace)
        raise Refused(
            f"the session's latest checkpoint was not laid into {workspace}: the engine's restore exited {code}, and "
            "its own words are above. The tree is left as it was found",
            "use the session in a container of the image its campaign ran in",
        )
    tree.settle(workspace)
    say(f"the session's latest checkpoint is laid into {workspace}")
    return LAID_IN


def lay_in(
    session_dir: Path | str,
    environ: Mapping[str, str] | None = None,
    say: Callable[[str], None] | None = None,
) -> str:
    """For a reader of a session in another container than its campaign's: make the served tree, which is as
    installed there, the campaign's. Returns ``THERE`` when the tree is a repository already and nothing is done,
    ``AS_INSTALLED`` when the campaign never ran or has no checkpoint yet, else ``LAID_IN``.

    Refuses a directory that holds no session, a served tree that is not here, a campaign that still runs, and a
    checkpoint the engine does not lay in (another image's tree), which leaves the tree as it was found. The
    engine writes the restore into the session's own records, and holds the session for the seconds it takes."""
    environ = os.environ if environ is None else environ
    say = say or (lambda text: print(f"[hyperloom] {text}", flush=True))
    session_dir = Path(session_dir).expanduser().resolve()
    document = _json(session_dir / session.MANIFEST)
    if document is None or document.get("schema") != session.MANIFEST_SCHEMA:
        raise Refused(f"{session_dir} holds no session of Hyperloom 2.0")
    workspace = Path(str(document.get("workspace_root") or ""))
    if not workspace.is_dir():
        raise Refused(f"the session's served tree, {workspace}, is not here")
    tree.writable(workspace)
    engine_session = session_dir / session.ENGINE_DIR
    if tree.unfinished(workspace):
        # A repository a resume made and has not had the tree laid into yet. While the campaign runs it may be
        # that campaign's own, a moment before its engine lays the tree in: it is not this reader's to unmake.
        if state(engine_session) == RUNNING:
            raise Refused(
                "this session's campaign still runs: its tree is laid in here once it has ended or handed over",
            )
        tree.unmake(workspace)
    if tree.is_repository(workspace):
        return THERE
    if not (engine_session / "session.json").is_file():
        return AS_INSTALLED
    config_path = session_dir / session.ENGINE_CONFIG
    env = engine.environment(engine.root(environ), environ, tree.identity(workspace, environ))
    log = session_dir / session.RUNS_DIR / "lay-in.log"
    return lay(
        engine_session, workspace, environ, say,
        lambda: engine.run(engine.restore_command(config_path), env, log),
        starts_the_engine=False,
    )  # fmt: skip


__all__ = [
    "AS_INSTALLED",
    "ENDED",
    "ENV_MINUTES",
    "ENV_SUCCESSOR",
    "ENV_UNTIL",
    "as_a_time",
    "GONE",
    "HANDED_OVER",
    "LAID_IN",
    "RUNNING",
    "THERE",
    "THE_ENGINE_S",
    "first_start",
    "flags",
    "kept",
    "kept_commit",
    "lay",
    "lay_in",
    "not_the_kept_tree",
    "ran_s",
    "silent_s",
    "state",
    "time_flags",
    "wait",
    "waits",
]
