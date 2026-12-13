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
"""

from __future__ import annotations

import calendar
import json
import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused

ENV_MINUTES = "HYPERLOOM_JOB_MINUTES"
ENV_UNTIL = "HYPERLOOM_JOB_UNTIL"
ENV_SUCCESSOR = "HYPERLOOM_JOB_SUCCESSOR"

#: The engine's records in its session.
LAUNCHER, RECORD, HANDOVER = "launcher", "launcher.json", "handover.json"
HEARTBEAT = "heartbeat.json"
CHECKPOINTS, LATEST, LANDED = "checkpoints", "LATEST", "landed.patch"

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


def kept(engine_session: Path) -> bool:
    """Whether the campaign left a tree to lay in: a checkpoint, or the patch of what it last kept."""
    return (engine_session / CHECKPOINTS / LATEST).exists() or (engine_session / LANDED).is_file()


__all__ = [
    "ENDED",
    "ENV_MINUTES",
    "ENV_SUCCESSOR",
    "ENV_UNTIL",
    "GONE",
    "HANDED_OVER",
    "RUNNING",
    "flags",
    "kept",
    "silent_s",
    "state",
    "wait",
    "waits",
]
