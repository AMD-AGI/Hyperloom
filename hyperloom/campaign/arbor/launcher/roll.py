# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A campaign over several jobs: rolling, under the launcher.

On a cluster whose jobs are short, a campaign goes from job to job. Under a host Arbor does not roll by itself: the
host gives each job the time by which it must hand over (``component.handoff``), Arbor starts no iteration that would
end after it, and the run ends ``handed_off``. The launcher is that host:

- **This job's hand-off time** (``--until``, or ``--job-minutes``) goes into the config the launcher derives. The
  campaign's deadline stays its own, counted from its first start.
- **The successor** (``--successor``) is the launcher's own command, the one that submits the next job. It is run
  once, when three quarters of the job have passed, and at the hand-over at the latest. Arbor is no party to it.
- **The hand-over** (``<session>/launcher/handover.json``) is written when a command ends ``handed_off``: which
  launch handed over, at what time, from which checkpoint, and what the successor's command answered. The launch
  then ends with 75, as a rolling job does.
- **The next job starts early,** since its successor is submitted before this job ends. Its launcher sees in the
  launcher's record that a launch with a hand-off time still runs, and waits for its hand-over (``wait``), up to
  half an hour past that time. A launch that was killed outright is not waited for (``gone``): its command stopped
  writing the session's heartbeat, and the next launch goes on to its check as after any run that was killed.
- **The next job's launcher** finds the hand-over before it starts anything (``take``). It checks the session's
  latest checkpoint (it is the session's own iteration, the one handed over, and its tree was captured), restores it
  into this node's workspace (``arbor restore``), and sets the hand-over aside. A hand-over it cannot read, a
  checkpoint that does not pass, or a restore that is refused mean one thing: it does not continue by itself.

All of it goes through the reference client (``host.checkpoint``, ``host.restore``): any other host does the same
three steps itself.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from arbor import host
from arbor.launcher import DIR, RECORD
from arbor.launcher.prepare import LauncherError, Prepared

_UTF8 = "utf-8"

HANDOVER, HANDOVER_SCHEMA = "handover.json", "arbor.launcher.handover/1"
#: The end of a command its host's hand-off time stopped, and the code a launch that hands over exits with.
HANDED_OFF = "handed_off"
EXIT_HANDED_OFF = host.EXIT_CODES["handed_off"]
#: How far into the job the successor is submitted: early enough to be queued and provisioned when this job ends.
SUCCESSOR_AT = 0.75
#: How long the successor's command may take, in seconds, and how much of what it printed is kept.
SUCCESSOR_S, KEPT = 300, 2000
#: How often the next job's launcher looks for the hand-over of a launch that still runs, and how long past that
#: launch's hand-off time it goes on looking, in seconds.
WAIT_POLL_S, WAIT_PAST_S = 20.0, 1800.0
#: How long a launch waits for the file of a hand-over its predecessor's record names, and how often it looks, in
#: seconds. Shared storage can show a file another node just wrote late, and latest to a node that has just looked
#: for it and not found it: the next job's launcher, which was polling for exactly that file.
SEEN_S, SEEN_POLL_S = 180.0, 3.0
#: How long a launch's command may be silent before the next job's launcher takes the launch for killed, in
#: seconds: three of the heartbeat's own intervals.
GONE_S = 3.0 * host.HEARTBEAT_S


def _iso(epoch: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def when(value) -> float:
    """A time given to the launcher, as epoch seconds: a number of them, or ISO 8601 with a timezone."""
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    try:
        at = datetime.fromisoformat(text[:-1] + "+00:00" if text[-1:] in ("Z", "z") else text)
    except ValueError:
        raise LauncherError(f"{value!r} is neither epoch seconds nor ISO 8601 (2030-01-01T00:00:00Z)") from None
    if at.tzinfo is None:
        raise LauncherError(f"{value!r} has no timezone: end it with Z or +hh:mm")
    return at.timestamp()


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding=_UTF8)
    os.replace(tmp, path)


@dataclass(frozen=True)
class Means:
    """How a rolling job reads the time and runs its successor's command: ``started``, when the job began (the
    clock's reading when None); ``run``, what runs the command (``subprocess.run`` when None); ``clock``."""

    started: float | None = None
    run: object = None
    clock: object = time.time


class Roll:
    """One job of a campaign that rolls: its hand-off time, its successor, and its hand-over."""

    def __init__(self, session, until: float, successor: str | None = None, *, say=print, means: Means | None = None):
        means = means or Means()
        started, run, clock = means.started, means.run, means.clock
        self.session, self.until, self.successor = Path(session), float(until), successor
        self.say, self.run, self.clock = say, run or subprocess.run, clock
        self.started = clock() if started is None else started
        self.due = self.started + SUCCESSOR_AT * max(0.0, self.until - self.started)
        self.submitted: dict | None = None

    def tick(self) -> None:
        """Called while a command runs: submit the successor once it is due."""
        if self.successor and self.submitted is None and self.clock() >= self.due:
            self.submit("three quarters of the job have passed")

    def submit(self, why: str) -> dict:
        """Run the successor's command, once; what it answered (kept in the launcher's records)."""
        if self.submitted is not None:
            return self.submitted
        rec = {"at": _iso(self.clock()), "why": why, "code": None, "output": ""}
        try:
            done = self.run(
                self.successor,
                shell=True,
                capture_output=True,
                text=True,
                timeout=SUCCESSOR_S,
                stdin=subprocess.DEVNULL,
            )
            rec.update(code=done.returncode, output=((done.stdout or "") + (done.stderr or "")).strip()[-KEPT:])
        except (OSError, subprocess.TimeoutExpired) as exc:
            rec["output"] = f"{type(exc).__name__}: {exc}"[:KEPT]
        self.submitted = rec
        self.say(
            f"the successor ({why}): exit {rec['code']}"
            + (f": {rec['output'].splitlines()[-1][:160]}" if rec["output"] else "")
        )
        if rec["code"] != 0:
            self.say("the successor's command did not succeed: nothing will continue this campaign by itself")
        return rec


def hand_over(session, launch: int, handoff: str | None, roll: Roll | None, say) -> dict:
    """Write the hand-over after a command that ended ``handed_off``: from which checkpoint the next job continues,
    and what became of the successor. The record."""
    session = Path(session)
    if roll is not None and roll.successor:
        roll.submit("the hand-over")  # at the latest: once only
    cp = host.checkpoint(session)
    doc = {
        "schema": HANDOVER_SCHEMA,
        "launch": launch,
        "at": _iso(),
        "handoff": handoff or (_iso(roll.until) if roll is not None else None),
        "checkpoint": (
            {"iteration": cp.iteration, "id": cp.id, "at": cp.at, "current": cp.current, "has_tree": cp.has_tree}
            if cp is not None
            else None
        ),
        "successor": roll.submitted if roll is not None else None,
    }
    _write(session / DIR / HANDOVER, doc)
    say(
        "handed over"
        + (f" at checkpoint {cp.iteration}" if cp is not None else ": the session has no checkpoint")
        + (
            "; the next job's launch continues from it"
            if doc["successor"] and doc["successor"]["code"] == 0
            else "; start the same `arbor launch` command in the next job to continue"
        )
    )
    return doc


def running(session) -> dict | None:
    """The campaign's last launch, when it has a hand-off time and has not ended: a job that still runs, or one
    that died without a word. From the launcher's own record."""
    try:
        doc = json.loads((Path(session) / DIR / RECORD).read_text(encoding=_UTF8))
        last = doc["launches"][-1]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None
    return last if isinstance(last, dict) and last.get("until") and not last.get("ended") else None


def gone(session, launch: dict, now: float | None = None) -> float | None:
    """For how many seconds a launch that was killed outright has been silent; None while it may live.

    A launch is taken for killed when the launcher's record holds a command of it that never ended, and neither
    that command's start nor the session's heartbeat is younger than ``GONE_S``: a command that runs rewrites the
    heartbeat every ``host.HEARTBEAT_S``. A launch between two commands, or one that waits for a person at a gate,
    runs no command and writes no heartbeat, so nothing is read into its silence."""
    session, now = Path(session), time.time() if now is None else now
    try:
        commands = json.loads((session / DIR / RECORD).read_text(encoding=_UTF8))["commands"]
        last = [c for c in commands if isinstance(c, dict) and c.get("launch") == launch.get("n")][-1]
        if last.get("ended"):
            return None
        silent = now - when(last["started"])
    except (OSError, ValueError, KeyError, IndexError, TypeError, LauncherError):
        return None
    age = (host.heartbeat(session, now) or {}).get("age_s")
    if age is not None:
        silent = min(silent, age)
    return silent if silent > GONE_S else None


def wait(session, say, *, clock=time.time, sleep=time.sleep) -> str | None:
    """Before anything else in a launch: when the launch before it still runs towards its hand-off time, wait for
    its hand-over, or for its end. None to go on; else why this launcher does not continue by itself: that launch
    neither handed over nor ended ``WAIT_PAST_S`` after its hand-off time.

    A launch that was killed outright (``gone``) is not waited for: it hands nothing over. This launch goes on as
    a start after any run that was killed does, and its check decides."""
    session = Path(session)
    prior = running(session)
    if prior is None or (session / DIR / HANDOVER).exists():
        return None
    try:
        give_up = when(prior["until"]) + WAIT_PAST_S
    except LauncherError:
        return None

    def killed() -> bool:
        silent = gone(session, prior, clock())
        if silent is not None:
            say(
                f"launch {prior.get('n')} of this campaign has no end in its record, and its command has written "
                f"no heartbeat for {silent / 60:.0f} min: it was killed, and hands nothing over. Going on as after "
                "any run that was killed: the start is checked, and a workspace that does not hold the session's "
                "tree is refused until `python3 -m arbor restore` puts it back"
            )
        return silent is not None

    if killed():
        return None
    say(
        f"launch {prior.get('n')} of this campaign still runs and hands over at {prior['until']}: waiting for its "
        "hand-over"
    )
    while clock() < give_up:
        now = running(session)
        if (session / DIR / HANDOVER).exists() or now is None or now.get("n") != prior.get("n") or killed():
            return None
        sleep(WAIT_POLL_S)
    return (
        f"launch {prior.get('n')} was to hand over at {prior['until']} and has neither handed over nor ended "
        f"{WAIT_PAST_S / 60:.0f} min after it: its job may have died"
    )


#: What the launcher adds to its line for each answer the restore gives on the dossier.
DOSSIER_SAID = {
    "same": "; the dossier is the checkpoint's",
    "written": "; the dossier written from the checkpoint (this checkout had none)",
    "replaced": "; this checkout's dossier differed: the checkpoint's is in its place, the old one moved aside",
}


def owed(session) -> int | None:
    """The number of the campaign's last launch, when its record says it handed over and no launch has taken that
    hand-over yet (a hand-over taken is set aside under the launch's number); else None. From the launcher's own
    record, which a launch writes whole at its end: a second word on the hand-over, beside its file."""
    session = Path(session)
    try:
        last = json.loads((session / DIR / RECORD).read_text(encoding=_UTF8))["launches"][-1]
        n = int(last.get("n") or 0)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None
    if not last.get("ended") or not isinstance(last.get("handed_over"), dict):
        return None
    return None if (session / DIR / f"handover-{n:04d}.json").exists() else n


def _waited(path: Path, n: int, say, clock, sleep) -> str | None:
    """Wait for a hand-over the last launch's record names and this node does not see yet: None once its file is
    there, else why the launcher gives up."""
    say(
        f"launch {n} of this campaign handed over, and its hand-over is not in this node's view of the session "
        f"yet: waiting for {path.name}"
    )
    give_up = clock() + SEEN_S
    while not path.exists():
        if clock() >= give_up:
            return (
                f"launch {n}'s record says it handed over, and {path} cannot be read here {SEEN_S:.0f} s "
                "later: the session's storage does not show this node what the last job wrote"
            )
        try:
            os.listdir(path.parent)  # a listing asks the storage again, where a lookup may answer from memory
        except OSError:  # the storage does not answer: asked again until the bound
            pass
        sleep(SEEN_POLL_S)
    return None


def _fits(session: Path, path: Path):
    """The hand-over's record and the session's latest checkpoint when the one is of the other; else why not."""
    try:
        rec = json.loads(path.read_text(encoding=_UTF8))
    except (OSError, ValueError):
        rec = None
    if not isinstance(rec, dict) or rec.get("schema") != HANDOVER_SCHEMA:
        return f"the hand-over {path} does not read as one"
    cp = host.checkpoint(session)
    if cp is None:
        return f"the session was handed over and has no checkpoint that reads ({session / host.CHECKPOINTS})"
    handed = rec.get("checkpoint") if isinstance(rec.get("checkpoint"), dict) else {}
    if not cp.current:
        return (
            f"the latest checkpoint is of iteration {cp.iteration}, which is not the session's own iteration: "
            "a pass's checkpoint failed to write, or the run was killed before it"
        )
    if handed.get("iteration") != cp.iteration:
        return (
            f"the session was handed over at checkpoint {handed.get('iteration')} and its latest is "
            f"{cp.iteration}: something ran on it since"
        )
    if cp.tree_error:
        return f"checkpoint {cp.iteration} holds no tree, so it cannot be restored: {cp.tree_error}"
    return rec, cp


def _laid_in(prepared: Prepared, rec: dict, cp, say) -> str | None:
    """Restore the checkpoint into this node's workspace and say what the campaign continues from; why not, when
    the restore did not lay it in or kept another dossier."""
    if cp.has_tree:
        # The checkpoint's dossier is the campaign's: a job in another checkout would go on with whatever dossier
        # that checkout holds, so this asks for the checkpoint's (the checkout's is moved aside, never deleted).
        restored = host.restore(prepared.config, env=prepared.env, dossier="checkpoint")
        if not restored.ok:
            return f"`arbor restore` did not lay checkpoint {cp.iteration} in: {restored.refused}"
        if restored.dossier == "kept":
            return (
                f"checkpoint {cp.iteration} is laid in, and the checkout's dossier differs from the "
                f"checkpoint's and was kept: {(restored.done or {}).get('dossier') or 'the restore says no more'}"
            )
        action = (restored.done or {}).get("action") or "restored"
        say(
            f"continuing the campaign launch {rec.get('launch')} handed over: checkpoint {cp.iteration}, {action}"
            + DOSSIER_SAID.get(restored.dossier, "")
        )
    else:
        say(
            f"continuing the campaign launch {rec.get('launch')} handed over: checkpoint {cp.iteration}; the "
            "campaign has no workspace, so nothing is restored"
        )
    return None


def take(session, prepared: Prepared, say, *, clock=time.time, sleep=time.sleep) -> str | None:
    """Before a launch's first command: when the session was handed over, check its latest checkpoint, restore it
    into this node's workspace, and set the hand-over aside. None to go on (also when nothing was handed over);
    else why this launcher does not continue by itself.

    A hand-over the last launch's record names and whose file this node does not see is waited for (``SEEN_S``),
    never skipped: a launch that went on without it would run the campaign on a workspace that is not its tree."""
    session = Path(session)
    path = session / DIR / HANDOVER
    if not path.exists():
        n = owed(session)
        if n is None:
            return None
        late = _waited(path, n, say, clock, sleep)
        if late:
            return late
    fit = _fits(session, path)
    if isinstance(fit, str):
        return fit
    rec, cp = fit
    why = _laid_in(prepared, rec, cp, say)
    if why:
        return why
    aside = path.with_name(f"handover-{int(rec.get('launch') or 0):04d}.json")
    os.replace(path, aside)
    return None
