# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the launcher runs: the campaign's config, as a host's (``<session>/launcher/config.json``).

A campaign's config says nothing of a host. Under the launcher the campaign is a host's run, so the launcher writes
the config Arbor is started on: every key of the campaign's, ``mode: component``, and a component block with this
launcher as the host and the deadline. The campaign's own file is never changed.

- **The campaign owns its KEEPs** (``component.keeps: "campaign"``): the launcher is the user's own, not a host
  that gates and merges. The campaign's target and round ends are read, a resume on a tree that is not the kept one
  is refused, no KEEP snapshot is written for a host to import, the user's ``settings.env`` applies, and a phase's
  default cap is a standalone run's. A component block of the config's own that states ``keeps`` is kept.
- **The deadline** is the config's ``time_budget_minutes`` (or ``--minutes``), as ``component.seconds``: it counts
  from the campaign's first start and is kept in the session, so starting the same command again does not restart it.
- **No deadline** is for a config that says so: ``"time_budget_minutes": "none"``, written as
  ``component.deadline: "none"``. Nothing then bounds the run but a STOP, a pause, the iteration limit and a job's
  hand-off time. A config that says nothing of a budget is refused here, and says how to give either.
- **The campaign's own turn caps** (its top-level ``phase_minutes``, minutes by phase, where 0 is no cap) are a
  host's ``component.phase_minutes`` (where -1 is no cap). A component block of the config's own that states a
  phase wins for that phase.
- **A session last run in one process, standalone** (``arbor run`` before it started the launcher, or with
  ``ARBOR_STANDALONE=1``; arbor.host 2.57: it may change hands, since the campaign owns its KEEPs before and
  after): its budget's spent time is Arbor's to say (``arbor check``'s ``bounds.spent_s``), and the
  deadline is what is left of the budget, counted from the start that takes the session over. It is an absolute
  time, kept in ``<session>/launcher/takeover.json`` for the launcher's later starts: ``component.seconds`` counts
  from the session's first start, which for such a session is long past. A budget with nothing left is refused.
  A session handed back to a run in one process and taken over again gets the sum anew. ``--minutes`` on a later start
  is the session's whole budget, as everywhere: less what it had spent in one process, from the take-over.
- **A job's hand-off time** (``--until``, ``--job-minutes``), for a campaign that goes from job to job, is written
  as ``component.handoff`` beside it (arbor/launcher/roll.py). It needs the checkpoints: a config that turns them
  off is refused with it.
- **A config that is a host's already** (``mode: component``) is run as it is: its block is its host's.
- **Where Arbor's packs are:** the derived config lives in the session, outside the checkout, so every command is
  started with ``ARBOR_ROOT``: the directory above the campaign's config that holds ``packs/``, else this checkout.
"""

from __future__ import annotations

import calendar
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from arbor.launcher import CONFIG, DIR, HOST_NAME

_MINUTE_S = 60
_UTF8 = "utf-8"

COMPONENT = "component"
#: The config's key for a standalone run's clock, which the deadline replaces.
BUDGET_KEY = "time_budget_minutes"
#: Its value for a campaign that has no deadline, and the block's for the same (arbor/component.py).
NO_BUDGET = "none"
#: Who owns a run's KEEPs (the block's ``keeps``): the launcher's campaigns own theirs.
KEEPS_KEY, KEEPS_CAMPAIGN = "keeps", "campaign"
#: ``<session>/launcher/takeover.json``: the deadline of a session the launcher took over from a run in one process.
TAKEOVER = "takeover.json"
#: The config's key for a standalone run's turn caps, minutes by phase (0: no cap); a host's run reads them from
#: its component block, under the same name (-1: no cap).
CAPS_KEY = "phase_minutes"


#: Set to 1, ``python3 -m arbor run`` runs a campaign in one process, as it did before the launcher became its way
#: to run one. For one release: a campaign that behaves differently under the launcher can be compared, and reported.
STANDALONE_ENV = "ARBOR_STANDALONE"
#: The older rolling, a job script's own chunks (arbor/cluster/handoff.py). It is the one process's own, and a host's
#: run refuses it, so a job script that sets it keeps the one process. The launcher's rolling (``--job-minutes``,
#: ``--successor``) is what replaces it.
ROLL_ENV = "ARBOR_ROLL"
_ON = ("1", "true", "yes", "on")


def runs_under_launcher(config, env=None) -> bool:
    """Whether ``python3 -m arbor run`` on this config is the launcher's to run, by the config and the environment:
    a campaign's own config (it reads, and is not a host's: no ``mode: component``), without ``ARBOR_STANDALONE=1``
    and without the older rolling (``ARBOR_ROLL=1``). The command's own part (the split, which is the launcher's
    when it is one of ``LAUNCHED_SPLITS``; ``--exit-at-handover``) is arbor/driver.py's ``launches``. ``arbor
    check`` asks this too, so the check and the command cannot disagree."""
    env = os.environ if env is None else env
    if str(env.get(STANDALONE_ENV, "")).strip().lower() in _ON or str(env.get(ROLL_ENV, "")).strip() == "1":
        return False
    try:
        doc = json.loads(Path(config).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("mode") != COMPONENT


#: How ``python3 -m arbor run`` would run a config, in one word (``arbor check``'s ``runs_under``, arbor.host 2.59).
LAUNCHER, PROCESS, HOST = "launcher", "process", "host"
RUNS_UNDER: dict[str, str] = {
    LAUNCHER: "Arbor's default launcher: `python3 -m arbor run` starts it on a campaign's own config, in the "
    "default split and with `--split workers`",
    PROCESS: "the command itself, with no launcher: one process, or a process for each side (`ARBOR_STANDALONE=1`, "
    "`ARBOR_ROLL=1`, `--split processes`, `--exit-at-handover`)",
    HOST: "a host: the config is in component mode, and its host starts each command",
}
#: The split a run takes when its command names none (arbor/driver.py ``SPLIT_ENV``).
SPLIT_ENV = "ARBOR_SPLIT"
#: The splits of ``arbor run`` the launcher runs: one worker at a time, and several at once in the config's slots
#: (arbor/launcher/round.py; since arbor.host 2.79). ``processes`` stays the command's own.
LAUNCHED_SPLITS = ("loop", "workers")


def runs_under(config, env=None) -> str | None:
    """How ``python3 -m arbor run --config`` would run this config, by the config and the environment
    (``RUNS_UNDER``); None for a config that does not read. The split is read from the environment
    (``ARBOR_SPLIT``; ``arbor check --split`` puts its flag there). ``--exit-at-handover`` is not known here: with
    it the run is the command's own, ``process``."""
    env = os.environ if env is None else env
    try:
        doc = json.loads(Path(config).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    if doc.get("mode") == COMPONENT:
        return HOST
    split = str(env.get(SPLIT_ENV) or "loop").strip()
    return LAUNCHER if split in LAUNCHED_SPLITS and runs_under_launcher(config, env) else PROCESS


class LauncherError(RuntimeError):
    """The launcher cannot run this campaign; the message says why and what to change."""


@dataclass(frozen=True)
class Prepared:
    """The campaign as the launcher runs it.

    - ``source``: the campaign's own config; ``config``: the one Arbor is started on (the same file for a host's);
    - ``session``: the campaign's session directory; ``root``: the Arbor checkout whose packs it uses;
    - ``derived``: whether ``config`` was written here; ``seconds``: the deadline it was given, when it was;
      ``no_deadline``: the config says it has none; ``keeps``: who owns its KEEPs, as the block says."""

    source: Path
    config: Path
    session: Path
    root: Path
    derived: bool
    seconds: int | None = None
    no_deadline: bool = False
    keeps: str | None = None
    #: The absolute deadline of a session taken over from a run in one process (ISO 8601), when it has one.
    deadline: str | None = None
    #: The campaign's budget in seconds as its config or ``--minutes`` gives it, whatever the deadline's form.
    budget_s: int | None = None

    @property
    def env(self) -> dict[str, str]:
        """What every command of the campaign is started with, beside this process's environment."""
        return {"ARBOR_ROOT": str(self.root)}


def arbor_root(config: Path) -> Path:
    """The checkout whose ``packs/`` the campaign uses: the nearest directory above its config that has one, as
    Arbor finds it, else the checkout this launcher is in."""
    here = config.parent
    for _ in range(10):
        if (here / "packs").is_dir():
            return here
        if here.parent == here:
            break
        here = here.parent
    return Path(__file__).resolve().parents[2]


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def component_config(
    doc: dict, minutes: float | None = None, handoff: float | None = None, deadline: str | None = None
) -> tuple[dict, int | None]:
    """The campaign's config ``doc`` as a host's, and the deadline's seconds when this gave it one. ``handoff``:
    this job's hand-off time, epoch seconds. ``deadline``: the absolute deadline of a session taken over from
    a run in one process (``takeover``), written in place of the seconds from a first start."""
    out = {k: v for k, v in doc.items() if k not in (BUDGET_KEY, CAPS_KEY)}
    out["mode"] = COMPONENT
    given = doc.get(COMPONENT)
    if given is not None and not isinstance(given, dict):
        raise LauncherError(f"the config's `{COMPONENT}` is not an object: {given!r}")
    block = dict(given or {})
    block.setdefault("host", HOST_NAME)
    block.setdefault(KEEPS_KEY, KEEPS_CAMPAIGN)
    caps = _caps(doc.get(CAPS_KEY), block.get(CAPS_KEY))
    if caps:
        block[CAPS_KEY] = caps
    seconds = None
    if block.get("deadline") is None and not block.get("seconds"):
        budget = minutes if minutes is not None else doc.get(BUDGET_KEY)
        if isinstance(budget, str) and budget.strip().lower() == NO_BUDGET:
            block["deadline"] = NO_BUDGET  # said, not left out: a config that forgot its budget is refused
        elif deadline:
            block["deadline"] = deadline  # a session taken over: what was left of the budget, from then
        elif not _number(budget) or budget <= 0:
            raise LauncherError(
                f"a campaign under the launcher needs a time budget, and this config gives none. Add "
                f'`"{BUDGET_KEY}": N` (minutes) to the config: it is the campaign\'s deadline, counted from its '
                f"first start. A campaign that is to run without one, as a config with no budget ran before "
                f'`arbor run` started the launcher, says so: `"{BUDGET_KEY}": "{NO_BUDGET}"`. For one start, `python3 -m arbor '
                f"launch --minutes N` gives the budget on the command line"
            )
        else:
            seconds = int(round(budget * _MINUTE_S))
            block["seconds"] = seconds
    if handoff is not None:
        if doc.get("checkpoints") is False:
            raise LauncherError(
                "a campaign that goes from job to job continues from its checkpoints, and the config "
                'says `"checkpoints": false`: take that out, or give no hand-off time'
            )
        block["handoff"] = float(handoff)
    out[COMPONENT] = block
    return out, seconds


def _caps(own, stated) -> dict:
    """The turn caps a host's run is given: the campaign's own (``own``, its top-level ``phase_minutes``, where a
    phase at 0 or less has no cap, which a host's block writes as -1) under what its component block states
    (``stated``), which wins by phase."""
    if own is None:
        return dict(stated) if isinstance(stated, dict) else {}
    if not isinstance(own, dict):
        raise LauncherError(f"the config's `{CAPS_KEY}` is not an object of minutes by phase: {own!r}")
    caps = {}
    for phase, minutes in own.items():
        if not _number(minutes):
            raise LauncherError(f"the config's `{CAPS_KEY}.{phase}` is not a number of minutes: {minutes!r}")
        caps[phase] = -1 if minutes <= 0 else minutes
    if stated is not None and not isinstance(stated, dict):
        raise LauncherError(f"the config's `{COMPONENT}.{CAPS_KEY}` is not an object: {stated!r}")
    return {**caps, **(stated or {})}


def _session(doc: dict, root: Path) -> Path:
    """The session directory the config names, as Arbor reads it: a relative one from the checkout the commands are
    started in (``root``)."""
    raw = doc.get("session_root")
    if not isinstance(raw, str) or not raw.strip():
        raise LauncherError(
            "the config has no `session_root`: the launcher keeps its records and the config it "
            "runs in the campaign's session"
        )
    path = Path(os.path.expandvars(os.path.expanduser(raw)))
    return path if path.is_absolute() else root / path


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def taken_over(session: Path) -> dict | None:
    """The record of a session the launcher took over from a run in one process (``TAKEOVER``), or None."""
    try:
        doc = json.loads((session / DIR / TAKEOVER).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and isinstance(doc.get("deadline"), str) else None


def take_over(session: Path, budget_s: float, spent_s: float | None, now: float | None = None) -> dict:
    """Record that this start takes the session over from a run in one process, with the deadline that follows: what is
    left of the budget, from now. Raises ``LauncherError`` when nothing is left."""
    now = time.time() if now is None else now
    spent = float(spent_s or 0.0)
    left = float(budget_s) - spent
    if left <= 0:
        raise LauncherError(
            f"this session was last run in one process (standalone) and has spent its time budget ({spent / _MINUTE_S:.0f} of "
            f"{budget_s / _MINUTE_S:.0f} minutes): give it a larger one with --minutes N (the whole budget, the spent "
            f'minutes included), or say `"{BUDGET_KEY}": "{NO_BUDGET}"`'
        )
    record = {
        "from": "standalone",
        "at": _iso(now),
        "budget_s": int(budget_s),
        "spent_s": round(spent, 1),
        "left_s": round(left, 1),
        "deadline": _iso(now + left),
    }
    place = session / DIR
    try:
        place.mkdir(parents=True, exist_ok=True)
        tmp = place / (TAKEOVER + ".tmp")
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding=_UTF8)
        os.replace(tmp, place / TAKEOVER)
    except OSError as exc:
        raise LauncherError(f"cannot write {place / TAKEOVER}: {exc}") from exc
    return record


def rebudget(session: Path, budget_s: float) -> dict:
    """A new budget (``--minutes``) for a session taken over earlier. It is the session's whole budget, as
    everywhere: what it had spent in one process counts against it, and so does the time since the take-over."""
    record = taken_over(session) or {}
    try:
        at = float(calendar.timegm(time.strptime(record.get("at"), "%Y-%m-%dT%H:%M:%SZ")))
    except (TypeError, ValueError):
        at = None
    return take_over(session, budget_s, record.get("spent_s"), now=at)


def session_of(config) -> Path | None:
    """The session a campaign's config runs in, read without writing anything; None for a config that does not
    read or names no session (``prepare`` says why)."""
    try:
        doc = json.loads(Path(config).resolve().read_text(encoding=_UTF8))
        return _session(doc, Path(__file__).resolve().parents[2]) if isinstance(doc, dict) else None
    except (OSError, ValueError, LauncherError):
        return None


def prepare(config, *, minutes: float | None = None, handoff: float | None = None) -> Prepared:
    """Read the campaign's config and write the one Arbor runs. ``handoff``: this job's hand-off time, epoch
    seconds. A session taken over from a run in one process keeps the deadline it was given then (``taken_over``), unless
    this start gives ``--minutes``. Raises ``LauncherError`` when it cannot."""
    source = Path(config).resolve()
    try:
        doc = json.loads(source.read_text(encoding=_UTF8))
    except OSError as exc:
        raise LauncherError(f"the config does not read: {exc}") from exc
    except ValueError as exc:
        raise LauncherError(f"the config {source} is not JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise LauncherError(f"the config {source} is not a JSON object")
    root = arbor_root(source)
    session = _session(doc, Path(__file__).resolve().parents[2])  # the client starts each command there
    if doc.get("mode") == COMPONENT:
        if minutes is not None:
            raise LauncherError(
                f"--minutes does not apply: {source} is a host's config (`mode: {COMPONENT}`), and "
                "its deadline is in its component block"
            )
        if handoff is not None:
            raise LauncherError(
                f"a hand-off time does not apply: {source} is a host's config (`mode: "
                f"{COMPONENT}`), and its host gives each job's in its component block"
            )
        return Prepared(source, source, session, root, derived=False)
    taken = taken_over(session) if minutes is None else None
    derived, seconds = component_config(doc, minutes, handoff, deadline=taken["deadline"] if taken else None)
    place = session / DIR
    target = place / CONFIG
    try:
        place.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(derived, indent=2) + "\n", encoding=_UTF8)
        os.replace(tmp, target)
    except OSError as exc:
        raise LauncherError(f"cannot write {target}: {exc}") from exc
    block = derived[COMPONENT]
    budget = minutes if minutes is not None else doc.get(BUDGET_KEY)
    absolute = block.get("deadline") if block.get("deadline") not in (None, NO_BUDGET) else None
    return Prepared(
        source,
        target,
        session,
        root,
        derived=True,
        seconds=seconds,
        no_deadline=block.get("deadline") == NO_BUDGET,
        keeps=block.get(KEEPS_KEY),
        deadline=absolute if taken and absolute == taken["deadline"] else None,
        budget_s=int(round(budget * _MINUTE_S)) if _number(budget) and budget > 0 else None,
    )
