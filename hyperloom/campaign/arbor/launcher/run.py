# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The launcher's run: the master, then a worker for the order it wrote, in turn, until the campaign ends.

Each command is a process of its own, started through the reference client (``arbor.host.launch``). When one ends,
the client says how (``Run.end``) and which side comes next (``Run.role_exit``): a worker after a master that ordered,
the master after a worker that reported. A command follows only one that handed over.

The end's outcome decides the rest, as it does for any launcher (the launcher family's ``recover`` skill):

- **resumable** (the model could not be reached, a phase hung, another driver held the session, a crash): the same
  command is started again after a pause, at most ``RESTARTS`` times in a row. It continues the session; the
  iteration a crash left without a verdict is booked NOT MEASURED at that start. An end that says the run's node is
  what failed (``another_node``) is not started again here.
- **anything else** ends the launcher with that command's code: the campaign's end, whichever side reached it (the
  master, or a worker at its last iteration or at a stop), a refusal, a pause. A paused or refused command is never
  started again by the launcher.

A SIGTERM or an interrupt is passed on to the command that is running, once, and no command is started after it.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from arbor import host
from arbor.launcher import DIR, RECORD, RECORD_SCHEMA
from arbor.launcher.ask import Gate, Typed
from arbor.launcher import roll as rolling
from arbor.launcher import round as dealt
from arbor.launcher.prepare import (
    SPLIT_ENV,
    TAKEOVER,
    LauncherError,
    Prepared,
    prepare,
    rebudget,
    session_of,
    take_over,
    taken_over,
)

#: Named so because a function here has a ``log`` of its own (a command's log file).
_logger = logging.getLogger(__name__)

_STORE_TRUE = "store_true"
_UTF8 = "utf-8"
_MINUTE_S = 60

MASTER, WORKER = "master", "worker"
#: The flags a worker does not take: its master had the campaign reviewed.
MASTER_ONLY = ("--review-gate", "--no-review-gate")
#: How the launcher runs the workers: one at a time, or several at once in the config's slots (arbor/launcher/round.py).
LOOP, WORKERS = "loop", "workers"
SPLITS = (LOOP, WORKERS)
#: How often the launcher looks at the command it started, in seconds; and at its gates (the review, a conflict).
POLL_S = 1.0
ASK_S = 2.0
#: The exit code of a launcher that could not start the campaign: a refusal's.
EXIT_REFUSED = host.EXIT_CODES["refused"]
#: The outcome of an end the same command continues from, and how often in a row the launcher starts it again, with
#: this pause before each (seconds).
RESUMABLE = "resumable"
RESTARTS = 3
RESTART_PAUSE_S = 60.0


@dataclass(frozen=True)
class Budget:
    """A campaign's time and this job's. ``minutes``: the campaign's budget, its deadline from its first start (the
    config's when None). ``until``: this job's hand-off time, epoch seconds, for a campaign that goes from job to
    job. ``successor``: the command that submits the next job (arbor/launcher/roll.py)."""

    minutes: float | None = None
    until: float | None = None
    successor: str | None = None


@dataclass(frozen=True)
class Console:
    """Where a launch speaks and listens. ``quiet``: the commands' output is not copied here. ``out``: where the
    launcher writes (this process's output when None). ``say``: how its own lines are said (a line on ``out`` when
    None). ``typed``: where a person's answers at a gate come from (its ``get()`` gives the next line or None);
    this process's terminal when None, and nothing when it has none. ``full_review``: the whole review document
    at the gate."""

    quiet: bool = False
    out: object = None
    say: object = None
    typed: object = None
    full_review: bool = False


@dataclass(frozen=True)
class Asked:
    """What a launch is asked to do. ``check_only``: the config Arbor would run is written and the start is
    checked, and nothing is started (``--check``). ``split``: ``workers`` for a master that deals its map to several
    workers at once (arbor/launcher/round.py); ``ARBOR_SPLIT`` when None. ``drop_round``: the round whose refused
    deliveries are dropped. ``restarts``: how many times in a row a command that ended resumable is started
    again. ``carry``: with a master that deals, every dealt order's session starts with the ledger records
    earlier workers wrote on its directions (``--continue``; ``arbor slots carry``)."""

    check_only: bool = False
    split: str | None = None
    drop_round: int | None = None
    restarts: int = RESTARTS
    carry: bool = False


def _iso(epoch: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _job_arguments(p: argparse.ArgumentParser) -> None:
    """The campaign's time and a job's: the budget, the restarts, a hand-off time, the successor."""
    p.add_argument(
        "--minutes",
        type=float,
        default=None,
        help="the campaign's time budget, its deadline from its first start; the config's "
        "time_budget_minutes by default",
    )
    p.add_argument(
        "--restarts",
        type=int,
        default=RESTARTS,
        metavar="N",
        help="how many times in a row a command that ended resumable (the model could not be reached, a "
        f"phase hung, a crash) is started again, after a pause (default {RESTARTS}; 0: never)",
    )
    p.add_argument(
        "--until",
        default=None,
        metavar="TIME",
        help="this job's hand-off time, for a campaign that goes from job to job: epoch seconds, or ISO "
        "8601 with a timezone. No iteration starts that would end after it, and the launch then ends "
        "handed over (exit 75); the next job's launch continues it",
    )
    p.add_argument(
        "--job-minutes",
        type=float,
        default=None,
        metavar="N",
        help="the same, as minutes from now (give one of the two)",
    )
    p.add_argument(
        "--successor",
        default=None,
        metavar="COMMAND",
        help="the command that submits the next job, run once when three quarters of this job have "
        "passed; needs a hand-off time",
    )


def _run_arguments(p: argparse.ArgumentParser) -> None:
    """How the commands run and what is shown: the split, a dropped round, the review's text, the output, a check."""
    p.add_argument(
        "--split",
        choices=SPLITS,
        default=None,
        help="loop: one worker at a time (the default); workers: the master deals its map to several "
        "workers at once, one in each slot of the config's `workers` block, and takes each "
        "round in (also ARBOR_SPLIT)",
    )
    p.add_argument(
        "--continue",
        dest="carry",
        action="store_true",
        help="with --split workers: a direction that is dealt again goes on from what its earlier "
        "workers learned. Every dealt order's session starts with the FACT and DEAD_END records "
        "the earlier orders that held its directions wrote in their own ledgers, each marked "
        "with where it came from (`arbor slots carry`). The round is a new round in every "
        "record; without this a dealt worker starts with an empty ledger",
    )
    p.add_argument(
        "--drop-round",
        type=int,
        default=None,
        metavar="N",
        help="with --split workers: drop round N's dealt work, whose deliveries the master refused. The "
        "file is kept under <session>/launcher/, the master is started without it, and the round "
        "is dealt again. Without this a refused round is given again at every start",
    )
    p.add_argument(
        "--full-review",
        action=_STORE_TRUE,
        help="at the review gate, print the whole review document, not its first two sections (the "
        "campaign, and the plan before the first iteration)",
    )
    p.add_argument(
        "--quiet",
        action=_STORE_TRUE,
        help="do not copy the commands' output here: it is in <session>/launcher/NNNN-<command>.log",
    )
    p.add_argument(
        "--check",
        action=_STORE_TRUE,
        help="write the config Arbor would run (<session>/launcher/config.json) and check the start: what "
        "would refuse it, what it warns of, what it would wait for. Nothing is started; exit 0 "
        "when the start would go ahead, 2 when it would be refused",
    )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arbor launch",
        description="Run a campaign under Arbor's default launcher: the master, then each worker, in turn, each a "
        "command of its own, as a host runs them. Every flag this command does not name is the "
        "commands' own (`arbor master`: --max-iters, --cooldown, --no-review-gate, ...) and is passed "
        "on.",
    )
    p.add_argument("--config", required=True, help="the campaign's config (JSON)")
    _job_arguments(p)
    _run_arguments(p)
    return p


class _Record:
    """``<session>/launcher/launcher.json``: the campaign as launched, each launch of it (``launches``), and each
    command with how it ended (``commands``, numbered through the session's life: a launch that continues the
    session goes on from the last, so no command's log is written over)."""

    def __init__(self, prepared: Prepared, flags: list[str]):
        self.path = prepared.session / DIR / RECORD
        before = self._read()
        self.launch = {
            "n": len(before["launches"]) + 1,
            "pid": os.getpid(),
            "flags": list(flags),
            "started": _iso(),
            "ended": None,
            "code": None,
            "stopped_by": None,
        }
        self.doc = {
            "schema": RECORD_SCHEMA,
            "config": str(prepared.source),
            "runs": str(prepared.config),
            "session": str(prepared.session),
            "derived": prepared.derived,
            "seconds": prepared.seconds,
            "launches": [*before["launches"], self.launch],
            "commands": before["commands"],
        }

    def _read(self) -> dict:
        """The record an earlier launch left: its launches and commands, or none when it does not read as one."""
        try:
            doc = json.loads(self.path.read_text(encoding=_UTF8))
        except (OSError, ValueError):
            doc = None
        ok = isinstance(doc, dict) and doc.get("schema") == RECORD_SCHEMA
        return {
            key: [e for e in doc.get(key) or [] if isinstance(e, dict)] if ok and isinstance(doc.get(key), list) else []
            for key in ("launches", "commands")
        }

    def next(self) -> int:
        """The next command's number: one past the last the session has, or the highest numbered log's."""
        logs = [int(p.name[:4]) for p in self.path.parent.glob("[0-9][0-9][0-9][0-9]-*.log")]
        return max([len(self.doc["commands"]), *logs]) + 1

    def add(self, entry: dict) -> dict:
        entry["launch"] = self.launch["n"]
        self.doc["commands"].append(entry)
        self.write()
        return entry

    def end(self, code, stopped_by) -> None:
        self.launch.update(ended=_iso(), code=code, stopped_by=stopped_by)
        self.write()

    def write(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.doc, indent=1) + "\n", encoding=_UTF8)
            os.replace(tmp, self.path)
        except OSError as exc:  # the record is the launcher's own: the campaign goes on without it
            print(f"[launcher] WARNING: {self.path} not written: {exc}", file=sys.stderr, flush=True)


def _relay(path: Path, done: threading.Event, out) -> None:
    """Copy what a command appends to its log to ``out``, until the command has ended and the log is read out."""
    try:
        with open(path, "rb") as log:
            while True:
                chunk = log.read(65536)
                if chunk:
                    out.write(chunk.decode(_UTF8, errors="replace"))
                    out.flush()
                    continue
                if done.is_set():
                    return
                time.sleep(0.5)
    except (OSError, ValueError):
        return


@dataclass(frozen=True)
class _Live:
    """What changes while a launch's commands run: ``stopping``, the stops asked so far (the signal handler
    appends to it), and ``tick``, a rolling job's call while a command runs (None with no job)."""

    stopping: list
    tick: object = None


def _asked_gate(gate: Gate, run, say) -> Gate | None:
    """Look at the gate once while a command runs: the gate, or None when it could not be read (it is then not
    asked again, and the command says how to answer it)."""
    try:
        gate.poll(run)
    except Exception as exc:  # the gate is a courtesy: the command waits by itself
        _logger.debug("the review gate could not be read while a command ran", exc_info=True)
        if say:
            say(f"the gate could not be read ({type(exc).__name__}: {exc}); the command says how to answer it")
        return None
    return gate


def _follow(run, log: Path, gate: Gate | None, console: Console, live: _Live) -> int | None:
    """Wait for ``run`` to end, its output relayed (``console``); a stop asked meanwhile is passed on to it, once;
    ``gate`` is looked at meanwhile (the review, a conflict), and the job's ``tick`` is called (``live``). Its exit
    code."""
    quiet, out, say, stopping, tick = console.quiet, console.out, console.say, live.stopping, live.tick
    done = threading.Event()
    relay = None
    if not quiet:
        relay = threading.Thread(target=_relay, args=(log, done, out), daemon=True)
        relay.start()
    passed = False
    ask_at = 0.0
    try:
        while run.running():
            if stopping and not passed:
                passed = run.terminate()
            if tick is not None and not stopping:
                tick()
            if gate is not None and not stopping and time.monotonic() >= ask_at:
                ask_at = time.monotonic() + ASK_S
                gate = _asked_gate(gate, run, say)
            time.sleep(POLL_S)
        return run.wait(30)
    finally:
        done.set()
        if relay is not None:
            relay.join(timeout=10)


def _pause(seconds: float, stopping: list) -> bool:
    """Wait ``seconds`` before a command is started again; False when a stop came meanwhile."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if stopping:
            return False
        time.sleep(min(POLL_S, max(0.0, until - time.monotonic())))
    return not stopping


@dataclass
class _Launch:
    """One launch, from its first check to its last command: what its steps share. ``console`` has its output and
    its ``say`` resolved, ``asked`` its split, and ``deals`` says whether the master deals. The start's steps fill
    ``earlier`` (an earlier launch's session, waited for), ``prepared``, ``took`` (a take-over's record) and
    ``checked``; ``_ready`` the gate, the session, the record, the job and ``live``. The rest is the loop's own:
    the command to start next with its arguments, the last command's exit code, and how often in a row a command
    was started again."""

    config: object
    flags: list
    budget: Budget
    console: Console
    asked: Asked
    deals: bool
    earlier: object = None
    prepared: Prepared | None = None
    took: dict | None = None
    checked: dict | None = None
    gate: Gate | None = None
    session: Path | None = None
    record: _Record | None = None
    job: object = None
    live: _Live | None = None
    worker_flags: tuple = ()
    command: str = MASTER
    args: tuple = ()
    code: int | None = None
    again: int = 0


@dataclass(frozen=True)
class _Ended:
    """How a command ended: its exit record (``info``) and its role's exit (``role``), the launch's code if it ends
    here (``last``), and the deliveries file the command was given (``handed``)."""

    info: object
    role: object
    last: int
    handed: str | None


def _master_args(it: _Launch, delivered: str | None) -> list[str]:
    """The master's arguments: ``--deal`` when it deals, the deliveries it is given, the commands' own flags."""
    return [*(["--deal"] if it.deals else []), *(["--delivered", delivered] if delivered else []), *it.flags]


def _start_prepared(it: _Launch) -> int | None:
    """An earlier launch of the campaign waited for; then the config Arbor runs, and the clock said."""
    config, say, check_only = it.config, it.console.say, it.asked.check_only
    minutes, until, successor = it.budget.minutes, it.budget.until, it.budget.successor
    # A launch of this campaign that still runs towards its hand-off time is waited for before anything is written.
    # The config Arbor runs is in the session, and that launch's commands read it at each start: a next job whose
    # own config names another container or checkout would hand them a container that is not on their node.
    earlier = None if check_only else session_of(config)
    held = rolling.wait(earlier, say) if earlier is not None else None
    if held:
        say(f"not continuing by itself: {held}")
        return EXIT_REFUSED
    try:
        if successor and until is None:
            raise LauncherError("--successor needs this job's hand-off time: --until or --job-minutes")
        prepared = prepare(config, minutes=minutes, handoff=until)
    except LauncherError as exc:
        say(f"refused: {exc}")
        return EXIT_REFUSED
    if prepared.derived:
        clock = (
            "no deadline: nothing bounds the run but a STOP, a pause, the iteration limit and a job's hand-off time"
            if prepared.no_deadline
            else f"the deadline: {prepared.deadline}, set when the launcher took this session over from a run in "
            f"one process"
            if prepared.deadline
            else f"the deadline: {prepared.seconds} s from its first start"
            if prepared.seconds
            else "the deadline: the config's own"
        )
        say(f"the campaign {prepared.source} runs as a host's: {prepared.config} ({clock})")
        if prepared.keeps == "campaign":
            say(
                "the campaign owns its KEEPs: its target and round ends are read, no KEEP snapshot is written, and "
                "your settings.env applies"
            )
    took = taken_over(prepared.session) if prepared.derived else None
    it.earlier, it.prepared, it.took = earlier, prepared, took
    return None


def _start_budget(it: _Launch) -> int | None:
    """A session taken over earlier, when this start states a budget: the budget counts from the take-over."""
    config, say, minutes, until = it.config, it.console.say, it.budget.minutes, it.budget.until
    prepared, took = it.prepared, it.took
    if took and minutes is not None and not prepared.no_deadline:
        # A session taken over earlier, and this start states a budget: the session's whole budget, as everywhere.
        # Counted from the session's first start it would be past already; it counts from the take-over, less
        # what the run in one process had spent by then.
        try:
            took = rebudget(prepared.session, minutes * _MINUTE_S)
            prepared = prepare(config, minutes=None, handoff=until)
        except LauncherError as exc:
            say(f"refused: {exc}")
            return EXIT_REFUSED
        say(
            f"--minutes {minutes:g} is this session's budget now: less the {took['spent_s'] / _MINUTE_S:.0f} minutes it "
            f"had spent in one process, counted from the take-over ({took['at']}), its deadline is "
            f"{took['deadline']}"
        )
    it.prepared, it.took = prepared, took
    return None


def _start_restored(it: _Launch) -> int | None:
    """A hand-over of the last job: its checkpoint restored before the check; with ``--check``, only said."""
    say, check_only, earlier, prepared = it.console.say, it.asked.check_only, it.earlier, it.prepared
    # A campaign the last job handed over: its checkpoint is checked and laid into this node's workspace before the
    # start is checked. The campaign owns its KEEPs, so the check refuses a workspace that does not hold the tree the
    # session kept, and a new job's does not until the restore.
    if not check_only:
        waited = earlier is not None and Path(earlier) == prepared.session  # above, before anything was written
        held = (None if waited else rolling.wait(prepared.session, say)) or rolling.take(
            prepared.session, prepared, say
        )
        if held:
            say(f"not continuing by itself: {held}")
            return EXIT_REFUSED
    elif (prepared.session / DIR / rolling.HANDOVER).exists():
        say(
            "a hand-over waits in this session: a start restores its checkpoint into this node's workspace first. "
            "The check below reads the workspace as it is now"
        )
    return None


def _start_checked(it: _Launch) -> int | None:
    """The start's check; a session last run in one process is taken over, and checked again."""
    config, say, flags, deals, until = it.config, it.console.say, it.flags, it.deals, it.budget.until
    prepared, took = it.prepared, it.took
    checked = host.check(prepared.config, [*flags, *(["--split", WORKERS] if deals else [])], env=prepared.env)
    # A session last run in one process, standalone (arbor.host 2.57): this start takes it over. Its budget's spent
    # time is the check's to say; the deadline is what is left, from now, and it is kept for the later starts. A
    # session handed back and taken over again gets the sum anew.
    bounds = ((checked.get("plan") or {}).get("bounds") or {}) if isinstance(checked.get("plan"), dict) else {}
    if prepared.derived and bounds.get("changing_from") == "standalone":
        spent = bounds.get("spent_s")
        budget_s = prepared.budget_s or (took or {}).get("budget_s")
        if prepared.no_deadline or not budget_s:
            say(
                "this session changes hands: it was last run in one process (standalone)"
                + ("; it has no deadline, as its config says" if prepared.no_deadline else "")
            )
        else:
            try:
                took = take_over(prepared.session, budget_s, spent)
                # With --minutes the budget is this start's own word: the same sum, kept the same way.
                prepared = prepare(config, minutes=None, handoff=until)
            except LauncherError as exc:
                say(f"refused: {exc}")
                return EXIT_REFUSED
            say(
                f"this session changes hands: it was last run in one process (standalone) and has spent "
                f"{took['spent_s'] / _MINUTE_S:.0f} of its {took['budget_s'] / _MINUTE_S:.0f} budget minutes. Its deadline is "
                f"{took['deadline']}: what is left, from this start ({prepared.session / DIR / TAKEOVER})"
            )
            checked = host.check(prepared.config, flags, env=prepared.env)
    it.prepared, it.took, it.checked = prepared, took, checked
    return None


def _start_answer(it: _Launch) -> int | None:
    """What the check answered: its refusals end the launch, its warnings and waits are said; ``--check`` ends here."""
    say, check_only, checked, prepared = it.console.say, it.asked.check_only, it.checked, it.prepared
    if not checked.get("ok"):
        for reason in checked.get("refused") or ["the check refused the start"]:
            say(f"refused: {reason}")
        return EXIT_REFUSED
    for warning in checked.get("warnings") or []:
        say(f"warning: {warning}")
    if checked.get("waits"):
        say(f"the start will wait for: {', '.join(map(str, checked['waits']))}")
    if check_only:
        say(
            f"the start would go ahead. The config Arbor runs is {prepared.config}: `python3 -m arbor check --config "
            f"{prepared.config}` prints its plan. Nothing was started"
        )
        return 0
    return None


#: The start of a launch, in order: each step answers the launch's exit code when it ends there, else None.
_START = (_start_prepared, _start_budget, _start_restored, _start_checked, _start_answer)


def _ready(it: _Launch) -> None:
    """What the commands run with: the gate, the session, the launch's record, a rolling job, the stops asked."""
    say, out, typed, full_review = it.console.say, it.console.out, it.console.typed, it.console.full_review
    checked, prepared, flags = it.checked, it.prepared, it.flags
    until, successor = it.budget.until, it.budget.successor
    if typed is None and sys.stdin is not None and sys.stdin.isatty():
        typed = Typed(sys.stdin)
    gate = Gate(say, out, typed=typed, full=full_review)
    session = Path(checked.get("session") or prepared.session)
    record = _Record(prepared, flags)
    job = rolling.Roll(session, until, successor, say=say) if until is not None else None
    if job is not None:
        record.launch.update(until=rolling._iso(until), successor=successor)
        say(
            f"this job hands over at {rolling._iso(until)}"
            + (f"; its successor is submitted at {rolling._iso(job.due)}" if successor else "")
        )
    it.gate, it.session, it.record, it.job = gate, session, record, job
    it.live = _Live([], job.tick if job is not None else None)


def _given(it: _Launch) -> str | None:
    """The deliveries the master is given first: the ones the launcher wrote last, unless their round is dropped."""
    say, flags, deals, session, drop_round = it.console.say, it.flags, it.deals, it.session, it.asked.drop_round
    worker_flags = [f for f in flags if f not in MASTER_ONLY]
    it.worker_flags = worker_flags
    # A master that deals takes each round in from the deliveries file the launcher wrote (arbor.host 2.76). The one
    # it wrote last is given again at a start: after a kill, or a hand-over whose integration did not fit, the
    # master goes on where it stopped; a round already taken in is said to be, and it goes on to the next.
    given = dealt.pending(session) if deals else None
    if drop_round is not None:
        of = (dealt._read(given) or {}).get("round") if given else None
        if of == drop_round:
            kept = dealt.drop(session, given, by=os.environ.get("USER") or os.environ.get("USERNAME") or "")
            say(
                f"--drop-round {drop_round}: round {drop_round}'s dealt work is dropped, as asked. Its deliveries "
                f"are kept in {kept}; the master is started without them, and the round is dealt again"
            )
            given = None
        else:
            say(
                f"--drop-round {drop_round}: no deliveries of round {drop_round} wait in this session"
                + (f" (round {of}'s do)" if given else "")
                + ": nothing is dropped"
            )
    if given:
        say(f"a dealt round's deliveries wait in this session: the master takes them in first ({given})")
    return given


def _command(it: _Launch) -> _Ended | int:
    """Start the launch's next command and follow it to its end: how it ended, or the launch's exit code when it
    could not be started."""
    say, prepared, session, record = it.console.say, it.prepared, it.session, it.record
    command, args, again, code, restarts = it.command, it.args, it.again, it.code, it.asked.restarts
    n = record.next()
    log = prepared.session / DIR / f"{n:04d}-{command}.log"
    entry = record.add(
        {
            "n": n,
            "command": command,
            "restart": again,
            "log": str(log),
            "started": _iso(),
            "ended": None,
            "code": None,
            "end": None,
            "outcome": None,
            "resumable": None,
            "role": None,
        }
    )
    say(
        f"{n}: arbor {command}"
        + (f" --order {args[1]}" if command == WORKER else "")
        + (f" (started again, {again} of {restarts})" if again else "")
    )
    try:
        run = host.launch(
            prepared.config if command == MASTER else None,
            args,
            command=command,
            env=prepared.env,
            log=log,
            precheck=False,
            session=session,
        )
    except host.HostError as exc:
        say(f"could not start arbor {command}: {exc}")
        entry.update(ended=_iso(), end="not_started")
        return EXIT_REFUSED if code is None else code
    it.code = code = _follow(run, log, it.gate if command == MASTER else None, it.console, it.live)
    info, role = run.end(), run.role_exit()
    entry.update(
        ended=_iso(),
        code=code,
        end=info.end if info else None,
        outcome=info.outcome if info else None,
        resumable=info.resumable if info else None,
        role=role.as_dict() if role else None,
    )
    record.write()
    say(
        f"{n}: arbor {command} ended: {info.end if info else 'no record'} (exit {code}"
        + (f", {info.outcome}" if info and info.outcome else "")
        + ")"
    )
    last = code if code is not None else 1
    handed = args[args.index("--delivered") + 1] if "--delivered" in args else None
    return _Ended(info, role, last, handed)


def _deliveries_refused(it: _Launch, end: _Ended) -> int | None:
    """The master refused the deliveries it was given: the launch ends for a person, unless their round is gone."""
    say, session, prepared = it.console.say, it.session, it.prepared
    info, handed, last = end.info, end.handed, end.last
    # The master refused a round's deliveries: at a start, or right after the round. Only when the
    # file's round is no longer the session's (a session restored to an earlier checkpoint) does the
    # launch go on without it. Any other refusal is a round the master still waits for, whose
    # workers' kept changes are in their additions: going on would lose them without a word, so the
    # launch ends for a person, at this start and at every later one.
    gone, why = dealt.round_gone(session, handed)
    noted = dealt.not_taken(session, handed, info.reasons, gone)
    for reason in info.reasons:
        say(f"refused: {reason}")
    if not gone:
        of = (dealt._read(handed) or {}).get("round")
        again = f"`python3 -m arbor master --config {prepared.config} --deal --delivered {handed}`"
        if dealt.final(info.reasons):
            # The master had begun taking in other deliveries for this round: a delivery is final,
            # so a round dealt again would be refused the same way. A drop is not offered.
            say(
                f"the master refused round {of}'s deliveries ({handed}): it had begun taking in other "
                f"deliveries for that round, and a delivery is final. Not continuing by itself, and "
                f"`--drop-round` cannot free this round: a round dealt again is refused the same "
                f"way. The way on is the first deliveries, with what they name put back, given "
                f"again; the launcher's record of the round ({noted}) says where a dropped copy is. "
                f"Or a person removes the master's record of that intake "
                f"(`<session>/integrate/round-{of}/intake.json`), which the launcher never does"
            )
        else:
            say(
                f"the master refused round {of}'s deliveries ({handed}); {why}. Not continuing by "
                f"itself, at this start or any later one: what its workers kept is in their "
                f"additions, and nothing has integrated it. Either put right what the refusal names "
                f"and give them again ({again}), or say that the round's work is dropped: this "
                f"command with `--drop-round {of}`, which keeps the file under the launcher's folder "
                f"and deals the round again. The refusal is noted in {noted}"
            )
        return last
    say(
        f"the master refused round deliveries it was given ({handed}): {why}. They are left where "
        f"they are and noted in {noted}; starting the master without them"
    )
    it.args = _master_args(it, None)
    return None


def _resumed(it: _Launch, info, last: int) -> int | None:
    """A command that ended resumable: started again after a pause (None), or the launch ends here."""
    say, stopping, again, restarts = it.console.say, it.live.stopping, it.again, it.asked.restarts
    if info.another_node:
        say("the run's node is what failed: start the same command on another node; it continues there")
    elif again >= restarts:
        say(
            f"it can be resumed, and was started again {again} time(s) in a row: ending here. The same "
            "`arbor launch` command continues the session"
        )
    else:
        again = it.again = again + 1
        say(
            f"it can be resumed ({info.end}): starting the same command again in "
            f"{RESTART_PAUSE_S:.0f} s ({again} of {restarts})"
        )
        if _pause(RESTART_PAUSE_S, stopping):
            return None
    return last


def _next_command(it: _Launch, end: _Ended) -> int | None:
    """What follows a command that ended well: the other side, a round of workers, or nothing (the launch's code)."""
    say, prepared, session, record, job, deals = it.console.say, it.prepared, it.session, it.record, it.job, it.deals
    worker_flags, until, stopping = it.worker_flags, it.budget.until, it.live.stopping
    info, role, last, code = end.info, end.role, end.last, it.code
    nxt = role.next if role else None
    ended = info is None or info.campaign_ended or bool(info.resumable)
    if code != 0 or ended or nxt is None:
        return last
    if nxt == WORKER:
        if not role.path:
            say("the master ordered a worker and named no work order: ending here")
            return 1
        if deals:
            # The round: several workers at once, then the master takes it in.
            delivered, how = dealt.Round(
                prepared.config,
                session,
                role.path,
                dealt.Launched(
                    worker_flags,
                    prepared.env,
                    until,
                    say,
                    stopping,
                    job.tick if job is not None else None,
                    carry=it.asked.carry,
                ),
            ).run()
            record.add(
                {
                    "n": record.next(),
                    "command": "round",
                    "restart": 0,
                    "log": None,
                    "started": _iso(),
                    "ended": _iso(),
                    "code": None,
                    "end": how,
                    "outcome": None,
                    "resumable": None,
                    "role": None,
                    "delivered": delivered,
                }
            )
            if delivered is None:
                return EXIT_REFUSED if how == dealt.REFUSED else last
            it.command, it.args = MASTER, _master_args(it, delivered)
        else:
            it.command, it.args = WORKER, ["--order", role.path, *worker_flags]
    else:
        it.command, it.args = MASTER, _master_args(it, None)
    return None


def _after(it: _Launch, end: _Ended) -> int | None:
    """After a command ended: the launch's exit code when nothing follows, None when the next command is named."""
    say, session, record, job, stopping = it.console.say, it.session, it.record, it.job, it.live.stopping
    info, last = end.info, end.last
    if end.handed and info is not None and info.end == "refused":
        return _deliveries_refused(it, end)
    # The exit record decides whether anything follows: a command that handed over is followed by the other
    # side; one that ended the campaign (a worker at its last iteration, a stop) is followed by nothing, or
    # the master's own end would be written over the record that says why.
    if info is not None and info.end == rolling.HANDED_OFF:
        # Its host's hand-off time stopped it: the campaign goes on in the next job, from its checkpoint.
        handed = rolling.hand_over(session, record.launch["n"], info.handoff, job, say)
        record.launch.update(handed_over=handed)
        return last
    if stopping:
        return last
    if info is not None and info.outcome == RESUMABLE:
        return _resumed(it, info, last)
    it.again = 0
    if info is not None and info.clearable is not None:
        _way_back(info, session, say)
    return _next_command(it, end)


def launch(
    config, flags=(), *, budget: Budget | None = None, console: Console | None = None, asked: Asked | None = None
) -> int:
    """Run the campaign of ``config`` under the launcher; the last command's exit code (``EXIT_REFUSED`` when nothing
    could be started). ``flags``: the commands' own, passed on. ``budget``: the campaign's time and this job's;
    ``console``: where the launch speaks and listens; ``asked``: what it is asked to do. Each is its defaults when
    None."""
    budget, console, asked = budget or Budget(), console or Console(), asked or Asked()
    split = str(asked.split or os.environ.get(SPLIT_ENV) or LOOP).strip()
    if split not in SPLITS:
        raise LauncherError(f"--split {split!r}: the launcher runs {' or '.join(SPLITS)}")
    out = console.out if console.out is not None else sys.stdout
    say = console.say or (lambda text: print(f"[launcher] {text}", file=out, flush=True))
    it = _Launch(
        config,
        [str(f) for f in flags],
        budget,
        replace(console, out=out, say=say),
        replace(asked, split=split),
        deals=split == WORKERS,
    )
    for step in _START:
        code = step(it)
        if code is not None:
            return code
    _ready(it)
    stopping = it.live.stopping

    def stop(signum, _frame) -> None:
        if not stopping:
            say(f"signal {signum}: passing the stop on to the running command; no command is started after it")
        stopping.append(signum)

    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, stop)
    it.command, it.args = MASTER, _master_args(it, _given(it))
    exits = None  # the code this launch exits with, once it has one
    try:
        while True:
            ended = _command(it)
            exits = ended if isinstance(ended, int) else _after(it, ended)
            if exits is not None:
                return exits
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        # The record says what the launch exits with: after a round the launcher could not deal that is not
        # the last command's code (a master that ordered exits 0, and the launch 2). A launch that ends on an
        # error of its own has no code yet, and its record keeps the last command's.
        it.record.end(it.code if exits is None else exits, stopping[0] if stopping else None)


def _way_back(info, session, say) -> None:
    """A run that stopped itself and waits for a person (an ``aborted`` end): the way back, said and never taken.
    The exit record's ``clearable`` (arbor.host 2.67) says whether a ``clear`` message applies; whether the cause
    is put right is a person's to say, so the launcher names the command and does not send it."""
    cause = f" ({info.cause}, by {info.by})" if info.cause else ""
    if info.clearable:
        say(
            f"the run stopped itself{cause} and waits for a person. Once the cause is put right, say so and start "
            f"the same command again: python3 -m arbor send --session {session} --kind clear --body "
            f'\'{{"reason": "<what was put right>"}}\''
        )
        if info.another_node:
            say("or start the same command on another node: the stop was this node's, and the run goes on there")
    else:
        say(
            f"the run stopped itself{cause}, and a `clear` message does not apply to this stop: its exit record "
            f"names the way back" + (f": {info.detail[:300]}" if info.detail else "")
        )


def main(argv: list[str] | None = None) -> int:
    args, passed = parser().parse_known_args(argv)
    if passed and passed[0] == "--":
        passed = passed[1:]
    try:
        if args.until is not None and args.job_minutes is not None:
            raise LauncherError("give --until or --job-minutes, not both")
        until = (
            rolling.when(args.until)
            if args.until is not None
            else (time.time() + args.job_minutes * _MINUTE_S if args.job_minutes is not None else None)
        )
    except LauncherError as exc:
        print(f"[launcher] refused: {exc}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    try:
        return launch(
            args.config,
            passed,
            budget=Budget(args.minutes, until, args.successor),
            console=Console(quiet=args.quiet, full_review=args.full_review),
            asked=Asked(
                check_only=args.check,
                split=args.split,
                drop_round=args.drop_round,
                restarts=max(0, args.restarts),
                carry=args.carry,
            ),
        )
    except LauncherError as exc:
        print(f"[launcher] refused: {exc}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
    except host.HostError as exc:
        print(f"[launcher] {exc}", file=sys.stderr, flush=True)
        return EXIT_REFUSED
