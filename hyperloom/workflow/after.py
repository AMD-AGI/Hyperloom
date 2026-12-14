# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What follows a campaign, as a flow of the workflow.

A campaign that has finished may be followed by steps that read its session and change nothing: an accuracy check,
a sweep over concurrencies. Each is a job of ``job.py``. This module runs them as a flow of fixed steps
(``fixed.py``) under the runner, on the machine the call is made on: one record says what ran and how it ended,
and one rule carries the work on after a stop.

- **A run of the flow** is a folder in the session, ``<session>/flows/after-<n>/``: its spec, the runner's record,
  and a folder for each step with the step's output (``job.log``) and what it left (``result.json``).
- **A sweep is steps of its own** (``steps_of``): ``sweep-begin``, a step for each point (``sweep-baseline-c64``),
  a step that stops each arm's server (``sweep-baseline-stop``), and a last one, ``sweep``, whose result is the
  sweep's. What one leaves for the next is in the session, and each needs the first: a sweep that is refused
  there ends every step with that refusal. A session that cannot be read gets the sweep as one step, which
  says why.
- **So is an accuracy check:** ``accuracy-begin``, a step for each arm's round (``accuracy-baseline``,
  ``accuracy-optimized``), and a last one, ``accuracy``, which gives the verdict and whose result is the check's.
- **Carried on.** A call with the same steps as the session's latest run, when that run is not over, carries that
  run on: a step that ended is not run again, and a step that was cut is launched again and goes on from what it
  left in the session. Any other call begins a new run.
- **A step's output** is printed as it comes. A call that carries a run on prints what its own steps write.
- **A stop.** SIGINT or SIGTERM is passed on to the step that runs, which ends in its own way, and no later step
  is started: the call ends with 7. A sweep's point or a check's round that the stop cut is not ended: the
  same call again launches that step, and it is read then.
- **This job's hand-off time.** A step that hands itself over (exit 75) ends the call with 75. It is not
  launched again here, where it would run past the job's end: the next job's call carries the run on. Every
  step is given the same time: minutes in the environment (``HYPERLOOM_JOB_MINUTES``) count from this call, not
  from each step's start. A caller that has run for a while before it calls gives the time itself
  (``HYPERLOOM_JOB_UNTIL``).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, api, jobs
from hyperloom.workflow import driver, fixed
from hyperloom.workflow import steps as runner

FLOWS, NAME, SPEC = "flows", "after", "spec.json"
#: Every step ran to an end of its own; a step handed itself over; the caller's stop came before a step.
DONE, HANDED_OVER, STOPPED = 0, runner.HANDED_OVER, driver.EXIT_STOPPED
#: The call was refused before a run was made.
REFUSED = 2
#: What launches a step when a call names nothing: ``None`` for a process of its own. ``fixed.inline`` runs
#: every step in the caller's process, for a caller whose steps must share it.
SPAWN: Callable[..., Any] | None = None


@dataclass(frozen=True)
class Followed:
    """How a run of the flow ended. ``exit_code`` is the runner's: 0 when every step ran to an end of its own,
    75 handed over, 7 stopped before a step, 4 another call drives the same run; 2 when the call was refused
    before a run was made, with why in ``refused``. ``steps`` holds what each step that ended left (its
    ``result.json``), by the step's id."""

    exit_code: int
    run_dir: Path | None = None
    steps: dict[str, dict[str, Any]] = field(default_factory=dict)
    refused: tuple[str, ...] = ()

    def code_of(self, step: str) -> int | None:
        """A step's own exit code; ``None`` for a step that has not ended."""
        code = (self.steps.get(step) or {}).get("exit_code")
        return code if isinstance(code, int) else None


def steps_of(
    session_dir: Path | str,
    *,
    accuracy: bool = False,
    sweep: bool = False,
    concs: Sequence[int] = (),
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """The steps that follow a session's campaign, in their order: its accuracy check, then its sweep, each of
    them steps of its own. The list is of the session's records and the request alone: the same at every call."""
    session = str(Path(session_dir))
    listed: list[dict[str, Any]] = []
    if accuracy:
        listed.extend(_accuracy_steps(session, limit))
    if sweep:
        listed.extend(_sweep_steps(session, [int(c) for c in concs]))
    return listed


#: The sweep's first step, which every other step of it needs, and its last, whose result is the sweep's.
SWEEP_BEGIN, SWEEP = "sweep-begin", "sweep"
#: The same of the accuracy check.
ACCURACY_BEGIN, ACCURACY = "accuracy-begin", "accuracy"


def _accuracy_steps(session: str, limit: int | None) -> list[dict[str, Any]]:
    """An accuracy check as the flow's steps: the front door's list of them (``api.accuracy_steps``), each a job.
    For a session that cannot be read, or a limit that is none, the check is one step, whose job says why."""
    whole = {"id": ACCURACY, "kind": "accuracy", "config": {"session_dir": session, "limit": limit}}
    try:
        order = api.accuracy_steps(session, limit)
    except (Refused, OSError, ValueError):
        return [whole]
    listed = []
    for step in order:
        config: dict[str, Any] = {"session_dir": session, "step": list(step)}
        if step[0] == "begin":
            listed.append({"id": ACCURACY_BEGIN, "kind": "accuracy", "config": {**config, "limit": limit}})
            continue
        name = f"accuracy-{step[1]}" if step[0] == "round" else ACCURACY
        listed.append({"id": name, "kind": "accuracy", "config": config, "needs": ACCURACY_BEGIN})
    return listed


def _sweep_steps(session: str, concs: list[int]) -> list[dict[str, Any]]:
    """A sweep as the flow's steps: the front door's list of them (``api.sweep_steps``), each a job. For a session
    that cannot be read, or concurrencies that are none, the sweep is one step, whose job says why."""
    whole = {"id": SWEEP, "kind": "sweep", "config": {"session_dir": session, "concs": concs}}
    try:
        order = api.sweep_steps(session, concs)
    except (Refused, OSError, ValueError):
        return [whole]
    listed = []
    for step in order:
        config: dict[str, Any] = {"session_dir": session, "step": list(step)}
        if step[0] == "begin":
            listed.append({"id": SWEEP_BEGIN, "kind": "sweep", "config": {**config, "concs": concs}})
            continue
        if step[0] == "point":
            name = f"sweep-{step[1]}-c{step[2]}"
        elif step[0] == "stop":
            name = f"sweep-{step[1]}-stop"
        else:
            name = SWEEP
        listed.append({"id": name, "kind": "sweep", "config": config, "needs": SWEEP_BEGIN})
    return listed


def _runs(session_dir: Path) -> list[Path]:
    """The session's runs of the flow, the latest last."""
    found = []
    for path in (session_dir / FLOWS).glob(f"{NAME}-*"):
        number = path.name.rpartition("-")[2]
        if path.is_dir() and number.isdigit():
            found.append((int(number), path))
    return [path for _, path in sorted(found)]


def _spec(listed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"workdir": ".", "nodes": ["here"], "launch": "{command}", "handover": "stop", "steps": list(listed)}


def _over(run_dir: Path) -> bool:
    flow = runner.load(run_dir / SPEC, fixed)
    return runner.latest_state(flow)[0] >= len(flow.blocks)


def run_dir_for(session_dir: Path, listed: Sequence[Mapping[str, Any]]) -> Path:
    """The run a call with these steps drives: the session's latest, when it has the same steps and is not over;
    else a new one, whose spec is written."""
    runs = _runs(session_dir)
    wanted = _spec(listed)
    if runs:
        try:
            same = json.loads((runs[-1] / SPEC).read_text(encoding="utf-8")) == wanted
        except (OSError, ValueError):
            same = False
        if same and not _over(runs[-1]):
            return runs[-1]
    number = int(runs[-1].name.rpartition("-")[2]) + 1 if runs else 1
    run_dir = session_dir / FLOWS / f"{NAME}-{number}"
    run_dir.mkdir(parents=True)
    (run_dir / SPEC).write_text(json.dumps(wanted, indent=2) + "\n", encoding="utf-8")
    return run_dir


def results(run_dir: Path) -> dict[str, dict[str, Any]]:
    """What each step of a run that has ended left, by the step's id."""
    flow, out = runner.load(run_dir / SPEC, fixed), {}
    for k, block in enumerate(flow.blocks):
        left = run_dir / "run" / f"s{k}-{block['id']}" / "result.json"
        if runner.done_file(flow, f"s{k}-{block['id']}").is_file() and left.is_file():
            try:
                out[block["id"]] = json.loads(left.read_text(encoding="utf-8"))
            except ValueError:
                out[block["id"]] = {}
    return out


def running(run_dir: Path) -> list[int]:
    """The process groups of the run's steps that were started and have not ended."""
    pids = []
    for started in (run_dir / "run").glob("*/started.json"):
        if (started.parent / "rc").exists():
            continue
        try:
            pid = json.loads(started.read_text(encoding="utf-8")).get("pid")
        except (OSError, ValueError):
            continue
        if isinstance(pid, int) and pid > 0:
            pids.append(pid)
    return pids


def pass_on(run_dir: Path, number: int) -> int:
    """Send a signal on to the steps of the run that are running; how many were sent it."""
    sent = 0
    for pid in running(run_dir):
        try:
            os.killpg(pid, number)
            sent += 1
        except (ProcessLookupError, PermissionError):
            pass
    return sent


def _logs(run_dir: Path) -> list[Path]:
    """The logs of the run's steps, in the steps' order."""

    def number(log: Path) -> int:
        digits = log.parent.name[1:].partition("-")[0]
        return int(digits) if digits.isdigit() else 0

    return sorted((run_dir / "run").glob("*/job.log"), key=number)


#: How much of a log's start tells a log that was written anew from the one an earlier call printed.
_HEAD = 256


def _head(log: Path) -> bytes:
    try:
        with log.open("rb") as stream:
            return stream.read(_HEAD)
    except OSError:
        return b""


def said_before(run_dir: Path) -> dict[Path, tuple[int, bytes]]:
    """What earlier calls have printed of each step's log: all that is there when a call begins, as its size and
    its start. A call that carries a run on prints what its own steps write, and not the steps before them
    again."""
    return {log: (log.stat().st_size, _head(log)) for log in _logs(run_dir)}


def _echo(run_dir: Path, over: threading.Event, before: dict[Path, tuple[int, bytes]] | None = None) -> None:
    """Print what the run's steps write to their logs, as it comes, until the run is over. ``before`` is what
    was printed of each log by earlier calls (``said_before``). A step that was cut is launched again and writes
    its log anew: a log whose start is no longer what it was is printed from its start."""
    seen = {log: size for log, (size, _) in (before or {}).items()}
    heads = {log: head for log, (size, head) in (before or {}).items() if size}
    while True:
        last = over.is_set()
        for log in _logs(run_dir):
            try:
                with log.open("rb") as stream:
                    if log in heads and stream.read(len(heads[log])) != heads[log]:
                        seen[log] = 0
                        del heads[log]
                    stream.seek(seen.get(log, 0))
                    new = stream.read()
            except OSError:
                continue
            if new:
                seen[log] = seen.get(log, 0) + len(new)
                sys.stdout.write(new.decode("utf-8", errors="replace"))
                sys.stdout.flush()
        if last:
            return
        over.wait(0.5)


def _one_hand_off_time(environ: Mapping[str, str], now: float) -> dict[str, str]:
    """The steps' environment. A hand-off time given in minutes becomes the time itself, counted from ``now``:
    each step is a process of its own, and minutes would count from each one's start."""
    given = dict(environ)
    if given.get(jobs.ENV_MINUTES, "").strip() and not given.get(jobs.ENV_UNTIL, "").strip():
        try:
            flags = jobs.flags(given, now)
        except Refused:
            return given  # not a number of minutes: the step that reads it says so
        given[jobs.ENV_UNTIL] = flags[flags.index("--until") + 1]
        del given[jobs.ENV_MINUTES]
    return given


def after(
    session_dir: Path | str,
    listed: Sequence[Mapping[str, Any]],
    *,
    environ: Mapping[str, str] | None = None,
    poll: float = 2.0,
    spawn: Callable[..., Any] | None = None,
) -> Followed:
    """Run the steps ``listed`` after the session's campaign (``steps_of`` makes the list), or carry the session's
    run of them on. ``spawn`` stands for the launch of a step when given (``fixed.inline`` runs each in this
    process); else a step is a process of its own with ``environ`` as its environment."""
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    if not listed:
        return Followed(exit_code=DONE)
    if not api.has_session(session_dir):  # nothing is made in a folder that is no session's
        return Followed(exit_code=REFUSED, refused=(f"{session_dir} holds no Hyperloom 2.0 session",))
    run_dir = run_dir_for(session_dir, listed)
    flow = runner.load(run_dir / SPEC, fixed)
    given = _one_hand_off_time(environ, time.time())

    def launch(spec: dict, node: str, command: str):
        return subprocess.Popen(
            ["bash", "-c", runner.launch_line(spec, node, command)],
            stdin=subprocess.DEVNULL, start_new_session=True, env=given,
        )  # fmt: skip

    stopped: list[str] = []

    def stop(number, _frame):
        stopped.append(signal.Signals(number).name)
        pass_on(run_dir, number)

    before = {}
    try:
        before = {number: signal.signal(number, stop) for number in (signal.SIGINT, signal.SIGTERM)}
    except ValueError:  # not the main thread: the caller owns the signals
        pass
    over = threading.Event()
    echo = threading.Thread(target=_echo, args=(run_dir, over, said_before(run_dir)), daemon=True)
    echo.start()
    inline = spawn or SPAWN
    try:
        # A step that ran in this process is over when it is launched: there is nothing to wait for between two.
        code = driver.run(
            flow, min(poll, 0.01) if inline else poll, spawn_fn=inline or launch, stop=lambda: bool(stopped)
        )
    finally:
        over.set()
        echo.join(timeout=10.0)
        for number, handler in before.items():
            signal.signal(number, handler)
    if stopped and code == HANDED_OVER:
        # The step that ran was cut by the stop, and left as one that is not ended: that is the stop's doing,
        # not a job's hand-off time, and no next job is asked for.
        code = STOPPED
    return Followed(exit_code=code, run_dir=run_dir, steps=results(run_dir))


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m hyperloom.workflow.after",
        description="Run the steps that follow a session's campaign, or carry the session's run of them on.",
    )
    parser.add_argument("session_dir", type=Path, metavar="SESSION", help="The session of a campaign that has ended")
    parser.add_argument("--accuracy", action="store_true", help="Score the launch it began with and the one it kept")
    parser.add_argument("--limit", type=int, default=None, help="How many of the task's questions a round scores")
    parser.add_argument("--sweep", action="store_true", help="Sweep those two launches over concurrencies")
    parser.add_argument(
        "--concs", default="", metavar="C1,C2,...", help="Concurrencies to sweep beside the campaign's own"
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        concs = [int(word) for word in args.concs.split(",") if word.strip()]
    except ValueError:
        print(f"--concs {args.concs}: whole numbers, separated by commas", file=sys.stderr)
        return 2
    listed = steps_of(args.session_dir, accuracy=args.accuracy, sweep=args.sweep, concs=concs, limit=args.limit)
    if not listed:
        print("name a step: --accuracy, --sweep, or both", file=sys.stderr)
        return 2
    began = time.time()
    got = after(args.session_dir, listed)
    for line in got.refused:
        print(line, file=sys.stderr)
    if got.run_dir is None:
        return got.exit_code
    for name in (step["id"] for step in listed):
        code = got.code_of(name)
        print(
            f"[hyperloom] after: {name}: "
            + ("not ended" if code is None else f"exit {code}, {got.steps[name].get('status')}")
        )
    print(f"[hyperloom] after: the run is {got.run_dir} ({time.time() - began:.0f} s)")
    if got.exit_code != DONE:
        return got.exit_code
    return max((got.code_of(step["id"]) or 0 for step in listed), default=0)


if __name__ == "__main__":
    sys.exit(main())
