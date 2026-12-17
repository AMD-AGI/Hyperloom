# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One job of a workflow, on its node, through the front door: a campaign, a reading, what reads a session
after its campaign (a sweep over concurrencies, an accuracy check), or a merge of what two campaigns kept.

A workflow's runner starts a job with a command and reads what the job left in its folder (``steps.py``). This
module is that command for the jobs most workflows are made of. It runs where the served tree is, calls the
front door (``hyperloom.frontdoor.api``), and leaves ``result.json`` in the job's folder. It reads no file of a
session itself.

    python -m hyperloom.workflow.job campaign --config C --out DIR [--objective TEXT]
    python -m hyperloom.workflow.job reading  --config C --out DIR [--current COMMIT]
    python -m hyperloom.workflow.job sweep    --config C --out DIR
    python -m hyperloom.workflow.job accuracy --config C --out DIR
    python -m hyperloom.workflow.job merge    --config C --out DIR

**A job's config** is a JSON file:

| Key | For | What it is |
| --- | --- | --- |
| ``argv`` | a campaign, and a reading before any campaign | the arguments of ``hyperloom optimize`` |
| ``session_dir`` | both | the campaign's session: where the campaign keeps it (a folder below the front door's workspace), and the one a reading reads |
| ``session_root`` | a campaign | where the job leaves what the campaign learned, for the workflow's planner |
| ``resume_argv`` | a campaign | what a run that carries the campaign on adds to ``--resume-from``; nothing when not given |
| ``start`` | a campaign | what the campaign begins on, given to its first start as ``--start-from``: a session (its kept tree and kept launch) or ``installed``; not given, the tree as it stands |
| ``onto``, ``add``, ``session_dir`` | a merge | the session whose kept tree is the base, the session whose kept work is added, and the merge's own session |
| ``start`` | a merge | what both sessions started from: a session, or ``installed``. The planner of fixed steps writes it |
| ``conc``, ``isl``, ``osl`` | a merge | the point the addition is measured at; not given, the point its own campaign ran at |
| ``launch``, ``tree``, ``server_args``, ``extra_env``, ``conc``, ``isl``, ``osl`` | a reading | which launch of the session, on which tree, with what added, at which point; all optional |
| ``metrics`` | a reading | which of the reading's figures are its ``total`` and its ``intvty`` |
| ``concs`` | a sweep | the concurrencies to sweep beside the campaign's own; none for the recipe's |
| ``step`` | a sweep, an accuracy check | one step of it, as the front door names them (a sweep's ``["begin"]``, ``["point", arm, conc]``, ``["stop", arm]``, ``["end"]``; a check's ``["begin"]``, ``["round", arm]``, ``["end"]``); without it the job is the whole sweep or check |
| ``limit`` | an accuracy check | how many of the task's questions each round scores; none for all |

A campaign's config is also a reading's: with nothing more said, the reading is of the launch the campaign kept,
on the tree as it stands, at the campaign's point. That is a campaign's closing reading.

A reading whose config has ``argv`` and whose session is not there yet makes the session first, without a
campaign: a reading before any campaign, of the launch a campaign there would start with. A campaign job on the
same session later carries on from it.

**What a campaign leaves:** ``result.json`` (how it ended, its session, its result in short), and under
``session_root`` two files a planner can learn from: ``session.json`` with ``lessons`` (each iteration's
``decision``, ``change``, ``reason`` and ``metric``) and ``directions.json`` with ``directions`` (the campaign's
map at its end). A campaign whose session is already there is carried on, not begun again: the front door is
given ``--resume-from`` with the session and what ``resume_argv`` adds, and nothing of ``argv``. So a later step
of a flow on the same session says in ``resume_argv`` what its own run is for.

**A campaign over several jobs.** With a hand-off time in the job's environment (``HYPERLOOM_JOB_MINUTES`` or
``HYPERLOOM_JOB_UNTIL``; ``hyperloom.frontdoor.jobs``) the campaign ends its part there, and this command exits
75 with ``handed_over`` in its result: not ended. The runner launches the job again, and that run carries the
campaign on from its session.

**What a reading leaves:** ``result.json`` with what it measured: ``total`` and ``intvty`` when both were
measured, the figures as the front door gave them, and what the reading was of.

**What a sweep and an accuracy check leave:** ``result.json`` with how it ended (``status``), the report it
wrote in the session and that report's content, and for a check its verdict (``passed``). Both read a session
whose campaign has ended, change nothing, and may be cut at the job's hand-off time as a campaign is: exit 75
with ``handed_over``, and the job launched again runs what is missing.

**A step of a sweep or of an accuracy check** is a job of its own: what one step leaves for the next is in the
session, so the steps of one sweep may be different processes, in different jobs of a scheduler. A step's
``result.json`` is the sweep's or the check's as that step left it; the last step's (``["end"]``) is its result.

**A stop.** SIGINT or SIGTERM is sent to a step's whole process group, so it stops the round in flight too. The
job of a point or of a round then cuts the sweep or the check there (an arm's server is stopped, the served tree
put back) and exits 75, as a job that handed itself over does: its point is not read, it is not ended, and the
run carried on launches it again. A round that had measured before the signal was seen keeps what it measured,
and the job exits 1.

**What a merge leaves:** ``result.json`` with how it ended, its session, and the addition's ``outcome`` as the
front door gives it, whose word is also the result's ``status``: ``kept``, ``dropped`` (not ahead of the base),
``conflict``, ``unmeasured``, ``not_integrated`` (declined before anything was merged) or ``nothing_to_add``. A
merge that ended with 0 has a session a later step can read or start from, whatever became of
the addition: with nothing kept it holds the base's tree. Cut at its job's hand-off time it exits 75, and the
same job run again takes it up. ``unsafe`` says that the served tree could not be put back (exit 4): nothing may
be served from that container.

**A job that needs another** (``_needs`` in its config: the other job's folder, which the planner of fixed steps
writes) does not run when that one did not end with 0. It leaves that job's result as its own, with ``not_run``
saying why, and exits with that job's code.

**The exit code** is the front door's: 0 finished, measured or settled, 1 failed or not, 2 refused, 3 the
session is held by another reader, 4 a merge whose served tree could not be put back, 75 handed over.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import api

#: Which figures of a reading are a point's two numbers, when the config names none.
METRICS = {"total": "output_throughput", "intvty": "p90_interactivity"}
#: The front door's exit code for work cut at its job's hand-off time: not ended.
HANDED_OVER = 75


def _read(path) -> dict[str, Any]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise SystemExit(f"{path}: a job's config is a JSON object")
    return document


def _write(path: Path, document: dict[str, Any]) -> None:
    """Whole or not at all: a job's files are read once the job has ended, and never half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def learned(run, where: Path) -> None:
    """What a campaign learned, as two files a planner reads: its lessons and its map of directions."""
    lessons = [{**row, "metric": row.get("output_throughput_per_gpu")} for row in run.lessons()]
    _write(where / "session.json", {"lessons": lessons})
    _write(where / "directions.json", {"directions": run.directions()})


def campaign_line(config: dict[str, Any], carried_on: bool) -> list[str]:
    """The arguments of ``hyperloom optimize`` a campaign's job gives the front door: those that begin its
    campaign, or with ``carried_on`` those that carry on the campaign its session holds."""
    session = [str(config["session_dir"])] if config.get("session_dir") else []
    if carried_on:
        return ["--resume-from", *session, *(str(x) for x in config.get("resume_argv") or [])]
    started = ["--start-from", str(config["start"])] if config.get("start") else []
    return [*(str(x) for x in config.get("argv") or []), *started, *(["--session-dir", *session] if session else [])]


def campaign(config: dict[str, Any], out: Path, objective: str | None = None, environ=None) -> int:
    """Run the config's campaign, or carry it on when its session is there; leave its result and what it learned."""
    there = bool(config.get("session_dir")) and api.has_session(Path(config["session_dir"]))
    run = api.campaign(campaign_line(config, carried_on=there), environ)
    if config.get("session_root"):
        learned(run, Path(config["session_root"]))
    _write(out / "result.json", {
        "exit_code": run.exit_code,
        "finished": run.finished,
        # Handed over at this job's hand-off time (exit 75): not ended, and this command run again carries it on.
        "handed_over": run.handed_over,
        "session_dir": str(run.session_dir) if run.session_dir is not None else None,
        "refused": list(run.refused),
        "result": run.result(),
        # Said, and not yet handed to the campaign: the front door takes neither so far.
        "objective": objective,
        "note": (out / "note.json").is_file(),
    })  # fmt: skip
    for line in run.refused:
        print(line, file=sys.stderr)
    return run.exit_code


def merge(config: dict[str, Any], out: Path, environ=None) -> int:
    """Add what one campaign kept onto what another kept, in a session of its own; leave how it ended."""
    for key in ("onto", "add", "session_dir"):
        if not config.get(key):
            raise SystemExit(f"a merge's config names its base, what it adds and its own session (no `{key}`)")
    start = config.get("start")
    got = api.merge(
        Path(config["onto"]),
        Path(config["add"]),
        session_dir=Path(config["session_dir"]),
        start=None if start in (None, "installed") else Path(start),
        conc=config.get("conc"),
        isl=config.get("isl"),
        osl=config.get("osl"),
        environ=environ,
    )
    outcome = got.outcome if isinstance(got.outcome, dict) else {}
    _write(out / "result.json", {
        "exit_code": got.exit_code,
        "handed_over": got.handed_over,
        # The served tree could not be put back (exit 4): nothing may be served from this container.
        "unsafe": got.unsafe,
        "session_dir": str(got.session_dir) if got.session_dir is not None else None,
        "refused": list(got.refused),
        "status": outcome.get("outcome"),
        "outcome": outcome,
    })  # fmt: skip
    for line in got.refused:
        print(line, file=sys.stderr)
    return got.exit_code


def reading(config: dict[str, Any], out: Path, current: str | None = None, environ=None) -> int:
    """Measure one round as the config says; leave what it measured."""
    if not config.get("session_dir"):
        raise SystemExit("a reading's config names the session it reads (session_dir)")
    session_dir = Path(config["session_dir"])
    if config.get("argv") and not api.has_session(session_dir):
        # A reading before any campaign: the session a campaign from this command line would run in is made, and
        # no campaign is run. A campaign started on it later is carried on from it.
        made = api.prepare([*(str(x) for x in config["argv"]), "--session-dir", str(session_dir)], environ)
        if made.session_dir is None:
            _write(out / "result.json", {"exit_code": made.exit_code, "measured": False, "refused": list(made.refused)})
            for line in made.refused:
                print(line, file=sys.stderr)
            return made.exit_code
    got = api.reading(
        session_dir,
        launch=config.get("launch") or "kept",
        tree=current or config.get("tree"),
        conc=config.get("conc"),
        isl=config.get("isl"),
        osl=config.get("osl"),
        server_args=config.get("server_args") or "",
        extra_env=config.get("extra_env"),
        environ=environ,
    )
    names = {**METRICS, **(config.get("metrics") or {})}
    result: dict[str, Any] = {
        "exit_code": got.exit_code,
        "measured": got.measured,
        "of": got.of,
        "figures": got.figures,
        "run_dir": str(got.run_dir) if got.run_dir is not None else None,
        "refused": list(got.refused),
    }
    total, intvty = got.figures.get(names["total"]), got.figures.get(names["intvty"])
    if got.measured and isinstance(total, (int, float)) and isinstance(intvty, (int, float)):
        result.update(total=total, intvty=intvty)
    _write(out / "result.json", result)
    for line in got.refused:
        print(line, file=sys.stderr)
    return got.exit_code


def _session_of(config: dict[str, Any], what: str) -> Path:
    if not config.get("session_dir"):
        raise SystemExit(f"{what}'s config names the session it reads (session_dir)")
    return Path(config["session_dir"])


def _left(out: Path, got: Any, **more: Any) -> int:
    """What a reader of a session left, as the job's result; the job's exit code. That is the reader's own, but
    for one that was cut before a part it was to read (``unread``: a stop, or the job's hand-off time): the job
    has not ended then, and exits 75 whatever cut it, so that the runner launches it again."""
    code = HANDED_OVER if getattr(got, "unread", False) else got.exit_code
    _write(out / "result.json", {
        "exit_code": got.exit_code,
        "status": got.status,
        # Not ended (the job exits 75): this command run again runs what is missing.
        "handed_over": code == HANDED_OVER,
        "report": str(got.report) if got.report is not None else None,
        "document": got.document,
        "refused": list(got.refused),
        **more,
    })  # fmt: skip
    for line in got.refused:
        print(line, file=sys.stderr)
    return code


@contextlib.contextmanager
def _stop_asked():
    """For the length of a step: SIGINT and SIGTERM are noted, and the caller's own handlers still hear them. Gives
    what the step asks between two parts of its work: the name of the signal that came, or ""."""
    seen: list[str] = []
    before: dict[int, Any] = {}

    def on(number, frame):
        seen.append(signal.Signals(number).name)
        if callable(before.get(number)):
            before[number](number, frame)

    try:
        for number in (signal.SIGINT, signal.SIGTERM):
            before[number] = signal.signal(number, on)
    except ValueError:  # not the main thread: the caller owns the signals
        pass
    try:
        yield lambda: seen[0] if seen else ""
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def sweep(config: dict[str, Any], out: Path, environ=None) -> int:
    """Sweep the config's session over concurrencies, or run the one step of a sweep the config names; leave how
    the sweep stands and its summary."""
    session_dir, concs = _session_of(config, "a sweep"), [int(c) for c in config.get("concs") or []]
    if config.get("step"):
        with _stop_asked() as asked:
            got = api.sweep_step(session_dir, config["step"], concs=concs, environ=environ, cancelled=asked)
    else:
        got = api.sweep(session_dir, concs=concs, environ=environ)
    return _left(out, got, curve=str(got.curve) if got.curve is not None else None)


def accuracy(config: dict[str, Any], out: Path, environ=None) -> int:
    """Score what the config's session kept against what it began with, or run the one step of a check the
    config names; leave how the check stands, and its verdict when it has one."""
    session_dir, limit = _session_of(config, "an accuracy check"), config.get("limit")
    if config.get("step"):
        with _stop_asked() as asked:
            got = api.accuracy_step(session_dir, config["step"], limit=limit, environ=environ, cancelled=asked)
    else:
        got = api.accuracy(session_dir, limit=limit, environ=environ)
    return _left(out, got, passed=got.passed)


def unmet(needs: Path, out: Path) -> int | None:
    """For a job that needs another: ``None`` when that one ended with 0. Else this job does not run: that one's
    result is left as this one's, and its exit code is returned."""
    try:
        code = int((needs / "rc").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        code = 1  # it has not ended, or left no code
    if code == 0:
        return None
    try:
        result = json.loads((needs / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = {}
    result = result if isinstance(result, dict) else {}
    why = f"the step it needs ({needs.name}) ended with {code}"
    _write(out / "result.json", {**result, "exit_code": result.get("exit_code", code), "not_run": why})
    print(f"not run: {why}", file=sys.stderr)
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hyperloom.workflow.job", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="kind", required=True)
    for kind in ("campaign", "reading", "sweep", "accuracy", "merge"):
        p = sub.add_parser(kind)
        p.add_argument("--config", required=True, help="the job's config, a JSON file")
        p.add_argument("--out", required=True, help="the job's folder")
        if kind == "campaign":
            p.add_argument("--objective", "--opt-objective", default=None, help="what the campaign is to raise")
        elif kind == "reading":
            p.add_argument("--current", default=None, help="the commit of the served tree to read")
    a = ap.parse_args(argv)
    config, out = _read(a.config), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    needs = config.pop("_needs", None)
    for folder in [needs] if isinstance(needs, str) else needs or []:
        code = unmet(Path(str(folder)), out)
        if code is not None:
            return code
    if a.kind == "campaign":
        return campaign(config, out, a.objective)
    if a.kind == "sweep":
        return sweep(config, out)
    if a.kind == "accuracy":
        return accuracy(config, out)
    if a.kind == "merge":
        return merge(config, out)
    return reading(config, out, a.current)


if __name__ == "__main__":
    sys.exit(main())
