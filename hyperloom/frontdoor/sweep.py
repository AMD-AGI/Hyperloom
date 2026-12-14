# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The concurrency sweep: how the launch a campaign began with and the launch it kept read at other concurrencies.

A campaign works at one concurrency. A sweep changes nothing and reads two arms at each concurrency of a ladder:
``baseline``, the launch the campaign began with on the tree it began on, and ``optimized``, the launch it kept on
the tree it kept. Each point is a reading (``reading.py``): one round of the bench that measures a campaign.

- **The ladder** is the concurrencies the caller gives, else the ones the base launch's recipe publishes
  (``point.source_concs``), each time with the campaign's own: the campaign's first, then ascending.
- **A point's launch** is the one the base launch's source publishes for its concurrency, with the arm's
  changes on top (``point.source_launches``; where it publishes none at that concurrency, the nearest higher
  one). A base whose source publishes no launch for each concurrency, as a launch file of the operator's, is
  swept with the session's own launch at every point. The summary's ``point_launches`` says which: ``source``
  or ``session``.
- **An arm's points share a server** (``reading.held_reading``): the baseline arm first, then the optimized one,
  each booted once, and once more where a point's launch is not the one before it. The server is held in a
  folder of the session from the arm's first point to its stop, and the served tree stays at the arm's commit
  for as long. With ``held=False`` every point boots a server of its own, and a concurrency's two arms are read
  one after the other, so a sweep that stops leaves pairs.
- **An AgentX session** is swept by replays: each point replays the campaign's corpus for the campaign's own
  window, on a server of its own, a concurrency's two arms one after the other. Every point sends the same
  requests, so none is read on a server another point fed. The comparison is on the figure the campaign is
  graded on, the p50 of normalized interactivity; a fixed workload's is on the output throughput.
- **A sweep that has nothing to compare is skipped,** with a reason: the campaign kept no change
  (``no_optimization``), there is no concurrency to sweep (``no_sweep_points``), or the campaign kept a source
  change and its tree is not here (``kept_tree_not_here``). In another container than the campaign's the served
  tree is as installed, and the sweep has the campaign's tree laid in first (``jobs.lay_in``); the kept tree is
  not here when that is refused, and the summary's ``skip_detail`` says why. It is not here either where another
  campaign has run on the served tree since this session's (``jobs.not_the_kept_tree``), whatever was kept.
- **A campaign that still runs is not swept:** the sweep is refused until it has ended or handed over.
- **What it leaves** in ``<session>/reports/``, written again after every point: ``conc_sweep_summary.json`` (a
  header, each arm's points, a comparison a concurrency, a summary) and ``conc_sweep_raw.csv`` (a row a point).
  The keys and their meaning are Hyperloom 1.x's (schema 2.1): a point's ``output_throughput`` is the whole
  server's. A point that did not measure is a ``failed`` row, and the sweep goes on. At its end the sweep draws
  ``conc_sweep_curve.png`` (``sweep_plot.py``), where matplotlib is installed.
- **A sweep that was cut is carried on.** A later sweep of the same session keeps the points that measured, as long
  as each arm's launch and tree are the ones it had, and measures the rest. A summary of another schema is set
  aside, and so is one with points when the sweep is skipped.
- **One sweep a session at a time:** a second one is refused while the first holds the session's sweep lock.
- **A stop.** SIGINT or SIGTERM cancels the sweep between two points; what was measured stays. A signal sent
  to the whole process group stops the round in flight too: such a point leaves no row, so that a later sweep,
  or the same run carried on, reads it. With a hand-off time
  in the environment (``jobs.py``), a point that would not end before it is not started, and the sweep ends as
  handed over: the same call in the next job carries it on. A point is taken to last as long as the longest so
  far, and a replay never less than its window. A sweep that is cut holds no server and leaves the served tree
  as it found it.
- **A sweep is steps,** and what one step leaves for the next is in the session: ``begin`` (which arms can be
  read here, a skip, the summary begun with the points an earlier sweep left), ``point`` (one arm at one
  concurrency), ``arm_stop`` (an arm's server stopped and the tree put back) and ``end`` (the status, the
  curve). ``steps`` lists them for a session in the order they run. ``sweep`` runs them in one process; each is
  also a call of its own, for a caller that runs every step as a job (``hyperloom/workflow``).
"""

from __future__ import annotations

import csv
import fcntl
import io
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, agentx, engine, jobs, session
from hyperloom.frontdoor import launch as launches
from hyperloom.frontdoor import reading as readings
from hyperloom.frontdoor import sweep_plot

SCHEMA = "2.1"
REPORTS, SUMMARY, RAW, LOCK = "reports", "conc_sweep_summary.json", "conc_sweep_raw.csv", "conc_sweep.lock"
CURVE = "conc_sweep_curve.png"
BASELINE, OPTIMIZED = "baseline", "optimized"
ARMS = (BASELINE, OPTIMIZED)
IN_PROGRESS, SUCCEEDED, PARTIAL, FAILED, CANCELLED, SKIPPED = (
    "in_progress", "succeeded", "partial", "failed", "cancelled", "skipped",
)  # fmt: skip
#: The statuses a sweep may end on and have nothing left to do.
SETTLED = (SUCCEEDED, PARTIAL, SKIPPED)
#: What ``Sweep.exit_code`` says: 0 settled, 1 not, 2 refused, 3 another sweep holds the session, 75 handed over.
DONE, NOT_SETTLED, REFUSED, HELD, HANDED_OVER = 0, 1, engine.INVALID, engine.HELD, engine.HANDED_OVER
#: The metric the comparison is made on: a fixed-length campaign is graded on its output throughput.
METRIC = "output_throughput"
CSV_COLUMNS = (
    "arm", "conc", "status", "output_throughput", "request_throughput", "total_token_throughput", "input_throughput",
    "e2e_norm_intvty_p90", "tpot_p90_ms", "ttft_mean_ms", "e2el_mean_ms", "duration_seconds", "completed_requests",
    "error_class", "error", "e2e_norm_intvty_p50",
)  # fmt: skip


@dataclass(frozen=True)
class Sweep:
    """How a sweep ended. ``status`` is the summary's; ``document`` is the summary as written."""

    exit_code: int
    status: str = ""
    #: The summary file; ``None`` when the sweep was refused before it wrote one.
    report: Path | None = None
    document: dict[str, Any] = field(default_factory=dict)
    refused: tuple[str, ...] = ()
    #: The curve's file; ``None`` when none was drawn: no point to draw, or no matplotlib here.
    curve: Path | None = None
    #: The sweep was cut before a point it was to read, and that point is not read: a stop that came before the
    #: point or stopped its round, or the job's hand-off time. A caller that runs each step as a job runs that
    #: step again when the run is carried on.
    unread: bool = False


def ladder(conc: int, concs: Sequence[int]) -> list[int]:
    """The sweep's concurrencies: the campaign's own first, then the others ascending."""
    return [conc, *sorted({int(c) for c in concs} - {conc})]


def _json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def _git(tree: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else ""


def _head(tree: Path) -> str:
    """The commit the served tree is at; "" for a tree that is in no repository."""
    return _git(tree, "rev-parse", "--verify", "--quiet", "HEAD")


def _first(tree: Path, began_on: str) -> str:
    """The commit the session began on, as a reading finds it: the one its manifest names when this repository has
    it, else the repository's root (a tree the front door made a repository of here)."""
    known = _git(tree, "rev-parse", "--verify", "--quiet", f"{began_on}^{{commit}}") if began_on else ""
    return known or (_git(tree, "rev-list", "--max-parents=0", "HEAD").split() or [""])[-1]


def _points(held: Mapping[str, Any], given: Sequence[int]) -> tuple[list[int], str]:
    """The ladder and where it is from: the caller's (``operator``), else the recipe's (``inferencex``)."""
    conc = int(held["campaign"]["conc"])
    if given:
        if any(not isinstance(c, int) or isinstance(c, bool) or c < 1 for c in given):
            raise Refused(f"a sweep's concurrencies are whole numbers of 1 or more, not {list(given)!r}")
        return ladder(conc, given), "operator"
    point = held["base_launch"].get("point")
    published = point.get("source_concs") if isinstance(point, dict) else None
    if isinstance(published, list) and published:
        return ladder(conc, [int(c) for c in published]), "inferencex"
    return [], ""


def _arms(held: Mapping[str, Any], served: Path, environ: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """What each arm is of, in 1.x's words: what the optimized launch adds to the start launch and takes from it,
    and the kept tree's commit as its overlay. A later sweep keeps an arm's points only when this is unchanged."""
    _, kept = readings.layers(held, readings.KEPT, environ)
    controls = {
        name: value
        for name, value in (("remove_args", kept["args"]["remove"]), ("unset_envs", kept["env"]["unset"]))
        if value
    }
    head = _head(served)
    began_on = _first(served, str(held["manifest"].get("tree_commit") or "")) if head else ""
    return {
        BASELINE: {"extra_server_args": "", "extra_envs": {}, "overlay": "", "controls": {}},
        OPTIMIZED: {
            "extra_server_args": launches.join_words(kept["args"]["add"]),
            "extra_envs": dict(kept["env"]["set"]),
            "overlay": head if head and head != began_on else "",
            "controls": controls,
        },
    }


def arms_here(
    session_dir: Path, held: Mapping[str, Any], environ: Mapping[str, str], say: Callable[[str], None]
) -> tuple[dict[str, dict[str, Any]], str, tuple[str, ...]]:
    """The session's two arms as they can be read here: what each is of, and, when they cannot be read, why (a
    reason and its detail; "" when they can): the campaign kept no change (``no_optimization``), or the tree it
    kept is not here (``kept_tree_not_here``). Where the served tree is as installed, the campaign's tree is
    laid in first. Refuses a served tree that is not here, and a campaign that still runs."""
    served = Path(str(held["manifest"].get("workspace_root") or ""))
    if not served.is_dir():
        raise Refused(f"the session's served tree, {served}, is not here")
    if jobs.state(session_dir / session.ENGINE_DIR) == jobs.RUNNING:
        raise Refused("this session's campaign still runs: what it kept is read once it has ended or handed over")
    kept_tree_here, not_laid, another_s = True, (), ""
    if readings.as_installed(served):  # the campaign ran in another container, and its tree is laid in first
        try:
            kept_tree_here = jobs.lay_in(session_dir, environ, say) != jobs.AS_INSTALLED
        except Refused as refused:
            kept_tree_here, not_laid = False, tuple(refused.lines)
    else:  # a repository: this session's while no other campaign has run on the tree since
        another_s = jobs.not_the_kept_tree(session_dir, served)
    arms = _arms(held, served, environ)
    if not _kept_a_change(arms):
        return arms, "no_optimization", ()
    landed = session_dir / "patches" / "landed.patch"
    if another_s:
        return arms, "kept_tree_not_here", (another_s,)
    if landed.is_file() and landed.stat().st_size and not kept_tree_here:
        return arms, "kept_tree_not_here", not_laid
    return arms, "", ()


def _kept_a_change(arms: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether the campaign kept anything: whether the optimized arm differs from the baseline at all, in its
    launch or in its tree."""
    return arms[OPTIMIZED] != arms[BASELINE]


def _row(arm: str, conc: int, got: readings.Reading) -> dict[str, Any]:
    """One point, with 1.x's keys. The throughputs are the whole server's."""
    figures = got.figures if got.measured else {}
    output, total = figures.get("output_throughput_total"), figures.get("total_token_throughput")
    both = isinstance(output, (int, float)) and isinstance(total, (int, float))
    why = None
    if not got.measured:
        why = "; ".join(got.refused) or readings.brief(got.figures.get("status")) or "the reading did not measure"
    return {
        "arm": arm,
        "conc": conc,
        "status": SUCCEEDED if got.measured else FAILED,
        "output_throughput": output,
        "request_throughput": figures.get("request_throughput"),
        "total_token_throughput": total,
        "input_throughput": total - output if both else None,
        "e2e_norm_intvty_p50": figures.get("e2e_norm_intvty_p50"),
        "e2e_norm_intvty_p90": figures.get("e2e_norm_intvty_p90"),
        "tpot_p90_ms": figures.get("tpot_p90_ms"),
        "ttft_mean_ms": figures.get("ttft_mean_ms"),
        "e2el_mean_ms": figures.get("e2el_mean_ms"),
        "duration_seconds": figures.get("duration_seconds"),
        "completed_requests": figures.get("completed_requests"),
        "error": why,
        "error_class": None if got.measured else ("refused" if got.refused else "not_measured"),
        "killed_overtime": False,
        "estimated_output_throughput": None,
        "workspace": str(got.run_dir) if got.run_dir is not None else None,
        "report_path": str(got.run_dir / "bench.json") if got.run_dir is not None else None,
    }


def _comparison(document: Mapping[str, Any], metric: str = METRIC) -> list[dict[str, Any]]:
    """A row for each concurrency either arm has a point at: the two values of ``metric`` and the optimized over
    the baseline."""
    by = {arm: {p["conc"]: p for p in document[arm]["points"]} for arm in ARMS}
    out = []
    for conc in document["concs"]:
        base, best = by[BASELINE].get(conc), by[OPTIMIZED].get(conc)
        if base is None and best is None:
            continue
        b = base.get(metric) if base and base["status"] == SUCCEEDED else None
        o = best.get(metric) if best and best["status"] == SUCCEEDED else None
        speedup = o / b if b and o else None
        out.append({
            "conc": conc, "baseline_value": b, "optimized_value": o,
            "speedup": speedup, "delta_pct": (speedup - 1.0) * 100.0 if speedup is not None else None,
            "baseline_status": base["status"] if base else None, "optimized_status": best["status"] if best else None,
            "baseline_guard": None, "optimized_guard": None, "guard_holds": None,
        })  # fmt: skip
    return out


def _summary(comparison: Sequence[Mapping[str, Any]], metric: str = METRIC) -> dict[str, Any]:
    pairs = [row for row in comparison if row["speedup"] is not None]
    failed = [
        row for row in comparison if row["speedup"] is None and row["baseline_status"] and row["optimized_status"]
    ]
    best = max(pairs, key=lambda row: row["speedup"], default=None)
    return {
        "metric": metric,
        "guard_axis": "",
        "successful_pairs": len(pairs),
        "failed_pairs": len(failed),
        "best_conc": best["conc"] if best else None,
        "best_speedup": best["speedup"] if best else None,
        "best_conc_guard_holds": None,
        "median_speedup": statistics.median(row["speedup"] for row in pairs) if pairs else None,
        "mean_speedup": statistics.fmean(row["speedup"] for row in pairs) if pairs else None,
    }


def _header(session_dir: Path, held: Mapping[str, Any]) -> dict[str, Any]:
    campaign, manifest, base = held["campaign"], held["manifest"], held["base_launch"]
    source = base.get("source") if isinstance(base.get("source"), dict) else {}
    topology = base.get("topology") if isinstance(base.get("topology"), dict) else {}
    tp = int(campaign.get("tp") or 1)
    of_agentx = campaign.get("workload") == agentx.AGENTX
    return {
        "schema_version": SCHEMA,
        "producer": "hyperloom-frontdoor",
        "session_id": manifest.get("session_id") or session_dir.name,
        "benchmark_mode": "agentx" if of_agentx else "synthetic",
        "framework": campaign.get("framework"),
        "precision": (manifest.get("recorded") or {}).get("precision"),
        "gpu_type": campaign.get("gpu_type") or manifest.get("gpu_type"),
        "gpu_count": tp,
        "isl": None if of_agentx else campaign.get("isl"),  # a replay has no sequence shape
        "osl": None if of_agentx else campaign.get("osl"),
        "tp": tp,
        "ep": topology.get("ep") or 1,
        "base_image": None,
        # Where a point takes its launch from: the source's own at each concurrency, or the session's at every one.
        "point_launches": readings.point_launches(base),
        "recipe": {key: source.get(key) for key in ("kind", "repo", "commit", "entry", "locator")},
    }


def _csv(document: Mapping[str, Any]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for arm in ARMS:
        for point in document[arm]["points"]:
            writer.writerow({key: "" if point.get(key) is None else point[key] for key in CSV_COLUMNS})
    return out.getvalue()


def _write(reports: Path, document: dict[str, Any]) -> None:
    """The summary, whole or not at all, and the CSV when the sweep has arms' points."""
    document.update(
        host=socket.gethostname(), pid=os.getpid(), updated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    reports.mkdir(parents=True, exist_ok=True)
    scratch = reports / f"{SUMMARY}.{os.getpid()}.tmp"
    scratch.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    os.replace(scratch, reports / SUMMARY)
    if "concs" in document:
        (reports / RAW).write_text(_csv(document), encoding="utf-8")


def _curve(reports: Path, document: Mapping[str, Any], model: str) -> Path | None:
    """Draw the curve of the points the summary holds, in place of an earlier one; ``None`` when none is drawn."""
    (reports / CURVE).unlink(missing_ok=True)  # an earlier sweep's curve is not this summary's
    options = sweep_plot.Options(
        # A model given as a path is named by its folder.
        model_label=Path(model).name if "/" in model else model,
        gpu_label=str(document.get("gpu_type") or ""), tp=int(document.get("tp") or 1),
        isl=int(document.get("isl") or 0), osl=int(document.get("osl") or 0),
    )  # fmt: skip
    drawn = sweep_plot.render(document, reports / CURVE, options)
    _say(f"the curve is {drawn}" if drawn else "no curve is drawn: no point to draw, or no matplotlib here")
    return drawn


def _set_aside(reports: Path, earlier: Mapping[str, Any]) -> None:
    """An earlier summary that a new one must not overwrite: kept under its schema's name."""
    version = str(earlier.get("schema_version") or "unknown")
    os.replace(reports / SUMMARY, reports / f"conc_sweep_summary.{version}.json")


def _carried(
    earlier: Mapping[str, Any], arms: Mapping[str, Mapping[str, Any]], concs: Sequence[int]
) -> dict[str, list]:
    """The points an earlier sweep measured that this one need not measure again: those of an arm whose launch and
    tree are unchanged, at a concurrency that is still a point."""
    out: dict[str, list] = {arm: [] for arm in ARMS}
    for arm in ARMS:
        was = earlier.get(arm) if isinstance(earlier.get(arm), dict) else {}
        if {key: was.get(key) for key in arms[arm]} != dict(arms[arm]):
            continue
        out[arm] = [p for p in was.get("points") or [] if p.get("status") == SUCCEEDED and p.get("conc") in concs]
    return out


def hand_off(environ: Mapping[str, str], now: float) -> float | None:
    """This job's hand-off time as epoch seconds; ``None`` when the environment names none."""
    given = jobs.flags(environ, now)
    if "--until" not in given:
        return None
    value = given[given.index("--until") + 1]
    try:
        return float(value)
    except ValueError:
        at = jobs._epoch(value)  # the same reading of a time the engine is given
        if at is None:
            raise Refused(f"${jobs.ENV_UNTIL}={value} is not a time") from None
        return at


def _say(line: str) -> None:
    print(f"[hyperloom] sweep: {line}", flush=True)


def _arm_folder(session_dir: Path, arm: str) -> Path:
    """Where an arm's server is held, from the arm's first point to its stop."""
    launch = readings.START if arm == BASELINE else readings.KEPT
    return session_dir / readings.READINGS_DIR / f"sweep-{launch}-held-{arm}"


def release_held(session_dir: Path, environ: Mapping[str, str]) -> None:
    """Nothing of a sweep stays held: each arm's server is stopped, and the served tree is as it was. Nothing to
    do where no sweep left a hold; what reads the session's arms off the served tree calls it first."""
    for arm in ARMS:
        readings.release(_arm_folder(session_dir, arm), environ)


def _order(concs: Sequence[int], one_server: bool) -> list[tuple]:
    """A sweep's points in the order they are read, and where an arm's server is stopped."""
    if not concs:
        return []
    if one_server:  # an arm's points together, on one server, which is stopped after them
        return [step for arm in ARMS for step in (*(("point", arm, conc) for conc in concs), ("stop", arm))]
    # a concurrency's two arms one after the other, each point on a server of its own
    return [("point", arm, conc) for conc in concs for arm in ARMS]


def _one_server(held: Mapping[str, Any], asked: bool) -> bool:
    """Whether an arm's points share a server. Every point of a replay sends the same requests, so none is read on
    a server another point fed."""
    return asked and held["campaign"].get("workload") != agentx.AGENTX


def steps(session_dir: Path | str, concs: Sequence[int] = (), *, held: bool = True) -> list[tuple]:
    """The steps of a sweep of this session, in the order they run: ``("begin",)``, a ``("point", arm, conc)`` for
    every point of the ladder, a ``("stop", arm)`` after the points of an arm that holds a server, ``("end",)``.
    The list is of the session's records alone, so it is the same at every call. Raises ``Refused`` for what is no
    session, and for concurrencies that are none."""
    records = readings.records(Path(session_dir))
    ladder_, _ = _points(records, list(concs))
    return [("begin",), *_order(ladder_, _one_server(records, held)), ("end",)]


def _locked(session_dir: Path, run: Callable[[], Sweep]) -> Sweep:
    """``run`` while this process holds the session's sweep lock. Never raises for what ``run`` refuses."""
    reports = session_dir / REPORTS
    reports.mkdir(parents=True, exist_ok=True)
    with open(reports / LOCK, "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return Sweep(exit_code=HELD, refused=(f"another sweep holds {session_dir} (the lock is {reports / LOCK})",))
        try:
            return run()
        except Refused as refused:
            return Sweep(exit_code=REFUSED, refused=tuple(refused.lines))


def _records(session_dir: Path, environ: Mapping[str, str]) -> tuple[dict[str, Any], float | None] | Sweep:
    """The session's records and this job's hand-off time; the refusal, for what cannot be swept at all."""
    try:
        return readings.records(session_dir), hand_off(environ, time.time())
    except Refused as refused:
        return Sweep(exit_code=REFUSED, refused=tuple(refused.lines))


def sweep(
    session_dir: Path | str,
    *,
    concs: Sequence[int] = (),
    environ: Mapping[str, str] | None = None,
    held: bool = True,
    read: Callable[..., readings.Reading] | None = None,
) -> Sweep:
    """Sweep the session's two arms over its ladder, and leave the summary. Never raises for a refused sweep.

    ``concs`` are the concurrencies to sweep beside the campaign's own; without them the recipe's are taken.
    ``held``: an arm's points share one server. ``read`` stands for ``reading.reading`` when given, and then
    every point is read by it, on its own: it is called with ``launch``, ``conc``, ``environ`` and
    ``point_launch``.

    Every step of the sweep runs in this process, in the order ``steps`` gives them.
    """
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    found = _records(session_dir, environ)
    if isinstance(found, Sweep):
        return found
    records, until = found
    one_server = _one_server(records, held and read is None)
    return _locked(
        session_dir,
        lambda: _swept(session_dir, records, list(concs), until, environ, read or readings.reading, one_server),
    )


def begin(session_dir: Path | str, *, concs: Sequence[int] = (), environ: Mapping[str, str] | None = None) -> Sweep:
    """A sweep's first step: which arms can be read here, and the summary begun with the points an earlier sweep
    of the same arms left. ``status`` is ``in_progress``, or ``skipped`` for a sweep that has nothing to compare,
    and then its other steps do nothing. Never raises for a refused sweep."""
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    found = _records(session_dir, environ)
    if isinstance(found, Sweep):
        return found
    return _locked(session_dir, lambda: _begun(session_dir, found[0], list(concs), environ))


def point(
    session_dir: Path | str,
    arm: str,
    conc: int,
    *,
    environ: Mapping[str, str] | None = None,
    held: bool = True,
    cancelled: Callable[[], str] | None = None,
) -> Sweep:
    """One point of a sweep that ``begin`` began: the arm read at the concurrency, and its row in the summary.

    ``exit_code`` is 0 when the sweep goes on: the point was read (measured or not: a point that did not measure is
    a failed row), the summary held it already, or the sweep is skipped. It is 75 for a point that would not end
    before the job's hand-off time, and 1 when ``cancelled`` named a reason (a signal's name) before the point or
    while it was read: the sweep is then cut, with nothing held. ``unread`` says whether the point is still to
    be read: it is after a hand-off, after a stop that came before the point, and after one that stopped its
    round; a point that measured before the stop was seen has its row. ``held`` is ``sweep``'s.
    """
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    found = _records(session_dir, environ)
    if isinstance(found, Sweep):
        return found
    records, until = found
    return _locked(
        session_dir,
        lambda: _measured(
            session_dir, records, arm, conc, environ=environ, read=readings.reading,
            one_server=_one_server(records, held), until=until, cancelled=cancelled or (lambda: ""),
        ),
    )  # fmt: skip


def arm_stop(session_dir: Path | str, arm: str, *, environ: Mapping[str, str] | None = None) -> Sweep:
    """After an arm's points: its server is stopped and the served tree put back. Nothing to do for an arm that
    holds none."""
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    found = _records(session_dir, environ)
    if isinstance(found, Sweep):
        return found
    return _locked(session_dir, lambda: _stopped(session_dir, arm, environ))


def end(session_dir: Path | str, *, environ: Mapping[str, str] | None = None) -> Sweep:
    """A sweep's last step: its status from the points the summary holds, and the curve. What ``sweep`` returns."""
    environ = os.environ if environ is None else environ
    session_dir = Path(session_dir)
    found = _records(session_dir, environ)
    if isinstance(found, Sweep):
        return found
    return _locked(session_dir, lambda: _ended(session_dir, found[0], environ))


def step(
    session_dir: Path | str,
    which: Sequence[Any],
    *,
    concs: Sequence[int] = (),
    environ: Mapping[str, str] | None = None,
    cancelled: Callable[[], str] | None = None,
) -> Sweep:
    """One step of a sweep, as ``steps`` names it: ``("begin",)`` with the sweep's ``concs``, ``("point", arm,
    conc)`` with ``cancelled``, ``("stop", arm)`` or ``("end",)``. For a caller that runs each step as a job."""
    which = list(which)
    if which == ["begin"]:
        return begin(session_dir, concs=concs, environ=environ)
    if len(which) == 3 and which[0] == "point" and isinstance(which[2], int) and not isinstance(which[2], bool):
        return point(session_dir, str(which[1]), which[2], environ=environ, cancelled=cancelled)
    if len(which) == 2 and which[0] == "stop":
        return arm_stop(session_dir, str(which[1]), environ=environ)
    if which == ["end"]:
        return end(session_dir, environ=environ)
    return Sweep(exit_code=REFUSED, refused=(f"{which!r} is no step of a sweep",))


def _skipped(
    session_dir: Path, header: dict[str, Any], reason: str, arms: Mapping[str, Mapping[str, Any]] | None,
    detail: Sequence[str] = (),
) -> Sweep:  # fmt: skip
    reports = session_dir / REPORTS
    earlier = _json(reports / SUMMARY)
    if any((earlier.get(arm) or {}).get("points") for arm in ARMS if isinstance(earlier.get(arm), dict)):
        _set_aside(reports, earlier)
    empty = {"extra_server_args": "", "extra_envs": {}, "overlay": "", "controls": {}}
    document = {
        **header,
        "status": SKIPPED,
        "skip_reason": reason,
        **({"skip_detail": "; ".join(detail)} if detail else {}),
        **{arm: {**(arms[arm] if arms else empty), "points": []} for arm in ARMS},
        "summary": {},
    }
    _write(reports, document)
    _say(f"skipped ({reason})" + (f": {'; '.join(detail)}" if detail else ""))
    return Sweep(exit_code=DONE, status=SKIPPED, report=reports / SUMMARY, document=document)


def _metric(held: Mapping[str, Any]) -> str:
    return agentx.GRADED_ON if held["campaign"].get("workload") == agentx.AGENTX else METRIC


def _begun(session_dir: Path, held: Mapping[str, Any], given: Sequence[int], environ: Mapping[str, str]) -> Sweep:
    reports = session_dir / REPORTS
    header = _header(session_dir, held)
    # What a sweep that was killed left held: the arms are read off the served tree as it stands.
    release_held(session_dir, environ)
    arms, why_not, detail = arms_here(session_dir, held, environ, _say)
    if why_not:
        return _skipped(session_dir, header, why_not, arms, detail)
    concs, source = _points(held, given)
    if not concs:
        return _skipped(session_dir, header, "no_sweep_points", arms)

    earlier = _json(reports / SUMMARY)
    carried: dict[str, list] = {arm: [] for arm in ARMS}
    if earlier:
        if earlier.get("schema_version") != SCHEMA:
            _set_aside(reports, earlier)
        elif earlier.get("status") != SKIPPED and earlier.get("point_launches") == header["point_launches"]:
            carried = _carried(earlier, arms, concs)
    document: dict[str, Any] = {
        **header,
        "status": IN_PROGRESS,
        "concs": concs,
        "concs_source": source,
        **{arm: {**arms[arm], "points": sorted(carried[arm], key=lambda p: concs.index(p["conc"]))} for arm in ARMS},
        "comparison": [],
        "summary": {},
        "workspace": str(session_dir / readings.READINGS_DIR),
        "estimated_sec": None,
        "elapsed_sec": 0.0,
        "cancel_reason": "",
    }
    metric = _metric(held)
    document["comparison"] = _comparison(document, metric)
    document["summary"] = _summary(document["comparison"], metric)
    _write(reports, document)
    kept = sum(len(points) for points in carried.values())
    _say(f"{len(ARMS) * len(concs) - kept} point(s) to measure at {concs} (from {source}), {kept} carried")
    return Sweep(exit_code=DONE, status=IN_PROGRESS, report=reports / SUMMARY, document=document)


def _begun_summary(session_dir: Path) -> dict[str, Any]:
    """The summary of a sweep that was begun and is not settled; refuses where there is none."""
    document = _json(session_dir / REPORTS / SUMMARY)
    if document.get("schema_version") != SCHEMA or document.get("status") not in (IN_PROGRESS, CANCELLED, SKIPPED):
        raise Refused(
            f"the sweep of {session_dir} is not begun: its first step leaves the summary the others go on from"
        )
    return document


def _closed(
    session_dir: Path, held: Mapping[str, Any], document: dict[str, Any], code: int | None = None,
    unread: bool = False,
) -> Sweep:  # fmt: skip
    """The summary as a sweep leaves it when it stops: written, said, and drawn."""
    reports = session_dir / REPORTS
    _write(reports, document)
    pairs, total = document["summary"]["successful_pairs"], len(document["concs"])
    _say(f"{document['status']}: {pairs} of {total} concurrencies have both arms; {reports / SUMMARY}")
    curve = _curve(reports, document, str(held["campaign"].get("model") or ""))
    if code is None:
        code = DONE if document["status"] in SETTLED else NOT_SETTLED
    return Sweep(
        exit_code=code, status=document["status"], report=reports / SUMMARY, document=document, curve=curve,
        unread=unread,
    )  # fmt: skip


def _cut(
    session_dir: Path, held: Mapping[str, Any], document: dict[str, Any], reason: str, code: int,
    environ: Mapping[str, str], unread: bool = True,
) -> Sweep:  # fmt: skip
    """A sweep that stops before its last point: nothing stays held, and what was measured stays in the summary.
    ``unread``: the point the sweep was at is not read."""
    release_held(session_dir, environ)
    document["status"], document["cancel_reason"] = CANCELLED, reason
    return _closed(session_dir, held, document, code, unread)


def _measured(
    session_dir: Path,
    held: Mapping[str, Any],
    arm: str,
    conc: int,
    *,
    environ: Mapping[str, str],
    read: Callable[..., readings.Reading],
    one_server: bool,
    until: float | None,
    cancelled: Callable[[], str],
) -> Sweep:
    reports = session_dir / REPORTS
    document = _begun_summary(session_dir)
    if document["status"] == SKIPPED:
        return Sweep(exit_code=DONE, status=SKIPPED, report=reports / SUMMARY, document=document)
    concs = document["concs"]
    if arm not in ARMS or conc not in concs:
        raise Refused(f"{arm} at C{conc} is no point of the sweep of {session_dir}: its arms are read at {concs}")
    if jobs.state(session_dir / session.ENGINE_DIR) == jobs.RUNNING:
        raise Refused("this session's campaign still runs: what it kept is read once it has ended or handed over")
    if any(p["conc"] == conc for p in document[arm]["points"]):  # an earlier sweep's, or read before a cut
        return Sweep(exit_code=DONE, status=document["status"], report=reports / SUMMARY, document=document)
    campaign = held["campaign"]
    of_agentx = campaign.get("workload") == agentx.AGENTX
    metric = _metric(held)
    # What a point lasts at the least, before one has been measured: a replay runs for the campaign's window.
    least = float(campaign.get("duration_sec") or agentx.DEFAULT_DURATION_SEC) if of_agentx else 0.0
    left = sum(1 for a in ARMS for c in concs if all(p["conc"] != c for p in document[a]["points"]))
    # A point is taken to last as long as the longest so far, which the summary's estimate holds for each point left.
    each = max(float(document.get("estimated_sec") or 0.0) / left, least)
    why = cancelled()
    if why:
        return _cut(session_dir, held, document, why, NOT_SETTLED, environ)
    if until is not None and time.time() + each > until:
        return _cut(session_dir, held, document, "the job's hand-off time", HANDED_OVER, environ)
    launch = readings.START if arm == BASELINE else readings.KEPT
    moved = document["point_launches"]
    started = time.time()
    if one_server:
        got = readings.held_reading(
            session_dir, _arm_folder(session_dir, arm), launch=launch, conc=conc, environ=environ, point_launch=moved
        )
    else:
        got = read(session_dir, launch=launch, conc=conc, environ=environ, point_launch=moved)
    took = time.time() - started
    why = cancelled()
    if why and not got.measured:
        # The signal went to the round too, and stopped it: the point is not read, and it is no failed row.
        _say(f"{arm} at C{conc}: its round was stopped ({why}); the point is not read")
        return _cut(session_dir, held, document, why, NOT_SETTLED, environ)
    points = [*document[arm]["points"], _row(arm, conc, got)]
    document[arm]["points"] = sorted(points, key=lambda p: concs.index(p["conc"]))
    document["status"], document["cancel_reason"] = IN_PROGRESS, ""
    document["comparison"] = _comparison(document, metric)
    document["summary"] = _summary(document["comparison"], metric)
    document["elapsed_sec"] = round(float(document.get("elapsed_sec") or 0.0) + took, 1)
    document["estimated_sec"] = round(max(each, took) * (left - 1))
    _write(reports, document)
    total = len(ARMS) * len(concs)
    _say(f"{arm} at C{conc}: {'measured' if got.measured else 'not measured'} ({total - left + 1} of {total})")
    if why:  # the point was read before the stop was seen: it stays, and the sweep is cut after it
        return _cut(session_dir, held, document, why, NOT_SETTLED, environ, unread=False)
    return Sweep(exit_code=DONE, status=IN_PROGRESS, report=reports / SUMMARY, document=document)


def _stopped(session_dir: Path, arm: str, environ: Mapping[str, str]) -> Sweep:
    if arm not in ARMS:
        raise Refused(f"a sweep's arms are {' and '.join(ARMS)}, not {arm!r}")
    readings.release(_arm_folder(session_dir, arm), environ)
    document = _json(session_dir / REPORTS / SUMMARY)
    return Sweep(
        exit_code=DONE, status=str(document.get("status") or ""), report=session_dir / REPORTS / SUMMARY,
        document=document,
    )  # fmt: skip


def _ended(session_dir: Path, held: Mapping[str, Any], environ: Mapping[str, str]) -> Sweep:
    document = _begun_summary(session_dir)
    if document["status"] == SKIPPED:
        return Sweep(exit_code=DONE, status=SKIPPED, report=session_dir / REPORTS / SUMMARY, document=document)
    release_held(session_dir, environ)
    pairs, total = document["summary"]["successful_pairs"], len(document["concs"])
    document["status"] = SUCCEEDED if pairs == total else PARTIAL if pairs else FAILED
    document["cancel_reason"] = ""
    return _closed(session_dir, held, document)


def _swept(
    session_dir: Path,
    held: Mapping[str, Any],
    given: Sequence[int],
    until: float | None,
    environ: Mapping[str, str],
    read: Callable[..., readings.Reading],
    one_server: bool = False,
) -> Sweep:
    """Every step of a sweep in this process, in their order."""
    got = _begun(session_dir, held, given, environ)
    if got.status == SKIPPED:
        return got
    cancel: list[str] = []

    def on_signal(number, _frame):
        cancel.append(signal.Signals(number).name)

    before = {}
    try:
        before = {number: signal.signal(number, on_signal) for number in (signal.SIGINT, signal.SIGTERM)}
    except ValueError:  # not the main thread: the caller owns the signals
        pass
    try:
        for step in _order(got.document["concs"], one_server):
            if step[0] == "stop":
                _stopped(session_dir, step[1], environ)
                continue
            got = _measured(
                session_dir, held, step[1], step[2], environ=environ, read=read, one_server=one_server,
                until=until, cancelled=lambda: cancel[0] if cancel else "",
            )  # fmt: skip
            if got.exit_code != DONE:  # cut: cancelled, or handed over
                return got
        return _ended(session_dir, held, environ)
    finally:
        release_held(session_dir, environ)  # no server outlives the call, whatever ended it
        for number, handler in before.items():
            signal.signal(number, handler)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="hyperloom conc-sweep",
        description="Sweep the launch a finished campaign began with and the one it kept over concurrencies, or "
        "carry on a sweep that was cut. The summary goes into the session's reports.",
        epilog="Exit codes: 0 the sweep is settled (succeeded, partial or skipped); 1 it is not (failed or "
        "cancelled); 2 refused; 3 another sweep or check holds the session; 4 another call drives the same run; "
        "75 handed over at the job's hand-off time.",
    )
    parser.add_argument("session_dir", type=Path, metavar="SESSION", help="The session of a campaign that has ended")
    parser.add_argument(
        "--conc-sweep-concs", default="", metavar="C1,C2,...",
        help="Concurrencies to sweep beside the campaign's own; without it, the ones the base launch's recipe publishes",
    )  # fmt: skip
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        concs = [int(word) for word in args.conc_sweep_concs.split(",") if word.strip()]
    except ValueError:
        print(f"--conc-sweep-concs {args.conc_sweep_concs}: whole numbers, separated by commas", file=sys.stderr)
        return REFUSED
    # The sweep runs as steps of the flow that follows a campaign (``hyperloom/workflow/after.py``), a job a
    # point: the session keeps the run's record, and the same command carries on a run that was cut. The last
    # step, ``sweep``, leaves the sweep's result.
    from hyperloom.workflow import after

    followed = after.after(args.session_dir, after.steps_of(args.session_dir, sweep=True, concs=concs))
    for line in followed.refused:
        print(line, file=sys.stderr)
    left = followed.steps.get("sweep") or {}
    if followed.exit_code != after.DONE:
        return followed.exit_code
    code = followed.code_of("sweep")
    if left.get("report"):
        # The reports again, with the sweep in them, as after a campaign's own sweep. What the sweep found stands
        # whatever their writing does.
        try:
            from hyperloom.frontdoor import deliver

            deliver.write(Path(args.session_dir))
        except Exception as error:  # noqa: BLE001
            _say(f"the session's reports were not written again ({type(error).__name__}: {error})")
    return NOT_SETTLED if code is None else code


__all__ = [
    "ARMS",
    "BASELINE",
    "OPTIMIZED",
    "SCHEMA",
    "SETTLED",
    "Sweep",
    "arm_stop",
    "begin",
    "end",
    "ladder",
    "main",
    "point",
    "release_held",
    "step",
    "steps",
    "sweep",
]

if __name__ == "__main__":
    sys.exit(main())
