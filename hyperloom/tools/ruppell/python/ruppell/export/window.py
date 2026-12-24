# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A window of steps for the exporters, without analysing whole processes.

An export of steps A to B keeps the records that start inside the window's span. Analysing every process whole
for that costs the whole run's memory and time, whatever the window. ``load`` gives the exporters, for each
process, the analysis of the slice that holds the window (ruppell.slices.SlicePlan, cut around the window), which
is the whole process's analysis for every record in the span.

Two things a slice of a process does not hold come from the run database (ruppell.db), built first when it is
not current, a process a worker:
- **the run's validation report** (each process's whole report, and the cross-rank merge), which an export
  carries: the database keeps each process's side of it, as `ruppell check` reads it;
- **a replay's number** among its graph's replays in the whole process: a slice numbers its own from 0, and
  the database's rows hold the process's numbers.

``load`` returns None where that cannot be done, and the exporter then analyses every process whole, as it
does without a window: no DuckDB or pyarrow, a database built in slices (it keeps no report of a process), or
a run whose processes ran no kernel. It says which in one line on stderr. A process that is small, or that the
window covers, or that holds a record with no correlation id inside the span, is analysed whole by itself.

``analyses`` is for a reader that takes neither (the PyTorch-profiler form, which carries no report and no
replay number): the slices' analyses alone, with no database.

``pick`` and ``picked`` are for steps spread over the run (`ruppell tracelens --kind K --max-steps N`): the
steps are picked from a process's markers and step fields, with no analysis, and each process is analysed as
the slices that hold them (ruppell.slices.UnionProc). Such an analysis numbers nothing across the process:
it is for the PyTorch-profiler form only.

A record's index in a slice's arrays is not its index in the file: an exporter that writes one (a flow id)
takes the file's from ``proc.rows``.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

from ruppell.engine import Analysis, Proc, process_dirs
from ruppell.refusal import MissingDependency, NoWork, Refusal
from ruppell.slices import SlicePlan

PLAN = "plan"


def _say(why: str) -> None:
    print(f"ruppell export: the window's processes are analysed whole ({why})", file=sys.stderr)


def replay_shift(a: Analysis, con) -> Optional[np.ndarray]:
    """What to add to a slice's replay numbers to have the whole process's: one value a graph of the
    analysis (and a last 0, for no graph). From the run database's rows: a kernel of each graph is looked up
    by its correlation id and dispatch id. None when the database does not hold one of them."""
    shift = np.zeros(len(a.graphs) + 1, np.int64)
    d = a.proc.d
    joined = np.nonzero((a.graph >= 0) & (a.replay >= 0))[0] if len(d) else np.zeros(0, np.int64)
    if not len(joined):
        return shift
    rank = con.execute("SELECT rank FROM ranks WHERE process = ?", [str(a.proc.name)]).fetchall()
    if len(rank) != 1:
        return None
    import pyarrow as pa

    g, first = np.unique(a.graph[joined], return_index=True)
    one = joined[first]  # a joined kernel of each graph
    corr, did = d["corr"][one].astype(np.int64), d["dispatch_id"][one].astype(np.int64)
    con.register(
        "_window_kernels",
        pa.table({"g": g.astype(np.int64), "corr": corr, "dispatch_id": did, "replay": a.replay[one].astype(np.int64)}),
    )
    try:
        rows = con.execute(
            "SELECT k.g, a.replay - k.replay FROM _window_kernels k JOIN activities a "
            "ON a.corr = k.corr AND a.dispatch_id = k.dispatch_id "
            "WHERE a.rank = ? AND a.corr BETWEEN ? AND ? AND a.replay >= 0",
            [int(rank[0][0]), int(corr.min()), int(corr.max())],
        ).fetchall()
    finally:
        con.unregister("_window_kernels")
    if sorted(r[0] for r in rows) != g.tolist():
        return None
    for gi, by in rows:
        shift[int(gi)] = int(by)
    return shift


def _one(proc_dir: str, steps: Tuple[int, int], floor: Optional[int], con) -> Analysis:
    plan = SlicePlan(proc_dir, window=steps, **({} if floor is None else {"floor": floor}))
    if len(plan) < 2 or not plan.window_exact:
        return Analysis(Proc(proc_dir))
    a = Analysis(plan.window_proc())
    if con is None:
        return a
    shift = replay_shift(a, con)
    if shift is None:
        return Analysis(Proc(proc_dir))
    a.replay_shift = shift
    return a


def analyses(run_dir: str, steps: Tuple[int, int], floor: Optional[int] = None, dirs: Optional[list] = None) -> list:
    """Each process's analysis for an export of the steps ``steps``, in the run's order (or of the process
    directories ``dirs``): of the slice that holds the window, or of the whole process where it is small or
    cannot be cut. No database: a slice's replay numbers are its own."""
    return [_one(d, steps, floor, None) for d in (process_dirs(run_dir) if dirs is None else dirs)]


def _step_fields(proc_dir: str) -> Dict[int, dict]:
    """Each step's phase and kind, from its fields (steps.tsv), as Proc reads them: a later line of a step
    adds to its fields. Only the lines that name one of the two are parsed."""
    out: Dict[int, dict] = {}
    path = os.path.join(proc_dir, "steps.tsv")
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"phase"' not in line and '"kind"' not in line:
                continue
            r = line.rstrip("\n").split("\t")
            try:
                obj = json.loads(r[2]) if len(r) >= 3 else {}
                if not ("_cpu" in obj and len(obj) == 1):
                    out.setdefault(int(r[0]), {}).update({k: obj[k] for k in ("phase", "kind") if k in obj})
            except ValueError:
                continue
    return out


def pick(proc_dir: str, steps: Optional[Tuple[int, int]], kind: str, max_steps: int) -> List[int]:
    """Up to ``max_steps`` traced engine steps of ``kind`` within ``steps``, evenly spaced over them: the steps
    torch_profiler.pick_steps takes from a process's whole analysis, found from its markers and its step
    fields alone. A step is traced when both of its markers are recorded; counter steps and the steps after
    them are left out, as they are left out of timing."""
    plan = SlicePlan(proc_dir, steps_per_slice=1 << 40)
    fields = _step_fields(proc_dir)
    skip = set(plan.counter_steps)
    if os.environ.get("RUPPELL_UNTIMED_AFTER_COUNTER", "1") != "0":
        skip |= plan.after_counter_steps
    ids = sorted(
        s
        for s in plan.step_ids.tolist()
        if fields.get(s, {}).get("phase") == "engine"
        and fields.get(s, {}).get("kind") == kind
        and (steps is None or steps[0] <= s <= steps[1])
        and s not in skip
    )
    if max_steps and len(ids) > max_steps:
        ids = [ids[i * len(ids) // max_steps] for i in range(max_steps)]
    return ids


def picked(run_dir: str, only: List[int], floor: Optional[int] = None, dirs: Optional[list] = None) -> list:
    """Each process's analysis for an export of the steps ``only`` (step ids), in the run's order (or of the
    process directories ``dirs``): of the slices that hold those steps, as one, or of the whole process where
    it is small or cannot be cut. What such an analysis numbers across the process is not the process's
    (ruppell.slices.UnionProc)."""
    out = []
    for d in process_dirs(run_dir) if dirs is None else dirs:
        plan = SlicePlan(d, picked=list(only), **({} if floor is None else {"floor": floor}))
        whole = len(plan) < 2 or not plan.window_exact
        out.append(Analysis(Proc(d)) if whole else Analysis(plan.picked_proc()))
    return out


def ran_kernels(a: Analysis) -> bool:
    """Whether the process ran kernels: a slice of one may hold none."""
    plan = getattr(a.proc, PLAN, None)
    return bool(plan.dispatches if plan is not None else len(a.proc.d))


def first(a: Analysis, name: str, field: str) -> Optional[int]:
    """The process's first time in a record file (None: no record): a slice's plan knows the whole file's."""
    plan = getattr(a.proc, PLAN, None)
    if plan is not None:
        return plan.first(name, field)
    rec = {"dispatch.bin": a.proc.d, "api.bin": a.proc.api, "ops.bin": a.proc.ops}[name]
    return int(rec[field].min()) if len(rec) else None


def load(run_dir: str, steps: Tuple[int, int], floor: Optional[int] = None) -> Optional[dict]:
    """A run for an export of the steps ``steps``: {"analyses": one a process, in the run's order, each of the
    slice that holds the window or of the whole process; "reports", "merge": each process's side of the run's
    validation report and the cross-rank merge, from the run database; "sliced": how many of the analyses
    are of a slice}. None where the exporter must analyse every process whole (the module's text).

    A slice's analysis carries ``replay_shift``: what to add to its replay numbers, by graph.
    ``floor``: the dispatches a window's slice is widened to (ruppell.slices.WINDOW_FLOOR)."""
    dirs = process_dirs(run_dir)
    if not dirs:
        return None  # the whole path says what the directory lacks
    try:
        from ruppell.db import ensure, summaries_of
        from ruppell.db.builder import need

        duckdb, _ = need()
        path, _ = ensure(run_dir, "ruppell")
    except NoWork:
        return None  # no kernel: whole analyses hold next to nothing
    except (MissingDependency, Refusal) as e:
        _say(str(e))
        return None
    con = duckdb.connect(path, read_only=True)
    try:
        try:
            reports, _, merge = summaries_of(con, con.execute("SELECT current_database()").fetchall()[0][0], path)
        except Refusal as e:
            _say(str(e))
            return None
        analyses = [_one(d, steps, floor, con) for d in dirs]
    finally:
        con.close()
    return {
        "analyses": analyses,
        "reports": reports,
        "merge": merge,
        "sliced": sum(1 for a in analyses if getattr(a.proc, PLAN, None) is not None),
    }
