# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`ruppell index RUN`: the viewer's bundle.

Runs the engine once per process and keeps what it computes (each kernel's
step, scope, aten op, graph, replay, node, collective call and NVTX range) as
columns, so the viewer never re-derives it:

    RUN/view/index.json           processes, time range, the step table across ranks, findings, run facts
    RUN/view/<proc>/meta.json     tracks, dictionaries (kernel names, scopes, ops, API calls, ranges, copies)
    RUN/view/<proc>/<col>.npy     kernels sorted by (stream, start); API calls, CPU ops and ranges sorted
                                  by (thread, start); copies by start
    RUN/view/birdeye/             birdeye's kernel table (readers.save_kernels), for its tables over a selection

With DuckDB installed (the analysis extra), the index is folded into the run's
database (ruppell.db): the database's workers, one per
process, write each process's columns and meta.json from the analysis they
already run, so a database built for the index costs one engine pass for
both; with the database current, the index's own workers make that pass. The
cross-rank pass (collective waits, the step table, findings) reads the columns
back memory-mapped, and birdeye's table comes from the database. Without
DuckDB, or with RUPPELL_INDEX_DB=0, every process is analysed here in turn.

Columns are plain .npy (memory-mapped by the server). Collectives are matched
across ranks by their order within a step: `k_wait` is how much longer a
collective ran than the same collective on the fastest rank, the time spent
waiting for a late peer; the fastest rank is the one that arrived last.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np

from ruppell.engine import Analysis, Proc, merge_report, process_dirs
from ruppell.view import native
from ruppell.view.index_base import (
    CATEGORIES,
    DERIVED_COUNTER,
    HOST_BLOCK_NS,
    IDLE_NS,
    SCHEDULER,
    SCHED_SHARE,
    SEVERITY,
    SHORT_NS,
    SKEW,
    SMALL_M,
    VERSION,
    WAIT_CALL,
    WAIT_NS,
    all_categories,
    category,
    gaps_in_steps,
    thresholds,
)
from ruppell.view.index_columns import _ProcIndex
from ruppell.view.index_workers import _index_procs, index_proc, view_worker
from ruppell.view.index_waits import _comm_waits, coll_by_step
from ruppell.view.index_findings import _Across, _run_findings
from ruppell.refusal import Refusal

# (`log` in this module is the line printer a build is given, so the module's logger has the longer name)
logger = logging.getLogger(__name__)

__all__ = [
    "CATEGORIES",
    "DERIVED_COUNTER",
    "HOST_BLOCK_NS",
    "IDLE_NS",
    "SCHEDULER",
    "SCHED_SHARE",
    "SEVERITY",
    "SHORT_NS",
    "SKEW",
    "SMALL_M",
    "VERSION",
    "WAIT_CALL",
    "WAIT_NS",
    "_comm_waits",
    "all_categories",
    "build",
    "category",
    "coll_by_step",
    "gaps_in_steps",
    "index_proc",
    "thresholds",
    "view_worker",
]


def _procs_in_turn(run_dir: str, out: str, log) -> list:
    """Every process that ran kernels, analysed and indexed here, one after another: the pass without the run
    database."""
    procs = []
    for d in process_dirs(run_dir):
        t = time.time()
        p = Proc(d)
        if not len(p.d):
            continue
        a = Analysis(p)
        pi = _ProcIndex(a, out, p.name, log)
        n = pi.build()
        pi.step_rows = pi.steps()
        procs.append(pi)
        log(
            f"[index] {p.label}: {n['kernels']} kernels on {n['streams']} streams, {n['api']} API calls, "
            f"{n['ops']} ops, {n['ranges']} ranges, {n['copies']} copies, {len(pi.step_rows)} steps "
            f"({time.time() - t:.1f} s)"
        )
    return procs


def _rank_of(pi):
    r = pi.p.context.get("rank")
    return (r if isinstance(r, int) else 1 << 30, pi.name)


def _rows_by_step(procs: list, waits: Dict[str, np.ndarray]) -> Dict[int, Dict[str, dict]]:
    """Each step's row of every process that has it, with the step's wait in collectives on that process."""
    by_step: Dict[int, Dict[str, dict]] = defaultdict(dict)
    for pi in procs:
        wait = waits[pi.name]
        ws = defaultdict(int)
        st = pi.cols["k_step"]
        nz = np.nonzero(wait > 0)[0]
        for s_, w_ in zip(st[nz].tolist(), wait[nz].tolist()):
            ws[s_] += w_
        for row in pi.step_rows:
            row = dict(row)
            row["comm_wait_ns"] = int(ws.get(row["step"], 0))
            by_step[row["step"]][pi.name] = row
    return by_step


def _step_head(sid: int, r0: dict, rows: List[dict]) -> dict:
    """What the table says of a step as one: its first rank's row, and the least busy share over the ranks."""
    return {
        "step": sid,
        "kind": r0["kind"],
        "phase": r0["phase"],
        "start": r0["start"],
        "period_ns": r0["period_ns"],
        "rows": r0["rows"],
        "running": r0["running"],
        "ctx_max": r0["ctx_max"],
        "top": r0["top"],
        "busy": round(
            min(r["busy_ns"] / r["period_ns"] for r in rows if r["period_ns"])
            if any(r["period_ns"] for r in rows)
            else 0,
            4,
        ),
    }


def _step_spread(per: Dict[str, dict]) -> dict:
    """A step's kernel time on each rank, and its skew."""
    rows = list(per.values())
    # a step's skew is of its work: the kernels that are not collectives (the rule rank_skew's)
    kn = [r["kernel_ns"] - r.get("comm_ns", 0) for r in rows]
    mean = sum(kn) / len(kn) if kn else 0
    return {
        "kernel_ns": {k: v["kernel_ns"] for k, v in per.items()},
        "work_ns": {k: v["kernel_ns"] - v.get("comm_ns", 0) for k, v in per.items()},
        "skew": round((max(kn) - min(kn)) / mean, 4) if mean > 0 and len(kn) > 1 else 0,
    }


def _step_table(procs: list, waits: Dict[str, np.ndarray], refused: dict, worst: Dict[int, dict]) -> List[dict]:
    """The step table across ranks: a row a step."""
    by_step = _rows_by_step(procs, waits)
    table = []
    for sid in sorted(by_step):
        per = by_step[sid]
        rows = list(per.values())
        r0 = per.get(procs[0].name) or rows[0]
        table.append(
            {
                **_step_head(sid, r0, rows),
                **_step_spread(per),
                "comm_wait_ns": None if sid in refused else {k: v["comm_wait_ns"] for k, v in per.items()},
                "comm_refused": refused.get(sid),
                "host_blocks": {
                    k: [{"op": b["op"], "ms": b["ms"]} for b in v["host_blocks"]]
                    for k, v in per.items()
                    if v["host_blocks"]
                },
                "idle_ns": {k: v["idle_ns"] for k, v in per.items() if v["idle_ns"]},
                "last": (worst.get(sid) or {}).get("last"),
                "counted": any(r.get("counted") for r in rows),
                "untimed": any(r.get("untimed") for r in rows),
            }
        )
    return table


def _run_facts(procs: list, across: _Across) -> dict:
    """The run's facts (index.json's ``facts``): what each process recorded, the checks across them, and the
    ranks the others waited for."""
    merge, strag = across.merge, across.strag
    return {
        "run_json": procs[0].p.run_info,
        "platform": procs[0].p.platform,
        "processes": [
            {
                "dir": pi.name,
                "label": pi.p.label,
                "rank": pi.p.context.get("rank"),
                "context": pi.p.context,
                "recorded": pi.recorded(),
                "report": {
                    k: pi.a.report.get(k)
                    for k in (
                        "dispatches",
                        "attributed_share",
                        "dropped_records",
                        "records_complete",
                        "graph_summary",
                        "steps",
                    )
                },
                "nccl": (pi.nccl_meta or {}).get("pairing"),
                "counters": {k: v for k, v in (pi.counter_meta or {}).items() if k != "step_readings"} or None,
            }
            for pi in procs
        ],
        "merge": merge,
        "stragglers": [{"proc": pi.name, "rank": pi.p.label, **strag[pi.name]} for pi in procs],
    }


def _birdeye_table(run_dir: str, procs: list, index: dict, log) -> None:
    """birdeye's table for the Stats tab: the run database's (counter steps kept, as the reader keeps them), or
    built from these analyses; never a second engine pass. ``index`` then says ``stats``, or in
    ``stats_error`` why the table was not built."""
    out = os.path.join(run_dir, "view")
    from_db, run = index["from_database"], index["facts"]
    try:
        from ruppell.birdeye.readers import read_ruppell, save_kernels

        t = time.time()
        if from_db:
            from ruppell import birdeye

            kt = birdeye.load(run_dir, keep_counter_steps=True)
            # its cross-process checks over the processes the index shows (those that ran kernels), as
            # the table built from these analyses had them; the database's cover every process
            kt.info["merge"] = run["merge"]
        else:
            kt = read_ruppell(run_dir, res={"analyses": [pi.a for pi in procs], "merge": run["merge"]})
        save_kernels(kt, os.path.join(out, "birdeye"))
        index["stats"] = True
        log(f"[index] birdeye table: {len(kt)} rows ({time.time() - t:.1f} s)")
    except Exception as e:  # the timeline does not need it; the Stats tab says it is missing
        logger.debug("the birdeye table was not built", exc_info=True)
        index["stats_error"] = f"{type(e).__name__}: {e}"
        log(f"[index] birdeye table not built: {index['stats_error']}")


def build(run_dir: str, log=print, stats: bool = True, reuse_stats: bool = False) -> dict:
    out = os.path.join(run_dir, "view")
    os.makedirs(out, exist_ok=True)
    t_all = time.time()
    procs = _index_procs(run_dir, out, log)
    from_db = procs is not None
    if procs is None:
        procs = _procs_in_turn(run_dir, out, log)
    if not procs:
        raise Refusal(f"{run_dir}: no process ran kernels")
    procs.sort(key=_rank_of)
    waits, refused, strag, worst = _comm_waits(procs)
    if refused:
        log(
            f"[index] comm wait refused on {len(refused)} steps: collective counts or names differ across ranks "
            f"(first: step {next(iter(refused))} {next(iter(refused.values()))})"
        )
    metas = []
    for pi in procs:
        r = pi.p.context.get("rank")
        metas.append(pi.write_meta(pi.p.label, r, waits[pi.name]))
    table = _step_table(procs, waits, refused, worst)
    across = _Across(worst, strag, coll_by_step(procs, waits, refused), merge_report([pi.a for pi in procs]))
    findings, not_run = _run_findings(run_dir, procs, table, across, from_db)
    for f in findings:
        log(f"[index] finding {f['id']}: {f['count']} occurrences, {f['impact']}")
    for f in not_run:
        log(f"[index] rule {f['id']} not run: {f['why']}")
    run = _run_facts(procs, across)
    index = {
        "version": VERSION,
        "run": os.path.abspath(run_dir),
        "processes": [{"dir": pi.name, "label": pi.p.label, "rank": pi.p.context.get("rank")} for pi in procs],
        "t0": min(m["t0"] for m in metas),
        "t1": max(m["t1"] for m in metas),
        "native": native.native(),
        "steps": table,
        "comm_refused_steps": len(refused),
        "run_json": procs[0].p.run_info,
        "findings": findings,
        "findings_not_run": not_run,
        "facts": run,
        "thresholds": thresholds(),
        "stats": False,
        "built_s": None,
        "from_database": from_db,
    }
    if stats and reuse_stats and os.path.exists(os.path.join(out, "birdeye", "kernels.json")):
        # the records have not changed: birdeye's table from the last index stands (it takes minutes on a large run)
        index["stats"] = True
        log("[index] birdeye table: reused")
    elif stats:
        _birdeye_table(run_dir, procs, index, log)
    index["built_s"] = round(time.time() - t_all, 1)
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(index, f, default=str)
    log(f"[index] {len(procs)} processes, {len(table)} steps, {len(findings)} findings, {index['built_s']} s -> {out}")
    return index
