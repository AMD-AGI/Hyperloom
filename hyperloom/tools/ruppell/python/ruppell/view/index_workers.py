# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every process's part of the index, made in worker processes, and what the cross-rank pass reads of each."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace
from typing import List, Optional

import numpy as np

from ruppell.engine import Analysis, Proc, process_dirs
from ruppell.view.index_columns import _ProcIndex, _save


# what of an analysis's report the run facts keep (index.json's facts.processes)
_REPORT_KEYS = ("dispatches", "attributed_share", "dropped_records", "records_complete", "graph_summary", "steps")


class _Npy(dict):
    """A process's saved columns with a prefix, memory-mapped on first use."""

    def __init__(self, d: str):
        super().__init__()
        self.d = d

    def __missing__(self, k):
        v = self[k] = np.load(os.path.join(self.d, k + ".npy"), mmap_mode="r")
        return v


class _Done:
    """A process's index as the cross-rank pass reads it, in place of its _ProcIndex: built in a
    worker and picklable; its columns are read back from the bundle, memory-mapped."""

    def __init__(self, pi: _ProcIndex, n: dict, meta: dict):
        p, a = pi.p, pi.a
        self.name, self.dir, self.n, self.secs = pi.name, pi.dir, n, 0.0
        self.p = SimpleNamespace(
            name=p.name,
            label=p.label,
            context=p.context,
            run_info=p.run_info,
            engine_steps_recorded=p.engine_steps_recorded,
            platform=p.platform,
            defs={k: v for k, v in p.defs.items() if v[0] == "scope"},
            op_sigs=dict(p.op_sigs),
        )
        self.a = SimpleNamespace(
            proc=self.p,
            report={k: a.report.get(k) for k in _REPORT_KEYS},
            step_list=[
                {"step": s["step"], "fields": {k: s["fields"][k] for k in ("phase", "fingerprint") if k in s["fields"]}}
                for s in a.step_list
            ],
        )
        self.step_rows, self.knames, self.kid_list = pi.step_rows, pi.knames, pi.kid_list
        self.nccl_meta, self.counter_meta = pi.nccl_meta, pi.counter_meta
        self._idle, self._recorded = pi.idle_gaps(), pi.recorded()
        self._t = {"t0": meta["t0"], "t1": meta["t1"]}

    @property
    def cols(self) -> dict:
        if "_cols" not in self.__dict__:
            self._cols = _Npy(self.dir)
        return self._cols

    @property
    def op_cols(self) -> dict:
        return self.cols

    def idle_gaps(self) -> List[dict]:
        return self._idle

    def recorded(self) -> dict:
        return self._recorded

    def write_meta(self, label: str, rank, comm_wait: Optional[np.ndarray]) -> dict:
        """meta.json is the worker's; the collective waits, which need every rank, are saved here."""
        if comm_wait is not None:
            _save(self.dir, "k_wait", comm_wait)
        return self._t

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_cols"}


def index_proc(a: Analysis, out: str, log=print) -> Optional[_Done]:
    """One process's part of the index, from its analysis: its columns and meta.json in OUT/<proc>/,
    and what the cross-rank pass needs of it. None for a process that ran no kernels. The run
    database's worker calls it with the analysis it already holds (ruppell.db.builder)."""
    if not len(a.proc.d):
        return None
    t = time.time()
    pi = _ProcIndex(a, out, a.proc.name, log)
    n = pi.build()
    pi.step_rows = pi.steps()
    meta = pi.write_meta(a.proc.label, a.proc.context.get("rank"), None)
    d = _Done(pi, n, meta)
    d.secs = time.time() - t
    return d


def view_worker(proc_dir: str, out: str) -> Optional[_Done]:
    """index_proc for one process directory, its analysis included (a worker of the index's own pass)."""
    t = time.time()
    p = Proc(proc_dir)
    if not len(p.d):
        return None
    d = index_proc(Analysis(p), out)
    d.secs = time.time() - t
    return d


def _index_procs(run_dir: str, out: str, log) -> Optional[List[_Done]]:
    """Every process's part in worker processes: from the run database's build when the database is
    missing or stale (one engine pass for both), else in a pass of the index's own. None without
    DuckDB (or with RUPPELL_INDEX_DB=0): the caller analyses every process itself."""
    if os.environ.get("RUPPELL_INDEX_DB") == "0":
        return None
    try:
        from ruppell.db.builder import need

        need()
    except RuntimeError:
        return None
    from ruppell.db import ensure_view
    from ruppell.db.builder import default_jobs

    path, built, done = ensure_view(run_dir, out)
    log(f"[index] database {path}: " + ("built, with the index's columns" if built else "current"))
    if done is None:
        dirs = process_dirs(run_dir)
        jobs = default_jobs(dirs)
        if jobs > 1:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
                done = list(ex.map(view_worker, dirs, [out] * len(dirs)))
        else:
            done = [view_worker(d, out) for d in dirs]
    done = [d for d in done if d is not None]
    for d in done:
        n = d.n
        log(
            f"[index] {d.p.label}: {n['kernels']} kernels on {n['streams']} streams, {n['api']} API calls, {n['ops']} ops, "
            f"{n['ranges']} ranges, {n['copies']} copies, {len(d.step_rows)} steps ({d.secs:.1f} s, in a worker)"
        )
    return done
