# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The analysis engine: joins one process's records, vectorized with numpy.

Its rules, at serving size (tens of millions of dispatches per process):

- graph-replayed dispatches join to the launches recorded while their graph
  was captured, by position in the replay (ordered by dispatch id), only if
  every replay of the graph has as many dispatches as the capture had
  operations and runs the same kernel sequence; otherwise the graph is
  refused, with the reason;
- eager dispatches take the scope pushed on the launching thread;
- steps are intervals between marker kernels on the GPU timeline.

For serving: when a process recorded the CPU window of
its steps, only kernels on the queue their step's markers ran on (the compute
stream) are placed by GPU time; kernels on other queues belong to the step
whose CPU window launched them, and those running outside that step on the
GPU are counted.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
from ruppell import formats
from ruppell.analysis.copies import Copies
from ruppell.analysis.graphs import GraphJoin, _depth_first
from ruppell.analysis.names import demangle, short_name
from ruppell.analysis.nccl import NCCL_DTYPE, NCCL_OP, NCCL_TICK_NS, NcclRecords, _nccl_tick, _read_nccl
from ruppell.analysis.ops import CpuOps
from ruppell.analysis.proc import Proc, process_dirs, refuse_no_records, refuse_untraced
from ruppell.analysis.ranges import Ranges
from ruppell.analysis.records import (
    API_DT,
    BWD_OP_SCOPE_BASE,
    BWD_SCOPE_BASE,
    CAP_BEGIN,
    CAP_DT,
    CAP_END,
    CAP_EVENT_RECORD,
    CAP_EVENT_WAIT,
    CAP_INSTANTIATE,
    CAP_KEY,
    CAP_LAUNCH,
    CAP_OP,
    CAP_OP_STREAM,
    COPY_DIRECTION,
    COPY_DT,
    COPY_MEMCPY,
    COPY_MEMSET,
    COUNTER_DT,
    DEVICE_COUNTER_DT,
    DISPATCH_DT,
    EVAL_PREFIX,
    HOW_BACKWARD,
    HOW_EAGER,
    HOW_GRAPH,
    HOW_GRAPH_NOSCOPE,
    HOW_NAMES,
    HOW_NONE,
    MARKER_BIT,
    MARKER_KERNEL,
    OP_ATEN,
    OP_DT,
    OP_SCOPE,
    OP_SEQ,
    RANGE_DT,
    RANGE_KIND,
    RANGE_MARK,
    RANGE_PUSH,
    RANGE_START,
    RECORD_VERSION,
    SELF_DT,
    _bin,
    _tsv,
    check_record_format,
    copy_name,
    record_dtypes,
)
from ruppell.analysis.report import Report
from ruppell.analysis.steps import Steps

__all__ = [
    "API_DT",
    "Analysis",
    "BWD_OP_SCOPE_BASE",
    "BWD_SCOPE_BASE",
    "CAP_BEGIN",
    "CAP_DT",
    "CAP_END",
    "CAP_EVENT_RECORD",
    "CAP_EVENT_WAIT",
    "CAP_INSTANTIATE",
    "CAP_KEY",
    "CAP_LAUNCH",
    "CAP_OP",
    "CAP_OP_STREAM",
    "COPY_DIRECTION",
    "COPY_DT",
    "COPY_MEMCPY",
    "COPY_MEMSET",
    "COUNTER_DT",
    "DEVICE_COUNTER_DT",
    "DISPATCH_DT",
    "EVAL_PREFIX",
    "HOW_BACKWARD",
    "HOW_EAGER",
    "HOW_GRAPH",
    "HOW_GRAPH_NOSCOPE",
    "HOW_NAMES",
    "HOW_NONE",
    "MARKER_BIT",
    "MARKER_KERNEL",
    "NCCL_DTYPE",
    "NCCL_OP",
    "NCCL_TICK_NS",
    "OP_ATEN",
    "OP_DT",
    "OP_SCOPE",
    "OP_SEQ",
    "Proc",
    "RANGE_DT",
    "RANGE_KIND",
    "RANGE_MARK",
    "RANGE_PUSH",
    "RANGE_START",
    "RECORD_VERSION",
    "SELF_DT",
    "_bin",
    "_depth_first",
    "_nccl_tick",
    "_read_nccl",
    "_tsv",
    "analyze_run",
    "check_record_format",
    "copy_name",
    "demangle",
    "formats",
    "merge_report",
    "process_dirs",
    "record_dtypes",
    "refuse_no_records",
    "refuse_untraced",
    "short_name",
]


class Analysis(GraphJoin, CpuOps, Ranges, Steps, NcclRecords, Copies, Report):
    """Per-dispatch results (numpy arrays aligned with proc.d) and a report."""

    def __init__(self, proc: Proc):
        self.proc = proc
        self._name_kernels()
        self._blank_results()
        self._collective_defs()

        self._join_graphs()
        self._eager()
        self._eager_launch_points()
        self._cpu_ops()
        self._eager_break_ops()
        self._ranges()
        self._calls()
        self._backward_scopes()
        self._steps()
        self._copies()
        self._counter_steps()
        self._nccl()
        self.report = self._report()

    def _name_kernels(self):
        """Each kernel's name, demangled, and which dispatches are the step marker's."""
        p = self.proc
        d = p.d
        n = len(d)
        dem = demangle([p.kernels.get(int(k), f"kernel_{int(k)}") for k in np.unique(d["kernel_id"])]) if n else {}
        self.kernel_name: Dict[int, str] = {}
        for k in np.unique(d["kernel_id"]) if n else []:
            raw = p.kernels.get(int(k), f"kernel_{int(k)}")
            self.kernel_name[int(k)] = dem.get(raw, raw)
        marker_kids = np.array([k for k, nm in self.kernel_name.items() if MARKER_KERNEL in nm], dtype=np.uint64)
        self.is_marker = np.isin(d["kernel_id"], marker_kids) if n else np.zeros(0, bool)
        self.is_profiler = np.zeros(n, bool)  # a kernel that is the counters' profiler's own

    def _blank_results(self):
        """The per-dispatch results, before any rule has run: no scope, no graph, no step."""
        n = len(self.proc.d)
        self.scope = np.zeros(n, dtype=np.int64)  # scope id, 0 = none
        self.how = np.zeros(n, dtype=np.int8)
        self.graph = np.full(n, -1, dtype=np.int32)  # index into self.graphs
        self.replay = np.full(n, -1, dtype=np.int64)
        self.node = np.full(n, -1, dtype=np.int32)
        self.step = np.full(n, -1, dtype=np.int64)  # step id
        self.step_rule = np.zeros(n, dtype=np.int8)  # 1 gpu time, 2 cpu owner
        self.outside_owner = np.zeros(n, dtype=bool)
        # the CPU time and thread a kernel was launched at: its launching call, or for a
        # replayed kernel the launch recorded while its graph was captured (CPU op tree)
        self.launch_ts = np.zeros(n, dtype=np.uint64)
        self.launch_tid = np.zeros(n, dtype=np.uint64)
        self.graphs: List[dict] = []
        self._captured_name: Dict[str, str] = {}  # captured kernels' names, demangled (_check_kernels)
        self._did_order = None  # dispatch indices by dispatch id (built on first repair)
        self._did_sorted = None

    def _collective_defs(self):
        """The collective calls' definitions, as arrays by scope id."""
        p = self.proc
        n = len(p.d)
        # collective calls: an adapter pushes one around each communication call,
        # either a "collective" definition with its parent scope in it, or (the tool pairing a kind
        # with its scope) a "collective_at" definition
        # {collective: the kind, parent: the scope}. Its kernels get the call's kind in ``coll``
        # (0: none) and keep the scope the call was made from (the parent) as their scope.
        self.coll = np.zeros(n, dtype=np.int64)
        self._scope_known = np.array(sorted(k for k, v in p.defs.items() if v[0] == "scope"), dtype=np.int64)
        coll_defs = sorted(
            [(k, k, int(v[2].get("parent") or 0)) for k, v in p.defs.items() if v[0] == "collective"]
            + [
                (k, int(v[2].get("collective") or 0), int(v[2].get("parent") or 0))
                for k, v in p.defs.items()
                if v[0] == "collective_at"
            ]
        )
        self._coll_keys = np.array([k for k, _, _ in coll_defs], dtype=np.int64)
        self._coll_kinds = np.array([c for _, c, _ in coll_defs], dtype=np.int64)
        self._coll_parents = np.array([v for _, _, v in coll_defs], dtype=np.int64)
        self._coll_defined = sum(1 for v in p.defs.values() if v[0] == "collective")

    # hardware counters (gray-parrot)
    def _counter_steps(self):
        """Counter steps: steps whose fields name the group counted (``counters``). The counting
        serialized their kernels, so every time the analysis reports (here, in the census, birdeye
        and the exports) leaves them out; their kernels are still counted, attributed and placed.
        ``untimed``: per dispatch, in a step left out of timing; ``copy_untimed`` the same for
        copies. The step after each counter step (``after_counter_step_ids``) is left out too: on
        MI350X its kernels ran as fast, but the step spanned 7% longer, the host refilling the queue
        after the counter step's drain.
        RUPPELL_UNTIMED_AFTER_COUNTER=0 keeps it."""
        d = self.proc.d
        order = sorted(self.step_list, key=lambda s: s["start"])
        cs = {s["step"] for s in order if "counters" in s["fields"]}
        self.counter_step_ids = cs
        self.after_counter_step_ids = {
            b["step"] for a, b in zip(order, order[1:]) if a["step"] in cs and b["step"] not in cs
        }
        plan = getattr(self.proc, "plan", None)
        if plan is not None:
            # a slice of a process (ruppell.slices): the step before its first is in another slice, so the
            # plan says which steps follow a counter step in the whole process
            mine = {s["step"] for s in order}
            self.after_counter_step_ids = {s for s in plan.after_counter_steps if s in mine and s not in cs}
        skip = set(cs)
        if os.environ.get("RUPPELL_UNTIMED_AFTER_COUNTER", "1") != "0":
            skip |= self.after_counter_step_ids
        self.untimed_step_ids = skip
        ids = np.array(sorted(skip), dtype=np.int64)
        self.untimed = np.isin(self.step, ids) if len(ids) and len(d) else np.zeros(len(d), bool)
        cstep = getattr(self, "copy_step", np.zeros(0, np.int64))
        self.copy_untimed = np.isin(cstep, ids) if len(ids) and len(cstep) else np.zeros(len(cstep), bool)

    def _counter_steps_report(self, work: np.ndarray) -> Optional[dict]:
        if not self.counter_step_ids:
            return None
        return {
            "steps": len(self.counter_step_ids),
            "kernels": int((work & np.isin(self.step, np.array(sorted(self.counter_step_ids), np.int64))).sum()),
            "after_steps": len(self.after_counter_step_ids),
            "left_out_of_timing": sorted(
                ["counter"] + (["after"] if self.untimed_step_ids - self.counter_step_ids else [])
            ),
            "untimed_kernels": int((work & self.untimed).sum()),
        }

    def _ext_to_scope(self, ext) -> tuple:
        """External ids to (scope ids, collective ids). A scope id stays; a collective call's id
        gives the scope it was called from (its definition's parent) and its kind (itself, or a
        "collective_at" definition's collective); markers and ids that name neither give 0."""
        ext = np.asarray(ext, dtype=np.uint64)
        e = np.where((ext != 0) & ((ext & MARKER_BIT) == 0), ext, 0).astype(np.int64)
        coll = np.zeros(len(e), np.int64)
        if len(self._coll_keys):
            pos = np.clip(np.searchsorted(self._coll_keys, e), 0, len(self._coll_keys) - 1)
            hit = self._coll_keys[pos] == e
            coll[hit] = self._coll_kinds[pos][hit]
            e = np.where(hit, self._coll_parents[pos], e)
        return np.where(np.isin(e, self._scope_known), e, 0), coll


def merge_report(analyses: List[Analysis]) -> dict:
    """Cross-process checks: step ids and fingerprints agree across ranks.

    Where each rank schedules its own batch (the run field ``rank_batches`` is ``own``: data-parallel
    attention), the ranks' fingerprints differ by design, and so do the steps each rank sampled. The ranks
    still step together, so what is held there is the number of engine steps each one recorded."""
    per, recorded, own = {}, {}, False
    for a in analyses:
        fp = {s["step"]: s["fields"].get("fingerprint") for s in a.step_list if s["fields"].get("phase") == "engine"}
        if fp:
            per[a.proc.label] = fp
            recorded[a.proc.label] = getattr(a.proc, "engine_steps_recorded", None)
            own = own or (getattr(a.proc, "context", None) or {}).get("rank_batches") == "own"
    out = {"processes": [a.proc.label for a in analyses], "ranks_with_engine_steps": sorted(per)}
    if len(per) >= 2 and own:
        out.update(_own_batches_merge(per, recorded))
    elif len(per) >= 2:
        out.update(_same_batch_merge(per))
    else:
        out["merge_ok"] = True
    return out


def _own_batches_merge(per: dict, recorded: dict) -> dict:
    """What is held across ranks that each schedule their own batch: the number of engine steps each recorded."""
    labels = sorted(per)
    counts = [recorded[l] for l in labels]
    return {
        "rank_batches": "own",
        "engine_steps_per_rank": {l: len(per[l]) for l in labels},
        "engine_steps_recorded_per_rank": {l: recorded[l] for l in labels},
        "fingerprint_mismatches": None,
        "first_divergent_step": None,
        "compared": "the engine steps each rank recorded, by their number; not the fingerprints, nor the "
        "steps each rank traced: each rank schedules its own batch",
        "merge_ok": None not in counts and len(set(counts)) == 1,
    }


def _same_batch_merge(per: dict) -> dict:
    """What is held across ranks that run one batch: the same step ids, and the same fingerprint at each step."""
    labels = sorted(per)
    ids = [set(per[l]) for l in labels]
    common = set.intersection(*ids)
    mismatch = []
    for s in sorted(common):
        vals = {per[l][s] for l in labels}
        if len(vals) > 1:
            mismatch.append(s)
    return {
        "engine_steps_per_rank": {l: len(per[l]) for l in labels},
        "step_ids_identical_across_ranks": all(x == ids[0] for x in ids),
        "fingerprint_mismatches": len(mismatch),
        "first_divergent_step": mismatch[0] if mismatch else None,
        "merge_ok": all(x == ids[0] for x in ids) and not mismatch,
    }


def analyze_run(path: str) -> Dict:
    dirs = process_dirs(path)
    if not dirs:
        refuse_no_records(path)
    analyses = [Analysis(Proc(p)) for p in dirs]
    return {"analyses": analyses, "merge": merge_report(analyses)}
