# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A process's part of the database, written a slice of the process at a time.

A worker (ruppell.db.worker.ruppell_worker) analyses its process whole, so its memory follows the process's
records. This writes the same part from the process's slices (ruppell.slices): each slice is read, analysed,
written and dropped, so the memory is a slice's.

**What makes the two parts the same.** A slice knows its own rows; four things belong to the process:
- **The lists** (kernel names, scopes, ops, signatures, collective calls). A slice has the entries its rows
  use, each known by what it is (RuppellPart.keys). The process's lists are the union of the slices' entries
  in the keys' order, which is the order the whole process's lists have. A slice's rows are written with the
  slice's own positions, and ``maps`` takes them to the process's.
- **The op invocation.** The rows carry its key (three columns, RuppellPart.inst_key), in values that mean the
  same in every slice. The database numbers the keys in their order when it takes the rows in, as the whole
  process's are numbered.
- **The graph and the replay.** A graph is known by its capture; the process's graphs are the union of the
  slices', in the whole process's order, and ``maps`` renumbers them. A replay's number counts the graph's
  replays in the slices before (``replay_base``).
- **The row's place** (``seq``): its dispatch's row in the file, less the markers before it; a copy's, after
  every kernel's.

Every recorded step (``all_steps``) is the process's too: each slice reads the steps' fields and host times
whole, and knows which steps it traced. The process's traced steps are the slices' together.
"""

from __future__ import annotations

import dataclasses
import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

from ruppell.birdeye.readers import LISTED, Builder, RuppellPart, recorded_steps, ruppell_facts
from ruppell.engine import API_DT, HOW_BACKWARD, HOW_NAMES, OP_DT, RANGE_DT, Analysis, short_name
from ruppell.refusal import Refusal
from ruppell.slices import SlicePlan

ENGINE = "engine"  # the phase of the engine's own steps
#: The columns of a slice's file that index one of the process's lists, and the graph.
MAPPED = tuple(LISTED) + ("graph",)
#: The op invocation's key, in a slice's file.
INST_KEY = ("inst_type", "inst_k1", "inst_k2")


@dataclasses.dataclass(frozen=True)
class Writing:
    """How a sliced part's files are written: Arrow and its Parquet module, the rows built and written at
    a time, and the columns the database adds to birdeye's, with their types (builder.EXTRA_COLS)."""

    pa: Any
    pq: Any
    block_rows: int
    extra_cols: dict


def graph_key(g: dict):
    """What a graph entry of the analysis is, whatever its index: its capture, or (a replay whose nodes
    no capture recorded) why it was refused. In the order the whole process's graphs come: the refused ones
    by their reason, then the captures by number."""
    return (1, int(g["capture"])) if g.get("capture") is not None else (0, str(g.get("reason")))


def union(slices: List[list]) -> tuple:
    """Several slices' keys as the process's: (the keys in order, each slice's positions in them)."""
    keys = sorted(set().union(*[set(k) for k in slices])) if slices else []
    place = {k: i for i, k in enumerate(keys)}
    return keys, [np.array([place[k] for k in s], np.int64) for s in slices]


def slice_table(rp: RuppellPart, i0: int, i1: int, w: Writing, index: int = 0):
    """Rows i0..i1 of a slice's part as an Arrow table: the list columns hold the slice's own positions, the
    graph its own index, and the op invocation its key. ``slice``: which slice of the process the rows are
    of, for the maps that take its positions to the process's."""
    pa, extra_cols = w.pa, w.extra_cols
    cols, extra = rp.rows(i0, i1)
    n = i1 - i0
    identity = {
        c: np.arange(len(v), dtype=np.int64)
        for c, v in (("name", rp.names), ("op", rp.ops), ("scope", rp.scopes), ("sig", rp.sigs), ("coll", rp.colls))
    }
    inst = cols.pop("inst")
    p = Builder.rows_of(n, identity, **cols, inst=inst)
    nk = rp.n_kernels
    k0, k1 = min(i0, nk), min(i1, nk)  # the block's kernels, then its copies
    c0, c1 = max(i0 - nk, 0), max(i1 - nk, 0)
    plan = rp.a.proc.plan
    typ, key1, key2 = rp.inst_key
    copy_rows = rp.a.proc.rows.get("copies.bin", np.zeros(0, np.int64))[c0:c1]
    seq = np.concatenate(
        [rp.row_numbers(rp.work[k0:k1]), plan.dispatches - len(plan.marker_rows) + copy_rows.astype(np.int64)]
    )
    out = {
        "seq": seq,
        "rank": np.zeros(n, np.int32),
        "slice": np.full(n, index, np.int16),
        "device": p["device"],
        "stream": p["stream"],
        "name": p["name"],
        "start": p["start"],
        "end": p["end"],
        "kind": p["kind"],
        "step": p["step"],
        "scope": p["scope"],
        "op": p["op"],
        "sig": p["sig"],
        # a copy is an invocation of its own, after every kernel's: type 4, by its row in the file
        "inst_type": np.concatenate([typ[k0:k1], np.full(c1 - c0, 4, np.int8)]),
        "inst_k1": np.concatenate([key1[k0:k1], copy_rows.astype(np.int64)]),
        "inst_k2": np.concatenate([key2[k0:k1], np.zeros(c1 - c0, np.int64)]),
        "launch": p["launch"],
        "linked": p["linked"],
        "coll": p["coll"],
        **{
            k: np.asarray(extra[k]).astype(dt, copy=False) if k in extra else np.full(n, -1, dt)
            for k, dt in extra_cols.items()
        },
    }
    return pa.table(out)


# ---- a kernel that belongs to another slice's step --------------------------------------------------


def outside_its_slice(an: Analysis) -> Optional[dict]:
    """Whether a kernel or a copy of this slice belongs to a step of another slice: None when none does, else
    {"count", "what", "step"} for the refusal.

    The analysis places a slice's kernels and copies among every step of the process (Analysis._steps, _copies),
    so each has the step the whole process's analysis gives it. A slice holds its own steps' markers only: a
    step it gives that is not one of those is another slice's, and what that slice says of the step (its
    kernels, its time, its scopes) would lack this kernel."""
    own = np.array(sorted({s["step"] for s in an.step_list}), np.int64)
    for what, step in (("kernels", an.step), ("copies", an.copy_step)):
        bad = (step >= 0) & ~np.isin(step, own)
        if bad.any():
            return {"count": int(bad.sum()), "what": what, "step": int(step[bad][0])}
    return None


def _refuse_stray(plan: SlicePlan, an: Analysis) -> None:
    """Refuse a process one of whose slices holds a kernel or a copy of another slice's step."""
    stray = outside_its_slice(an)
    if stray is not None:
        raise Refusal(
            f"{plan.path}: it cannot be built in slices: {stray['count']} {stray['what']} of one slice "
            f"belong to a step of another slice (step {stray['step']} among them), so the slices' "
            "steps would not be the whole process's: build it whole, without --slice-dispatches"
        )


def _slice_file(rp: RuppellPart, path: str, w: Writing, j: int) -> None:
    """Slice ``j``'s rows to its file, a block at a time."""
    block_rows, pq = w.block_rows, w.pq
    writer = None
    try:
        for i0 in range(0, max(rp.n, 1), block_rows):
            table = slice_table(rp, i0, min(rp.n, i0 + block_rows), w, j)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema, compression="zstd")
            writer.write_table(table)
            del table
    finally:
        if writer is not None:
            writer.close()


def _process_lists(keys: dict, items: dict, graphs: list, slices: List[dict]) -> tuple:
    """The process's lists from its slices' entries, and into each slice its ``maps`` to them. Returns the
    lists and the process's graph keys in order."""
    # the process's lists: the slices' entries in the keys' order, then interned as a whole part's are
    order = {lst: union(keys[lst]) for lst in LISTED.values()}
    whole = {lst: [items[lst][k] for k in order[lst][0]] for lst in LISTED.values()}
    lists, part_ids = Builder.lists_of(**whole)
    gkeys, gplace = union(graphs)
    for j, s in enumerate(slices):
        s["maps"] = {}
        for col, lst in LISTED.items():
            ids = part_ids[col]
            place = order[lst][1][j]
            s["maps"][col] = ids[place] if ids is not None and len(place) else np.zeros(0, np.int64)
        s["maps"]["graph"] = gplace[j]
    return lists, gkeys


def write_sliced_part(plan: SlicePlan, part_path: str, w: Writing, each=None) -> dict:
    """The process's part, a slice at a time: one Parquet file a slice (``part_path`` with -sN before its
    extension), and what the database needs to take them in as one part.

    Returns {"rank", "n", "lists" (the process's, interned as Builder.lists_of does), "steps", "all_steps"
    (every step the process recorded, readers.recorded_steps), "slices": [{"path", "n", "maps": {column: the
    slice's values to the process's part ids}}], "graphs": the process's graph keys in order, "copies_base":
    the row number of the first copy}. ``each(analysis, part)`` is called for every slice while its analysis
    is alive, for what else the caller takes from it."""
    slices: List[dict] = []
    keys: Dict[str, List[list]] = {lst: [] for lst in LISTED.values()}
    items: Dict[str, dict] = {lst: {} for lst in LISTED.values()}
    graphs: List[list] = []
    replay_base: Dict[Optional[int], int] = {}
    steps: List[dict] = []
    step_fields: Dict[int, dict] = {}
    step_cpu: Dict[int, list] = {}
    rank = None
    for j in range(len(plan)):
        sp = plan.proc(j)
        sp.replay_base = dict(replay_base)
        t_analysis = time.time()
        an = Analysis(sp)
        t_analysis = time.time() - t_analysis
        _refuse_stray(plan, an)
        rp = RuppellPart(an)
        rank = rank or rp.rank
        path = part_path.replace(".parquet", f"-s{j}.parquet")
        _slice_file(rp, path, w, j)
        ks, ls = rp.keys(), rp.lists()
        for lst in LISTED.values():
            keys[lst].append(ks[lst])
            items[lst].update(zip(ks[lst], ls[lst]))
        graphs.append([graph_key(g) for g in an.graphs])
        for g in an.graphs:
            if g.get("capture") is not None:
                replay_base[g["capture"]] = replay_base.get(g["capture"], 0) + int(g["replays"])
        steps += rp.steps
        step_fields, step_cpu = sp.step_fields, sp.step_cpu  # the same in every slice: steps.tsv is read whole
        slices.append({"path": path, "n": int(rp.n), "analysis_s": round(t_analysis, 2)})
        if each is not None:
            each(an, rp)
        del rp, an, sp
    lists, gkeys = _process_lists(keys, items, graphs, slices)
    steps.sort(key=lambda s: (s["start"], s["step"]))
    return {
        "rank": rank,
        "n": sum(s["n"] for s in slices),
        "lists": lists,
        "steps": steps,
        "all_steps": recorded_steps(step_fields, step_cpu, [s["step"] for s in steps]),
        "slices": slices,
        "graphs": gkeys,
        "copies_base": int(plan.dispatches - len(plan.marker_rows)),
    }


# ---- what a worker reports for its process beside the rows ----------------------------------------

#: A graph entry's fields that add up over the slices of a process.
GRAPH_SUMS = (
    "replays",
    "replays_joined",
    "replays_refused",
    "replays_with_a_different_kernel_sequence",
    "replays_with_a_different_dispatch_count",
    "kernels",
    "kernels_on_one_node_twice_in_a_replay",
)


#: The keys of a process's report (Analysis.report) that are ordered or cut over the whole process, each by a
#: rule of its own: RankMerge.report leaves them out.
REPORT_LATER = (
    "unattributed",
    "graphs",
    "graph_summary",
    "cpu_ops",
    "nvtx",
    "collectives",
    "counter_steps",
    "nccl",
    "backward_link",
)
#: The same of the report's ``steps``: the first twenty kernels outside a step, each with the steps around it.
STEPS_LATER = ("outside_or_straddling_after_first_engine_step",)
#: The counts of the report's ``steps`` that add up over the slices: a step is in one slice, with both of its
#: markers, and a slice counts its kernels among the process's steps (Analysis._steps).
STEP_SUMS = (
    "count",
    "engine_steps",
    "unpaired_markers",
    "markers_without_code",
    "kernels_inside_one_step",
    "kernels_inside_more_than_one_step",
    "kernels_straddling_a_step_end",
    "kernels_outside_any_step",
    "kernels_outside_any_step_before_first_engine_step",
    "kernels_outside_any_step_after_first_engine_step",
    "side_stream_kernels",
    "side_stream_kernels_owned",
    "side_stream_kernels_unowned_after_first_engine_step",
    "side_stream_kernels_running_outside_their_step",
)


def _in_file_order(by: Dict[str, List[int]]) -> dict:
    """{name: [count, its first row in the file]} as {name: count}, in the order of the first rows: the order
    a whole process meets the names in."""
    return {k: v[0] for k, v in sorted(by.items(), key=lambda kv: kv[1][1])}


class RankMerge:
    """What a worker reports for its process beside the rows (db.worker.ruppell_worker: the facts, the
    coverage, the process's row, its markers, its graphs), put together from the process's slices.
    Counts and times add up; shares are a sum over a sum; the lists a whole process orders by its rows are
    ordered by each entry's first row in the file. ``add`` is called with every slice's analysis.

    ``report`` is the process's report (Analysis.report) put together the same way, but for the keys of
    REPORT_LATER and STEPS_LATER."""

    def __init__(self, plan: SlicePlan):
        self.plan = plan
        self.facts0: Optional[dict] = None
        self.cov0: Optional[dict] = None
        self.proc0: Optional[dict] = None
        self.side0: Optional[dict] = None
        self.has_work = False
        self.engine: List[tuple] = []  # (GPU start, step, fingerprint) of the engine steps
        self.t_work = self.t_attr = self.t_op = self.t_range = 0
        self.how: Dict[str, List[int]] = {}  # attribution -> [kernels, its first row in the file]
        self.un: Dict[int, List[int]] = {}  # kernel id -> [kernels with no scope, their time]
        self.names: Dict[int, str] = {}
        self.outside = 0
        self.has_steps = False
        self.one_step = True
        self.copies: Optional[dict] = None
        self.t_copies_attr = 0
        self.copy_how: Dict[str, List[int]] = {}
        self.graphs: Dict[tuple, dict] = {}
        self.dispatches = 0
        self.markers: List[dict] = []
        self.rep0: Optional[dict] = None  # the first slice's report, but REPORT_LATER
        self.rep_differs: set = set()  # its keys that a later slice has another value of
        self.rep_disp: Counter = Counter()  # the report's dispatches, added up
        self.rep_steps: Counter = Counter()  # its steps' counts that add up (STEP_SUMS)
        self.rep_api = 0
        self.t_first: Optional[int] = None  # the first dispatch's start, the last one's end
        self.t_last = 0
        self.step_fields: dict = {}  # every step's fields: a slice reads them whole

    def add(self, an: Analysis, rp: RuppellPart) -> None:
        from ruppell.db.worker import _proc_markers, _proc_row, _side_dicts

        p, d = an.proc, an.proc.d
        if p.context.get("schema") == "training" or (len(d) and (an.how == HOW_BACKWARD).any()):
            raise Refusal(
                f"{p.path}: a training run is not built in slices yet (its backward attribution has "
                "not been checked across slices): build it whole, without --slice-dispatches"
            )
        rows = p.rows.get("dispatch.bin", np.zeros(0, np.int64))
        if self.facts0 is None:
            self.facts0, self.cov0, self.proc0 = ruppell_facts(an), rp.coverage, _proc_row(an)
            self.side0 = _side_dicts(an)
        self.has_work |= bool(len(d) and (~an.is_marker).any())
        self.engine += [
            (s["start"], s["step"], s["fields"].get("fingerprint"))
            for s in an.step_list
            if s["fields"].get("phase") == ENGINE
        ]
        self.dispatches += len(d)
        self._add_report(an)
        self._add_times(an, rows)
        self._add_copies(an)
        self._add_graphs(an)
        # the markers, by their rows in the file
        mk = _proc_markers(an)
        mk["seq"] = rows[np.nonzero(an.is_marker)[0]].astype(np.int64) if len(d) else np.zeros(0, np.int64)
        self.markers.append(mk)

    def _add_report(self, an: Analysis) -> None:
        """A slice's report into the process's: what adds up, which of its keys differ between slices, and the
        first and the last dispatch's times."""
        p, d, r = an.proc, an.proc.d, an.report
        # the report: what adds up, and which of its keys are not the same in every slice
        rep = {k: v for k, v in r.items() if k not in REPORT_LATER}
        if self.rep0 is None:
            self.rep0, self.step_fields = rep, p.step_fields
        for k, v in rep.items():
            v0 = self.rep0.get(k)
            if k in ("steps", "records") and isinstance(v, dict) and isinstance(v0, dict):
                self.rep_differs |= {f"{k}.{x}" for x in set(v) | set(v0) if x not in v or x not in v0 or v[x] != v0[x]}
            elif v != v0:
                self.rep_differs.add(k)
        self.rep_disp.update(r["dispatches"])
        self.rep_steps.update({k: v for k, v in r["steps"].items() if k in STEP_SUMS})
        self.rep_api += r["records"]["api"]
        if len(d):
            t0, t1 = int(d["start"].min()), int(d["end"].max())
            self.t_first = t0 if self.t_first is None else min(self.t_first, t0)
            self.t_last = max(self.t_last, t1)

    def _add_times(self, an: Analysis, rows: np.ndarray) -> None:
        """A slice's GPU time and kernels by attribution, its kernels with no scope, and what it says of the
        steps. ``rows``: its dispatches' rows in the file."""
        p, d, r = an.proc, an.proc.d, an.report
        # times and counts, as Analysis._report takes them: the work is every kernel but the markers and the
        # profiler's own, and times leave the counter steps out
        work = (~an.is_marker & ~an.is_profiler) if len(d) else np.zeros(0, bool)
        timed = work & ~an.untimed
        dur = (d["end"] - d["start"]).astype(np.int64) if len(d) else np.zeros(0, np.int64)
        self.t_work += int(dur[timed].sum())
        self.t_attr += int(dur[timed & (an.scope > 0)].sum())
        if len(p.ops):
            self.t_op += int(dur[timed & (an.cpu_op >= 0)].sum())
        self.t_range += int(dur[timed & (an.nvtx >= 0)].sum())
        hw = an.how[work]
        for h, first, n in zip(*np.unique(hw, return_index=True, return_counts=True)):
            e = self.how.setdefault(HOW_NAMES[int(h)], [0, int(rows[np.nonzero(work)[0][first]])])
            e[0], e[1] = e[0] + int(n), min(e[1], int(rows[np.nonzero(work)[0][first]]))
        sel = timed & (an.scope == 0)
        kids, inv = np.unique(d["kernel_id"][sel], return_inverse=True)
        counts = np.bincount(inv, minlength=len(kids))
        times = np.bincount(inv, weights=dur[sel], minlength=len(kids))
        for k, c, t in zip(kids.tolist(), counts.tolist(), times.tolist()):
            e = self.un.setdefault(int(k), [0, 0])
            e[0], e[1] = e[0] + int(c), e[1] + int(t)
            self.names[int(k)] = short_name(an.kernel_name.get(int(k), str(k)))
        if "kernels_outside_any_step" in r["steps"]:  # the process has steps: a slice with none says so too
            self.has_steps = True
            self.outside += int(r["steps"].get("kernels_outside_any_step") or 0)
            self.one_step &= bool(r["steps"].get("every_kernel_in_exactly_one_step"))
        elif work.any():
            self.one_step = False

    def _add_copies(self, an: Analysis) -> None:
        """A slice's copies into the process's, where it records them."""
        p, r = an.proc, an.report
        # the copies, as Analysis._copies_report
        cr = r.get("copies")
        if cr is not None:
            c = p.copies
            cdur = np.where(an.copy_untimed, 0, (c["end"] - c["start"]).astype(np.int64))
            self.t_copies_attr += int(cdur[an.copy_scope > 0].sum())
            crows = p.rows.get("copies.bin", np.zeros(0, np.int64))
            for h, first, n in zip(*np.unique(an.copy_how, return_index=True, return_counts=True)):
                e = self.copy_how.setdefault(HOW_NAMES[int(h)], [0, int(crows[first])])
                e[0], e[1] = e[0] + int(n), min(e[1], int(crows[first]))
            m = self.copies
            if m is None:
                m = self.copies = {"count": 0, "gpu_time_ns": 0, "in_a_step": 0, "step_rule": Counter(), "by_name": {}}
            for k in ("count", "gpu_time_ns", "in_a_step"):
                m[k] += cr[k]
            m["step_rule"].update(cr["step_rule"])
            for nm, v in cr["by_name"].items():
                e = m["by_name"].setdefault(nm, {"count": 0, "bytes": 0, "gpu_time_ns": 0})
                for k in e:
                    e[k] += v[k]

    def _add_graphs(self, an: Analysis) -> None:
        """A slice's graphs into the process's."""
        # the graphs: one entry a capture (or a reason), its counts added, its queues united
        for g in an.graphs:
            e = self.graphs.get(graph_key(g))
            if e is None:
                self.graphs[graph_key(g)] = e = {**g, "_queues": set(g.get("replay_queue_ids") or [])}
                continue
            for k in GRAPH_SUMS:
                if k in g:
                    e[k] = e.get(k, 0) + g[k]
            e["_queues"] |= set(g.get("replay_queue_ids") or [])
            if g.get("joined") and not e.get("joined"):  # joined in a later slice: that slice's fields
                e.update({k: v for k, v in g.items() if k not in GRAPH_SUMS and k != "replay_queue_ids"})
            for k, v in g.items():
                e.setdefault(k, v)

    def merged_graphs(self) -> List[dict]:
        """The process's graphs, in the order a whole process has them."""
        out = []
        for key in sorted(self.graphs):
            g = dict(self.graphs[key])
            queues = g.pop("_queues")
            if "replay_queue_ids" in g:
                g["replay_queue_ids"] = sorted(queues)
                g["replay_queues"] = len(queues)
            if g.get("joined"):
                g["reason"] = None
            out.append(g)
        return out

    def facts(self) -> dict:
        ops = os.path.join(self.plan.path, "ops.bin")
        return {
            **self.facts0,
            "has_work": self.has_work,
            "op_tree": os.path.exists(ops) and os.path.getsize(ops) >= OP_DT.itemsize,
            "incomplete": bool(self.engine) and not self.cov0["records_complete"],
            "engine_steps": [
                {"step": s, "fields": {"phase": ENGINE, "fingerprint": fp}}
                for _, s, fp in sorted(self.engine, key=lambda e: (e[0], e[1]))
            ],
        }

    def merged_copies(self) -> Optional[dict]:
        """The process's copies as its report has them (Analysis._copies_report); None where it records none."""
        m = self.copies
        if m is None:
            return None
        return {
            "count": m["count"],
            "gpu_time_ns": m["gpu_time_ns"],
            "attributed_share": (self.t_copies_attr / m["gpu_time_ns"]) if m["gpu_time_ns"] else None,
            "attributed_by": _in_file_order(self.copy_how),
            "in_a_step": m["in_a_step"],
            "step_rule": {k: int(m["step_rule"].get(k, 0)) for k in ("gpu time", "cpu owner")},
            "by_name": {k: m["by_name"][k] for k in sorted(m["by_name"])},
        }

    def _same(self, key: str, value):
        """``value``, the process's own, where every slice has it; an error where they differ."""
        if key in self.rep_differs:
            raise ValueError(f"the slices of one process disagree on its report's {key}")
        return value

    def _report_steps(self) -> dict:
        """The report's ``steps`` from the slices': the counts added up, what is said of consecutive steps said
        of the plan's, and the rest the process's own."""
        r0, plan, s, same = self.rep0, self.plan, self.rep_steps, self._same
        steps: dict = {}
        for k, v in r0["steps"].items():
            if k in STEPS_LATER:
                continue
            if k in STEP_SUMS:
                steps[k] = int(s[k])
            elif k == "named_steps":
                phases = [self.step_fields.get(x, {}).get("phase", "unnamed") for x in plan.step_ids.tolist()]
                steps[k] = dict(Counter(ph for ph in phases if ph != ENGINE))
            elif k in ("overlapping_steps", "max_step_overlap_ns"):
                ended, begins = plan.step_end[:-1].astype(np.int64), plan.step_start[1:].astype(np.int64)
                ov = (ended - begins)[begins < ended]
                steps[k] = int(len(ov)) if k == "overlapping_steps" else (int(ov.max()) if len(ov) else 0)
            elif k == "every_kernel_in_exactly_one_step":
                steps[k] = (
                    s["kernels_inside_more_than_one_step"] == 0
                    and s["kernels_straddling_a_step_end"] == 0
                    and s["kernels_outside_any_step"] == 0
                    and s["side_stream_kernels_owned"] == s["side_stream_kernels"]
                )
            elif k == "every_kernel_after_first_engine_step_in_one_step":
                steps[k] = (
                    s["kernels_outside_any_step_after_first_engine_step"] == 0
                    and s["kernels_inside_more_than_one_step"] == 0
                )
            else:
                steps[k] = same(f"steps.{k}", v)
        return steps

    def report(self) -> dict:
        """The process's report (Analysis.report) from its slices', in its own order of keys, but for the keys
        of REPORT_LATER and, in ``steps``, of STEPS_LATER.

        - Counts and times add up: the dispatches, the GPU time, the steps' counts (STEP_SUMS), the copies, the
          API calls. Shares and the dispatch rate are taken from the sums, as the analysis takes them.
        - What a whole process orders by its rows (``attributed_by``) is in the order of each entry's first row
          in the file.
        - What is said of consecutive steps is said of the plan's: the steps that overlap, and the named steps
          in the steps' order.
        - Any other value is the process's own, the same in every slice (its label, its context, its buffer,
          whether its records are complete, the rule for the other queues): carried as it is. A value this
          does not know and that differs between slices is an error, not a guess."""
        r0, same = self.rep0, self._same
        steps = self._report_steps()
        span = (self.t_last - self.t_first) if self.t_first is not None else 0
        out: dict = {}
        for k, v in r0.items():
            if k == "dispatch_rate_per_s":
                out[k] = round(self.dispatches / (span / 1e9), 1) if span else None
            elif k == "dispatches":
                out[k] = {x: int(self.rep_disp[x]) for x in v}
            elif k == "gpu_time_ns":
                out[k] = {"work": self.t_work, "attributed": self.t_attr}
            elif k == "attributed_share":
                out[k] = (self.t_attr / self.t_work) if self.t_work else None
            elif k == "attributed_by":
                out[k] = _in_file_order(self.how)
            elif k == "steps":
                out[k] = steps
            elif k == "copies":
                out[k] = self.merged_copies()
            elif k == "records":
                out[k] = {x: (self.rep_api if x == "api" else same(f"records.{x}", y)) for x, y in v.items()}
            else:
                out[k] = same(k, v)
        return out

    def coverage(self) -> dict:
        un, un_t = Counter(), Counter()
        for k in sorted(self.un):  # by kernel id, as a whole process meets them
            un[self.names[k]] += self.un[k][0]
            un_t[self.names[k]] += self.un[k][1]
        graphs = self.merged_graphs()
        return {
            **self.cov0,
            "attributed_share": (self.t_attr / self.t_work) if self.t_work else None,
            "attributed_by": _in_file_order(self.how),
            "unattributed": [{"kernel": k, "count": un[k], "gpu_time_ns": un_t[k]} for k, _ in un.most_common(50)][:10],
            "graph_replays_refused": sum(
                g.get("replays_refused", g["replays"] if not g["joined"] else 0) for g in graphs
            ),
            "graph_replays": sum(g["replays"] for g in graphs),
            "kernels_outside_any_step": self.outside if self.has_steps else None,
            "every_kernel_in_exactly_one_step": self.one_step if self.has_steps else None,
            "cpu_ops_gpu_time_share": ((self.t_op / self.t_work) if self.t_work else None)
            if self.facts()["op_tree"]
            else None,
            "copies": self.merged_copies(),
            "nvtx_gpu_time_share": ((self.t_range / self.t_work) if self.t_work else None)
            if os.path.exists(os.path.join(self.plan.path, "ranges.bin"))
            else None,
        }

    def proc(self) -> dict:
        return {**self.proc0, "dispatches": self.dispatches}

    def all_markers(self) -> dict:
        keys = list(self.markers[0])
        out = {k: np.concatenate([m[k] for m in self.markers]) for k in keys}
        order = np.argsort(out["seq"], kind="stable")
        return {k: v[order] for k, v in out.items()}

    def side_dicts(self) -> dict:
        from ruppell.db.worker import graph_rows

        return {**self.side0, "graphs": graph_rows(self.merged_graphs())}


#: Where a row of the census part's load (census.part) says whether its step was traced, and whether it is left
#: out of timing: the two values a slice knows of its own steps only.
LOAD_TRACED, LOAD_UNTIMED = 7, 9


class CensusMerge:
    """A process's census part (ruppell.census.part) from its slices' parts, equal to the whole process's.

    Every row of it is a step's, and a step is in one slice: both of its markers are, and so is every kernel
    the analysis puts in it. So the rows are the slices' rows, put in the whole process's order:
    - ``steps``: by the step's start on the GPU, as the analysis orders its steps;
    - ``scopes``: the steps in that order, a step's scopes as its slice has them (by scope id);
    - ``scope_table``: the slices' entries together, by scope id. A scope's id is the process's.
    What belongs to the process is the same in every slice, which reads the steps' fields, their host times
    and the clock whole: its label, its clock offset, whether its records are complete, and the ``load`` rows
    but for two values a slice knows of its own steps only, which are taken from all slices together (whether
    the step was traced, and whether it is left out of timing). Any other value must be the same in every
    slice, and is carried as it is: a value this does not know and that differs is an error, not a guess.

    ``add`` is called with every slice's analysis, also one whose part is None (a slice of counter steps
    only still has traced steps)."""

    def __init__(self):
        self.parts: List[dict] = []
        self.traced: set = set()
        self.untimed: set = set()

    def add(self, an: Analysis) -> None:
        from ruppell import census

        self.traced |= {s["step"] for s in an.step_list}
        self.untimed |= set(an.untimed_step_ids)
        cp = census.part(an)
        if cp is not None:
            self.parts.append(cp)

    def part(self) -> Optional[dict]:
        """The process's census part, or None where the whole process has none (no slice has one)."""
        if not self.parts:
            return None
        first = self.parts[0]
        steps = sorted((s for cp in self.parts for s in cp["steps"]), key=lambda s: (s["start_ns"], s["step"]))
        place = {s["step"]: i for i, s in enumerate(steps)}
        cols = {k: np.concatenate([np.asarray(cp["scopes"][k]) for cp in self.parts]) for k in first["scopes"]}
        # a step's rows are together and by scope in its slice: only the steps' order is the process's
        order = np.argsort(np.array([place[int(s)] for s in cols["step"].tolist()], np.int64), kind="stable")
        table: Dict[str, dict] = {}
        for cp in self.parts:
            table.update(cp["scope_table"])
        load = [tuple(self._flags(row)) for row in first["load"]]
        for cp in self.parts[1:]:
            if [tuple(self._flags(row)) for row in cp["load"]] != load:
                raise ValueError("the slices of one process disagree on its recorded steps (the census part's load)")
        out = {
            "steps": steps,
            "scopes": {k: v[order] for k, v in cols.items()},
            "scope_table": {k: table[k] for k in sorted(table, key=int)},
            "load": load,
            "counter_steps_left_out": len(self.untimed),
        }
        for k, v in first.items():
            if k in out:
                continue
            if any(cp[k] != v for cp in self.parts[1:]):
                raise ValueError(f"the slices of one process disagree on its census part's {k}")
            out[k] = v
        return {k: out[k] for k in first}  # in the part's own order of keys

    def _flags(self, row: tuple) -> list:
        """A load row with what a slice knows of its own steps only taken from every slice."""
        r = list(row)
        if len(r) > LOAD_UNTIMED:
            r[LOAD_TRACED], r[LOAD_UNTIMED] = r[1] in self.traced, r[1] in self.untimed
        return r


def worker(proc_dir: str, part_path: str, dispatches_per_slice: int) -> Optional[dict]:
    """One process of a ruppell run, analysed in slices of about ``dispatches_per_slice`` dispatches: what
    db.worker.ruppell_worker returns for the process whole, with the part in one file a slice. None when the
    process is one slice (a process that small is analysed whole)."""
    from ruppell.db.builder import EXTRA_COLS, PART_ROWS, SIDE_TABLES, _peak_rss_mb, need
    from ruppell.db.worker import _write_side, write_counter_sides

    _, pa = need()
    import pyarrow.parquet as pq

    t0 = time.time()
    plan = SlicePlan(proc_dir, dispatches_per_slice=dispatches_per_slice)
    if len(plan) < 2:
        return None
    merge = RankMerge(plan)
    block = max(1, int(os.environ.get("RUPPELL_DB_PART_ROWS", PART_ROWS)))
    part = write_sliced_part(plan, part_path, Writing(pa, pq, block, EXTRA_COLS), each=merge.add)
    facts = merge.facts()
    out = {
        "facts": facts,
        "part": None,
        "coverage": None,
        "proc": merge.proc(),
        "markers": merge.all_markers(),
        "analysis_s": round(sum(s["analysis_s"] for s in part["slices"]), 2),
    }
    if facts["has_work"]:
        out["coverage"] = merge.coverage()
        out["part"] = {**part, "inst_max": -1, "path": None}  # the database numbers the op invocations
        t1 = time.time()
        # the process's other records, as they are in the files: a block at a time, through a memory map
        files = {"api": ("api.bin", API_DT), "ops": ("ops.bin", OP_DT), "ranges": ("ranges.bin", RANGE_DT)}
        out["side"] = {}
        for t, (attr, cols) in SIDE_TABLES.items():
            name, dt = files[attr]
            f = os.path.join(proc_dir, name)
            n = os.path.getsize(f) // dt.itemsize if os.path.exists(f) else 0
            rec = np.memmap(f, dtype=dt, mode="r", shape=(n,)) if n else np.zeros(0, dt)
            path = part_path.replace(".parquet", f"-{t}.parquet")
            out["side"][t] = (path, _write_side(rec, cols, path, pa))
        out["side"].update(write_counter_sides(proc_dir, part_path, pa))
        out["side_dicts"] = merge.side_dicts()
        out["side_s"] = round(time.time() - t1, 2)
    else:
        for s in part["slices"]:
            if os.path.exists(s["path"]):
                os.remove(s["path"])
    out["worker_s"] = round(time.time() - t0, 2)
    out["peak_rss_mb"] = _peak_rss_mb()
    return out
