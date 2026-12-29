# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Chrome trace (Trace Event Format JSON) from a run directory.

A run holds one directory per traced process, or is one process itself.
Each process gets:
- a host process: one thread per launching CPU thread, HIP API calls;
- one GPU process per agent it used: one thread per hardware queue (with
  overlap lanes: a track cannot hold overlapping slices, and kernels on one
  queue can overlap by a few hundred ns), a "steps" track and a
  "ruppell markers" track;
- flow arrows from each launching call to the kernels it produced.

`steps=(A, B)` exports a window: the engine steps A..B of every process (or,
for runs without engine steps, the steps A..B), with the kernels and calls
that start inside it. The census always covers every step.

A window is made from the slice of each process that holds it, not from the
whole process (ruppell.export.window): the trace is the same, and the run's
validation report, which the trace carries, is read from the run database.
Where that cannot be done (no DuckDB, a database built in slices), every
process is analysed whole, as for an export without a window.

Timestamps are the SDK's, shared by processes on one node; the validation
block reports the clock-pair spread between processes.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from ruppell.engine import (
    COPY_MEMSET,
    HOW_NAMES,
    OP_ATEN,
    OP_SCOPE,
    RANGE_MARK,
    RANGE_PUSH,
    RANGE_START,
    Analysis,
    analyze_run,
    short_name,
)
from ruppell.export import window
from ruppell.limits import is_collective
from ruppell.validate import report as run_report

PROCESS_NAME = "process_name"
THREAD_NAME = "thread_name"
MARKER = "marker"
NVTX = "nvtx"
LAUNCH = "launch"

STEPS_TID = 0  # lanes 0..99
MARKERS_TID = 100  # lanes 100..199; queue q uses (q + 1) * 1000 + lane
COPIES_TID = 200  # lanes 200..299: memory copies and sets on the GPU they touch
NVTX_TID = 1 << 30  # a host thread's NVTX (ROCTX) ranges: their own track, NVTX_TID + the thread id
PIDS_A_PROCESS = 100  # a process's GPUs take the trace's pids from 10000 + 100 * its number


def _lanes(items: List[Tuple[int, int, int]]) -> Dict[int, int]:
    """items: (start, end, key). key -> first free lane."""
    ends: List[int] = []
    out: Dict[int, int] = {}
    for s, e, k in sorted(items):
        for li, le in enumerate(ends):
            if le <= s:
                ends[li] = e
                out[k] = li
                break
        else:
            ends.append(e)
            out[k] = len(ends) - 1
    return out


def _window(a: Analysis, steps: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    plan = getattr(a.proc, "plan", None)
    if steps is not None and plan is not None:
        return plan.span(steps)  # a slice of the process: the window's span is the process's
    if steps is None or not a.step_list:
        return None
    lo, hi = steps
    engine = [s for s in a.step_list if s["fields"].get("phase") == "engine"]
    pool = engine if engine else a.step_list
    sel = [s for s in pool if lo <= s["step"] <= hi]
    if not sel:
        return (0, 0)
    return (min(s["start"] for s in sel), max(s["end"] for s in sel))


def _kept(w: Optional[Tuple[int, int]], starts: np.ndarray) -> np.ndarray:
    """Which of ``starts`` the window's span ``w`` holds: every one where there is no window."""
    if w is None:
        return np.ones(len(starts), bool)
    return (starts >= w[0]) & (starts <= w[1])


def _first_time(analyses: List[Analysis], windows: list) -> int:
    """The earliest record the trace keeps, over every process: its timestamps count from there."""
    t0 = None
    for a, w in zip(analyses, windows):
        for arr in (a.proc.d["start"], a.proc.api["start"], a.proc.ops["t0"], a.proc.copies["start"]):
            m = _kept(w, arr)
            if m.any():
                v = int(arr[m].min())
                t0 = v if t0 is None else min(t0, v)
    return t0 or 0


class _Trace:
    """A trace being built: its events, the time their timestamps count from, and how many overlap lanes its
    GPU threads were given."""

    def __init__(self, t0: int):
        self.t0 = t0
        self.events: List[dict] = []
        self.lanes_added = 0

    def us(self, t) -> float:
        """A record's time, in the trace's microseconds."""
        return round((int(t) - self.t0) / 1000.0, 3)


class _Part:
    """One process's part of a trace: the process, the window's span in it, and where its events go (its host
    process, the GPU process of each agent it used, and the thread of each dispatch the trace keeps)."""

    def __init__(self, k: int, a: Analysis, w: Optional[Tuple[int, int]]):
        self.k = k  # the process's place in the run
        self.a = a
        self.w = w
        self.host_pid = 10 * k + 1
        p, d = a.proc, a.proc.d
        # a slice of the process (a window's): a record's index here is not its index in the file, and a
        # replay's number counts from the slice's first
        rows = getattr(p, "rows", {})
        self.drow, self.rrow = rows.get("dispatch.bin"), rows.get("ranges.bin")
        self.shift = getattr(a, "replay_shift", None)
        dm = _kept(w, d["start"]) if len(d) else np.zeros(0, bool)
        self.idx = np.nonzero(dm)[0]
        self.agents: Dict[int, int] = {}
        for ag in sorted({int(x) for x in d["agent_id"][self.idx]}):
            self.agents[ag] = 10000 + PIDS_A_PROCESS * k + len(self.agents)
        self.gpu_pid = next(iter(self.agents.values()), 10000 + PIDS_A_PROCESS * k)
        self.steps = [s for s in a.step_list if w is None or (s["start"] >= w[0] and s["start"] <= w[1])]
        self.step_lane = _lanes([(s["start"], s["end"], n) for n, s in enumerate(self.steps)])
        self.tid_of: Dict[int, int] = {}
        self.thread_names = self._threads()
        self.api_kept = _kept(w, p.api["start"]) if len(p.api) else np.zeros(0, bool)
        self.api_by_corr: dict = {}  # the launching calls kept, by correlation id: filled with their events

    def _queue_numbers(self) -> Dict[tuple, int]:
        """Each agent's queues among the dispatches kept, numbered from 1 in the agent."""
        d, idx = self.a.proc.d, self.idx
        qindex: Dict[tuple, int] = {}
        for ag, q in sorted({(int(x), int(y)) for x, y in zip(d["agent_id"][idx], d["queue_id"][idx])}):
            qindex[(ag, q)] = 1 + sum(1 for kk in qindex if kk[0] == ag)
        return qindex

    def _tracks(self) -> Dict[tuple, List[Tuple[int, int, int]]]:
        """The dispatches kept, by track: an agent's markers, or one of its queues."""
        a, d = self.a, self.a.proc.d
        by_track: Dict[tuple, List[Tuple[int, int, int]]] = {}
        for i in self.idx.tolist():
            ag = int(d["agent_id"][i])
            track = (ag, MARKER) if a.is_marker[i] else (ag, int(d["queue_id"][i]))
            by_track.setdefault(track, []).append((int(d["start"][i]), int(d["end"][i]), i))
        return by_track

    def _threads(self) -> Dict[Tuple[int, int], str]:
        """Give each dispatch kept its thread (``tid_of``): a lane of its queue's track, or of the markers'. The
        labels of those threads and of the steps' lanes, by GPU process and thread."""
        qindex = self._queue_numbers()
        names: Dict[Tuple[int, int], str] = {}
        for (ag, q), items in self._tracks().items():
            pid = self.agents[ag]
            for i, lane in _lanes(items).items():
                if q == MARKER:
                    tid = MARKERS_TID + lane
                    label = "ruppell markers" + (f" (overlap {lane})" if lane else "")
                else:
                    qi = qindex[(ag, q)]
                    tid = (qi + 1) * 1000 + lane
                    label = f"queue {qi} ({q:#x})" + (f" (overlap {lane})" if lane else "")
                self.tid_of[i] = tid
                names[(pid, tid)] = label
        for lane in self.step_lane.values():
            names[(self.gpu_pid, STEPS_TID + lane)] = "steps (GPU markers)" + (f" (overlap {lane})" if lane else "")
        return names


def _host_names(trace: _Trace, part: _Part) -> None:
    """The host process's name, and its place among the processes."""
    p, k, host_pid = part.a.proc, part.k, part.host_pid
    trace.events.append(
        {
            "ph": "M",
            "name": PROCESS_NAME,
            "pid": host_pid,
            "args": {"name": f"{p.label}: host (HIP API)"},
        }
    )
    trace.events.append({"ph": "M", "name": "process_sort_index", "pid": host_pid, "args": {"sort_index": 10 * k}})


def _gpu_names(trace: _Trace, part: _Part) -> None:
    """The names of the GPU processes (one an agent; one for a process that used none) and of their threads.
    The overlap lanes among the threads are counted."""
    ev, p, names = trace.events, part.a.proc, part.thread_names
    for ag, pid in part.agents.items():
        ev.append(
            {
                "ph": "M",
                "name": PROCESS_NAME,
                "pid": pid,
                "args": {"name": f"{p.label}: GPU agent {ag}"},
            }
        )
        ev.append({"ph": "M", "name": "process_sort_index", "pid": pid, "args": {"sort_index": pid}})
    if not part.agents:
        ev.append({"ph": "M", "name": PROCESS_NAME, "pid": part.gpu_pid, "args": {"name": f"{p.label}: GPU"}})
    for (pid, tid), label in sorted(names.items()):
        ev.append({"ph": "M", "name": THREAD_NAME, "pid": pid, "tid": tid, "args": {"name": label}})
        ev.append({"ph": "M", "name": "thread_sort_index", "pid": pid, "tid": tid, "args": {"sort_index": tid}})
    trace.lanes_added += sum(1 for n in names.values() if "(overlap" in n)


def _step_events(trace: _Trace, part: _Part) -> None:
    """A slice for each step kept, on the steps' track of the process's first GPU."""
    us = trace.us
    for n, s in enumerate(part.steps):
        args = {"step": s["step"], **s["fields"]}
        trace.events.append(
            {
                "ph": "X",
                "cat": "step",
                "name": f"step {s['step']}",
                "pid": part.gpu_pid,
                "tid": STEPS_TID + part.step_lane[n],
                "ts": us(s["start"]),
                "dur": us(s["end"]) - us(s["start"]),
                "args": args,
            }
        )


def _dispatch_args(r, nm: str) -> dict:
    """The fields of a dispatch's record ``r`` (kernel ``nm``), as its event's arguments."""
    return {
        "kernel": nm,
        "corr": int(r["corr"]),
        "dispatch_id": int(r["dispatch_id"]),
        "queue": hex(int(r["queue_id"])),
        "grid": [int(r["gx"]), int(r["gy"]), int(r["gz"])],
        "workgroup": [int(r["wx"]), int(r["wy"]), int(r["wz"])],
    }


def _launched_by(part: _Part, i: int, nm: str, args: dict) -> str:
    """What launched kernel ``i`` (named ``nm``), added to its arguments: its ranges, its collective call, the
    collectives library's own record of it and its scope. Its label: the kernel's short name, after the scope's
    name or, with no scope, the innermost range's."""
    a = part.a
    label = short_name(nm)
    if is_collective(nm):
        args["ruppell_limits"] = ["collective-wait"]
    sc = a.scope_info(int(a.scope[i])) if a.scope[i] > 0 else None
    if a.nvtx[i] >= 0:  # NVTX (ROCTX) ranges, outermost first; they sit outside the scope
        args["nvtx"] = a.range_path(int(a.nvtx[i]))
    if a.coll[i] > 0:  # the collective call that launched it, beside its scope
        args["collective"] = a.coll_info(int(a.coll[i]))
    nc = a.nccl_info(i)  # NCCL's own record of it (nccl.tsv)
    if nc:
        args["nccl"] = nc
    if sc:
        args["scope"] = sc
        label = f"{sc['name']} · {label}"
    elif a.nvtx[i] >= 0:
        label = f"{args['nvtx'][-1]} · {label}"
    return label


def _ran_as(part: _Part, i: int, args: dict) -> None:
    """How kernel ``i`` ran, added to its arguments: how it got its scope, the graph replay it was part of, its
    CPU operation and its step."""
    a, shift = part.a, part.shift
    args["attribution"] = HOW_NAMES[int(a.how[i])]
    if a.graph[i] >= 0:
        args["graph"] = {
            "key": a.graphs[int(a.graph[i])]["key"],
            "replay": int(a.replay[i]) + (int(shift[int(a.graph[i])]) if shift is not None else 0),
            "node": int(a.node[i]),
        }
    if a.cpu_op[i] >= 0:
        oi = a.op_info(int(a.cpu_op[i]))
        args["op"] = {"name": oi["name"], "dims": oi["dims"], "types": oi["types"]}
    if a.step[i] >= 0:
        args["step"] = int(a.step[i])
        if a.step_rule[i] == 2:
            args["step_by"] = "launching step (side stream)"
            if a.outside_owner[i]:
                args["runs_outside_its_step"] = True


def _kernel_events(trace: _Trace, part: _Part) -> None:
    """A slice for each dispatch kept, on its thread: a kernel with what launched it and how it ran, or a step
    marker."""
    a, d, us = part.a, part.a.proc.d, trace.us
    for i in part.idx.tolist():
        r = d[i]
        nm = a.kernel_name.get(int(r["kernel_id"]), str(int(r["kernel_id"])))
        args = _dispatch_args(r, nm)
        if a.is_marker[i]:
            cat, label = MARKER, "step marker"
        else:
            cat, label = "kernel", _launched_by(part, i, nm, args)
            _ran_as(part, i, args)
        trace.events.append(
            {
                "ph": "X",
                "cat": cat,
                "name": label,
                "pid": part.agents[int(r["agent_id"])],
                "tid": part.tid_of[i],
                "ts": us(r["start"]),
                "dur": us(r["end"]) - us(r["start"]),
                "args": args,
            }
        )


def _copies_by_gpu(part: _Part) -> Dict[int, List[Tuple[int, int, int]]]:
    """The copies and sets kept, by the GPU process each is drawn in: the first of its destination and its
    source that is an agent the process used, else the process's first GPU."""
    c, agents = part.a.proc.copies, part.agents
    ci = np.nonzero(_kept(part.w, c["start"]))[0] if len(c) else np.zeros(0, np.int64)
    by_pid: Dict[int, List[Tuple[int, int, int]]] = {}
    for j in ci.tolist():
        pid = next(
            (agents[dv] for dv in (int(c["dst_device"][j]), int(c["src_device"][j])) if dv in agents), part.gpu_pid
        )
        by_pid.setdefault(pid, []).append((int(c["start"][j]), int(c["end"][j]), j))
    return by_pid


def _copy_lane_names(trace: _Trace, pid: int, lanes: Dict[int, int]) -> None:
    """The names of the copies' threads in one GPU process: a thread a lane."""
    for lane in sorted(set(lanes.values())):
        trace.events.append(
            {
                "ph": "M",
                "name": THREAD_NAME,
                "pid": pid,
                "tid": COPIES_TID + lane,
                "args": {"name": "copies" + (f" (overlap {lane})" if lane else "")},
            }
        )
        trace.events.append(
            {
                "ph": "M",
                "name": "thread_sort_index",
                "pid": pid,
                "tid": COPIES_TID + lane,
                "args": {"sort_index": COPIES_TID + lane},
            }
        )


def _copy_event(trace: _Trace, part: _Part, j: int, pid: int, lane: int) -> None:
    """A slice for copy or set ``j``, on lane ``lane`` of the copies' track in GPU process ``pid``."""
    a, us = part.a, trace.us
    x = a.proc.copies[j]
    args = {"bytes": int(x["bytes"]), "corr": int(x["corr"]), "attribution": HOW_NAMES[int(a.copy_how[j])]}
    if x["kind"] == COPY_MEMSET:
        args["value"] = int(x["value"])
    label = a.copy_names[j]
    sc = a.scope_info(int(a.copy_scope[j])) if a.copy_scope[j] > 0 else None
    if sc:
        args["scope"] = sc
        label = f"{sc['name']} · {label}"
    if a.copy_step[j] >= 0:
        args["step"] = int(a.copy_step[j])
    trace.events.append(
        {
            "ph": "X",
            "cat": "memcpy" if x["kind"] != COPY_MEMSET else "memset",
            "name": label,
            "pid": pid,
            "tid": COPIES_TID + lane,
            "ts": us(x["start"]),
            "dur": us(x["end"]) - us(x["start"]),
            "args": args,
        }
    )


def _copy_events(trace: _Trace, part: _Part) -> None:
    """Memory copies and sets (copies.bin): a "copies" track on the GPU each touches (a ROCm copy names agents;
    a device-to-host one's destination is the host)."""
    for pid, items in _copies_by_gpu(part).items():
        lanes = _lanes(items)
        _copy_lane_names(trace, pid, lanes)
        for j, lane in lanes.items():
            _copy_event(trace, part, j, pid, lane)


def _api_events(trace: _Trace, part: _Part) -> None:
    """A slice for each launching call kept, on its host thread. The calls are kept by correlation id, for the
    flow arrows."""
    p, us = part.a.proc, trace.us
    for j in np.nonzero(part.api_kept)[0].tolist():
        x = p.api[j]
        op = p.api_ops.get(int(x["op"]), f"hip_op_{int(x['op'])}")
        trace.events.append(
            {
                "ph": "X",
                "cat": "hip_api",
                "name": op,
                "pid": part.host_pid,
                "tid": int(x["thread_id"]),
                "ts": us(x["start"]),
                "dur": us(x["end"]) - us(x["start"]),
                "args": {"corr": int(x["corr"])},
            }
        )
        part.api_by_corr[int(x["corr"])] = x


def _op_events(trace: _Trace, part: _Part) -> None:
    """The CPU op tree (RUPPELL_CPU_OPS): aten ops and ruppell scopes, nested slices on the host threads, around
    the API calls they made."""
    a, p, us = part.a, part.a.proc, trace.us
    if not len(p.ops):
        return
    # aten ops and scopes only: a sequence-number record (RUPPELL_OP_SEQ)
    # holds the number in t1 and is no interval (exported as
    # scopes, they once read -33,811 s)
    om = _kept(part.w, p.ops["t0"]) & np.isin(p.ops["kind"], (OP_ATEN, OP_SCOPE))
    for j in np.nonzero(om)[0].tolist():
        r = p.ops[j]
        if int(r["kind"]) == OP_ATEN:
            sig = p.op_sigs.get(int(r["id"]), {})
            name, cat, oargs = (
                sig.get("name", "op"),
                "cpu_op",
                {"dims": sig.get("dims"), "types": sig.get("types")},
            )
        else:
            name, cat, oargs = a.scope_name(int(r["id"])) or str(int(r["id"])), "scope", {}
        trace.events.append(
            {
                "ph": "X",
                "cat": cat,
                "name": name,
                "pid": part.host_pid,
                "tid": int(r["thread_id"]),
                "ts": us(r["t0"]),
                "dur": us(r["t1"]) - us(r["t0"]),
                "args": oargs,
            }
        )


def _range_args(p, x) -> dict:
    """A range's domain, payload and category, as its event's arguments (``x``: its record)."""
    rargs = {"domain": p.range_names.get(int(x["name"]), ("?",))[0]}
    if 1 <= int(x["payload_type"]) <= 6:  # NVTX's scalar payloads; the bits as given
        rargs["payload"] = {"type": int(x["payload_type"]), "bits": int(x["payload"])}
    elif x["payload_type"]:  # an extension payload (NCCL's): a pointer, gone after the call
        rargs["payload"] = {"type": int(x["payload_type"]), "extension": True}
    if x["category"]:
        rargs["category"] = int(x["category"])
    return rargs


def _thread_range(trace: _Trace, part: _Part, j: int) -> None:
    """A push range as a slice, or a mark as an instant, on the ranges' own track of its thread."""
    a, us = part.a, trace.us
    x = a.proc.ranges[j]
    name, rargs = a.range_label(j), _range_args(a.proc, x)
    tid = NVTX_TID + int(x["thread_id"])
    if int(x["kind"]) == RANGE_PUSH:
        trace.events.append(
            {
                "ph": "X",
                "cat": NVTX,
                "name": name,
                "pid": part.host_pid,
                "tid": tid,
                "ts": us(x["t0"]),
                "dur": us(x["t1"]) - us(x["t0"]),
                "args": rargs,
            }
        )
    else:
        trace.events.append(
            {
                "ph": "i",
                "s": "t",
                "cat": NVTX,
                "name": name,
                "pid": part.host_pid,
                "tid": tid,
                "ts": us(x["t0"]),
                "args": rargs,
            }
        )


def _async_range(trace: _Trace, part: _Part, j: int) -> None:
    """A start/end range as an async slice: its begin and its end on the thread that started it."""
    a, k, rrow = part.a, part.k, part.rrow
    x = a.proc.ranges[j]
    name, rargs = a.range_label(j), _range_args(a.proc, x)
    rargs["end_thread"] = int(x["end_thread_id"])
    for ph, t in (("b", x["t0"]), ("e", x["t1"])):
        trace.events.append(
            {
                "ph": ph,
                "cat": NVTX,
                "name": name,
                "id": f"{k}.{j if rrow is None else int(rrow[j])}",
                "pid": part.host_pid,
                "tid": int(x["thread_id"]),
                "ts": trace.us(t),
                "args": rargs if ph == "b" else {},
            }
        )


def _range_events(trace: _Trace, part: _Part) -> None:
    """NVTX (ROCTX) ranges: push ranges as slices on a track of their own per thread (they need not nest with
    the op tree's slices), start/end ranges as async slices, marks as instants on that track."""
    rr = part.a.proc.ranges
    if not len(rr):
        return
    nvtx_tids = set()
    for j in np.nonzero(_kept(part.w, rr["t0"]))[0].tolist():
        kind = int(rr["kind"][j])
        if kind == RANGE_START:
            _async_range(trace, part, j)
        elif kind in (RANGE_PUSH, RANGE_MARK):
            nvtx_tids.add(int(rr["thread_id"][j]))
            _thread_range(trace, part, j)
    for t in sorted(nvtx_tids):
        trace.events.append(
            {
                "ph": "M",
                "name": THREAD_NAME,
                "pid": part.host_pid,
                "tid": NVTX_TID + t,
                "args": {"name": f"thread {t} nvtx"},
            }
        )


def _host_thread_names(trace: _Trace, part: _Part) -> None:
    """The names of the host threads that made the calls kept."""
    host_pid = part.host_pid
    for tid in sorted({int(t) for t in part.a.proc.api["thread_id"][part.api_kept]}):
        trace.events.append(
            {"ph": "M", "name": THREAD_NAME, "pid": host_pid, "tid": tid, "args": {"name": f"thread {tid}"}}
        )


def _flow_events(trace: _Trace, part: _Part) -> None:
    """A flow arrow from each launching call kept to each kernel it produced."""
    a, d, us = part.a, part.a.proc.d, trace.us
    k, drow = part.k, part.drow
    for i in part.idx.tolist():
        if a.is_marker[i]:
            continue
        x = part.api_by_corr.get(int(d["corr"][i]))
        if x is None:
            continue
        fid = k * 1_000_000_000_000 + (i if drow is None else int(drow[i]))
        # start 1 ns into the launching call (a replay's first kernels can
        # begin before hipGraphLaunch returns); end at the kernel's midpoint
        trace.events.append(
            {
                "ph": "s",
                "cat": LAUNCH,
                "name": LAUNCH,
                "id": fid,
                "pid": part.host_pid,
                "tid": int(x["thread_id"]),
                "ts": us(int(x["start"]) + min(1, int(x["end"] - x["start"]))),
            }
        )
        trace.events.append(
            {
                "ph": "f",
                "bp": "e",
                "cat": LAUNCH,
                "name": LAUNCH,
                "id": fid,
                "pid": part.agents[int(d["agent_id"][i])],
                "tid": part.tid_of[i],
                "ts": us(int(d["start"][i]) + int(d["end"][i] - d["start"][i]) // 2),
            }
        )


def _counter_events(trace: _Trace, part: _Part) -> None:
    """gray-parrot's device readings over the run as counter tracks on the GPU: the activity per
    reading (GPU, CU and MFMA busy, HBM GB/s; gray_parrot/pm.py)."""
    from ruppell.gray_parrot import pm

    mnames, m0, m1, mvals, _ = pm.samples(part.a.proc.path)
    if not len(m0):
        return
    keep = _kept(part.w, m0)
    for j, label in mnames.items():
        for r in np.nonzero(keep & ~np.isnan(mvals[:, j]))[0].tolist():
            x = mvals[r, j]
            trace.events.append(
                {
                    "ph": "C",
                    "cat": "counters",
                    "name": label,
                    "pid": part.gpu_pid,
                    "ts": trace.us(m0[r]),
                    "args": {"value": round(float(x), 4)},
                }
            )


def build(
    run_dir: str, flows: bool = True, steps: Optional[Tuple[int, int]] = None, floor: Optional[int] = None
) -> dict:
    """``floor``: with a window, the dispatches each process's slice is widened to (ruppell.slices.WINDOW_FLOOR)."""
    win = window.load(run_dir, steps, floor) if steps is not None else None
    res = analyze_run(run_dir) if win is None else None
    analyses: List[Analysis] = win["analyses"] if win is not None else res["analyses"]
    windows = [_window(a, steps) for a in analyses]
    trace = _Trace(_first_time(analyses, windows))
    for k, (a, w) in enumerate(zip(analyses, windows)):
        part = _Part(k, a, w)
        _host_names(trace, part)
        _gpu_names(trace, part)
        _step_events(trace, part)
        _kernel_events(trace, part)
        _copy_events(trace, part)
        _api_events(trace, part)
        _op_events(trace, part)
        _range_events(trace, part)
        _host_thread_names(trace, part)
        if flows:
            _flow_events(trace, part)
        _counter_events(trace, part)
    ev, lanes_added = trace.events, trace.lanes_added

    if win is not None:
        out = run_report.assemble(win["reports"], win["merge"], run_dir, run_report.Exported(steps, flows, lanes_added))
    else:
        out = _report(res, steps, flows, lanes_added, run_dir)
    return {"traceEvents": ev, "displayTimeUnit": "ns", "otherData": {"ruppell": out}}


def _report(
    res: dict,
    steps: Optional[Tuple[int, int]],
    flows: Optional[bool],
    lanes_added: Optional[int],
    run_dir: Optional[str] = None,
) -> dict:
    """The run's validation report: each process's, the limitations, the cross-rank merge and the schema
    (ruppell.validate.report has its two parts)."""
    parts = [run_report.part(a) for a in res["analyses"]]
    return run_report.assemble(parts, res["merge"], run_dir, run_report.Exported(steps, flows, lanes_added))


def report(run_dir: str) -> dict:
    """The validation report `export` writes to report.json, built without the Chrome trace (which a served
    run's full detail makes about 1 GB): for `ruppell check`. No trace, so flows and the
    lanes added are None."""
    return _report(analyze_run(run_dir), None, None, None, run_dir)


def export(run_dir: str, out_path: str, flows: bool = True, steps: Optional[Tuple[int, int]] = None) -> dict:
    trace = build(run_dir, flows=flows, steps=steps)
    with open(out_path, "w") as f:
        json.dump(trace, f, separators=(",", ":"))
    return trace["otherData"]["ruppell"]
