# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The collectives library's own records of its calls: reading them, and pairing them with the kernels."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np
from ruppell.analysis.records import _by_corr, _tsv

COLL = "coll"
SEND = "Send"
RECV = "Recv"
SENDRECV = "SendRecv"
#: an element's bytes, for the datatypes of 32 and of 64 bits
BYTES_32 = 4
BYTES_64 = 8

# ns per tick of RCCL's GPU timer when the run cannot measure it (_nccl_tick): wall_clock64 (ROCm 7.2),
# 100 MHz on gfx9
NCCL_TICK_NS = {"rocm": 10}


def _nccl_tick(tasks: List[dict], platform: str) -> dict:
    """ns per tick of the GPU timer in NCCL's channel times, measured against the tasks' host times
    (CLOCK_REALTIME, when the plugin saw the task): the median of (host, GPU) differences between
    the first timed task and each one at least 1 s later. Taken when within 1% of a whole number,
    the platform's otherwise (too short a run, or a timer that is neither)."""
    pts = sorted((k["t"], k["gpu_start"]) for k in tasks if k["gpu_start"])
    r = None
    if len(pts) > 1:
        h, g = np.array(pts, np.float64).T
        far = (h - h[0] >= 1e9) & (g > g[0])
        if far.any():
            r = float(np.median((h[far] - h[0]) / (g[far] - g[0])))
    n = round(r) if r else 0
    if n >= 1 and abs(r - n) <= 0.01 * n:
        return {"ns_per_tick": n, "measured_ns_per_tick": r, "source": "measured"}
    return {"ns_per_tick": NCCL_TICK_NS.get(platform, 1), "measured_ns_per_tick": r, "source": "platform"}


def _comm_line(x: List[str]) -> dict:
    """A communicator, from its line."""
    return {
        "name": x[2],
        "nodes": int(x[3]),
        "ranks": int(x[4]),
        "rank": int(x[5]),
        "interface": x[7] if len(x) > 7 else None,
    }


def _api_line(x: List[str]) -> dict:
    """An API call, from its line."""
    return {
        "kind": x[3],
        "func": x[4],
        "count": int(x[5]),
        "datatype": x[6],
        "graph_captured": x[9] == "1",
        "comm": int(x[1]),
        "root": int(x[7]),
        "t": int(x[10]),
    }


def _coll_task(x: List[str]) -> dict:
    """A collective's task, from its line."""
    return {
        "kind": COLL,
        "comm": int(x[1]),
        "id": int(x[2]),
        "api": int(x[3]),
        "seq": int(x[4]),
        "func": x[5],
        "count": int(x[6]),
        "datatype": x[7],
        "root": int(x[8]),
        "channels": int(x[9]),
        "warps": int(x[10]),
        "algo": x[11],
        "proto": x[12],
        "t": int(x[13]),
    }


def _p2p_task(x: List[str]) -> dict:
    """A point-to-point task, from its line."""
    return {
        "kind": "p2p",
        "comm": int(x[1]),
        "id": int(x[2]),
        "api": int(x[3]),
        "seq": None,
        "func": x[4],
        "count": int(x[5]),
        "datatype": x[6],
        "peer": int(x[7]),
        "channels": int(x[8]),
        "warps": None,
        "algo": None,
        "proto": None,
        "t": int(x[9]),
    }


class _NcclLines:
    """nccl.tsv's lines, taken in by kind: the communicators, the API calls and the tasks, each task's channel
    times (``spans`` from its chs line, ``chans`` from ch lines), and how many lines the plugin could not keep.
    """

    def __init__(self):
        self.comms: Dict[int, dict] = {}
        self.apis: Dict[int, dict] = {}
        self.tasks: List[dict] = []
        self.chans: Dict[int, list] = defaultdict(list)
        self.spans: Dict[int, tuple] = {}
        self.dropped = 0

    def take(self, x: List[str]) -> None:
        """One line of the file. A line that does not parse raises IndexError or ValueError."""
        if x[0] == "comm":
            self.comms[int(x[1])] = _comm_line(x)
        elif x[0] == "api":
            self.apis[int(x[2])] = _api_line(x)
        elif x[0] == COLL:
            self.tasks.append(_coll_task(x))
        elif x[0] == "p2p":
            self.tasks.append(_p2p_task(x))
        elif x[0] == "chs":
            self.spans[int(x[2])] = (int(x[3]), int(x[4]), int(x[5]))
        elif x[0] == "ch":
            self.chans[int(x[2])].append((int(x[3]), int(x[4]), int(x[5])))
        elif x[0] == "drop":
            self.dropped += int(x[1])


def _time_tasks(lines: _NcclLines) -> None:
    """Each task's start and stop on the GPU over its channels, in the timer's own ticks, how many of its
    channels were timed, and whether its call was captured into a graph."""
    tasks, chans, spans, apis = lines.tasks, lines.chans, lines.spans, lines.apis
    for k in tasks:
        ch = [c[1:] for c in chans.get(k["id"], []) if c[2]]
        n, sp = len(ch), spans.get(k["id"])
        if sp and sp[0]:
            ch.append(sp[1:])
            n += sp[0]
        k["gpu_start"] = min(c[0] for c in ch) if ch else None
        k["gpu_stop"] = max(c[1] for c in ch) if ch else None
        k["channels_timed"] = n
        k["graph_captured"] = apis.get(k["api"], {}).get("graph_captured", False)


def _untasked_calls(apis: Dict[int, dict], tasks: List[dict]) -> List[dict]:
    """The collective API calls that made no task, each as a launch of its own, from the call."""
    made = {k["api"] for k in tasks}
    return [
        {
            "kind": "api",
            "comm": a["comm"],
            "id": i,
            "api": i,
            "seq": None,
            "func": a["func"],
            "count": a["count"],
            "datatype": a["datatype"],
            "root": a["root"],
            "channels": None,
            "warps": None,
            "algo": None,
            "proto": None,
            "t": a["t"],
            "gpu_start": None,
            "gpu_stop": None,
            "channels_timed": 0,
            "graph_captured": a["graph_captured"],
        }
        for i, a in apis.items()
        if a["kind"] == COLL and i not in made
    ]


def _read_nccl(path: str, platform: str) -> Optional[dict]:
    """nccl.tsv, ruppell's NCCL profiler plugin's lines (runtime/src/nccl_profiler.cpp):
    communicators, API calls, and tasks (collectives and p2p) in issue order, each with its
    kernel channels' GPU start and stop in ns of the GPU's own timer (NCCL's globaltimer; RCCL's
    wall_clock64 ticks, scaled by _nccl_tick): from the task's chs line (its channels' first start
    and last stop), and from ch lines (one per channel: older versions of the plugin, and a
    channel whose task's slot was reused). None when the run has none. A process killed
    mid-write can leave a partial last line: lines that do not parse are skipped. A drop line
    counts the lines the plugin could not keep.
    A collective API call (interface v5) that made no task is a launch of its own, from the call:
    function, count, datatype and root, with no algorithm, channels or GPU span. NCCL 2.29 gives
    broadcasts no task (they run from its own queue) but reports each call."""
    if not os.path.exists(path):
        return None
    lines = _NcclLines()
    bad = 0
    for x in _tsv(path):
        try:
            lines.take(x)
        except (IndexError, ValueError):
            bad += 1
    tasks = lines.tasks
    tasks.sort(key=lambda k: k["id"])
    _time_tasks(lines)
    timer = _nccl_tick(tasks, platform)
    if timer["ns_per_tick"] != 1:
        for k in tasks:
            if k["gpu_start"]:
                k["gpu_start"] *= timer["ns_per_tick"]
                k["gpu_stop"] *= timer["ns_per_tick"]
    untasked = _untasked_calls(lines.apis, tasks)
    launches = sorted(_launches(tasks) + untasked, key=lambda k: k["id"])
    return {
        "comms": lines.comms,
        "apis": lines.apis,
        "tasks": launches,
        "task_lines": len(tasks),
        "api_only": len(untasked),
        "unparsed_lines": bad,
        "dropped_lines": lines.dropped,
        "gpu_timer": timer,
    }


def _joined_launch(g: List[dict]) -> dict:
    """The one launch that the tasks of one call or group are (``_launches``)."""
    colls = [k for k in g if k["kind"] == COLL]
    if colls:
        base = dict(colls[0])
    else:
        send = next((k for k in g if k["func"] == SEND), g[0])
        base = {
            **send,
            "func": SENDRECV if any(k["func"] == RECV for k in g) else send["func"],
            "peer": None,
            "channels": max(k["channels"] for k in g),
        }
    starts = [k["gpu_start"] for k in g if k["gpu_start"]]
    stops = [k["gpu_stop"] for k in g if k["gpu_stop"]]
    base.update(
        gpu_start=min(starts) if starts else None,
        gpu_stop=max(stops) if stops else None,
        channels_timed=sum(k["channels_timed"] for k in g),
        parts=len(g),
        graph_captured=any(k["graph_captured"] for k in g),
    )
    return base


def _launches(tasks: List[dict]) -> List[dict]:
    """The plugin's tasks as kernel launches, in issue order. The tasks one API call (interface v5)
    or one group (v4) made run in one kernel, so they are one launch: RCCL at 8 ranks (MI350X)
    runs an all-gather as 16 p2p tasks, a send and a receive per peer. A launch of one
    task is that task. Of several: its coll task if it has one, otherwise "SendRecv" with a send's
    count (each send carries the call's whole input); the GPU span over all of them, and
    ``parts``. Tasks with no call or group (api 0: older v4 files) are a launch each."""
    groups: Dict[tuple, List[dict]] = {}
    for k in tasks:
        groups.setdefault((k["comm"], k["api"]) if k["api"] else ("task", k["id"]), []).append(k)
    out = []
    for g in groups.values():
        out.append(g[0] if len(g) == 1 else _joined_launch(g))
    out.sort(key=lambda k: k["id"])
    return out


NCCL_DTYPE = {
    "ncclInt8": ("int8", 1),
    "ncclUint8": ("uint8", 1),
    "ncclInt32": ("int32", BYTES_32),
    "ncclUint32": ("uint32", BYTES_32),
    "ncclInt64": ("int64", BYTES_64),
    "ncclUint64": ("uint64", BYTES_64),
    "ncclFloat16": ("float16", 2),
    "ncclFloat32": ("float32", BYTES_32),
    "ncclFloat64": ("float64", BYTES_64),
    "ncclBfloat16": ("bfloat16", 2),
    "ncclFloat8e4m3": ("float8_e4m3fn", 1),
    "ncclFloat8e5m2": ("float8_e5m2", 1),
}
NCCL_OP = {
    "AllReduce": "all_reduce",
    "AllGather": "all_gather",
    "ReduceScatter": "reduce_scatter",
    "Broadcast": "broadcast",
    "Reduce": "reduce",
    "AllToAll": "all_to_all",
    "Send": "send",
    "Recv": "recv",
}


def _timer_fit(gv: list) -> dict:
    """One GPU's offsets between the library's timer and the kernels' starts (``gv``: each paired launch's
    start by the timer, and the kernel's start less that): their median and spread, and a line through them."""
    g, v = np.array(gv, np.int64).T
    o = {"median_ns": int(np.median(v)), "spread_p1_p99_ns": int(np.percentile(v, 99) - np.percentile(v, 1))}
    x, y = (g - g.min()).astype(np.float64), (v - o["median_ns"]).astype(np.float64)
    if len(v) > 2 and x.max() > 0:
        # a minority whose GPU start is not its kernel's must not tilt the line: RCCL at 8
        # ranks attaches other kernels' channel events to a task, one 10.8 s old in a 14 s
        # DDP run on MI350X, which a fit over all of them followed. So the first fit
        # is on the launches near the median offset, the second on those near that line;
        # within_100us says how many are near it
        far = np.abs(y)
        keep = far <= max(5 * float(np.median(far)), 1_000_000.0)
        b, c = np.polyfit(x[keep], y[keep], 1) if keep.sum() > 2 else np.polyfit(x, y, 1)
        res = y - (b * x + c)
        far = np.abs(res - np.median(res))
        keep = far <= max(5 * float(np.median(far)), 1000.0)
        if keep.sum() > 2 and not keep.all():
            b, c = np.polyfit(x[keep], y[keep], 1)
            res = y - (b * x + c)
        o.update(
            drift_ppm=round(float(b) * 1e6, 3),
            residual_p1_p99_ns=int(np.percentile(res, 99) - np.percentile(res, 1)),
            residual_max_ns=int(np.abs(res).max()),
            residual_p50_abs_ns=int(np.median(np.abs(res))),
            within_100us=round(float((np.abs(res) <= 100_000).mean()), 4),
        )
    return o


def _call_row(key: tuple) -> dict:
    """A row of the report's ``by_call`` with nothing counted yet, for one kind of call (``key``: its function,
    datatype, count, algorithm, protocol and channels)."""
    return {
        "func": key[0],
        "datatype": key[1],
        "count": key[2],
        "algo": key[3],
        "proto": key[4],
        "channels": key[5],
        "kernels": 0,
        "gpu_time_ns": 0,
        "nccl_span_ns": 0,
        "timed": 0,
    }


class NcclRecords:
    """The part of the analysis that pairs the collectives' kernels with the library's own records of its calls.

    Its methods are ``ruppell.engine.Analysis``'s own: ``self`` is the analysis, and the arrays they read are the
    ones its ``__init__`` and its other parts make.
    """

    # NCCL's own records of its calls (nccl.tsv)
    @staticmethod
    def _nccl_name_agrees(func: str, kernel: str) -> Optional[bool]:
        """Whether an NCCL task's function is the kernel's (None: the kernel's name does not say,
        as RCCL's ncclDevKernel_Generic does not)."""
        if "Generic" in kernel:
            return None
        if func in (SEND, RECV):
            return "SendRecv" in kernel or func in kernel
        return func in kernel

    @staticmethod
    def _nccl_kernel_func(kernel: str) -> Optional[str]:
        """The function an NCCL kernel's name says (ncclDevKernel_AllReduce_Sum_bf16_RING_LL:
        AllReduce), keyed as _nccl_task_func keys a task's; None when it says none."""
        parts = kernel.split("(")[0].split("_")
        f = parts[1] if len(parts) > 1 and parts[0] in ("ncclDevKernel", "ncclKernel") else None
        return None if f in (None, "", "Generic") else f

    @staticmethod
    def _nccl_task_func(func: str) -> str:
        return SENDRECV if func in (SEND, RECV, SENDRECV) else func

    def _nccl(self):
        """Each eager NCCL kernel's launch in nccl.tsv, ruppell's NCCL profiler plugin (_launches:
        a task, or the tasks of one call or group). Both sides
        are in issue order: the plugin's launches by id, the kernels by their launching call's start
        (the kernel's own start when the call is not recorded), which holds across streams.
        Where kernels' names say their function, as NCCL's do, the k-th eager task of a function
        pairs with the k-th eager kernel of that function (``paired_by`` "function"), so a kernel
        the library gave no task leaves the others paired: NCCL gave DDP's broadcasts none,
        and pairing all by order slipped a call at each. RCCL's kernels
        (ncclDevKernel_Generic) name no function, so there the k-th eager task pairs with the
        k-th eager NCCL kernel ("order"). Graph-captured tasks, which NCCL reports once at
        capture, are left out. The pairing is checked by name, and by NCCL's GPU timer against
        ruppell's kernel start: the timer has its own offset per GPU and drifts a little, so a
        line is fitted per GPU, and a pairing off by a call leaves residuals as large as the
        time between calls. With RCCL the residuals are the only check.
        ``nccl_task``: index into proc.nccl["tasks"], -1 when none.
        A slice of a process (ruppell.slices) pairs its kernels from where the slices before it stopped:
        its plan counted each function's eager kernels, in every slice and in all."""
        p, d = self.proc, self.proc.d
        self.nccl_task = np.full(len(d), -1, np.int64)
        self._nccl_pairing: Optional[dict] = None
        if not p.nccl or not len(d):
            return
        tasks = p.nccl["tasks"]
        eager_t = [i for i, k in enumerate(tasks) if not k["graph_captured"]]
        cand, kf = self._nccl_kernels()
        pairs, paired_by = self._nccl_pairs(eager_t, cand, kf)
        n = len(pairs)
        for i, ti in pairs:
            self.nccl_task[i] = ti
        used_k, used_t = {i for i, _ in pairs}, {ti for _, ti in pairs}
        left_k = Counter(f or "?" for i, f in zip(cand, kf) if i not in used_k)
        left_t = Counter(tasks[ti]["func"] for ti in eager_t if ti not in used_t)
        agree, off = self._nccl_checks(pairs)
        self._nccl_pairing = {
            "eager_tasks": len(eager_t),
            "graph_captured_tasks": len(tasks) - len(eager_t),
            "eager_nccl_kernels": int(len(cand)),
            "paired": int(n),
            "paired_by": paired_by,
            "names_agree": agree[True],
            "names_differ": agree[False],
            "names_unknown": agree[None],
            "unpaired_tasks": len(eager_t) - n,
            "unpaired_kernels": int(len(cand)) - n,
            "unpaired_tasks_by_function": dict(left_t),
            "unpaired_kernels_by_function": dict(left_k),
            "gpu_timer_offset": off,
        }

    def _nccl_kernels(self):
        """The eager NCCL kernels in issue order (by their launching call's start, a kernel's own where its call
        is not recorded), and the function each one's name says (None for a name that says none)."""
        p, d = self.proc, self.proc.d
        rep = getattr(self, "is_replayed", np.zeros(len(d), bool))
        kids = np.array(
            [k for k, nm in self.kernel_name.items() if nm.startswith(("ncclDevKernel", "ncclKernel"))], dtype=np.uint64
        )
        cand = np.nonzero(np.isin(d["kernel_id"], kids) & ~rep & ~self.is_marker)[0]
        launch = (
            _by_corr(d["corr"][cand], p.api["corr"], p.api["start"]) if len(p.api) else np.zeros(len(cand), np.uint64)
        )
        cand = cand[np.argsort(np.where(launch > 0, launch, d["start"][cand]), kind="stable")].tolist()
        kf = [self._nccl_kernel_func(self.kernel_name.get(int(d["kernel_id"][i]), "")) for i in cand]
        return cand, kf

    def _nccl_pairs(self, eager_t: list, cand: list, kf: list):
        """The kernels paired with the library's eager tasks (kernel index, task index), and how: by
        "function" where the kernels' names say theirs, by "order" where they say none."""
        p = self.proc
        tasks = p.nccl["tasks"]
        # each function's eager kernels: in the whole process, and before this slice of it (none: this is
        # the whole process). None: the kernels whose names say no function.
        plan = getattr(p, "plan", None)
        total = plan.nccl_total if plan is not None else Counter(kf)
        seen = plan.nccl_seen[p.index] if plan is not None else {}
        if not any(n for f, n in total.items() if f is not None):
            return list(zip(cand, eager_t[seen.get(None, 0) :])), "order"
        by_t: Dict[str, list] = defaultdict(list)
        by_k: Dict[Optional[str], list] = defaultdict(list)
        for ti in eager_t:
            by_t[self._nccl_task_func(tasks[ti]["func"])].append(ti)
        for i, f in zip(cand, kf):
            by_k[f].append(i)
        pairs = [pr for f, ks in by_k.items() if f is not None for pr in zip(ks, by_t.get(f, [])[seen.get(f, 0) :])]
        # the tasks the named kernels take, over the whole process: a function's first tasks, one a kernel
        used = {ti for f, n in total.items() if f is not None for ti in by_t.get(f, [])[:n]}
        left = [ti for ti in eager_t if ti not in used]
        pairs += zip(by_k.get(None, []), left[seen.get(None, 0) :])  # names that say none
        return pairs, "function"

    def _nccl_checks(self, pairs: list):
        """The pairing's two checks: how many pairs' names agree, and for each GPU the fit of the library's
        timer against the kernels' starts."""
        d, tasks = self.proc.d, self.proc.nccl["tasks"]
        agree = Counter()
        offsets: Dict[int, list] = defaultdict(list)
        for i, ti in pairs:
            k = tasks[ti]
            agree[self._nccl_name_agrees(k["func"], self.kernel_name.get(int(d["kernel_id"][i]), ""))] += 1
            if k["gpu_start"]:
                offsets[int(d["agent_id"][i])].append((k["gpu_start"], int(d["start"][i]) - k["gpu_start"]))
        return agree, {str(dev): _timer_fit(gv) for dev, gv in offsets.items()}

    def nccl_info(self, i: int) -> Optional[dict]:
        """Kernel ``i``'s NCCL launch (_launches: one task, or the parts of one call or group): what
        NCCL chose for the call (algorithm, protocol, channels, warps), its sequence number, and
        its kernel channels' span on the GPU (ns)."""
        ti = int(self.nccl_task[i]) if hasattr(self, "nccl_task") else -1
        if ti < 0:
            return None
        k = self.proc.nccl["tasks"][ti]
        span = (k["gpu_stop"] - k["gpu_start"]) if k["gpu_start"] else None
        return {
            "func": k["func"],
            "seq": k["seq"],
            "count": k["count"],
            "datatype": k["datatype"],
            "algo": k["algo"],
            "proto": k["proto"],
            "channels": k["channels"],
            "warps": k["warps"],
            "gpu_span_ns": span,
            "comm": k["comm"],
            "parts": k.get("parts", 1),
        }

    def _nccl_bytes(self, k: dict) -> Optional[int]:
        """One rank's input bytes for NCCL task k, as the adapter records a call's. NCCL counts an
        all-gather or a broadcast in bytes (ncclInt8), and a reduce-scatter by its output."""
        size = NCCL_DTYPE.get(k["datatype"], (None, 0))[1]
        if not size:
            return None
        n = k["count"] * size
        if k["func"] == "ReduceScatter":
            n *= self.proc.nccl["comms"].get(k["comm"], {}).get("ranks", 1)
        return n

    def _nccl_report(self) -> Optional[dict]:
        """What nccl.tsv holds and how it paired with the NCCL kernels, and per call kind (function,
        datatype, count, algorithm, protocol, channels): the paired kernels, ruppell's GPU time for
        them, and NCCL's own span of their channels (first channel's start to last one's stop).
        ``call_bytes``: for kernels that also carry an adapter's call, the call's bytes against
        NCCL's, the check that the adapter recorded the input it was given."""
        p, d = self.proc, self.proc.d
        if not p.nccl:
            return None
        rows: Dict[tuple, dict] = {}
        sizes = Counter()
        differ: Dict[tuple, int] = Counter()
        dur = (d["end"] - d["start"]).astype(np.int64) if len(d) else np.zeros(0, np.int64)
        coll = getattr(self, "coll", None)  # the analysis's attribute, not the record's kind
        for i in np.nonzero(self.nccl_task >= 0)[0].tolist():
            k = p.nccl["tasks"][int(self.nccl_task[i])]
            ci = self.coll_info(int(coll[i])) if coll is not None and coll[i] > 0 else None
            if ci and isinstance(ci.get("bytes"), int) and ci["bytes"] >= 0:
                nb = self._nccl_bytes(k)
                sizes[nb == ci["bytes"]] += 1
                if nb != ci["bytes"]:
                    differ[(ci["op"], ci.get("backend"), ci.get("method"), ci["bytes"], k["func"], nb)] += 1
            key = (k["func"], k["datatype"], k["count"], k["algo"], k["proto"], k["channels"])
            r = rows.setdefault(key, _call_row(key))
            r["kernels"] += 1
            if self.untimed[i]:
                continue  # in a counter step: counted, not timed
            r["gpu_time_ns"] += int(dur[i])
            if k["gpu_start"]:
                r["timed"] += 1
                r["nccl_span_ns"] += int(k["gpu_stop"] - k["gpu_start"])
        return {
            "comms": {str(h): c for h, c in p.nccl["comms"].items()},
            "tasks": len(p.nccl["tasks"]),
            "task_lines": p.nccl.get("task_lines", len(p.nccl["tasks"])),
            "api_only": p.nccl.get("api_only", 0),
            "unparsed_lines": p.nccl["unparsed_lines"],
            "dropped_lines": p.nccl.get("dropped_lines", 0),
            "gpu_timer": p.nccl["gpu_timer"],
            **(self._nccl_pairing or {}),
            "call_bytes": {
                "agree": sizes[True],
                "differ": sizes[False],
                "differing": [
                    {
                        "op": key[0],
                        "backend": key[1],
                        "method": key[2],
                        "call_bytes": key[3],
                        "nccl": key[4],
                        "nccl_bytes": key[5],
                        "kernels": n,
                    }
                    for key, n in differ.most_common(10)
                ],
            },
            "by_call": sorted(rows.values(), key=lambda r: -r["gpu_time_ns"])[:100],
        }
