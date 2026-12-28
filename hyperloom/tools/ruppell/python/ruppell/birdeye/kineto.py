# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A PyTorch profiler (Kineto) trace as a part of a kernel table."""

from __future__ import annotations

import dataclasses
import json
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from ruppell.birdeye.kernels import KIND_KERNEL, KIND_MEMCPY, KIND_MEMSET, LAUNCH_EAGER, LAUNCH_GRAPH, LAUNCH_UNKNOWN
from ruppell.birdeye.parts import Builder, _Intern, _assign_steps, _ns
from ruppell.engine import MARKER_KERNEL


def _innermost(op_s: np.ndarray, op_e: np.ndarray, names: List[str], q: np.ndarray) -> np.ndarray:
    """For each query time, the index of the innermost op open at it ([start,
    end], ops nested on one thread), skipping TraceLens's pass-through
    `execute`; -1 when none. A sweep: at equal times an op starts before a
    point, a point comes before an op ends, a longer op starts first."""
    out = np.full(len(q), -1, np.int64)
    if not len(op_s) or not len(q):
        return out
    no, nq = len(op_s), len(q)
    t = np.concatenate([op_s, q, op_e])
    typ = np.concatenate([np.zeros(no, np.int8), np.ones(nq, np.int8), np.full(no, 2, np.int8)])
    ref = np.concatenate([np.arange(no), np.arange(nq), np.arange(no)])
    tie = np.concatenate([-(op_e - op_s), np.zeros(nq + no, np.int64)])
    stack: List[int] = []
    for j in np.lexsort((tie, typ, t)).tolist():
        k, r = int(typ[j]), int(ref[j])
        if k == 0:
            stack.append(r)
        elif k == 1:
            for o in reversed(stack):
                if names[o] != "execute":
                    out[r] = o
                    break
        elif stack and stack[-1] == r:
            stack.pop()
        elif r in stack:
            stack.remove(r)
    return out


STEP_ANN = re.compile(r"^step (\d+)\b")
PROFILER_STEP = re.compile(r"^ProfilerStep#(\d+)")
GPU_CATS = {
    "kernel": KIND_KERNEL,
    "gpu_memcpy": KIND_MEMCPY,
    "memcpy": KIND_MEMCPY,
    "gpu_memset": KIND_MEMSET,
    "memset": KIND_MEMSET,
}
RUNTIME_CATS = {"cuda_runtime", "cuda_driver", "hip_runtime", "hip_driver", "runtime"}


@dataclasses.dataclass
class _Events:
    """A trace's complete events, by kind: its GPU activities with the step markers apart, its runtime calls by
    correlation id, its CPU ops by thread, and its annotations on the GPU and on the CPU."""

    gpu: list
    markers: list
    rt: dict
    ops: dict
    gann: list
    cann: list


def _events(tr) -> _Events:
    """The complete events of a trace, by kind."""
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    gpu, rt, ops, gann, cann = [], {}, defaultdict(list), [], []
    for e in ev:
        if e.get("ph") != "X":
            continue
        c = str(e.get("cat") or "").lower()
        if c in GPU_CATS:
            gpu.append(e)
        elif c in RUNTIME_CATS:
            cid = (e.get("args") or {}).get("correlation")
            if cid is not None:
                rt[cid] = e
        elif c in ("cpu_op", "operator"):
            ops[(e.get("pid"), e.get("tid"))].append(e)
        elif c == "gpu_user_annotation":
            gann.append(e)
        elif c == "user_annotation":
            cann.append(e)
    markers = [e for e in gpu if MARKER_KERNEL in str(e.get("name", ""))]
    gpu = [e for e in gpu if MARKER_KERNEL not in str(e.get("name", ""))]
    return _Events(gpu, markers, rt, ops, gann, cann)


@dataclasses.dataclass
class _Rows:
    """A trace's GPU activities as rows: the names they index, their columns, and each one's arguments,
    correlation id and runtime call (None: the trace has none for it)."""

    names: list
    name_idx: np.ndarray
    start: np.ndarray
    end: np.ndarray
    kind: np.ndarray
    args: list
    device: np.ndarray
    stream: np.ndarray
    corr: list
    rts: list


def _rows(ev: _Events) -> _Rows:
    """The GPU activities of a trace as rows."""
    gpu, rt = ev.gpu, ev.rt
    names_i = _Intern()
    name_idx = np.array([names_i(str(e.get("name", ""))) for e in gpu], np.int64)
    start = np.array([_ns(e["ts"]) for e in gpu], np.int64)
    end = start + np.array([_ns(e.get("dur", 0)) for e in gpu], np.int64)
    kind = np.array([GPU_CATS[str(e.get("cat")).lower()] for e in gpu], np.int8)
    args = [e.get("args") or {} for e in gpu]
    device = np.array([int(a.get("device", e.get("pid", 0)) or 0) for a, e in zip(args, gpu)], np.int64)
    stream = np.array([int(a.get("stream", e.get("tid", 0)) or 0) for a, e in zip(args, gpu)], np.int64)
    corr = [a.get("correlation") for a in args]
    rts = [rt.get(c) if c is not None else None for c in corr]
    return _Rows(names_i.items, name_idx, start, end, kind, args, device, stream, corr, rts)


def _launch_kinds(rows: _Rows) -> np.ndarray:
    """How each row was launched: unknown without its runtime call, by a graph where the call's name or
    ruppell's attribution says so, else eager."""
    rts, args = rows.rts, rows.args
    launch = np.array(
        [
            LAUNCH_UNKNOWN
            if r is None
            else (LAUNCH_GRAPH if "graphlaunch" in str(r.get("name", "")).lower() else LAUNCH_EAGER)
            for r in rts
        ],
        np.int8,
    )
    attribution = [a.get("ruppell_attribution") for a in args]
    if any(x is not None for x in attribution):
        launch = np.where(np.array([str(x or "").startswith("graph") for x in attribution]), LAUNCH_GRAPH, launch)
    return launch


def _ops_of(ev: _Events, rts: list):
    """Each kernel's op: the innermost cpu_op open at its runtime call, on that call's thread. Returns each
    kernel's place among the op events gathered (-1: none), and those events."""
    ops, n = ev.ops, len(rts)
    op_of = np.full(n, -1, np.int64)
    op_events: List[dict] = []
    by_thread: Dict[tuple, List[int]] = defaultdict(list)
    for i, r in enumerate(rts):
        if r is not None:
            by_thread[(r.get("pid"), r.get("tid"))].append(i)
    for key, kis in by_thread.items():
        evs = ops.get(key, [])
        if not evs:
            continue
        os_ = np.array([_ns(o["ts"]) for o in evs], np.int64)
        oe = os_ + np.array([_ns(o.get("dur", 0)) for o in evs], np.int64)
        q = np.array([_ns(rts[i]["ts"]) for i in kis], np.int64)
        inner = _innermost(os_, oe, [str(o.get("name", "")) for o in evs], q)
        base = len(op_events)
        op_events.extend(evs)
        for i, j in zip(kis, inner.tolist()):
            if j >= 0:
                op_of[i] = base + j
    return op_of, op_events


def _op_lists(op_of: np.ndarray, op_events: list) -> dict:
    """The ops and signatures of the kernels' ops and each kernel's index into them, as Builder.add takes
    them."""
    n = len(op_of)
    ops_i, sigs_i = _Intern(), _Intern()
    op_idx = np.full(n, -1, np.int64)
    sig_idx = np.full(n, -1, np.int64)
    for i in np.nonzero(op_of >= 0)[0].tolist():
        o = op_events[int(op_of[i])]
        oa = o.get("args") or {}
        op_idx[i] = ops_i(str(o.get("name", "")))
        dims, types = oa.get("Input Dims"), oa.get("Input type")
        if dims is not None:
            sig_idx[i] = sigs_i(json.dumps([dims, types], default=str))
    return {
        "ops": ops_i.items,
        "op_idx": op_idx,
        "sigs": [tuple(json.loads(s)) for s in sigs_i.items],
        "sig_idx": sig_idx,
    }


def _launch_groups(op_of: np.ndarray, rows: _Rows) -> np.ndarray:
    """Each row's launch group: its op; a kernel without an op is its own launch group under its runtime call
    (TraceLens's launcher)."""
    corr, rts, n = rows.corr, rows.rts, len(op_of)
    inst = np.where(op_of >= 0, op_of, -1)
    nxt = int(op_of.max()) + 1 if n else 0
    rt_inst: Dict[object, int] = {}
    for i in np.nonzero(op_of < 0)[0].tolist():
        c = corr[i]
        if c is None or rts[i] is None:
            inst[i] = nxt
            nxt += 1
        else:
            j = rt_inst.get(c)
            if j is None:
                j = rt_inst[c] = nxt
                nxt += 1
            inst[i] = j
    return inst


def _steps_by_id(rsteps: list, gann: list):
    """Steps where ruppell's export put a step id on each kernel: every kernel's step, and the steps from the
    annotations on the GPU."""
    steps: List[dict] = []
    step = np.array([int(s) if s is not None else -1 for s in rsteps], np.int64)
    for e in gann:
        # the step id in the args; older exports have it only in the name (the name is now the
        # framework's own step annotation where the adapter computed one)
        ga = dict(e.get("args") or {})
        sid = ga.pop("ruppell_step", None)
        ga.pop("External id", None)
        if sid is None:
            m = STEP_ANN.match(str(e.get("name", "")))
            sid = int(m.group(1)) if m else None
        if sid is not None:
            s0 = _ns(e["ts"])
            steps.append({"step": int(sid), "start": s0, "end": s0 + _ns(e.get("dur", 0)), "fields": ga})
    return steps, step


def _steps_by_marker(markers: list, start: np.ndarray, info: dict, path: str):
    """Steps from ruppell's step marker kernels, numbered in time order (none where they do not alternate)."""
    from ruppell.validate.witness import _marker_steps

    ms = _marker_steps(
        [str(e.get("name")) for e in markers],
        [_ns(e["ts"]) for e in markers],
        [_ns(e["ts"]) + _ns(e.get("dur", 0)) for e in markers],
    )
    if ms is None:
        info.setdefault("notes", []).append(
            f"{os.path.basename(path)}: step markers do not alternate begin, end; no steps"
        )
        return [], np.full(len(start), -1, np.int64)
    steps = [{"step": k, "start": s, "end": e_, "fields": {}} for k, (s, e_) in enumerate(ms)]
    step = _assign_steps(start, [(s["start"], s["end"], s["step"]) for s in steps])
    info.setdefault("steps_from", "ruppell step marker kernels (numbered in time order)")
    return steps, step


def _steps_by_annotation(gann: list, start: np.ndarray, info: dict):
    """Steps from ProfilerStep#N annotations on the GPU; None for a trace that has none."""
    g = [(e, PROFILER_STEP.match(str(e.get("name", "")))) for e in gann]
    g = [(e, m) for e, m in g if m]
    if not g:
        return None
    steps = [
        {
            "step": int(m.group(1)),
            "start": _ns(e["ts"]),
            "end": _ns(e["ts"]) + _ns(e.get("dur", 0)),
            "fields": {"phase": "ProfilerStep"},
        }
        for e, m in g
    ]
    step = _assign_steps(start, [(s["start"], s["end"], s["step"]) for s in steps])
    info.setdefault("steps_from", "ProfilerStep#N GPU annotations")
    return steps, step


def _steps_by_cpu_range(cann: list, rows: _Rows, info: dict):
    """Steps from ProfilerStep#N ranges on the CPU, by each kernel's launching call (none without them)."""
    start, end, rts = rows.start, rows.end, rows.rts
    steps: List[dict] = []
    step = np.full(len(start), -1, np.int64)
    c = [(e, PROFILER_STEP.match(str(e.get("name", "")))) for e in cann]
    c = [(e, m) for e, m in c if m]
    if c:
        iv = [(_ns(e["ts"]), _ns(e["ts"]) + _ns(e.get("dur", 0)), int(m.group(1))) for e, m in c]
        lt = np.array([_ns(r["ts"]) if r is not None else -1 for r in rts], np.int64)
        step = np.where(lt >= 0, _assign_steps(lt, iv), -1)
        for _, _, sid in iv:
            sel = step == sid
            if sel.any():
                steps.append(
                    {
                        "step": sid,
                        "start": int(start[sel].min()),
                        "end": int(end[sel].max()),
                        "fields": {"phase": "ProfilerStep"},
                    }
                )
        info.setdefault(
            "steps_from",
            "ProfilerStep#N CPU ranges, by each kernel's launching call; a step's GPU interval is its kernels' span",
        )
    return steps, step


def _steps_of(ev: _Events, rows: _Rows, info: dict, path: str):
    """The trace's steps and each row's step id (-1: none), from the first of these the trace has: ruppell's
    step id on each kernel, ruppell's step markers, ProfilerStep#N annotations on the GPU, the same on the
    CPU. ``info`` is told which."""
    rsteps = [a.get("ruppell_step") for a in rows.args]
    if any(s is not None for s in rsteps):
        info.setdefault("steps_from", "ruppell step ids on each kernel (ruppell_step)")
        return _steps_by_id(rsteps, ev.gann)
    if ev.markers:
        return _steps_by_marker(ev.markers, rows.start, info, path)
    return _steps_by_annotation(ev.gann, rows.start, info) or _steps_by_cpu_range(ev.cann, rows, info)


def _rank_of(tr) -> Optional[int]:
    """The rank a trace names: its distributedInfo's, else the one in ruppell's label of the process."""
    rup = (tr.get("otherData") or {}).get("ruppell") if isinstance(tr, dict) else None
    rank_no = None
    di = tr.get("distributedInfo") if isinstance(tr, dict) else None
    if isinstance(di, dict) and di.get("rank") is not None:
        rank_no = int(di["rank"])
    elif rup and isinstance(rup.get("process"), str):
        m = re.match(r"rank (\d+)", rup["process"])
        rank_no = int(m.group(1)) if m else None
    return rank_no


def _read_torch(tr, path: str, b: Builder, index: int) -> None:
    ev = _events(tr)
    rows = _rows(ev)
    n = len(ev.gpu)
    linked = np.array([r is not None for r in rows.rts], bool)
    op_of, op_events = _ops_of(ev, rows.rts)
    scopes_i = _Intern()
    scope_idx = np.array([scopes_i(a.get("ruppell_scope")) for a in rows.args], np.int64)
    steps, step = _steps_of(ev, rows, b.info, path)
    b.add(
        {"rank": _rank_of(tr), "process": os.path.basename(path), "file": path},
        n,
        names=rows.names,
        name_idx=rows.name_idx,
        start=rows.start,
        end=rows.end,
        device=rows.device,
        stream=rows.stream,
        kind=rows.kind,
        step=step,
        scopes=scopes_i.items,
        scope_idx=scope_idx,
        inst=_launch_groups(op_of, rows),
        launch=_launch_kinds(rows),
        linked=linked,
        steps=steps,
        **_op_lists(op_of, op_events),
    )
    b.info["coverage"].append(
        {
            "process": os.path.basename(path),
            "kernels": n,
            "unlinked_kernels": int((~linked).sum()),
            "kernels_with_an_op": int((op_of >= 0).sum()),
        }
    )
