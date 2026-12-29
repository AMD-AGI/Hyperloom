# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A ruppell run in the PyTorch profiler's trace vocabulary, for tools that
read only that (AMD TraceLens).

Such tools build their op tree from `cpu_op` events on a host thread, the
`cuda_runtime` calls nested inside them, and the kernels those calls
launched (linked by `correlation` and `ac2g` flows). A PyTorch profiler trace
of a graph replay gives them one graph launch call with every replayed kernel
under it. Here each kernel's ruppell scope becomes the op that launched it:

- eager kernels: the real launching call, with its real CPU interval, is
  wrapped in a `cpu_op` named after the scope's op (module class, or the op
  given to `ruppell.scope`), with `Input Dims` from the scope's shape;
- replayed kernels: the real graph launch call's interval is divided among the
  replay's kernels in node order, one `cpu_op` and one launch per kernel.
  These CPU intervals are synthetic (the replay launched them in one call);
  their GPU times and the attribution are ruppell's.

A kernel's `args.module` is the module that launched it, by class, inside the one around it
(`Qwen3MLP.RowParallelLinear`). A step's `user_annotation` has the step's time on the GPU (`args.gpu_us`) and,
where the file leaves out the steps after it, the time up to the next step it holds (`args.unrecorded_us`).

Copies and fills are `gpu_memcpy` and `gpu_memset` events: the copies a DMA engine ran, and what HIP ran as a
kernel of its own (`__amd_rocclr_copyBuffer`, `__amd_rocclr_fillBuffer`).

Kernels with no scope get a `cpu_op` named `unattributed`; kernels whose
launching call was not recorded are left unlinked. The step markers are not
exported; engine steps become `gpu_user_annotation` ranges. One process per
file (these tools read one rank at a time); `write_ranks` writes every rank,
from one analysis, as `ruppell tracelens` does.

Op names (without the CPU op tree, which names ops by aten op): "op", the
scope's op (the module class under the vLLM adapter), or "path", the scope's
module path with layer indices folded (`model.layers.*.attn.o_proj`), which
keeps apart modules of one class and still sums over layers.
"""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ruppell.classify import LAYER
from ruppell.engine import HOW_NAMES, OP_ATEN, OP_SCOPE, Analysis, Proc, analyze_run, process_dirs
from ruppell.export import window
from ruppell.export.chrome import COPIES_TID, _window
from ruppell.limits import for_run, is_collective, markdown

DISPATCHES = "dispatch.bin"  # a process's record files: of its kernels,
CALLS = "api.bin"  # of its launching calls
OPS = "ops.bin"  # and of its CPU op tree
START = "start"  # the field of a kernel's or a call's record that holds its start
CPU_OP = "cpu_op"  # the PyTorch profiler's category for an op on a host thread
MEMCPY = "gpu_memcpy"  # its category for a copy on the GPU,
HIP_KERNELS = {"__amd_rocclr_copy": MEMCPY, "__amd_rocclr_fill": "gpu_memset"}  # also one HIP runs as a kernel
AC2G = "ac2g"  # and its flow from a launching call to a kernel: the flow events' category and name
NS_PER_US = 1000.0  # records hold nanoseconds; a trace's times are in microseconds,
DECIMALS = 4  # kept to a tenth of a nanosecond


def _op_name(a: Analysis, sid: int, op_names: str = "op") -> Tuple[str, Optional[str], list]:
    info = a.scope_info(sid) if sid > 0 else None
    if not info:
        return "unattributed", None, []
    shape = info.get("shape")
    dims = [list(shape)] if isinstance(shape, (list, tuple)) else []
    if op_names == "path":
        return LAYER.sub(".*", info["name"]), info["name"], dims
    return str(info.get("op") or info["name"]), info["name"], dims


def _kernel_analyses(
    run_dir: str, steps: Optional[Tuple[int, int]] = None, floor: Optional[int] = None, only: Optional[int] = None
) -> List[Analysis]:
    """The analyses of the processes that ran kernels, in directory order. With a window of ``steps``, each is
    of the slice of its process that holds the window (ruppell.export.window): what is written of the window is
    the same, and no process is held whole. ``only``: that one of them alone, by its index."""
    if steps is None:
        analyses = [a for a in analyze_run(run_dir)["analyses"] if len(a.proc.d)]
    else:
        dirs = _kernel_dirs(run_dir)
        if only is not None:
            dirs = dirs[only : only + 1] if only >= 0 else []
        analyses = [a for a in window.analyses(run_dir, steps, floor, dirs) if window.ran_kernels(a)]
    if not analyses:
        raise ValueError(f"{run_dir}: no process ran kernels")
    return analyses


def _kernel_dirs(run_dir: str) -> List[str]:
    """The directories of the processes that ran kernels, in the run's order, from their record files' sizes."""
    if not process_dirs(run_dir):
        analyze_run(run_dir)  # refuses, and says what the directory lacks
    return [
        d
        for d in process_dirs(run_dir)
        if os.path.exists(os.path.join(d, DISPATCHES)) and os.path.getsize(os.path.join(d, DISPATCHES))
    ]


def build(
    run_dir: str,
    process: int = 0,
    steps: Optional[Tuple[int, int]] = None,
    op_names: str = "op",
    floor: Optional[int] = None,
) -> dict:
    """``process``: the index among processes that ran kernels (ranks, in
    directory order). ``floor``: with a window, the dispatches the process's slice is widened to."""
    if steps is not None:
        return _build(_kernel_analyses(run_dir, steps, floor, only=process)[0], run_dir, steps, op_names)
    return _build(_kernel_analyses(run_dir)[process], run_dir, steps, op_names)


def _t0(a: Analysis) -> int:
    t = [
        x
        for x in (
            window.first(a, DISPATCHES, START),
            window.first(a, CALLS, START),
            window.first(a, OPS, "t0"),
        )
        if x is not None
    ]
    return min(t) if t else 0


def _op_args(sig: dict) -> dict:
    """An op's ``Input Strides`` and ``Concrete Inputs``, as the torch profiler
    writes them (TraceLens's perf models read both), where the op tree kept them."""
    out = {}
    if sig.get("strides") is not None:
        out["Input Strides"] = sig["strides"]
    if sig.get("concrete") is not None:
        out["Concrete Inputs"] = sig["concrete"]
    return out


@dataclass(frozen=True)
class _Ranks:
    """What the files of a run's ranks share.
    ``only``: export these step ids alone (kernels, the CPU ops inside their
    host windows, their annotations), not everything between ``steps``.
    ``t_zero``: the time every rank's file counts from (ranks on one node share
    the profiler's clock; a per-file zero shifts ranks against each other, and
    TraceLens's collective report then reads the shift as skew).
    ``launched``: of the aten ops, only those that launched a kernel. The others are half of a server's file."""

    only: Optional[List[int]] = None
    t_zero: Optional[int] = None
    launched: bool = False


class _Kept:
    """What of a process a trace holds: the window's span ``w`` (None without a window), the step ids ``only``
    exported alone (None: every step), the kernels and the DMA engines' copies kept, by index (``idx``,
    ``copies``), and the host windows of the steps exported alone, in order (``cpu_iv``)."""

    def __init__(self, a: Analysis, steps: Optional[Tuple[int, int]], only: Optional[List[int]]):
        d = a.proc.d
        w = _window(a, steps)
        c = a.proc.copies
        keep = ~a.is_marker & ~a.untimed  # counter steps' kernels were serialized (gray-parrot)
        copies = ~a.copy_untimed
        if w is not None:
            keep &= (d["start"] >= w[0]) & (d["start"] <= w[1])
            copies &= (c["start"] >= w[0]) & (c["start"] <= w[1])
        cpu_iv: List[Tuple[int, int]] = []
        if only is not None:
            keep &= np.isin(a.step, np.asarray(sorted(only), dtype=a.step.dtype))
            copies &= np.isin(a.copy_step, sorted(only))
            sel = [s for s in a.step_list if s["step"] in set(only)]
            cpu_iv = sorted((int(s.get("cpu_begin") or s["start"]), int(s.get("cpu_end") or s["end"])) for s in sel)
        self.w, self.only, self.cpu_iv = w, only, cpu_iv
        self.idx, self.copies = np.nonzero(keep)[0], np.nonzero(copies)[0]


def _zero(a: Analysis, idx: np.ndarray, t_zero: Optional[int]) -> int:
    """The time a trace's timestamps count from: ``t_zero`` where the ranks share one, else the earliest of the
    kernels kept (``idx``), the process's first launching call and its first op."""
    d = a.proc.d
    t0 = int(d["start"][idx].min()) if len(idx) else 0
    for name, field in ((CALLS, START), (OPS, "t0")):  # the process's first, also for a slice of it
        t = window.first(a, name, field)
        t0 = min(t0, t) if t is not None else t0
    if t_zero is not None:
        t0 = t_zero
    return t0


class _Trace:
    """One process's trace being built: its events and the time their timestamps count from, whether the
    process recorded its op tree, the next free External id and the ones the recorded ops of eager kernels took,
    the class of each scope, the GPUs named so far, the kernels left unlinked and the CPU span of the launches
    written."""

    def __init__(self, a: Analysis, t0: int, op_names: str):
        p = a.proc
        api = p.api
        ao = np.argsort(api["corr"], kind="stable")
        ac = api["corr"][ao]
        self.a, self.t0, self.op_names = a, t0, op_names
        self.ao, self.ac = ao, ac  # the launching calls in correlation order, and their correlations in it
        # with the CPU op tree (RUPPELL_CPU_OPS), the real ops and scopes are the host
        # side: eager launches keep their real calls inside them, and replayed kernels
        # take the op that was running when their graph was captured
        self.op_mode = window.first(a, OPS, "t0") is not None  # the process recorded its op tree
        host_pid = int(p.meta.get("pid", 1)) or 1
        ev: List[dict] = [{"ph": "M", "name": "process_name", "pid": host_pid, "args": {"name": f"{p.label} (host)"}}]
        self.host_pid, self.events = host_pid, ev
        self.names: Dict[int, str] = {}  # each GPU's name, by its device
        self.next_id = 1
        self.op_ids: Dict[int, int] = {}  # an eager kernel's op, by its index in the op tree: its External id
        # a module's class, by its scope's name: of the first scope of the name, an eager break takes it later
        self.classes = {name: attrs.get("op") for kind, name, attrs in reversed(p.defs.values()) if kind == "scope"}
        self.unlinked = 0
        self.cpu_lo, self.cpu_hi = 1 << 64, 0  # the CPU span of the launches exported

    def us(self, t) -> float:
        """A record's time, in the trace's microseconds."""
        return round((int(t) - self.t0) / NS_PER_US, DECIMALS)


def _module(classes: Dict[str, Optional[str]], scope: str) -> str:
    """The module ``scope`` names and the one around it, by class (``Qwen3MLP.RowParallelLinear``), one name for all
    layers. A part of the path without a class of its own keeps its name; a layer's index is left out."""
    parts = scope.split(".")
    labels = []
    for n, part in enumerate(parts, 1):
        cls = classes.get(".".join(parts[:n]))
        if cls and cls not in parts:
            labels.append(cls)
        elif not part.isdigit():
            labels.append(part)
    return ".".join(labels[-2:])


def _by_call(a: Analysis, idx: np.ndarray) -> Dict[int, List[int]]:
    """The kernels ``idx``, by the correlation of the call that launched them."""
    d = a.proc.d
    groups: Dict[int, List[int]] = {}
    for i in idx.tolist():
        groups.setdefault(int(d["corr"][i]), []).append(i)
    return groups


def _outer_ops(a: Analysis, i: int) -> tuple:
    """The ops open around kernel ``i``'s innermost op at its capture,
    outermost first (empty for an eager kernel or one under a single op)."""
    sid = int(a.cpu_stack[i]) if getattr(a, "cpu_stack", None) is not None else -1
    return a.cpu_stacks[sid][:-1] if sid >= 0 else ()


def _replayed_units(trace: _Trace, members: List[int]) -> List[List[int]]:
    """A replayed call's kernels, put in node order, as units: one an op of the trace."""
    a, d, op_mode = trace.a, trace.a.proc.d, trace.op_mode
    members.sort(key=lambda i: (int(a.node[i]), int(d["start"][i])))
    # one op per replayed kernel; with the op tree, one per op captured: consecutive kernels
    # launched inside the same op at capture (a split-K GEMM and its reduction) share it, so a
    # reader counts the op's FLOPs once, over all its kernels
    units = []
    for i in members:
        c_op = int(a.cpu_op[i]) if op_mode else -1
        if units and c_op >= 0 and int(a.cpu_op[units[-1][-1]]) == c_op:
            units[-1].append(i)
        else:
            units.append([i])
    return units


class _Call:
    """One launching call's kernels in a trace: the call's record (None where it was not recorded; else with
    its interval, its thread and its name), whether it replayed a graph, and the kernels as units. While the
    call's interval is shared out among the units: the ops open around the unit written last, where that unit
    ended, and how many kernels the units written hold."""

    def __init__(self, trace: _Trace, corr: int, members: List[int]):
        a, p, api, op_mode = trace.a, trace.a.proc, trace.a.proc.api, trace.op_mode
        ao, ac = trace.ao, trace.ac
        j = int(np.searchsorted(ac, np.uint64(corr)))  # a plain int converts the whole array, once a call
        rec = api[ao[j]] if j < len(ac) and ac[j] == corr else None
        replayed = bool(a.is_replayed[members[:1]].any()) if hasattr(a, "is_replayed") else False
        units = _replayed_units(trace, members) if replayed else [members]  # one op per eager call
        self.rec, self.replayed, self.units = rec, replayed, units
        if rec is not None:
            self.s, self.e, self.tid = int(rec["start"]), int(rec["end"]), int(rec["thread_id"])
            self.name = p.api_ops.get(int(rec["op"]), "launch")
        # a replayed kernel's ops around its innermost one at capture, outermost first:
        # nested around its slice of the launch, one event per op over the run of kernels it covered
        outer_of = [_outer_ops(a, u[0]) for u in units] if replayed and op_mode else []
        self.outer_of = outer_of
        self.depth = max((len(o) for o in outer_of), default=0)
        self.open_: List[list] = []  # [op index, begin], one per level
        self.last_b = 0
        self.n_k = sum(len(u) for u in units)
        self.k0 = 0  # kernels in the units before this one


@dataclass(frozen=True)
class _Unit:
    """One op of a launching call in a trace: its kernels, the correlation of each, the op's External id, its
    name and its scope, and its inputs' dims and types with the op tree's other arguments."""

    kernels: List[int]
    corrs: List[int]
    ext: int
    op: str
    scope: Optional[str]
    dims: list
    types: list
    extra: dict


def _unit(trace: _Trace, unit: List[int], replayed: bool) -> _Unit:
    """The kernels ``unit`` as an op of the trace, with the next free ids: named after the first kernel's scope,
    or, with the op tree, after the op that launched it (for a replayed kernel, the op that was running at its
    graph's capture)."""
    a, op_names, op_mode = trace.a, trace.op_names, trace.op_mode
    i0 = unit[0]
    op, scope, dims = _op_name(a, int(a.scope[i0]), op_names)
    types = ["" for _ in dims]
    info = a.op_info(int(a.cpu_op[i0])) if op_mode else None
    extra = {}
    if info:
        op, dims, types = info["name"], info["dims"] or [], info["types"] or []
        extra = _op_args(info)
    c = trace.next_id
    trace.next_id += 1
    # a replayed unit's kernels each get their own launch and correlation, under the op's External
    # id, as a torch trace has them (TraceLens links a launch to one kernel)
    corrs = [c] * len(unit)
    if replayed:
        for j in range(1, len(unit)):
            corrs[j] = trace.next_id
            trace.next_id += 1
    # an eager unit's op is the tree's own, written once: every kernel launched inside it has its id
    ext = trace.op_ids.setdefault(int(a.cpu_op[i0]), c) if info and not replayed else c
    return _Unit(unit, corrs, ext, op, scope, dims, types, extra)


def _kernel_events(trace: _Trace, call: _Call, u: _Unit) -> None:
    """A slice for each kernel of a unit, on its GPU's queue. Where the call was recorded, the flow arrows from
    the unit's launches end at them: at the first kernel of an eager unit, at each kernel of a replayed one."""
    a, d, ev, us, names = trace.a, trace.a.proc.d, trace.events, trace.us, trace.names
    rec, replayed = call.rec, call.replayed
    unit, corrs, scope = u.kernels, u.corrs, u.scope
    module = _module(trace.classes, scope) if scope else None
    for i, ci in zip(unit, corrs):
        nm = a.kernel_name.get(int(d["kernel_id"][i]), str(int(d["kernel_id"][i])))
        dev = int(d["agent_id"][i])
        names.setdefault(dev, f"GPU {dev}")
        args = {
            "External id": u.ext,
            "correlation": ci,
            "device": dev,
            "stream": int(d["queue_id"][i]),
            "grid": [int(d["gx"][i]), int(d["gy"][i]), int(d["gz"][i])],
            "block": [int(d["wx"][i]), int(d["wy"][i]), int(d["wz"][i])],
            "module": module,
            "ruppell_scope": scope,
            "ruppell_attribution": HOW_NAMES[int(a.how[i])],
            "ruppell_step": int(a.step[i]),
        }
        if is_collective(nm):
            args["ruppell_limits"] = ["collective-wait"]
        if a.graph[i] >= 0:
            args["ruppell_graph"] = a.graphs[int(a.graph[i])]["key"]
        ev.append(
            {
                "ph": "X",
                "cat": next((cat for name, cat in HIP_KERNELS.items() if nm.startswith(name)), "kernel"),
                "name": nm,
                "pid": dev,
                "tid": int(d["queue_id"][i]),
                "ts": us(d["start"][i]),
                "dur": round(int(d["end"][i] - d["start"][i]) / NS_PER_US, DECIMALS),
                "args": args,
            }
        )
        if rec is not None and (i == unit[0] or replayed):
            ev.append(
                {
                    "ph": "f",
                    "bp": "e",
                    "cat": AC2G,
                    "name": AC2G,
                    "id": ci,
                    "pid": dev,
                    "tid": int(d["queue_id"][i]),
                    "ts": us(d["start"][i]),
                }
            )


def _real_launch(trace: _Trace, call: _Call, ext: int, c: int) -> None:
    """An eager call as it was made, with its External id and its correlation ``c``, and the start of the flow
    arrow to what it launched."""
    ev, us, host_pid = trace.events, trace.us, trace.host_pid
    s, e, tid = call.s, call.e, call.tid
    ev.append(
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": call.name,
            "pid": host_pid,
            "tid": tid,
            "ts": us(s),
            "dur": round((e - s) / NS_PER_US, DECIMALS),
            "args": {"External id": ext, "correlation": c},
        }
    )
    ev.append({"ph": "s", "cat": AC2G, "name": AC2G, "id": c, "pid": host_pid, "tid": tid, "ts": us(s)})


def _share(call: _Call, unit: List[int]) -> Tuple[int, int]:
    """Where the slice of the call's interval that the kernels ``unit`` take begins and ends. The next unit's
    slice begins where this one ends."""
    s, e, n_k, k0, depth = call.s, call.e, call.n_k, call.k0, call.depth
    span = max(e - s, n_k * (8 + 2 * depth))
    a_ = s + span * k0 // n_k
    b_ = s + span * (k0 + len(unit)) // n_k
    call.k0 += len(unit)
    return a_, b_


def _close_outer(trace: _Trace, call: _Call, k: int, end: int) -> None:
    """Write the open outer ops from level ``k`` down as cpu_op events ending
    at ``end``, innermost first; each level sits 1 ns inside the one around it.
    Each takes the next free External id."""
    a, ev, us, open_ = trace.a, trace.events, trace.us, call.open_
    pid, tid = trace.host_pid, call.tid
    while len(open_) > k:
        lvl = len(open_) - 1
        oi, begin = open_.pop()
        inf = a.op_info(oi) or {"name": "op"}
        ev.append(
            {
                "ph": "X",
                "cat": CPU_OP,
                "name": inf["name"],
                "pid": pid,
                "tid": tid,
                "ts": us(begin + lvl),
                "dur": round((end - 2 - lvl - begin - lvl) / NS_PER_US, DECIMALS),
                "args": {
                    "External id": trace.next_id,
                    "Input Dims": inf.get("dims") or [],
                    "Input type": inf.get("types") or [],
                    **_op_args(inf),
                    "ruppell_captured": True,
                },
            }
        )
        trace.next_id += 1


def _outer_around(trace: _Trace, call: _Call, outer: tuple, a_: int) -> None:
    """Have the ops ``outer`` (outermost first) open around a unit that begins at ``a_``: the open ops that are
    not around it are written, ending there, and the ones not yet open are opened there."""
    open_ = call.open_
    k = 0
    while k < len(open_) and k < len(outer) and open_[k][0] == outer[k]:
        k += 1
    _close_outer(trace, call, k, a_)
    open_.extend([oi, a_] for oi in outer[k:])


def _unit_launches(trace: _Trace, call: _Call, u: _Unit, room: Tuple[int, int]) -> None:
    """A unit's launches, inside its op, each with the start of the flow arrow to its kernel: one launch for an
    eager unit; for a replayed one, a launch a kernel, named with the kernel's graph node. ``room``: where the
    op's inside begins and how long it is; the launches share it in the kernels' order."""
    a, ev, us, host_pid = trace.a, trace.events, trace.us, trace.host_pid
    replayed, tid = call.replayed, call.tid
    unit, corrs = u.kernels, u.corrs
    x0, w_ = room
    m = len(unit) if replayed else 1
    for j in range(m):
        r0 = x0 + w_ * j // m
        r1 = x0 + w_ * (j + 1) // m - (1 if j < m - 1 else 0)
        ev.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": call.name + (f" [node {int(a.node[unit[j]])}]" if replayed else ""),
                "pid": host_pid,
                "tid": tid,
                "ts": us(r0),
                "dur": round((r1 - r0) / NS_PER_US, DECIMALS),
                "args": {"External id": u.ext, "correlation": corrs[j]},
            }
        )
        ev.append(
            {
                "ph": "s",
                "cat": AC2G,
                "name": AC2G,
                "id": corrs[j],
                "pid": host_pid,
                "tid": tid,
                "ts": us(r0),
            }
        )


def _shared_launches(trace: _Trace, call: _Call, u: _Unit, n: int) -> None:
    """The host side of unit ``n`` of a call whose interval its units share: the ops around the unit at its
    graph's capture, the unit's op over its slice of the interval, and its launches inside the op."""
    ev, us, host_pid, tid = trace.events, trace.us, trace.host_pid, call.tid
    op, scope, dims, types, extra = u.op, u.scope, u.dims, u.types, u.extra
    # the call's interval, shared out among its units in order; each op
    # ends 2 ns before the next begins, so no float rounding of ts + dur
    # makes a reader nest one inside the other (TraceLens then drops it).
    # The ops around a unit's take 1 ns more at each end per level.
    # Slices are by kernel, so a unit's launches each have room.
    a_, b_ = _share(call, u.kernels)
    outer = call.outer_of[n] if call.outer_of else ()
    _outer_around(trace, call, outer, a_)
    dd = len(outer)
    call.last_b = b_
    op_args = {"External id": u.ext, "Input Dims": dims, "Input type": types, **extra, "ruppell_scope": scope}
    ev.append(
        {
            "ph": "X",
            "cat": CPU_OP,
            "name": op,
            "pid": host_pid,
            "tid": tid,
            "ts": us(a_ + dd),
            "dur": round((b_ - a_ - 2 - 2 * dd) / NS_PER_US, DECIMALS),
            "args": op_args,
        }
    )
    x0, w_ = a_ + dd + 1, b_ - a_ - 4 - 2 * dd
    _unit_launches(trace, call, u, (x0, w_))


def _call_events(trace: _Trace, corr: int, members: List[int]) -> None:
    """What the kernels ``members`` of the call with correlation ``corr`` give the trace: a slice each, and
    where the call was recorded its host side, unit by unit."""
    call = _Call(trace, corr, members)
    if call.rec is None:
        trace.unlinked += len(members)
    else:
        trace.cpu_lo, trace.cpu_hi = min(trace.cpu_lo, call.s), max(trace.cpu_hi, call.e)
    for n, unit in enumerate(call.units):
        u = _unit(trace, unit, call.replayed)
        _kernel_events(trace, call, u)
        if call.rec is None:
            continue
        if trace.op_mode and not call.replayed:
            # the real call, inside the real op the tree recorded
            _real_launch(trace, call, u.ext, u.corrs[0])
            continue
        _shared_launches(trace, call, u, n)
    if call.open_:
        _close_outer(trace, call, 0, call.last_b)


def _copy_event(trace: _Trace, j: int) -> None:
    """Copy ``j`` that a DMA engine ran, on the copies' track of its GPU, and its launching call."""
    a, us, c = trace.a, trace.us, trace.next_id
    x = a.proc.copies[j]
    trace.next_id += 1
    dev = int(x["src_device" if a.copy_names[j] == "Memcpy DtoH" else "dst_device"])
    trace.events.append(
        {
            "ph": "X",
            "cat": MEMCPY,
            "name": a.copy_names[j],
            "pid": dev,
            "tid": COPIES_TID,
            "ts": us(x["start"]),
            "dur": round(int(x["end"] - x["start"]) / NS_PER_US, DECIMALS),
            "args": {
                "External id": c,
                "correlation": c,
                "device": dev,
                "stream": COPIES_TID,
                "bytes": int(x["bytes"]),
                "ruppell_scope": a.scope_name(int(a.copy_scope[j])),
                "ruppell_step": int(a.copy_step[j]),
            },
        }
    )
    flow = {"ph": "f", "bp": "e", "cat": AC2G, "name": AC2G, "id": c, "pid": dev, "tid": COPIES_TID}
    call = _Call(trace, int(x["corr"]), [])
    if call.rec is not None:
        trace.events.append({**flow, "ts": us(x["start"])})
        _real_launch(trace, call, c, c)


def _aten_event(trace: _Trace, j: int, r) -> None:
    """A slice for an aten op of the tree (op ``j``, with its record ``r``), on its host thread, with its inputs,
    and the External id its eager kernels have where it launched any."""
    p, ev, us, host_pid = trace.a.proc, trace.events, trace.us, trace.host_pid
    sig = p.op_sigs.get(int(r["id"]), {})
    ev.append(
        {
            "ph": "X",
            "cat": CPU_OP,
            "name": sig.get("name", "op"),
            "pid": host_pid,
            "tid": int(r["thread_id"]),
            "ts": us(r["t0"]),
            "dur": round(int(r["t1"] - r["t0"]) / NS_PER_US, DECIMALS),
            "args": {
                **({"External id": trace.op_ids[j]} if j in trace.op_ids else {}),
                "Input Dims": sig.get("dims") or [],
                "Input type": sig.get("types") or [],
                **_op_args(sig),
            },
        }
    )


def _scope_events(trace: _Trace, j: int, r) -> None:
    """A slice for a scope of the tree (op ``j``, with its record ``r``), on its host thread, as a module's
    call; and for an eager break's replay, the op that was captured, back inside it."""
    a, ev, us, host_pid = trace.a, trace.events, trace.us, trace.host_pid
    ev.append(
        {
            "ph": "X",
            "cat": "python_function",
            "name": f"nn.Module: {a.scope_name(int(r['id'])) or r['id']}",
            "pid": host_pid,
            "tid": int(r["thread_id"]),
            "ts": us(r["t0"]),
            "dur": round(int(r["t1"] - r["t0"]) / NS_PER_US, DECIMALS),
            "args": {},
        }
    )
    # an eager break's replay: the op that added it at capture, back around it (its replay
    # bypasses torch.ops); 1 ns inside the scope at each end. Not at the capture itself,
    # where the real op is recorded.
    ei = getattr(a, "eager_op", {}).get(int(r["id"]))
    if ei is not None and getattr(a, "eager_first", {}).get(int(r["id"])) != j and r["t1"] - r["t0"] > 2:
        inf = a.op_info(ei) or {"name": "op"}
        ev.append(
            {
                "ph": "X",
                "cat": CPU_OP,
                "name": inf["name"],
                "pid": host_pid,
                "tid": int(r["thread_id"]),
                "ts": us(r["t0"] + 1),
                "dur": round(int(r["t1"] - r["t0"] - 2) / NS_PER_US, DECIMALS),
                "args": {
                    "Input Dims": inf.get("dims") or [],
                    "Input type": inf.get("types") or [],
                    **_op_args(inf),
                    "ruppell_captured": True,
                },
            }
        )


def _op_events(trace: _Trace, kept: _Kept, launched: bool) -> None:
    """The CPU op tree around the launches written: its aten ops and its scopes, on their host threads. Where
    steps are exported alone, only the ops inside those steps' host windows."""
    o, cpu_lo, cpu_hi = trace.a.proc.ops, trace.cpu_lo, trace.cpu_hi
    only, cpu_iv = kept.only, kept.cpu_iv
    # aten ops and scopes only (a RUPPELL_OP_SEQ record is no interval)
    om = (o["t1"] >= cpu_lo) & (o["t0"] <= cpu_hi) & np.isin(o["kind"], (OP_ATEN, OP_SCOPE))
    if only is not None:
        # only the ops inside the selected steps' host windows
        starts = np.array([x for x, _ in cpu_iv], dtype=np.int64)
        ends = np.array([y for _, y in cpu_iv], dtype=np.int64)
        k = np.searchsorted(starts, o["t0"].astype(np.int64), side="right") - 1
        om &= (k >= 0) & (o["t0"].astype(np.int64) <= ends[np.clip(k, 0, None)])
    if launched:
        om &= (o["kind"] == OP_SCOPE) | np.isin(np.arange(len(o)), list(trace.op_ids))
    for j in np.nonzero(om)[0].tolist():
        r = o[j]
        if int(r["kind"]) == OP_ATEN:
            _aten_event(trace, j, r)
        else:
            _scope_events(trace, j, r)


def _step_thread(t, thr, cb: int, ce: int) -> Optional[int]:
    """The thread that made most of the launches inside a step's host window
    (the step's own thread: steps record no thread id), or None. ``t``, ``thr``:
    the launches' start times, sorted, and their threads."""
    lo, hi = np.searchsorted(t, cb, side="left"), np.searchsorted(t, ce, side="right")
    if hi <= lo:
        return None
    ids, n = np.unique(thr[lo:hi], return_counts=True)
    return int(ids[int(np.argmax(n))])


def _step_events(trace: _Trace, kept: _Kept) -> None:
    """The engine steps the trace holds, as a PyTorch trace's user annotations are."""
    a, api, ev, us, names = trace.a, trace.a.proc.api, trace.events, trace.us, trace.names
    host_pid, w, only = trace.host_pid, kept.w, kept.only
    dev0 = min(names)
    # A step is two events with one name and one External id, as record_function makes them: a CPU
    # user_annotation over the step's host window (TraceLens finds steps there, and reads their phase and
    # attention shape from the name) and a gpu_user_annotation over its kernels. The name is the framework's
    # own step annotation where the adapter computed it (fields "annotation"). Ids count on from the
    # kernels' so none is shared with a launch.
    by_t = np.argsort(api["start"], kind="stable")
    api_t, api_thr = api["start"][by_t], api["thread_id"][by_t]
    ann_id = trace.next_id
    exported = [
        s
        for s in a.step_list
        if (w is None or (s["start"] >= w[0] and s["end"] <= w[1])) and (only is None or s["step"] in set(only))
    ]
    for s, held in zip(exported, [*exported[1:], None]):
        f = s["fields"]
        nm = (
            f.get("annotation")
            or f"step {s['step']} {f.get('kind', f.get('phase', ''))} r{f.get('running_requests', '')} rows{f.get('rows', '')}".strip()
        )
        k, ann_id = ann_id, ann_id + 1
        dur = round(int(s["end"] - s["start"]) / NS_PER_US, DECIMALS)
        ev.append(
            {
                "ph": "X",
                "cat": "gpu_user_annotation",
                "name": nm,
                "pid": dev0,
                "tid": 0,
                "ts": us(s["start"]),
                "dur": dur,
                "args": {**f, "External id": k, "ruppell_step": s["step"]},
            }
        )
        unrecorded = {}
        if held is not None and held["step"] != s["step"] + 1:
            unrecorded["unrecorded_us"] = round(int(held["start"] - s["end"]) / NS_PER_US, DECIMALS)
        cb, ce = s.get("cpu_begin"), s.get("cpu_end")
        if cb is None or ce is None or ce < cb:
            continue
        tid = _step_thread(api_t, api_thr, int(cb), int(ce))
        if tid is None:
            continue
        ev.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": nm,
                "pid": host_pid,
                "tid": tid,
                "ts": us(cb),
                "dur": round(int(ce - cb) / NS_PER_US, DECIMALS),
                "args": {"External id": k, "gpu_us": dur, **unrecorded},
            }
        )


def _build(
    a: Analysis,
    run_dir: str,
    steps: Optional[Tuple[int, int]],
    op_names: str,
    ranks: _Ranks = _Ranks(),
) -> dict:
    """One process's trace. ``ranks``: what its file shares with the files of the run's other ranks; as it
    stands, the process is written by itself."""
    p, only = a.proc, ranks.only
    kept = _Kept(a, steps, only)
    trace = _Trace(a, _zero(a, kept.idx, ranks.t_zero), op_names)
    for corr, members in _by_call(a, kept.idx).items():
        _call_events(trace, corr, members)
    for j in kept.copies.tolist():
        _copy_event(trace, j)
    if trace.op_mode and trace.cpu_hi:
        _op_events(trace, kept, ranks.launched)
    for dev, label in trace.names.items():
        trace.events.append({"ph": "M", "name": "process_name", "pid": dev, "args": {"name": label}})
    if trace.names:  # engine steps, as a PyTorch trace's user annotations are
        _step_events(trace, kept)
    op_mode = trace.op_mode
    return {
        "traceEvents": trace.events,
        "displayTimeUnit": "ms",
        "otherData": {
            "ruppell": {
                "process": p.label,
                "run": run_dir,
                "window_steps": steps,
                "steps_exported": sorted(only) if only is not None else None,
                "kernels": int(len(kept.idx)),
                "unlinked_kernels": trace.unlinked,
                "cpu_op_tree": op_mode,
                "op_names": "aten" if op_mode else op_names,
                "limitations": for_run(p.meta, export="torch", cpu_ops=op_mode, copies=p.copies_recorded),
                "note": "PyTorch-profiler form of a ruppell run; CPU intervals of replayed kernels are synthetic",
            }
        },
    }


def export(run_dir: str, out: str, process: int = 0, steps: Optional[Tuple[int, int]] = None) -> dict:
    trace = build(run_dir, process=process, steps=steps)
    with open(out, "w") as f:
        json.dump(trace, f)
    return trace["otherData"]["ruppell"]


def export_steps(proc_dir: str, steps: List[int], out: str) -> None:
    """The trace of the engine steps ``steps`` of the process whose records are in ``proc_dir``; gzipped where ``out``
    ends in ``.gz``."""
    trace = _build(Analysis(Proc(proc_dir)), proc_dir, None, "op", _Ranks(only=steps, launched=True))
    with gzip.open(out, "wt", compresslevel=3) if out.endswith(".gz") else open(out, "w") as f:
        f.write(json.dumps(trace))


def pick_steps(a: Analysis, steps: Optional[Tuple[int, int]], kind: str, max_steps: int) -> List[int]:
    """Up to ``max_steps`` traced engine steps of ``kind`` within ``steps``,
    evenly spaced over them (every rank has the same step ids and kinds)."""
    ids = [
        s["step"]
        for s in a.step_list
        if s["fields"].get("phase") == "engine"
        and s["fields"].get("kind") == kind
        and (steps is None or steps[0] <= s["step"] <= steps[1])
        and s["step"] not in a.untimed_step_ids
    ]
    ids.sort()
    if max_steps and len(ids) > max_steps:
        ids = [ids[i * len(ids) // max_steps] for i in range(max_steps)]
    return ids


@dataclass(frozen=True)
class Asked:
    """What the ranks' files may be asked beside the run and their place: write_ranks' keywords, each with the
    default it had (write_ranks' docstring says what each asks)."""

    steps: Optional[Tuple[int, int]] = None
    op_names: str = "path"
    kind: Optional[str] = None
    max_steps: int = 0
    floor: Optional[int] = None


def write_ranks(run_dir: str, out_dir: str, **asked) -> List[str]:
    """Every process that ran kernels, one file each (rank<N>.json), from one
    analysis of the run: for TraceLens's per-rank and collective reports.
    The keywords are Asked's: ``steps``, ``op_names``, ``kind``, ``max_steps`` and ``floor``.
    With ``kind``: only up to ``max_steps`` traced steps of that kind (the
    same steps on every rank), for a file TraceLens can read in minutes.
    With a window of ``steps``, each rank's file is made from the slice of the rank that holds the window;
    with ``kind``, from the slices that hold the picked steps, which are picked from the first rank's markers
    and step fields (``floor``: the dispatches the slices are widened to). Without either, from whole ranks."""
    o = Asked(**asked)
    steps, op_names, kind, max_steps, floor = o.steps, o.op_names, o.kind, o.max_steps, o.floor
    os.makedirs(out_dir, exist_ok=True)
    paths: List[str] = []
    if kind:
        dirs = _kernel_dirs(run_dir)
        if not dirs:
            raise ValueError(f"{run_dir}: no process ran kernels")
        only = window.pick(dirs[0], steps, kind, max_steps)
        analyses = [a for a in window.picked(run_dir, only, floor, dirs) if window.ran_kernels(a)]
    else:
        analyses = _kernel_analyses(run_dir, steps, floor)
        only = None
    t_zero = min(_t0(a) for a in analyses)  # one zero for every rank's file
    if only is not None and not only:
        raise ValueError(f"no traced {kind} steps in {steps}")
    with open(os.path.join(out_dir, "LIMITATIONS.md"), "w") as f:
        f.write(
            markdown(
                for_run(
                    analyses[0].proc.meta,
                    export="torch",
                    cpu_ops=any(window.first(a, OPS, "t0") is not None for a in analyses),
                    copies=all(a.proc.copies_recorded for a in analyses),
                )
            )
        )
    for i, a in enumerate(analyses):
        rank = a.proc.context.get("rank")
        stem = f"rank{rank}" if rank is not None else f"process{i}"
        path = os.path.join(out_dir, stem + ".json")
        if path in paths:
            path = os.path.join(out_dir, f"{stem}_p{i}.json")
        with open(path, "w") as f:
            json.dump(_build(a, run_dir, steps, op_names, _Ranks(only, t_zero)), f)
        paths.append(path)
    return paths
