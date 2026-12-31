# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One traced process's records, a slice at a time.

The analysis (ruppell.engine.Analysis) holds a process's records and a dozen arrays of one value per dispatch,
so its memory follows the records. A process analysed in slices needs a slice's memory. That is sound because
a dispatch's results depend on the records near it, with the exceptions handled here.

**Where the records are cut.** At the correlation id of a step's begin marker.
- A graph replay's dispatches carry their launch call's id, and an eager kernel its call's. So the dispatches,
  the API calls and the copies of ids c0..c1 keep each launch with its kernels, and each step with both of its
  markers.
- The records matched by time (the CPU op tree, NVTX and ROCTX ranges, collective calls recorded as ranges, the
  tool's own time) are kept where they overlap the slice's API calls, and where they overlap a graph capture: a
  replayed kernel's op and range are the ones open when its graph was captured, not when it ran. The capture
  windows are a floor on a slice's size, set by startup and not by the run's length.
- The capture records, the definitions, the step fields and NCCL's lines are small, and go to every slice whole.

**What a slice cannot see, and the plan tells it.** Two of the analysis's results look across the process:
- NCCL's k-th task of a function is its k-th eager kernel of that function, counted from the start. The plan
  counts each function's eager NCCL kernels, in every slice and in all (``nccl_seen``, ``nccl_total``).
- The step after a counter step is left out of timing, and can be the next slice's first. The plan lists those
  steps (``after_counter_steps``).
- A kernel's step is found among the process's steps, by a rule decided over the process. A kernel on a queue
  its step's markers ran on goes by its time on the GPU; one on another queue goes by the host window its launch
  falls in, unless a step of the process has no host window, and then every kernel goes by its time on the
  GPU. The plan knows every step's window on the GPU and its markers' queue (``step_ids``, ``step_start``,
  ``step_end``, ``step_queue``), and each slice reads the steps' host times whole. So the
  analysis places a slice's kernels among every step of the process, as it places the whole process's
  (Analysis._steps), and counts them so (inside one step, inside two that overlap, outside any).
So a slice needs nothing from the slices before it, only the plan: slices can be analysed in any order.

**What cannot be cut.** A kernel belongs to a step by its time on the GPU or by its launch's time on the host,
not by its correlation id. Launched before a step's begin marker, it is in the slice before that step's, and can
still run inside that step, or be launched inside its host window. The slice's analysis gives it that step, as
the whole process's does, but the step's own slice does not hold the kernel: what a slice says of its steps
would lack it. Such a process is refused by the sliced build (ruppell.db.sliced.outside_its_slice), not built
differently.

**A window of steps.** A reader of a window (an export of steps A to B) needs the records that start inside the
window's span on the GPU, not a whole process. ``SlicePlan(path, window=(A, B))`` cuts one slice around it:
- the span is the window's steps' (the engine steps A to B where the process has engine steps, as the
  exporters take a window), from the first one's start to the last one's end;
- the slice holds every dispatch, API call and copy that starts inside the span: a record is kept by its
  time and cut by its correlation id, and a call launched after the window's last step can start inside the
  span, so the cut is found from the records, in one pass over the three files;
- it is widened by a step on each side, and then by steps until it holds ``floor`` dispatches: what a slice's
  analysis decides from its own records (a graph's usual kernel sequence, see below) is then decided from as
  many as a slice of the sliced build has;
- the records kept by time (ops, ranges) are also kept where they start inside the span.
``window_slice`` is that slice's number, ``window_span`` the span. ``window_exact`` is False when a record that
starts in the span has no correlation id, so no cut holds it: the reader then takes the whole process.

**Steps picked over the run.** A reader of a few steps spread over the run (every hundredth decode step) gets
them the same way: ``SlicePlan(path, picked=[step ids])`` cuts a slice around each picked step, with a step
on each side, and widens them all until together they hold ``floor`` dispatches. ``picked_slices`` are their
numbers, and ``picked_proc()`` is one Proc of them all (UnionProc), so the reader has one analysis. What the
analysis numbers across the process is then not the process's: NCCL's k-th task, and a replay's number among
its graph's. It is for a reader that takes neither.
``first(name, field)`` is a record file's first time over the whole process, for a reader that counts time
from it.

**What a slice decides from its own records, and the plan does not tell it.** A graph's replays join when they
run the graph's usual kernel sequence, which is the most common one among the replays the analysis holds
(Analysis._join_graphs). A slice takes the most common one among its own. A replay with another sequence is
refused whole and in slices alike as long as its slice holds more replays of the usual one; a slice that held
only odd replays of a graph would join them. No run recorded so far has such a slice: the recorded runs
checked have no odd replay at all. The sliced build's slices and a window's floor are a million dispatches or
more for that reason, which covers a graph replayed often. It does not cover a graph replayed a few times in
a run: such a graph has one or two replays in a slice whatever the slice's size, so an odd replay of it would
be its slice's usual one. Closing that needs the plan to find each graph's usual sequence over the process.

**What it reads.** SlicePlan passes over the dispatch file through a memory map, a block at a time: once for the
markers and NCCL's kernels, and once more when a slice is a number of dispatches. SliceProc is a Proc whose
record arrays hold its slice only: each file is memory-mapped, and the slice's rows are copied out. ``rows``
keeps each file's row numbers, so a result that indexes a slice's records (an op, a range) or a row's place in
the file can be given for the whole process.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ruppell.engine import (
    API_DT,
    CAP_BEGIN,
    CAP_DT,
    CAP_END,
    CAP_LAUNCH,
    COPY_DT,
    DISPATCH_DT,
    MARKER_BIT,
    MARKER_KERNEL,
    OP_DT,
    Analysis,
    Proc,
    _bin,
    _tsv,
    check_record_format,
    demangle,
)

DISPATCH_BIN = "dispatch.bin"
RIGHT = "right"
#: the bits of a marker's code that say its kind
KIND_BITS = np.uint64(3)
#: the columns of a step's line that has its fields: the step, its start, the fields
WITH_FIELDS = 3

#: Dispatch records read at a time in a pass over the file.
SCAN_ROWS = 8_000_000
#: The dispatches a window's slice is widened to, where the process has as many around the window.
WINDOW_FLOOR = 1_000_000


@dataclasses.dataclass(frozen=True)
class _Asked:
    """How a process is to be cut, as a plan was asked (SlicePlan's docstring says what each one is)."""

    steps_per_slice: Optional[int] = None
    dispatches_per_slice: Optional[int] = None
    window: Optional[Tuple[int, int]] = None
    floor: int = WINDOW_FLOOR
    picked: Optional[List[int]] = None

    def check(self) -> None:
        """One way of cutting, and a slice of one step or one dispatch at least."""
        steps_per_slice, dispatches_per_slice = self.steps_per_slice, self.dispatches_per_slice
        window, picked = self.window, self.picked
        if sum(x is not None for x in (steps_per_slice, dispatches_per_slice, window, picked)) != 1:
            raise ValueError(
                "a slice is a number of steps, a number of dispatches, or the process is cut around a "
                "window of steps or around picked steps: give one"
            )
        if (
            window is None
            and picked is None
            and (steps_per_slice if steps_per_slice is not None else dispatches_per_slice) < 1
        ):
            raise ValueError(
                f"slices of {steps_per_slice if steps_per_slice is not None else dispatches_per_slice} "
                f"{'steps' if steps_per_slice is not None else 'dispatches'}: want 1 or more"
            )


def _plan_meta(path: str) -> dict:
    """The process's meta.json ({} when it is missing or cannot be read)."""
    try:
        with open(os.path.join(path, "meta.json")) as f:
            meta: dict = json.load(f)
    except (OSError, ValueError):
        return {}
    return meta


def _capture_windows(cap: np.ndarray) -> List[List[int]]:
    """The graph captures' time windows, merged where they touch."""
    open_cap: Dict[int, int] = {}
    windows: List[List[int]] = []
    for kind, tid, ts, *_ in cap.tolist():
        if kind == CAP_BEGIN:
            open_cap[tid] = ts
        elif kind == CAP_END and tid in open_cap:
            windows.append([open_cap.pop(tid), ts])
    windows.sort()
    merged: List[List[int]] = []
    for w0, w1 in windows:
        if merged and w0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], w1)
        else:
            merged.append([w0, w1])
    return merged


@dataclasses.dataclass
class _NcclKernels:
    """NCCL's kernels by the function their names say, as the analysis reads them (Analysis._nccl): the
    functions in the order they are first met (None: a name that says none), the kernels' ids in order, and
    each kernel's function as a place in ``funcs``."""

    funcs: List[Optional[str]]
    kids: np.ndarray
    func: np.ndarray


def _nccl_kernels(path: str, raw: Dict[int, str]) -> _NcclKernels:
    """The process's NCCL kernels (none without nccl.tsv), from its kernels' names."""
    funcs: List[Optional[str]] = []
    nccl_kids, nccl_func = np.zeros(0, np.uint64), np.zeros(0, np.int64)
    if os.path.exists(os.path.join(path, "nccl.tsv")):
        cand = {k: nm for k, nm in raw.items() if "nccl" in nm}
        dem = demangle(sorted(set(cand.values())))
        named = {k: dem.get(nm, nm) for k, nm in cand.items()}
        named = {k: nm for k, nm in named.items() if nm.startswith(("ncclDevKernel", "ncclKernel"))}
        for nm in named.values():
            fn = Analysis._nccl_kernel_func(nm)
            if fn not in funcs:
                funcs.append(fn)
        nccl_kids = np.array(sorted(named), dtype=np.uint64)
        nccl_func = np.array([funcs.index(Analysis._nccl_kernel_func(named[int(k)])) for k in nccl_kids], np.int64)
    return _NcclKernels(funcs, nccl_kids, nccl_func)


def _is_begin(ext: np.ndarray) -> np.ndarray:
    """A marker's code (an external id with the marker bit): which are a step's begin."""
    return ((ext & MARKER_BIT) != 0) & ((ext & KIND_BITS) == 1)


class _Scan:
    """What one pass over a process's dispatches gathers for its plan, a block of SCAN_ROWS at a time: the begin
    markers' correlation ids, the markers' own records and their rows in the file, and the eager NCCL kernels.
    """

    #: The record's field for the queue a dispatch ran on.
    QUEUE = "queue_id"

    def __init__(self, kids: np.ndarray, launches: np.ndarray, nccl: _NcclKernels):
        self.kids, self.launches, self.nccl = kids, launches, nccl
        self.begins: List[np.ndarray] = []
        self.m_corr, self.m_start, self.m_end, self.m_ext, self.m_row, self.m_queue = [], [], [], [], [], []
        self.marker_rows: List[np.ndarray] = []  # every marker's row in the file
        self.k_corr, self.k_func = [], []  # the eager NCCL kernels

    def take(self, i: int, c: np.ndarray) -> None:
        """One block of the dispatch file, which starts at row ``i``."""
        kid, corr = np.asarray(c["kernel_id"]), np.asarray(c["corr"])
        is_m = np.isin(kid, self.kids)
        self.marker_rows.append(i + np.nonzero(is_m)[0])
        self._codes_of(c, corr, is_m)
        self.m_corr.append(corr[is_m])  # two a step: small beside the dispatches
        self.m_start.append(np.asarray(c["start"])[is_m])
        self.m_end.append(np.asarray(c["end"])[is_m])
        self.m_row.append(i + np.nonzero(is_m)[0])
        self.m_queue.append(np.asarray(c[self.QUEUE])[is_m])
        nccl = self.nccl
        if len(nccl.kids):
            replayed = self._replayed(c, corr)
            pos = np.clip(np.searchsorted(nccl.kids, kid), 0, len(nccl.kids) - 1)
            eager = (nccl.kids[pos] == kid) & ~replayed & ~is_m
            self.k_corr.append(corr[eager])
            self.k_func.append(nccl.func[pos[eager]])

    def _codes_of(self, c: np.ndarray, corr: np.ndarray, is_m: np.ndarray) -> None:
        """The markers' codes in one block: a dispatch record carries its external id."""
        ext = np.asarray(c["ext"])
        self.begins.append(corr[is_m & _is_begin(ext)])
        self.m_ext.append(ext[is_m])

    def _replayed(self, c: np.ndarray, corr: np.ndarray) -> np.ndarray:
        """Which dispatches of a block a graph launch issued: those with a launch's correlation id."""
        launches = self.launches
        pos = np.clip(np.searchsorted(launches, corr), 0, max(len(launches) - 1, 0))
        return (launches[pos] == corr) if len(launches) else np.zeros(len(corr), bool)

    def codes(self) -> np.ndarray:
        """The markers' codes, in the order of ``m_corr``."""
        return np.concatenate(self.m_ext)


@dataclasses.dataclass
class _Held:
    """What the records hold around the spans a plan is cut around: the lowest and the highest correlation id
    of the records that start in each span, and the dispatches launched before each begin marker (the last:
    all of them)."""

    low: np.ndarray
    high: np.ndarray
    before: np.ndarray


def _ranges_of(held: _Held, b: np.ndarray) -> List[List[int]]:
    """Each span's slice: from begin marker i0 (-1: with the process) to before begin marker i1 (len(b): to
    its end), with a step more on each side. Never back into what precedes the first step (startup, which
    can hold more dispatches than the run) unless a span reaches there."""
    top = np.iinfo(np.uint64).max
    cmin, cmax = held.low, held.high
    at = []
    for lo, hi in zip(cmin.tolist(), cmax.tolist()):
        if lo == top:
            continue
        i0 = int(np.searchsorted(b, np.uint64(lo), side=RIGHT)) - 1
        i1 = int(np.searchsorted(b, np.uint64(hi), side=RIGHT))
        at.append([i0 - 1 if i0 > 0 else i0, min(i1 + 1, len(b))])
    return at


def _joined(x: List[List[int]]) -> List[List[int]]:
    """Slices as ranges of begin markers, those that touch as one."""
    out: List[List[int]] = []
    for i0, i1 in sorted(x):
        if out and i0 <= out[-1][1]:
            out[-1][1] = max(out[-1][1], i1)
        else:
            out.append([i0, i1])
    return out


def _size(x: List[List[int]], before: np.ndarray) -> int:
    """The dispatches the slices hold together (``before``: the dispatches before each begin marker)."""
    return int(sum(before[i1] - (before[i0] if i0 >= 0 else 0) for i0, i1 in x))


class SlicePlan:
    """Where one process's records are cut, and what a slice cannot see by itself.

    - ``cuts``: the correlation ids of the begin markers the slices start at, in launch order.
    - ``capture_windows``: the graph captures' time windows, merged.
    - ``nccl_total``, ``nccl_seen[j]``: each function's eager NCCL kernels in the process, and in the slices
      before slice j (None: kernels whose names say no function).
    - ``after_counter_steps``: the steps that follow a counter step.
    - ``step_ids``, ``step_start``, ``step_end``: every step with both of its markers, in the order of its
      begin marker on the GPU, with its window there as the analysis takes it (its last begin marker's start
      to its last end marker's end); ``step_queue``: the queue that begin marker ran on.
    - ``compute_queues``: the queues that carry markers.
    - ``window_slice``, ``window_span``, ``window_exact`` (a plan around a window of steps): the slice that
      holds the window, the window's span on the GPU, and whether the slice holds every record of the span.
    - ``picked_slices``, ``spans`` (a plan around picked steps, or a window): the slices that hold them, and
      their spans on the GPU, merged where they touch.
    - ``counter_steps``: the steps whose fields name a counter group.

    A slice is ``steps_per_slice`` steps, or the steps that hold about ``dispatches_per_slice`` dispatches:
    a slice ends at the first step boundary once it has that many. Memory follows the dispatches, and steps
    differ widely in theirs (startup's hold far more than a decode step's), so the second gives even slices.
    Or the process is cut around a ``window`` of steps (A, B), into the slice that holds it and what is before
    and after: ``floor`` is the dispatches that slice is widened to. Or around the steps ``picked`` (step
    ids), a slice around each, which hold ``floor`` dispatches together."""

    def __init__(self, path: str, steps_per_slice: Optional[int] = None, **cut):
        asked = _Asked(steps_per_slice=steps_per_slice, **cut)
        asked.check()
        dispatches_per_slice, window, picked = asked.dispatches_per_slice, asked.window, asked.picked
        self.path = path
        self.steps_per_slice, self.dispatches_per_slice = steps_per_slice, dispatches_per_slice
        self.window, self.picked = window, picked
        self.picked_slices: List[int] = []
        self.spans: List[Tuple[int, int]] = []
        self.window_slice: Optional[int] = None
        self.window_span: Optional[Tuple[int, int]] = None
        self.window_exact = True
        self._first: Dict[Tuple[str, str], Optional[int]] = {}
        meta = _plan_meta(path)
        self.platform = meta.get("platform", "rocm")
        # the plan maps the dispatch file itself, before any slice is read as a Proc: records in another format,
        # or of another size, are refused here as a whole process's are
        check_record_format(path, meta, self.platform)
        dt = DISPATCH_DT
        self._dt = {"dispatch.bin": dt, "api.bin": API_DT, "copies.bin": COPY_DT, "ops.bin": OP_DT}
        f = os.path.join(path, DISPATCH_BIN)
        n = os.path.getsize(f) // dt.itemsize if os.path.exists(f) else 0
        self.dispatches = n
        mm = np.memmap(f, dtype=dt, mode="r", shape=(n,)) if n else np.zeros(0, dt)
        raw = {int(r[0]): (r[1] if len(r) > 1 else "") for r in _tsv(os.path.join(path, "kernels.tsv"))}
        kids = np.array(sorted(k for k, nm in raw.items() if MARKER_KERNEL in nm), dtype=np.uint64)

        # the capture records: the captures' windows, and (ROCm) the graph launches, whose dispatches are replays
        cap = _bin(os.path.join(path, "capture.bin"), CAP_DT)
        self.capture_windows = _capture_windows(cap)
        self._in_captures: Dict[str, np.ndarray] = {}
        launches = np.unique(cap["c"][cap["kind"] == CAP_LAUNCH])
        # the counter steps (gray-parrot), by their fields: whether any step is one
        self.counter_steps = self._counter_steps(path)
        scan = _Scan(kids, launches, _nccl_kernels(path, raw))
        for i in range(0, n, SCAN_ROWS):  # one pass over the dispatches
            scan.take(i, mm[i : i + SCAN_ROWS])
        self._steps_of_markers(scan)

        b = np.unique(np.concatenate(scan.begins)) if scan.begins else np.zeros(0, np.uint64)
        self.steps = int(len(b))
        self.marker_rows = np.concatenate(scan.marker_rows) if scan.marker_rows else np.zeros(0, np.int64)
        self.cuts = self._cut(b, asked)
        self._count_nccl(scan)

    def _steps_of_markers(self, scan: _Scan) -> None:
        """The steps, in the order of their begin markers on the GPU, as the analysis orders them
        (Analysis._steps, _counter_steps): a step is one with both of its markers. Then the steps that follow a
        counter step."""
        self.after_counter_steps: Set[int] = set()
        self.step_ids = np.zeros(0, np.int64)
        self.step_start = np.zeros(0, np.uint64)
        self.step_end = np.zeros(0, np.uint64)
        self.step_queue = np.zeros(0, np.uint64)
        self.compute_queues: List[int] = []
        if not scan.m_corr:
            return
        ms, mr = np.concatenate(scan.m_start), np.concatenate(scan.m_row)
        me, mq = np.concatenate(scan.m_end), np.concatenate(scan.m_queue)
        code = scan.codes()
        counter_steps = self.counter_steps
        coded = (code & MARKER_BIT) != 0
        step = ((code[coded] & ~MARKER_BIT) >> np.uint64(2)).astype(np.int64)
        kind = (code[coded] & KIND_BITS).astype(np.int64)
        self.compute_queues = sorted({int(q) for q in mq[coded]})
        begin_at: Dict[int, int] = {}
        end_at: Dict[int, int] = {}
        queue_of: Dict[int, int] = {}
        columns = (step, kind, ms[coded], me[coded], mq[coded])
        for _, (sid, k, st, en, q) in sorted(zip(mr[coded].tolist(), zip(*(c.tolist() for c in columns)))):
            if k == 1:
                begin_at[sid], queue_of[sid] = st, q  # the last marker of a step wins, as in the analysis
            else:
                end_at[sid] = en
        order = sorted((s for s in sorted(begin_at) if s in end_at), key=lambda s: begin_at[s])
        self.step_ids = np.array(order, np.int64)
        self.step_start = np.array([begin_at[s] for s in order], np.uint64)
        self.step_end = np.array([end_at[s] for s in order], np.uint64)
        self.step_queue = np.array([queue_of[s] for s in order], np.uint64)
        self.after_counter_steps = {
            y for x, y in zip(order, order[1:]) if x in counter_steps and y not in counter_steps
        }

    def _cut(self, b: np.ndarray, asked: _Asked) -> np.ndarray:
        """The cuts, by the way the plan was asked for (``b``: the begin markers' correlation ids, in order)."""
        if asked.window is not None:
            self.window_span = self.span(asked.window)
            sel = self._window_steps(asked.window)
            cuts = self._cuts_around(b, [sel] if sel else [], asked.floor)
            self.window_slice = self.picked_slices[0]
            return cuts
        if asked.picked is not None:
            at = {s: i for i, s in enumerate(self.step_ids.tolist())}
            return self._cuts_around(b, [[at[s]] for s in sorted(set(asked.picked)) if s in at], asked.floor)
        if asked.steps_per_slice is not None:
            return b[asked.steps_per_slice :: asked.steps_per_slice].astype(np.uint64)
        return self._cuts_by_dispatches(b, asked.dispatches_per_slice)

    def _cuts_by_dispatches(self, b: np.ndarray, per: int) -> np.ndarray:
        """The dispatches before each begin marker, in launch order (a second pass over the file), then a cut at
        the first begin marker that has ``per`` dispatches since the last cut."""
        mm = self._map(DISPATCH_BIN)
        n = len(mm)
        counts = np.zeros(len(b) + 1, np.int64)
        for i in range(0, n, SCAN_ROWS):
            counts += np.bincount(
                np.searchsorted(b, np.asarray(mm["corr"][i : i + SCAN_ROWS]), side=RIGHT), minlength=len(b) + 1
            )
        before = np.cumsum(counts)[:-1]  # dispatches launched before begin marker i
        at, base = [], 0
        while True:
            i = int(np.searchsorted(before, base + per, side="left"))
            if i >= len(b):
                break
            at.append(i)
            base = int(before[i])
        return b[at].astype(np.uint64) if at else np.zeros(0, np.uint64)

    def _count_nccl(self, scan: _Scan) -> None:
        """Each function's eager NCCL kernels: in the process, and before each slice."""
        funcs = scan.nccl.funcs
        self.nccl_total: Counter = Counter()
        self.nccl_seen: List[Dict[Optional[str], int]] = [{} for _ in range(len(self.cuts) + 1)]
        if scan.k_corr:
            kc, kfn = np.concatenate(scan.k_corr), np.concatenate(scan.k_func)
            per = np.zeros((len(self.cuts) + 1, max(len(funcs), 1)), np.int64)
            np.add.at(per, (np.searchsorted(self.cuts, kc, side=RIGHT), kfn), 1)
            self.nccl_total = Counter({funcs[i]: int(x) for i, x in enumerate(per.sum(axis=0)) if x})
            seen = np.cumsum(per, axis=0) - per
            self.nccl_seen = [{funcs[i]: int(x) for i, x in enumerate(row) if x} for row in seen]

    def _map(self, name: str) -> np.ndarray:
        """A record file of the process through a memory map (no record: an empty array)."""
        dt = self._dt[name]
        f = os.path.join(self.path, name)
        n = os.path.getsize(f) // dt.itemsize if os.path.exists(f) else 0
        return np.memmap(f, dtype=dt, mode="r", shape=(n,)) if n else np.zeros(0, dt)

    def _window_steps(self, window: Tuple[int, int]) -> List[int]:
        """The steps of a window, as places in ``step_ids``: the engine steps A to B where the process has
        engine steps, else the steps A to B, as the exporters take a window (export.chrome._window)."""
        lo, hi = window
        ids = self.step_ids.tolist()
        phase = self._step_phases(self.path)
        engine = [i for i, s in enumerate(ids) if phase.get(s) == "engine"]
        pool = engine if engine else list(range(len(ids)))
        return [i for i in pool if lo <= ids[i] <= hi]

    def span(self, window: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """A window's span on the GPU over the whole process: from its first step's start to its last one's
        end; (0, 0) when the process has no step in it; None when the process has no step at all (a reader
        then keeps everything)."""
        if not len(self.step_ids):
            return None
        sel = self._window_steps(window)
        if not sel:
            return (0, 0)
        return int(self.step_start[sel].min()), int(self.step_end[sel].max())

    def _cuts_around(self, b: np.ndarray, groups: List[List[int]], floor: int) -> np.ndarray:
        """The cuts around groups of steps (places in ``step_ids``): a slice around each group, which holds
        every record that starts inside the group's span, widened by a step on each side, and then all of
        them by steps until together they hold ``floor`` dispatches. Slices that touch are one. Sets
        ``spans``, ``picked_slices`` and ``window_exact``. ``b``: the begin markers' correlation ids, in order."""
        if not groups or not len(b):
            # no step asked for is the process's: nothing starts in them, and its first step stands for them
            self.picked_slices = [min(len(b), 1)]
            return b[:2].astype(np.uint64)
        self.spans = _merged([(int(self.step_start[g].min()), int(self.step_end[g].max())) for g in groups])
        held = self._held(b)
        at = _joined(_ranges_of(held, b))
        if not at:
            self.picked_slices = [1]
            return b[:2].astype(np.uint64)
        before = held.before
        while _size(at, before) < floor and any(i0 > 0 or i1 < len(b) for i0, i1 in at):
            at = _joined([[i0 - 1 if i0 > 0 else i0, min(i1 + 1, len(b))] for i0, i1 in at])
        cuts = sorted({int(b[i0]) for i0, _ in at if i0 >= 0} | {int(b[i1]) for _, i1 in at if i1 < len(b)})
        cuts = np.array(cuts, dtype=np.uint64)
        self.picked_slices = [int(np.searchsorted(cuts, b[i0], side=RIGHT)) if i0 >= 0 else 0 for i0, _ in at]
        return cuts

    def _held(self, b: np.ndarray) -> _Held:
        """What the records hold around ``spans`` (one pass over the dispatches, the API calls and the copies).
        A record with no correlation id is in no cut: ``window_exact`` then says so."""
        w0 = np.array([s[0] for s in self.spans], np.uint64)
        w1 = np.array([s[1] for s in self.spans], np.uint64)
        # the correlation ids of the records that start in each span, and the dispatches before each begin marker
        top = np.iinfo(np.uint64).max
        cmin, cmax = np.full(len(w0), top, np.uint64), np.zeros(len(w0), np.uint64)
        counts = np.zeros(len(b) + 1, np.int64)
        for name in (DISPATCH_BIN, "api.bin", "copies.bin"):
            rec = self._map(name)
            for i in range(0, len(rec), SCAN_ROWS):
                c = rec[i : i + SCAN_ROWS]
                corr, start = np.asarray(c["corr"]), np.asarray(c["start"])
                if name == DISPATCH_BIN:
                    counts += np.bincount(np.searchsorted(b, corr, side=RIGHT), minlength=len(b) + 1)
                k = np.searchsorted(w0, start, side=RIGHT) - 1
                inside = (k >= 0) & (start <= w1[np.clip(k, 0, None)])
                if (corr[inside] == 0).any():  # a record with no correlation id: no cut holds it
                    self.window_exact = False
                    inside &= corr != 0
                np.minimum.at(cmin, k[inside], corr[inside])
                np.maximum.at(cmax, k[inside], corr[inside])
        return _Held(cmin, cmax, np.cumsum(counts))

    @staticmethod
    def _step_phases(path: str) -> Dict[int, str]:
        """Each step's phase, from its fields (steps.tsv), as Proc reads them: a later line of a step adds to
        its fields. Only the lines that name a phase are parsed."""
        out: Dict[int, str] = {}
        p = os.path.join(path, "steps.tsv")
        if not os.path.exists(p):
            return out
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"phase"' not in line:
                    continue
                r = line.rstrip("\n").split("\t")
                try:
                    obj = json.loads(r[2]) if len(r) >= WITH_FIELDS else {}
                    if "phase" in obj and not ("_cpu" in obj and len(obj) == 1):
                        out[int(r[0])] = obj["phase"]
                except ValueError:
                    continue
        return out

    def first(self, name: str, field: str) -> Optional[int]:
        """The smallest value of a record file's time column over the whole process (None: no record): what a
        reader that counts time from the process's first record takes, where a slice has its own records only."""
        key = (name, field)
        if key not in self._first:
            rec, v = self._map(name), None
            for i in range(0, len(rec), SCAN_ROWS):
                x = int(np.asarray(rec[field][i : i + SCAN_ROWS]).min())
                v = x if v is None else min(v, x)
            self._first[key] = v
        return self._first[key]

    def window_proc(self) -> "SliceProc":
        """The slice that holds the plan's window."""
        return SliceProc(self, self.window_slice)

    def picked_proc(self) -> "SliceProc":
        """The slices that hold the plan's picked steps, as one Proc."""
        return UnionProc(self) if len(self.picked_slices) > 1 else SliceProc(self, self.picked_slices[0])

    @staticmethod
    def _counter_steps(path: str) -> Set[int]:
        """The steps whose fields name a counter group (steps.tsv: step, time, fields as JSON). Only the lines
        that mention one are parsed: a long run has a line or more a step."""
        out: Set[int] = set()
        p = os.path.join(path, "steps.tsv")
        if not os.path.exists(p):
            return out
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"counters"' not in line:
                    continue
                r = line.rstrip("\n").split("\t")
                try:
                    if len(r) >= WITH_FIELDS and "counters" in json.loads(r[2]):
                        out.add(int(r[0]))
                except ValueError:
                    continue
        return out

    def __len__(self) -> int:
        return len(self.cuts) + 1

    def bounds(self, j: int) -> Tuple[np.uint64, Optional[np.uint64]]:
        """Slice j's correlation ids: from the first (inclusive) to the second (exclusive; None: no end)."""
        return (self.cuts[j - 1] if j else np.uint64(0)), (self.cuts[j] if j < len(self.cuts) else None)

    def in_captures(self, name: str, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
        """Which of a record file's intervals overlap a graph capture. The same for every slice, so it is
        found once per file. The windows are merged, so they are disjoint and in order: an interval overlaps
        one when the last window that starts by its end also ends at or after its start."""
        keep = self._in_captures.get(name)
        if keep is None:
            if self.capture_windows:
                w = np.array(self.capture_windows, dtype=np.uint64)
                k = np.searchsorted(w[:, 0], np.asarray(t1), side=RIGHT) - 1
                keep = (k >= 0) & (w[:, 1][np.clip(k, 0, None)] >= np.asarray(t0))
            else:
                keep = np.zeros(len(t0), bool)
            self._in_captures[name] = keep
        return keep

    def row_numbers(self, rows: np.ndarray) -> np.ndarray:
        """Dispatch rows' numbers among the process's kernel rows, in the file's order: the row in the file,
        less the markers before it. What the whole process's rows are numbered (0, 1, 2, ...)."""
        return (np.asarray(rows, np.int64) - np.searchsorted(self.marker_rows, rows)).astype(np.int64)

    def proc(self, j: int) -> "SliceProc":
        return SliceProc(self, j)


class SliceProc(Proc):
    """A Proc that holds slice ``j`` of its plan's process: what the analysis is given. ``rows[file]``: the
    slice's row numbers in that file. The analysis asks ``plan`` for what the slice cannot see."""

    BY_CORR = ("dispatch.bin", "api.bin", "copies.bin")
    BY_TIME = {
        "ops.bin": ("t0", "t1"),
        "ranges.bin": ("t0", "t1"),
        "calls.bin": ("t0", "t1"),
        "self.bin": ("start", "end"),
    }

    def __init__(self, plan: SlicePlan, j: int):
        self.plan, self.index = plan, j
        self.corr0, self.corr1 = plan.bounds(j)
        self.rows: Dict[str, np.ndarray] = {}
        super().__init__(plan.path)

    def _records(self, name: str, dt: np.dtype, note: bool = True) -> np.ndarray:
        if name not in self.BY_CORR and name not in self.BY_TIME:
            return super()._records(name, dt, note)
        path = os.path.join(self.path, name)
        if not os.path.exists(path):
            return np.zeros(0, dtype=dt)
        size = os.path.getsize(path)
        if size % dt.itemsize and note:
            self.truncated[name] = size % dt.itemsize
        n = size // dt.itemsize
        if not n:
            return np.zeros(0, dtype=dt)
        mm = np.memmap(path, dtype=dt, mode="r", shape=(n,))
        if name in self.BY_CORR:
            sel = self._by_corr(mm["corr"])
        else:
            f0, f1 = self.BY_TIME[name]
            t0, t1 = mm[f0], mm[f1]
            sel = self.plan.in_captures(name, t0, t1) | self._by_time(t0, t1)
        rows = np.nonzero(sel)[0]
        self.rows[name] = rows
        return np.array(mm[rows])

    def _by_corr(self, corr: np.ndarray) -> np.ndarray:
        """Which records of a file cut by correlation id are the slice's."""
        sel = corr >= self.corr0
        if self.corr1 is not None:
            sel &= corr < self.corr1
        return sel

    def _by_time(self, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
        """Which records of a file kept by time are the slice's, beside those that overlap a graph capture:
        those that overlap the slice's API calls, and for a window's slice those that start inside its span."""
        sel = np.zeros(len(t0), bool)
        if len(self.api):  # the API calls are read first (Proc.__init__)
            sel = (t1 >= self.api["start"].min()) & (t0 <= self.api["end"].max())
        if self.plan.window_span is not None and self.index == self.plan.window_slice:
            w0, w1 = self.plan.window_span  # a window's reader keeps what starts inside its span
            sel = sel | ((t0 >= w0) & (t0 <= w1))
        return sel


def _overlaps(w: List[Tuple[int, int]], t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """Which intervals overlap one of the windows ``w``, which are disjoint and in order: an interval does
    when the last window that starts by its end also ends at or after its start."""
    if not w:
        return np.zeros(len(t0), bool)
    a = np.array(w, dtype=np.uint64)
    k = np.searchsorted(a[:, 0], np.asarray(t1), side=RIGHT) - 1
    return (k >= 0) & (a[:, 1][np.clip(k, 0, None)] >= np.asarray(t0))


def _merged(w: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[List[int]] = []
    for w0, w1 in sorted(w):
        if out and w0 <= out[-1][1]:
            out[-1][1] = max(out[-1][1], w1)
        else:
            out.append([w0, w1])
    return [(x, y) for x, y in out]


class UnionProc(SliceProc):
    """The slices that hold a plan's picked steps, as one Proc: what the analysis is given for a reader of
    steps spread over the run. Its records are those slices', in the files' order.

    What the analysis numbers across the process is not the process's here: NCCL's k-th task is counted
    from the first of the slices, and a replay's number among the replays the slices hold. Everything it
    decides for a record from the records near it is the whole process's, as in a slice."""

    def __init__(self, plan: SlicePlan):
        self.all_bounds = [plan.bounds(j) for j in plan.picked_slices]
        self._api_spans: Optional[List[Tuple[int, int]]] = None
        super().__init__(plan, plan.picked_slices[0])

    def _by_corr(self, corr: np.ndarray) -> np.ndarray:
        sel = np.zeros(len(corr), bool)
        for c0, c1 in self.all_bounds:
            m = corr >= c0
            if c1 is not None:
                m &= corr < c1
            sel |= m
        return sel

    def _by_time(self, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
        if self._api_spans is None:  # each slice's API calls' span, and each picked step's span
            spans = list(self.plan.spans)
            for c0, c1 in self.all_bounds:
                m = self.api["corr"] >= c0
                if c1 is not None:
                    m &= self.api["corr"] < c1
                if m.any():
                    spans.append((int(self.api["start"][m].min()), int(self.api["end"][m].max())))
            self._api_spans = _merged(spans)
        return _overlaps(self._api_spans, t0, t1)
