# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kernel-level shares of a window of a serving trace, read from the window's own GPU events.

An aten op's host-side duration is not the GPU's on a decode window after a CUDA-graph replay: the ROCm profiler stamps the eager kernels queued behind a replay (ROCm/rocm-systems#13882) as starting while the
replay still runs on their one in-order stream and ending at the window's end, so each claims a replay's length while
they really last very little. The window's raw events are right: the replay's kernels keep their names, order and durations. So the shares a brief
reads are computed from them, per kernel, and sum to 100% of the window's kernel time.

An event is **excluded** when it overlaps another event of its stream by more than :data:`JITTER_US` (overlaps of that
size are the profiler's clock jitter, not a defect): a stream runs one kernel at a time, so one of the two has wrong
timestamps. The shorter stays, because a misreported event claims more than it ran: the one that spans
hundreds of real kernels is the one dropped, and so is a long one that overlaps a short real kernel by a few
microseconds. The report states ``excluded_events`` and ``excluded_claimed_ms``, the time those events claim.

Leaving them out biases the shares only by what they really cost, which the window cannot say (its timestamps for them are
the defect), so the rest of the rank trace does: the median duration of the same kernel among the trace's events that are not
excluded, in the windows without a replay in flight. The window is **degraded**, with the reason, and gives no shares, when

* it has no GPU kernel events, or the events kept fill under :data:`MIN_GPU_BUSY_PERCENT` of its GPU span: the kernels of
  its graph replays are missing from the trace, so what is left is the eager ops around them, not the step;
* a collective (an all-reduce, all-gather, reduce-scatter or all-to-all) lasts on average over
  :data:`MAX_COLLECTIVE_STALL` times its median: some of its calls waited for a rank that was held up, so the window's time
  is that wait (a decode step many times longer than a healthy one), not the step's work. A few calls that waited in a
  long window are no stall: together they must be over :data:`MAX_EXCLUDED_SHARE` of the kept kernel time;
* an excluded kernel has no clean instance anywhere in the trace, so what it costs is unknown; or
* the excluded events' estimated cost is over :data:`MAX_EXCLUDED_SHARE` of the kept kernel time: the shares could rank
  wrongly, because every kept share is that much too high and an excluded kernel might outrank a listed one.

A kernel is named by its function, with the template arguments and the parameter list dropped; a hipBLASLt (Tensile)
kernel by its signature, without the tile (``_MT...``) that makes every shape its own name. A name that several modules
launch (the four FlyDSL GEMMs of a layer are all ``kernel_gemm_0``) is split, ``name [Module.Submodule]``, when the events
say which module launched each (:mod:`~.kernel_launchers`); an event without a known launcher keeps the plain name.
"""

from __future__ import annotations

import bisect
import gzip
import json
import math
import re
import statistics
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

KERNEL_CATEGORY = "kernel"
#: The ``cat`` of the trace events that run on the GPU.
GPU_CATEGORIES = frozenset({KERNEL_CATEGORY, "gpu_memcpy", "gpu_memset"})
#: How much earlier than the previous event's end of its stream an event may start without being excluded, in microseconds.
#: Overlaps of a few microseconds or less are the profiler's clock jitter (a long GEMM that starts a hair before its
#: predecessor ended); the defect's are a replay's length.
JITTER_US = 5.0
#: The least a window's recorded kernels must fill of its GPU span: a fully recorded window fills nearly all of it, one
#: whose graph replays lost their kernels far less. Under a tenth of the span the kernels are not the window's work.
MIN_GPU_BUSY_PERCENT = 10.0
#: The excluded events' estimated cost, as a share of the kept kernel time, above which the shares are not given: in a
#: decode window of a graph replay with its eager tail, the excluded kernels cost a small fraction of the kept time.
MAX_EXCLUDED_SHARE = 0.05
#: How many times its median a collective may last on average before the window is a stall. A healthy profile's
#: collective calls stay within a small multiple of their median; a stalled one's mean is far above its median and
#: nearly all of its window is that collective.
MAX_COLLECTIVE_STALL = 20.0
#: The fewest calls of a collective whose median says what one call costs.
MIN_COLLECTIVE_CALLS = 8
COLLECTIVE = re.compile(r"all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|all2all|ar_ll|nccl|rccl", re.IGNORECASE)
KERNEL_SHARES_FILE = "kernel_shares.csv"
#: The prefix of the kernels the HIP runtime runs a graph's copy and fill nodes with.
RUNTIME_COPY = "__amd_rocclr_"
#: The name prefix of a Python frame the profiler records for an ``nn.Module`` call.
MODULE_FRAME = "nn.Module: "
_LABEL_CHARS = 120
_LAUNCHER_CHARS = 60
_US_PER_MS = 1000.0
_FUNCTION = re.compile(r"(?:\(anonymous namespace\)|[^<(])+")
_MANGLED = re.compile(r"_Z(?:N[KV]*)?(?=\d)")
_LENGTH = re.compile(r"\d+")
_TENSILE_TILE = re.compile(r"_MT\d.*$")
#: The suffix ROCm gives a kernel's descriptor symbol (``chunk_fwd_kernel_o.kd``), which some traces name it by.
_CODE_OBJECT_SUFFIX = ".kd"
#: hipBLASLt's split-K epilogue: a Tensile kernel of its own, whose name otherwise reads as its GEMM's.
_TENSILE_EPILOGUE = "_PostGSU"
#: Kernels that only call the one their first template argument names (CK-tile's ``kentry``, rocprim's
#: ``trampoline_kernel``): that one is what ran, so it takes the trampoline's place in the label.
_TRAMPOLINES = ("kentry", "trampoline_kernel")
_CALLEE_SUFFIXES = ("Kernel", "_kernel", "selector")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
_LENGTH_PREFIX = re.compile(r"(\d+)(?=[A-Za-z_])")
_ENCODING = "utf-8"
_UNREADABLE = (OSError, EOFError, ValueError, zlib.error)


class KernelTraceError(Exception):
    """A trace that cannot be read as Chrome trace events."""


@dataclass(frozen=True, slots=True)
class GpuEvent:
    """One GPU event of a trace: the ``(device, stream)`` that ran it, microseconds, and the kernel's raw name.

    ``correlation`` ties it to the host call that launched it (a graph launch's kernels share one) and ``external`` to the
    host op that launched it; ``launcher`` is the module that launched it, ``op`` that host op and ``inputs`` its tensor
    inputs (``"(64,5120) c10::BFloat16"``), each empty while unknown.
    """

    stream: tuple[str, str]
    start: float
    end: float
    name: str
    correlation: int | None = None
    category: str = KERNEL_CATEGORY
    launcher: str = ""
    external: int | None = None
    op: str = ""
    inputs: tuple[str, ...] = ()

    @property
    def duration(self) -> float:
        return self.end - self.start


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def gpu_event(raw: Any) -> GpuEvent | None:
    if not isinstance(raw, dict) or raw.get("ph") != "X" or raw.get("cat") not in GPU_CATEGORIES:
        return None
    start, duration, name = _number(raw.get("ts")), _number(raw.get("dur")), raw.get("name")
    if start is None or duration is None or duration < 0 or not isinstance(name, str):
        return None
    args = raw.get("args") if isinstance(raw.get("args"), dict) else {}
    correlation, external = _number(args.get("correlation")), _number(args.get("External id"))
    return GpuEvent(
        (str(raw.get("pid")), str(args.get("stream", ""))),
        start,
        start + duration,
        name,
        int(correlation) if correlation is not None else None,
        raw["cat"],
        launcher=str(args.get("module") or ""),
        external=int(external) if external is not None else None,
    )


def _without_python_frames(event: dict[str, Any]) -> dict[str, Any] | None:
    """Drop a Python stack frame other than an ``nn.Module`` one while the file is parsed: a trace recorded with stacks is
    mostly such frames (nine in ten events), and only the module frames name a launcher."""
    if event.get("cat") == "python_function" and not str(event.get("name", "")).startswith(MODULE_FRAME):
        return None
    return event


def trace_events(path: Path) -> list[Any]:
    """The ``traceEvents`` of the Chrome trace at ``path`` (``.json`` or ``.json.gz``), without the Python stack frames
    that name no module."""
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding=_ENCODING, errors="replace") as handle:
            payload = json.load(handle, object_hook=_without_python_frames)
    except _UNREADABLE as exc:
        raise KernelTraceError(f"{path.name} is not a readable trace: {exc!r}") from None
    events = payload.get("traceEvents") if isinstance(payload, dict) else payload
    if not isinstance(events, list):
        raise KernelTraceError(f"{path.name} has no traceEvents list")
    return [event for event in events if event is not None]


@dataclass(frozen=True)
class InOrder:
    """The events of a trace split by the stream order: those that run one after another, and the ones that overlap them."""

    kept: list[GpuEvent]
    excluded: list[GpuEvent]


def _runs(events: list[GpuEvent]) -> Iterator[list[GpuEvent]]:
    """The events of one stream by start, cut wherever one starts no earlier than the jitter before all the ones before it
    ended: a stream in order is a series of runs of one event, and only a run of several holds a conflict."""
    run: list[GpuEvent] = []
    reach = -math.inf
    for event in sorted(events, key=lambda e: (e.start, e.end)):
        if run and event.start >= reach - JITTER_US:
            yield run
            run, reach = [], -math.inf
        run.append(event)
        reach = max(reach, event.end)
    if run:
        yield run


def _keep_shortest(run: list[GpuEvent], into: InOrder) -> None:
    """Settle one run, shortest event first: an event stays unless it overlaps one already kept."""
    kept: list[GpuEvent] = []
    for event in sorted(run, key=lambda e: (e.duration, e.start)):
        at = bisect.bisect_left(kept, event.start, key=lambda e: e.start)
        before, after = (kept[at - 1] if at else None), (kept[at] if at < len(kept) else None)
        if (before and before.end - JITTER_US > event.start) or (after and event.end - JITTER_US > after.start):
            into.excluded.append(event)
        else:
            kept.insert(at, event)
    into.kept.extend(kept)


def split_in_order(events: Iterable[GpuEvent]) -> InOrder:
    """Per stream, the events that run one after another, and the ones that overlap them by more than :data:`JITTER_US`.

    Of events that overlap, the shortest stay: a misreported event claims more than it ran, so the real kernels it spans
    outrank it however few they are (even one that ends a microsecond after it), and the one that spans hundreds is the one
    dropped.
    """
    by_stream: dict[tuple[str, str], list[GpuEvent]] = defaultdict(list)
    for event in events:
        by_stream[event.stream].append(event)
    ordered = InOrder([], [])
    for stream_events in by_stream.values():
        for run in _runs(stream_events):
            if len(run) == 1:
                ordered.kept.extend(run)
            else:
                _keep_shortest(run, ordered)
    return ordered


def _trampolined(text: str, mangled: bool) -> str:
    """The kernel a trampoline's template arguments name: the first identifier after the trampoline's own that ends like a
    kernel's; empty when none does. A mangled name prefixes each identifier with its length."""
    if mangled:
        names = (text[m.end() : m.end() + int(m.group(1))] for m in _LENGTH_PREFIX.finditer(text))
    else:
        names = (m.group() for m in _IDENTIFIER.finditer(text, text.find("<") + 1 or len(text)))
    return next((n for n in names if n.endswith(_CALLEE_SUFFIXES) and not n.endswith(_TRAMPOLINES)), "")


def kernel_label(name: str) -> str:
    """The kernel's function name: no ``void``, template arguments or parameters; a Tensile kernel without its tile, a
    trampoline replaced by the kernel it calls."""
    text = name.strip()
    mangled = _MANGLED.match(text)
    if mangled:
        parts: list[str] = []
        rest = text[mangled.end() :]
        while (length := _LENGTH.match(rest)) is not None:
            end = length.end() + int(length.group())
            parts.append(rest[length.end() : end])
            rest = rest[end:]
        label = "::".join(parts)
    else:
        found = _FUNCTION.match(text.removeprefix("void ").removesuffix(_CODE_OBJECT_SUFFIX))
        label = found.group().strip() if found else ""
    if label.startswith("Cijk_"):
        stripped = _TENSILE_TILE.sub("", label)
        label = stripped + (
            _TENSILE_EPILOGUE if _TENSILE_EPILOGUE in label and _TENSILE_EPILOGUE not in stripped else ""
        )
    if label.endswith(_TRAMPOLINES) and (kernel := _trampolined(text, mangled is not None)):
        namespace = label.rpartition("::")[0]
        label = f"{namespace}::{kernel}" if namespace else kernel
    return (label or text)[:_LABEL_CHARS]


def _busy_us(events: Iterable[GpuEvent]) -> float:
    """The time at least one of ``events`` runs: the union of their intervals."""
    busy, reach = 0.0, -math.inf
    for event in sorted(events, key=lambda e: e.start):
        if event.end > reach:
            busy += event.end - max(event.start, reach)
            reach = event.end
    return busy


@dataclass(frozen=True)
class KernelRow:
    """One kernel of the window: its label, its share of the kept kernel time, that time in ms, and how many ran."""

    name: str
    percent: float
    time_ms: float
    count: int


@dataclass(frozen=True)
class KernelWindow:
    """What a window's GPU events make of its kernel shares; see the module docstring for the rules."""

    rows: tuple[KernelRow, ...]
    kernel_ms: float
    span_ms: float
    busy_percent: float
    excluded_events: int
    excluded_claimed_ms: float
    excluded_estimated_ms: float
    unbounded: tuple[str, ...]
    stalled_reason: str = ""

    @property
    def degraded_reason(self) -> str:
        """Why the window gives no shares, empty when it does."""
        return self.starved_reason or self.stalled_reason or self.excluded_reason

    @property
    def starved_reason(self) -> str:
        if not self.rows:
            return "the window holds no GPU kernel events in order, so there is no step to take shares of"
        if self.busy_percent >= MIN_GPU_BUSY_PERCENT:
            return ""
        return (
            f"the window's recorded GPU kernels fill {self.busy_percent:.1f}% of its {self.span_ms:.2f} ms GPU span (under "
            f"{MIN_GPU_BUSY_PERCENT:g}%): the kernels of its CUDA-graph replays are missing from the trace, so what is "
            "left is the eager ops around them"
        )

    @property
    def excluded_reason(self) -> str:
        if not self.excluded_events:
            return ""
        left_out = (
            f"{self.excluded_events} GPU events start before the previous event of their stream ended (they claim "
            f"{self.excluded_claimed_ms:.2f} ms), so the profiler's timestamps are wrong for them and they are left out; "
        )
        if self.unbounded:
            return f"{left_out}the trace holds no undisturbed instance of {', '.join(self.unbounded)} to say what they cost"
        if self.excluded_estimated_ms > MAX_EXCLUDED_SHARE * self.kernel_ms:
            return (
                f"{left_out}they are estimated at {self.excluded_estimated_ms:.2f} ms, over {MAX_EXCLUDED_SHARE:.0%} of "
                f"the other kernels' {self.kernel_ms:.2f} ms, so the shares could rank wrongly"
            )
        return ""

    @property
    def shares(self) -> dict[str, float]:
        """The percent of the kept kernel time of each kernel label, the largest first."""
        return {row.name: row.percent for row in self.rows}


def _launcher_split(labels: list[tuple[str, str]]) -> set[str]:
    """The kernel labels that more than one module launched: only those are split by launcher."""
    launchers: dict[str, set[str]] = defaultdict(set)
    for label, launcher in labels:
        if launcher:
            launchers[label].add(launcher)
    return {label for label, modules in launchers.items() if len(modules) > 1}


def _rows(kept: list[GpuEvent]) -> tuple[KernelRow, ...]:
    labels = [(kernel_label(event.name), event.launcher) for event in kept]
    split = _launcher_split(labels)
    time_us: dict[str, float] = defaultdict(float)
    count: dict[str, int] = defaultdict(int)
    for event, (label, launcher) in zip(kept, labels, strict=True):
        key = f"{label} [{launcher[:_LAUNCHER_CHARS]}]" if launcher and label in split else label
        time_us[key] += event.duration
        count[key] += 1
    total = math.fsum(time_us.values())
    if total <= 0:
        return ()
    ranked = sorted(time_us.items(), key=lambda item: (-item[1], item[0]))
    return tuple(KernelRow(name, 100.0 * us / total, us / _US_PER_MS, count[name]) for name, us in ranked)


@dataclass(frozen=True)
class ExcludedCost:
    """What excluded events really cost, in ms, and the labels of the kernels with no undisturbed instance to say."""

    time_ms: float
    unbounded: tuple[str, ...]


def _excluded_cost(excluded: list[GpuEvent], reference: Callable[[], Iterable[GpuEvent]]) -> ExcludedCost:
    """The excluded events' cost: each at the median of its kernel's undisturbed instances in the whole rank trace."""
    durations: dict[str, list[float]] = defaultdict(list)
    for event in split_in_order(reference()).kept:
        durations[event.name].append(event.duration)
    cost_us = 0.0
    unknown: set[str] = set()
    for event in excluded:
        if event.name in durations:
            cost_us += statistics.median(durations[event.name])
        else:
            unknown.add(kernel_label(event.name))
    return ExcludedCost(cost_us / _US_PER_MS, tuple(sorted(unknown)))


def stalled_collective(kept: Iterable[GpuEvent]) -> str:
    """Why the collectives of ``kept`` say the window is a stall (see :data:`MAX_COLLECTIVE_STALL`); empty when not."""
    durations: dict[str, list[float]] = defaultdict(list)
    kept_us = 0.0
    for event in kept:
        kept_us += event.duration
        label = kernel_label(event.name)
        if COLLECTIVE.search(label):
            durations[label].append(event.duration)
    for label, calls in sorted(durations.items()):
        median, mean = statistics.median(calls), statistics.fmean(calls)
        counts = (mean - median) * len(calls) > MAX_EXCLUDED_SHARE * kept_us
        if counts and len(calls) >= MIN_COLLECTIVE_CALLS and median > 0 and mean > MAX_COLLECTIVE_STALL * median:
            return (
                f"the collective {label} lasts {mean:.1f} us on average over its {len(calls)} calls against a median of "
                f"{median:.1f} us (over {MAX_COLLECTIVE_STALL:g}x): its calls waited for a rank that was held up, so the "
                "window's time is that wait, not the step's work"
            )
    return ""


def kernel_window(
    window: list[GpuEvent], reference: Callable[[], Iterable[GpuEvent]], span_us: float | None = None
) -> KernelWindow:
    """The kernel shares of the GPU events of one window; ``reference`` reads the whole rank trace's, only if needed.

    ``span_us`` is the window's GPU span when its events are not one stretch of time (the steps of one phase, between
    which the other phase runs): the sum of each stretch's span. By default it is from the first event to the last.
    """
    ordered = split_in_order(window)
    rows = _rows(ordered.kept)
    if span_us is None:
        span_us = max((e.end for e in window), default=0.0) - min((e.start for e in window), default=0.0)
    cost = _excluded_cost(ordered.excluded, reference) if ordered.excluded else ExcludedCost(0.0, ())
    return KernelWindow(
        rows=rows,
        kernel_ms=math.fsum(row.time_ms for row in rows),
        span_ms=span_us / _US_PER_MS,
        busy_percent=100.0 * _busy_us(ordered.kept) / span_us if span_us > 0 else 0.0,
        excluded_events=len(ordered.excluded),
        excluded_claimed_ms=math.fsum(event.duration for event in ordered.excluded) / _US_PER_MS,
        excluded_estimated_ms=cost.time_ms,
        unbounded=cost.unbounded,
        stalled_reason=stalled_collective(ordered.kept),
    )


__all__ = [
    "COLLECTIVE",
    "JITTER_US",
    "KERNEL_CATEGORY",
    "KERNEL_SHARES_FILE",
    "MODULE_FRAME",
    "RUNTIME_COPY",
    "MAX_COLLECTIVE_STALL",
    "MAX_EXCLUDED_SHARE",
    "MIN_COLLECTIVE_CALLS",
    "MIN_GPU_BUSY_PERCENT",
    "GpuEvent",
    "InOrder",
    "KernelRow",
    "KernelTraceError",
    "KernelWindow",
    "gpu_event",
    "kernel_label",
    "kernel_window",
    "split_in_order",
    "stalled_collective",
    "trace_events",
]
