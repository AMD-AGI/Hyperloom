# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The module and host op that launched each kernel of a trace, from its host calls and the graph captures beside it.

A launcher is the innermost ``nn.Module`` python frame (``nn.Module: RowParallelLinear_3``) that was running when the kernel
was launched and the module around it, without the instance numbers: in a layer of an ``Attention`` and an ``MLP``
module, ``MLP.RowParallelLinear`` is the MLP's down projection and ``Attention.RowParallelLinear`` the attention's output
projection, so a layer's four GEMMs, all ``kernel_gemm_0`` to the profiler, have four launchers. The host op is the
``cpu_op`` the kernel's ``External id`` names, with the shapes and dtypes of its tensor inputs. A kernel that names its module
itself (``args.module``, which the PyTorch profiler does not write) keeps it.

**An eager kernel** has its launch call in the trace (a ``cuda_runtime`` event with the kernel's correlation id); the
launcher is the module frames of the launching thread that span that call.

**A graph replay's kernels** have none: the trace records one ``hipGraphLaunch`` call and the kernels that share its
correlation id, and no frame of the model, which ran once, when the graph was captured. A framework that profiles its
graph captures writes one trace per captured batch size into a folder beside the trace: SGLang
``{Runner}_bs_{N}[_variant]_rank{R}.json.gz`` into ``graph_capture_profile/``, ATOM ``bs_{N}_q_{Q}_rank{R}.json.gz``
into ``capture_traces/``. The file name says the batch size and the rank; a speculative decoder has several captures of one
size (target and drafter, filtered and unfiltered candidates). A capture holds every kernel it launched, as a
``hipLaunchKernel``-family call whose ``args.kernel`` is the kernel's name, inside the module frames and host op that
called it. The replay's slots take the capture's launches in order: a graph on one stream runs its kernels in the order
they were captured, so the n-th slot is the n-th launch. That is read only from the capture, of the smallest size that
holds the replay's batch, whose kernels are the replay's by name and count, on one stream; anything else keeps the plain
names, with the reason.

The capture's name is taken for the slot, not the trace's: the trace can record the names of a replay in another order
than its slots run (a recorded decode replay can have kernels under the name of a neighbour), and the slots' times
follow the capture. By the capture's names every layer's copy of one GEMM takes about the same time and each of the four
streams its weights at a plausible fraction of the card's memory bandwidth; by the recorded names the same
``kernel_gemm_0`` shows widely different times.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .._trace_rank import trace_rank
from .kernel_shares import MODULE_FRAME, RUNTIME_COPY, GpuEvent, KernelTraceError, gpu_event, trace_events
from .steps import Step, read_steps, step_index

#: The host call that launches a captured graph; the kernels of one replay share its correlation id.
GRAPH_LAUNCH = "hipGraphLaunch"
#: The host op ruppell gives a replayed kernel whose launcher it does not know; the frames around the replay are no launcher.
UNATTRIBUTED = "unattributed"
_LAUNCH_CALL = re.compile(r"hip\w*LaunchKernel")
_MODULE = re.compile(rf"^{re.escape(MODULE_FRAME)}(.+?)(?:_\d+)?$")
#: A graph-capture trace of one batch size: ``..._bs_64[_variant]_rank0.json.gz`` (SGLang) or ``bs_64_q_1_rank0.json.gz``
#: (ATOM).
_CAPTURE_FILE = re.compile(r"^(?:\w*?_)?bs_(\d+)(?:_\w*?)?_rank\d+\.json(?:\.gz)?$")
#: A launcher is the innermost module and the one that holds it.
_PATH_DEPTH = 2

Thread = tuple[Any, Any]


@dataclass(frozen=True)
class Replay:
    """A CUDA-graph launch whose kernels the trace records: their ``correlation`` id, and the batch size the step
    annotation around the launch call names (``None`` when no annotation does)."""

    correlation: int
    batch_size: int | None


@dataclass(frozen=True)
class TraceWindow:
    """The GPU events of a trace (the eager kernels already with their launchers and host ops), and its graph launches."""

    events: list[GpuEvent]
    replays: tuple[Replay, ...]


@dataclass(frozen=True)
class Launch:
    """One kernel launch of a graph capture: the kernel's name, the module that launched it, its host op and inputs."""

    kernel: str
    launcher: str
    op: str = ""
    inputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Relabelled:
    """A trace's events with the launchers found for them, and what finding them changed.

    ``launched`` counts the kernels with a launcher, ``renamed`` those of a replay whose recorded name is not the capture's
    at their slot, ``paired`` the replayed kernels that took a capture's slot, ``notes`` the replays left as recorded and
    why.
    """

    events: list[GpuEvent]
    launched: int
    renamed: int
    notes: tuple[str, ...]
    paired: int = 0


@dataclass(frozen=True)
class _Span:
    thread: Thread
    start: float
    end: float
    label: str


def _span(event: dict[str, Any], label: str) -> _Span | None:
    start, duration = event.get("ts"), event.get("dur", 0)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (start, duration)):
        return None
    return _Span((event.get("pid"), event.get("tid")), float(start), float(start) + float(duration), label)


def _module_frames(raw: list[Any]) -> dict[Thread, list[_Span]]:
    """The ``nn.Module`` frames of a trace per thread, outermost first among those that start together."""
    frames: dict[Thread, list[_Span]] = defaultdict(list)
    for event in raw:
        named = _MODULE.match(str(event.get("name"))) if isinstance(event, dict) else None
        span = _span(event, named.group(1)) if named and event.get("cat") == "python_function" else None
        if span:
            frames[span.thread].append(span)
    for spans in frames.values():
        spans.sort(key=lambda s: (s.start, s.start - s.end))
    return frames


def _launchers(calls: list[_Span], frames: dict[Thread, list[_Span]]) -> list[str]:
    """The launcher of each call, from the module frames of its thread that span it."""
    open_frames: dict[Thread, list[_Span]] = defaultdict(list)
    seen: dict[Thread, int] = defaultdict(int)
    labels = [""] * len(calls)
    for at in sorted(range(len(calls)), key=lambda i: calls[i].start):
        call = calls[at]
        around, own = open_frames[call.thread], frames[call.thread]
        while seen[call.thread] < len(own) and own[seen[call.thread]].start <= call.start:
            around.append(own[seen[call.thread]])
            seen[call.thread] += 1
        around[:] = [f for f in around if f.end >= call.start]
        labels[at] = ".".join(f.label for f in around[-_PATH_DEPTH:])
    return labels


def _int_arg(event: dict[str, Any], key: str) -> int | None:
    args = event.get("args")
    value = args.get(key) if isinstance(args, dict) else None
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _host_calls(raw: list[Any]) -> dict[int, dict[str, Any]]:
    """The host calls of a trace (``cuda_runtime`` events) by the correlation id of what they launched."""
    calls: dict[int, dict[str, Any]] = {}
    for event in raw:
        if isinstance(event, dict) and event.get("cat") == "cuda_runtime":
            correlation = _int_arg(event, "correlation")
            if correlation is not None:
                calls.setdefault(correlation, event)
    return calls


def _inputs(op: dict[str, Any]) -> tuple[str, ...]:
    """The tensor inputs of a host op as ``"(d0,d1) dtype"``, in argument order; a scalar or an absent input is left out."""
    args = op.get("args") if isinstance(op.get("args"), dict) else {}
    dims, types = args.get("Input Dims") or [], args.get("Input type") or []
    found = []
    for shape, dtype in zip(dims, types):
        if isinstance(shape, list) and shape and all(isinstance(d, int) for d in shape):
            found.append(f"({','.join(map(str, shape))}) {dtype}")
    return tuple(found)


def _host_ops(raw: list[Any]) -> dict[int, tuple[str, tuple[str, ...]]]:
    """The name and tensor inputs of each host op of a trace (``cpu_op`` events), by its ``External id``."""
    ops: dict[int, tuple[str, tuple[str, ...]]] = {}
    for event in raw:
        if isinstance(event, dict) and event.get("cat") == "cpu_op":
            external = _int_arg(event, "External id")
            if external is not None and event.get("name") != UNATTRIBUTED:
                ops.setdefault(external, (str(event.get("name", "")), _inputs(event)))
    return ops


def _batch_size(steps: list[Step], starts: list[float], call: dict[str, Any]) -> int | None:
    """The batch size of the step in whose interval the graph launch ``call`` was made; ``None`` when no step names one."""
    index = step_index(steps, starts, float(call["ts"])) if isinstance(call.get("ts"), (int, float)) else None
    size = steps[index].batch_size if index is not None else 0
    return size or None


def _eager_labels(raw: list[Any], events: list[GpuEvent], calls: dict[int, dict[str, Any]]) -> list[GpuEvent]:
    """``events`` with the launcher of each kernel whose launch call the trace holds, and the host op its
    ``External id`` names."""
    wanted = sorted({e.correlation for e in events if e.correlation in calls})
    spans = [_span(calls[correlation], "") for correlation in wanted]
    labels = _launchers([s for s in spans if s], _module_frames(raw))
    launcher = dict(zip((c for c, s in zip(wanted, spans, strict=True) if s), labels, strict=True))
    ops = _host_ops(raw)
    labelled = []
    for event in events:
        op, inputs = ops.get(event.external, ("", ())) if event.external is not None else ("", ())
        labelled.append(
            replace(event, launcher=event.launcher or launcher.get(event.correlation, ""), op=op, inputs=inputs)
        )
    return labelled


def read_window(raw: list[Any]) -> TraceWindow:
    """The GPU events of a trace's ``raw`` events: eager kernels with their launchers and host ops, graph replays listed
    for the capture."""
    events = [event for event in map(gpu_event, raw) if event is not None]
    calls = _host_calls(raw)
    recorded = {e.correlation for e in events}
    graphs = {c for c in recorded if c in calls and calls[c].get("name") == GRAPH_LAUNCH}
    steps = read_steps(raw)
    starts = [step.start for step in steps]
    replays = tuple(Replay(c, _batch_size(steps, starts, calls[c])) for c in sorted(graphs))
    eager = {c: call for c, call in calls.items() if not str(call.get("name")).startswith(GRAPH_LAUNCH)}
    return TraceWindow(_eager_labels(raw, events, eager), replays)


def _capture_calls(raw: list[Any]) -> list[dict[str, Any]]:
    """The kernel launches between the capture's begin and end calls, in the order they were made."""
    calls = [e for e in raw if isinstance(e, dict) and e.get("cat") == "cuda_runtime" and _span(e, "")]
    begins = [e["ts"] for e in calls if str(e.get("name")).endswith("StreamBeginCapture")]
    ends = [e["ts"] for e in calls if str(e.get("name")).endswith("StreamEndCapture")]
    if not begins or not ends:
        return []
    inside = [e for e in calls if min(begins) <= e["ts"] <= max(ends) and _LAUNCH_CALL.fullmatch(str(e.get("name")))]
    named = [e for e in inside if isinstance(e.get("args"), dict) and isinstance(e["args"].get("kernel"), str)]
    return sorted(named, key=lambda e: e["ts"])


def read_launches(path: Path) -> list[Launch]:
    """The kernels the graph capture trace at ``path`` launched, in order, each with the module that launched it and its
    host op.

    A launch outside every ``nn.Module`` frame has an empty launcher.
    """
    raw = trace_events(path)
    calls = _capture_calls(raw)
    spans = [s for s in (_span(call, call["args"]["kernel"]) for call in calls) if s]
    labels = _launchers(spans, _module_frames(raw))
    ops = _host_ops(raw)
    launches = []
    for call, span, label in zip(calls, spans, labels, strict=True):
        external = _int_arg(call, "External id")
        op, inputs = ops.get(external, ("", ())) if external is not None else ("", ())
        launches.append(Launch(span.label, label, op, inputs))
    return launches


def capture_traces(folder: Path, rank: int | None) -> dict[int, list[Path]]:
    """The graph-capture traces in ``folder`` by the batch size their file names give, for ``rank`` (the lowest rank's
    when the folder has none of ``rank``'s: every rank captures the same model)."""
    by_rank: dict[int, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    try:
        files = sorted(folder.iterdir())
    except OSError:
        return {}
    for path in files:
        named = _CAPTURE_FILE.match(path.name)
        if named and path.is_file():
            by_rank[trace_rank(path) or 0][int(named.group(1))].append(path)
    if not by_rank:
        return {}
    return dict(by_rank.get(rank if rank is not None else -1) or by_rank[min(by_rank)])


class _Unpaired(Exception):
    """A replay that takes no launcher from its capture; the message says why."""


def _slots(events: list[GpuEvent], replay: Replay) -> list[int]:
    """Where the kernels of ``replay`` sit in ``events``, in the order they ran, on one stream; a runtime copy kernel is
    a copy node the capture recorded as a copy call, not a launch, so it takes no slot."""
    own = [
        i
        for i, e in enumerate(events)
        if e.correlation == replay.correlation and e.category == "kernel" and not e.name.startswith(RUNTIME_COPY)
    ]
    slots = sorted(own, key=lambda i: events[i].start)
    if len({events[i].stream for i in slots}) > 1:
        raise _Unpaired("its kernels run on more than one stream, so their order is not the capture's")
    return slots


def _launches_for(
    replay: Replay, recorded: Counter[str], captures: dict[int, list[Path]], cache: dict[Path, list[Launch]]
) -> list[Launch]:
    """The launches of the capture of the smallest size that holds ``replay``'s batch whose kernels are the ``recorded``
    ones, each file read once."""
    if not captures or replay.batch_size is None:
        raise _Unpaired("it has no capture folder, or its step names no batch size")
    fits = [size for size in captures if size >= replay.batch_size]
    if not fits:
        raise _Unpaired(f"no capture of {replay.batch_size} requests or more is beside the trace")
    size, unreadable = min(fits), []
    for path in captures[size]:
        if path not in cache:
            try:
                cache[path] = read_launches(path)
            except KernelTraceError as exc:
                unreadable.append(str(exc))
                cache[path] = []
        if cache[path] and Counter(launch.kernel for launch in cache[path]) == recorded:
            return cache[path]
    if unreadable and len(unreadable) == len(captures[size]):
        raise _Unpaired("; ".join(unreadable))
    counts = sorted({len(cache[path]) for path in captures[size]})
    raise _Unpaired(f"its {sum(recorded.values())} kernels are not the {counts} its captures of size {size} launched")


def relabel_replays(window: TraceWindow, captures: dict[int, list[Path]]) -> Relabelled:
    """``window``'s events, the kernels of each graph replay given the launcher and host op the matching capture records.

    A replay that cannot be paired with a capture stays as recorded, and ``notes`` says why, once per reason.
    """
    events = list(window.events)
    unpaired: dict[str, list[int]] = {}
    cache: dict[Path, list[Launch]] = {}
    renamed = paired = 0
    for replay in window.replays:
        try:
            slots = _slots(events, replay)
            launches = _launches_for(replay, Counter(events[i].name for i in slots), captures, cache)
        except _Unpaired as reason:
            unpaired.setdefault(str(reason), []).append(replay.correlation)
            continue
        for index, launch in zip(slots, launches, strict=True):
            renamed += events[index].name != launch.kernel
            events[index] = replace(
                events[index], name=launch.kernel, launcher=launch.launcher, op=launch.op, inputs=launch.inputs
            )
        paired += len(slots)
    notes = tuple(
        f"{len(ids)} graph replay(s) left as recorded (correlation {ids[0]} first): {reason}"
        for reason, ids in unpaired.items()
    )
    return Relabelled(events, sum(1 for e in events if e.launcher), renamed, notes, paired)


def read_launched_trace(raw: list[Any], trace: Path, folder: Path | None) -> Relabelled:
    """The GPU events of a trace's ``raw`` events, each with the module and host op that launched it where the trace or
    the graph captures in ``folder`` say; ``trace`` names the rank whose captures are read."""
    captures = capture_traces(folder, trace_rank(trace)) if folder is not None else {}
    return relabel_replays(read_window(raw), captures)


__all__ = [
    "GRAPH_LAUNCH",
    "Launch",
    "Relabelled",
    "Replay",
    "TraceWindow",
    "capture_traces",
    "read_launched_trace",
    "read_launches",
    "read_window",
    "relabel_replays",
]
