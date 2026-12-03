# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The digest of a serving profile's trace: what ran on the GPU, under which phase, launched by what, and how much of it
the trace could say.

One rank trace is read once (the first trace of the input that holds GPU kernels; a graph-capture sidecar never is). Each
kernel is labelled with the module and host op that launched it (:mod:`~.kernel_launchers`): an eager kernel from its
own launch call, a graph replay's from the capture beside the trace. A trace with no capture to read (vLLM records none)
labels a replayed kernel only when every eager launch of that kernel name in the trace ran under one module and host op,
and leaves the rest as kernel names: a label is given only where the trace says it. The kernels are split by the phase
of the step they belong to (:mod:`~.steps`); a trace that annotates no step is one ``whole`` window.

Every number rests on the kernels the trace recorded in stream order (:func:`~.kernel_shares.split_in_order`). The digest
says how much of the kernel time it could place in a step, pair with a capture, give shapes and give a module
(:class:`Coverage`), and warns when one falls below its floor: what the digest does not give, the raw trace still holds,
and its path is in every output for whoever reads it next.

It writes ``trace_digest.json`` (the phases, timeline, coverage, warnings and GEMM shapes), ``ops.csv`` (each phase's op
table, :mod:`~.ops`), ``digest.md`` (the top of each table, for a model to read) and, when the graded wave's shares are
not degraded, ``kernel_shares.csv`` (:mod:`~.phase_mix`).
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from hyperloom_common.gpu_card import GpuCard
from hyperloom_common.jsonio import read_json

from ._capture_shapes import discover_capture_folder, is_capture_fragment
from ._trace_inputs import discover_trace_inputs
from .kernel_launchers import GRAPH_LAUNCH, read_launched_trace
from .kernel_shares import (
    COLLECTIVE,
    KERNEL_CATEGORY,
    KERNEL_SHARES_FILE,
    GpuEvent,
    RUNTIME_COPY,
    KernelTraceError,
    kernel_label,
    split_in_order,
    trace_events,
)
from .ops import OpRow, computes_gemm, op_rows
from .phase_mix import WAVE_PHASES, GradedMix, PhaseWindow, Workload, graded_mix, phase_window, write_mix_table
from .steps import PHASES, Step, launch_times, read_steps, step_windows

DIGEST_JSON, OPS_CSV, DIGEST_MD = "trace_digest.json", "ops.csv", "digest.md"
WHOLE = "whole"
#: The share of kernel time below which a coverage measure is warned about.
COVERAGE_FLOORS = {"stepped": 0.9, "graph_labelled": 0.9, "with_shapes": 0.5, "with_module": 0.5}
#: The warnings that leave the digest's phase split and shares in doubt, not just some labels.
DEGRADING_WARNINGS = frozenset({"no_step_annotations", "low_stepped"})
_PROBE_LIMIT = 8
_TOP_ROWS = 20
_US_PER_MS = 1000.0


class TraceInputError(Exception):
    """A trace input the digest cannot read; ``error_class`` names why."""

    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class


def read_rank_trace(trace_input: Path) -> tuple[Path, list[Any]]:
    """The trace of the input that holds GPU kernels (the file itself, or the first trace of a directory that does) and its
    events, each candidate parsed once."""
    try:
        _, found = discover_trace_inputs(trace_input)
    except FileNotFoundError as exc:
        raise TraceInputError("trace_input_missing", str(exc)) from None
    root = trace_input if trace_input.is_dir() else trace_input.parent
    files = [path for path in found if not is_capture_fragment(path, root)]
    if found and not files:
        raise TraceInputError(
            "trace_without_serving_steps",
            f"every trace under {trace_input} is a CUDA-graph capture sidecar: the profiler recorded no serving step",
        )
    for candidate in files[:_PROBE_LIMIT]:
        try:
            raw = trace_events(candidate)
        except KernelTraceError:
            continue
        if any(isinstance(e, dict) and e.get("cat") == KERNEL_CATEGORY for e in raw):
            return candidate, raw
    raise TraceInputError(
        "trace_without_gpu_kernels", f"none of the first {_PROBE_LIMIT} traces under {trace_input} has a GPU kernel"
    )


@dataclass(frozen=True)
class Timeline:
    """Where the GPU time of the stepped kernels went, in ms over their span: busy, compute, communication and copies,
    and the communication and copies that no compute kernel overlaps."""

    span_ms: float
    busy_ms: float
    compute_ms: float
    comm_ms: float
    exposed_comm_ms: float
    memcpy_ms: float
    exposed_memcpy_ms: float

    @property
    def idle_ms(self) -> float:
        return max(self.span_ms - self.busy_ms, 0.0)


@dataclass(frozen=True)
class Coverage:
    """Shares of kernel time: in a step, run by graph replays, of the replayed time labelled (by a capture or by an
    unambiguous name; the runtime's copy kernels left out), with input shapes and with a launching module."""

    stepped: float
    graph_replayed: float
    graph_labelled: float
    with_shapes: float
    with_module: float


@dataclass(frozen=True)
class HealthWarning:
    """What the digest could not say, under a code a reader can tell apart from the others."""

    code: str
    message: str


@dataclass(frozen=True)
class Phase:
    """One phase of the trace: its steps, their prompt tokens and batch sizes, its kernel time and its op table."""

    steps: int
    tokens: int
    batch_sizes: Mapping[int, int]
    kernel_ms: float
    rows: tuple[OpRow, ...]

    @property
    def step_gpu_ms(self) -> float:
        return self.kernel_ms / self.steps if self.steps else 0.0


@dataclass(frozen=True)
class TraceDigest:
    """What :func:`analyse` makes of one rank trace; :func:`write_digest` writes it."""

    trace: Path
    capture: Path | None
    phases: Mapping[str, Phase]
    timeline: Timeline
    coverage: Coverage
    warnings: tuple[HealthWarning, ...]
    gemm_shapes: tuple[Mapping[str, Any], ...]
    wave: tuple[PhaseWindow, ...]
    mix: GradedMix
    launcher_notes: tuple[str, ...]


def _union(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _length(intervals: list[tuple[float, float]]) -> float:
    return math.fsum(end - start for start, end in intervals)


def _overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        total += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def timeline(kept: list[GpuEvent]) -> Timeline:
    """The timeline of the kept GPU events of the trace's steps."""
    comm = _union(
        (e.start, e.end) for e in kept if e.category == KERNEL_CATEGORY and COLLECTIVE.search(kernel_label(e.name))
    )
    copies = _union((e.start, e.end) for e in kept if e.category != KERNEL_CATEGORY)
    compute = _union(
        (e.start, e.end) for e in kept if e.category == KERNEL_CATEGORY and not COLLECTIVE.search(kernel_label(e.name))
    )
    span = (max(e.end for e in kept) - min(e.start for e in kept)) if kept else 0.0
    ms = 1.0 / _US_PER_MS
    return Timeline(
        span_ms=span * ms,
        busy_ms=_length(_union((e.start, e.end) for e in kept)) * ms,
        compute_ms=_length(compute) * ms,
        comm_ms=_length(comm) * ms,
        exposed_comm_ms=(_length(comm) - _overlap(comm, compute)) * ms,
        memcpy_ms=_length(copies) * ms,
        exposed_memcpy_ms=(_length(copies) - _overlap(copies, compute)) * ms,
    )


def _labelled_by_name(events: list[GpuEvent], launches: set[int]) -> list[GpuEvent]:
    """Label each unlabelled kernel whose name every labelled eager launch in the trace (none of ``launches``, the graph
    launches) ran under one module and host op."""
    seen: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for event in events:
        if (event.op or event.launcher) and event.correlation not in launches:
            seen[event.name].add((event.op, event.launcher))
    labelled = []
    for event in events:
        known = seen.get(event.name, set())
        if not (event.op or event.launcher) and len(known) == 1:
            op, launcher = next(iter(known))
            event = replace(event, op=op, launcher=launcher)
        labelled.append(event)
    return labelled


def _share(events: list[GpuEvent], keep: Any) -> float:
    total = math.fsum(e.duration for e in events)
    return math.fsum(e.duration for e in events if keep(e)) / total if total > 0 else 0.0


def _gemm_shapes(rows: Iterable[OpRow]) -> tuple[dict[str, Any], ...]:
    """The distinct GEMM calls the op tables name (of kernels that compute a GEMM): host op, module and inputs, with the
    calls of each shape."""
    calls: Counter[tuple[str, str, tuple[str, ...]]] = Counter()
    for row in rows:
        if row.category == "GEMM" and computes_gemm(row.label):
            for inputs, count in row.shapes:
                calls[(row.op, row.module, inputs)] += count
    return tuple(
        {"op": op, "module": module, "inputs": list(inputs), "calls": count}
        for (op, module, inputs), count in calls.most_common()
    )


def analyse(
    trace_input: Path, *, workload: Workload | None, card: GpuCard | None, capture: Path | None = None
) -> TraceDigest:
    """The digest of the rank trace of ``trace_input`` (a trace or a directory of them), its capture folder ``capture`` or
    the one beside it, the graded wave weighted by ``workload`` and the rooflines measured against ``card``.

    Raises :class:`TraceInputError` when the input holds no trace with GPU kernels or the trace cannot be read.
    """
    trace, raw = read_rank_trace(trace_input)
    folder = capture or discover_capture_folder(trace_input, [trace])
    launched = read_launched_trace(raw, trace, folder)
    launches = graph_launches(raw)
    events = _labelled_by_name(launched.events, launches)
    steps = read_steps(raw)
    windows = step_windows(events, steps, launch_times(raw))
    stepped = [e for name in PHASES for e in windows.events[name]] if steps else windows.unstepped
    phases = {}
    for name, members in (dict(windows.events) if steps else {WHOLE: windows.unstepped}).items():
        kept = split_in_order(members).kept
        if kept:
            phases[name] = Phase(
                steps=windows.steps.get(name, 0),
                tokens=windows.tokens.get(name, 0),
                batch_sizes=dict(sorted(windows.batch_sizes.get(name, Counter()).items())),
                kernel_ms=math.fsum(e.duration for e in kept) / _US_PER_MS,
                rows=op_rows(kept, card),
            )
    coverage = _coverage(events, stepped if steps else [], launches)
    wave = tuple(phase_window(phase, windows, lambda: events) for phase in WAVE_PHASES) if steps else ()
    return TraceDigest(
        trace=trace,
        capture=folder,
        phases=phases,
        timeline=timeline(split_in_order(stepped).kept),
        coverage=coverage,
        warnings=_warnings(coverage, steps, captured=folder is not None),
        gemm_shapes=_gemm_shapes(row for phase in phases.values() for row in phase.rows),
        wave=wave,
        mix=graded_mix(wave, workload) if wave else GradedMix({}, (), "the trace annotates no serving step", ""),
        launcher_notes=launched.notes,
    )


def graph_launches(raw: Iterable[Any]) -> set[int]:
    """The correlation ids of a trace's graph launches."""
    return {
        e["args"]["correlation"]
        for e in raw
        if isinstance(e, dict) and e.get("name") == GRAPH_LAUNCH and isinstance(e.get("args"), dict)
    }


def _coverage(events: list[GpuEvent], stepped: list[GpuEvent], launches: set[int]) -> Coverage:
    kernels = [e for e in events if e.category == KERNEL_CATEGORY]
    in_step = {id(e) for e in stepped}
    replayed = [e for e in kernels if e.correlation in launches and not e.name.startswith(RUNTIME_COPY)]
    return Coverage(
        stepped=_share(kernels, lambda e: id(e) in in_step),
        graph_replayed=_share(kernels, lambda e: e.correlation in launches),
        graph_labelled=_share(replayed, lambda e: bool(e.launcher or e.op)) if replayed else 1.0,
        with_shapes=_share(kernels, lambda e: bool(e.inputs)),
        with_module=_share(kernels, lambda e: bool(e.launcher)),
    )


def _warnings(coverage: Coverage, steps: list[Step], *, captured: bool) -> tuple[HealthWarning, ...]:
    found = []
    stepped = bool(steps)
    if any(step.draft for step in steps):
        found.append(
            HealthWarning(
                "speculative_decoding",
                "a decode step is one draft-and-verify iteration, and the graded wave counts one output token per step: "
                "the tokens a step accepts are not modelled",
            )
        )
    if not stepped:
        found.append(
            HealthWarning(
                "no_step_annotations", "the trace annotates no serving step: one window, no prefill/decode split"
            )
        )
    if coverage.graph_replayed and not captured:
        found.append(
            HealthWarning(
                "no_graph_captures",
                "no graph-capture trace is beside the trace: a replayed kernel is labelled only when its name has one "
                "module and op in the trace, and replayed GEMMs give no shapes",
            )
        )
    checked = {"stepped": stepped, "graph_labelled": coverage.graph_replayed > 0}
    for name, floor in COVERAGE_FLOORS.items():
        value = getattr(coverage, name)
        if checked.get(name, True) and value < floor:
            found.append(
                HealthWarning(f"low_{name}", f"{name} covers {value:.0%} of the kernel time, under {floor:.0%}")
            )
    return tuple(found)


def _row_fields(phase: str, row: OpRow) -> dict[str, Any]:
    roofline = asdict(row.roofline) if row.roofline else {}
    return {
        "phase": phase,
        "kernel": row.kernel,
        "label": row.label,
        "module": row.module,
        "op": row.op,
        "shapes": json.dumps([{"inputs": list(inputs), "calls": calls} for inputs, calls in row.shapes]),
        "count": row.count,
        "time_ms": round(row.time_ms, 4),
        "percent": round(row.percent, 4),
        "category": row.category,
        "not_rewritable": row.not_rewritable,
        **{key: roofline.get(key, "") for key in ("tflops", "tbps", "bound", "efficiency_percent")},
    }


def _summary(digest: TraceDigest) -> dict[str, Any]:
    line = digest.timeline
    return {
        "trace": str(digest.trace),
        "capture_folder": str(digest.capture or ""),
        "timeline": {**asdict(line), "idle_ms": line.idle_ms},
        "coverage": asdict(digest.coverage),
        "warnings": [asdict(warning) for warning in digest.warnings],
        "phases": {
            name: {
                "steps": phase.steps,
                "tokens": phase.tokens,
                "batch_sizes": phase.batch_sizes,
                "kernel_ms": round(phase.kernel_ms, 3),
                "step_gpu_ms": round(phase.step_gpu_ms, 3),
            }
            for name, phase in digest.phases.items()
        },
        "gemm_shapes": list(digest.gemm_shapes),
        "launcher_notes": list(digest.launcher_notes[:20]),
    }


def _markdown(digest: TraceDigest) -> str:
    line = digest.timeline
    span = line.span_ms or 1.0
    lines = [
        "# Trace digest",
        "",
        f"Raw trace: `{digest.trace}`" + (f"; graph captures: `{digest.capture}`" if digest.capture else ""),
        "",
        "## Executive Summary",
        "",
        f"- GPU span {line.span_ms:.1f} ms: busy {100 * line.busy_ms / span:.1f}%, idle {100 * line.idle_ms / span:.1f}%, "
        f"compute {100 * line.compute_ms / span:.1f}%, exposed communication {100 * line.exposed_comm_ms / span:.1f}%, "
        f"exposed memcpy {100 * line.exposed_memcpy_ms / span:.1f}%",
        *(
            f"- {name} {phase.steps} steps, {phase.step_gpu_ms:.2f} ms GPU per step"
            for name, phase in digest.phases.items()
        ),
        *(f"- Warning ({warning.code}): {warning.message}" for warning in digest.warnings),
    ]
    if digest.warnings:
        lines += ["", "What this digest lacks, the raw trace above holds: read it yourself, any way you need."]
    for name, phase in digest.phases.items():
        lines += [
            "",
            f"## {name}",
            "",
            "| % | kernel | module | op | shapes | category | roofline |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in phase.rows[:_TOP_ROWS]:
            shape = " x ".join(row.shapes[0][0]) if row.shapes else ""
            roof = f"{row.roofline.bound} {row.roofline.efficiency_percent}%" if row.roofline else ""
            lines.append(
                f"| {row.percent:.1f} | {row.label} | {row.module} | {row.op} | {shape} | {row.category} | {roof} |"
            )
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class DigestFiles:
    """Where :func:`write_digest` put the digest; ``kernel_shares`` is ``None`` when the graded wave gives no shares."""

    summary: Path
    ops: Path
    markdown: Path
    kernel_shares: Path | None


def _ops_rows(ops: Path) -> list[dict[str, str]]:
    try:
        with ops.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def _top_category(rows: list[dict[str, str]]) -> str | None:
    by_category: Counter[str] = Counter()
    for row in rows:
        by_category[row["category"]] += float(row["time_ms"])
    return max(by_category, key=by_category.__getitem__) if by_category else None


def _top_op(rows: list[dict[str, str]]) -> dict[str, Any] | None:
    total = math.fsum(float(row["time_ms"]) for row in rows)
    if total <= 0:
        return None
    top = max(rows, key=lambda row: float(row["time_ms"]))
    return {
        "name": top["label"],
        "gpu_pct": round(100.0 * float(top["time_ms"]) / total, 2),
        "efficiency_pct": float(top["efficiency_percent"]) if top["efficiency_percent"] else None,
        "bound_type": top["bound"],
        "category": top["category"],
    }


def workload_summary(markdown: Path) -> dict[str, Any]:
    """The shares of the GPU span of the digest whose ``digest.md`` is ``markdown`` (compute, idle, exposed
    communication and copies, in percent), the category with the most kernel time and its largest op, over every phase;
    ``None`` for each the files beside it do not give (a report of a session recorded before the digest has none beside
    it)."""
    line = read_json(markdown.with_name(DIGEST_JSON), {}, require_dict=True).get("timeline") or {}
    span = float(line.get("span_ms") or 0.0)
    rows = _ops_rows(markdown.with_name(OPS_CSV))
    top = _top_op(rows)

    def share(key: str) -> float | None:
        return round(100.0 * float(line[key]) / span, 2) if span > 0 and key in line else None

    return {
        "compute_pct": share("compute_ms"),
        "idle_pct": share("idle_ms"),
        "comm_pct": share("exposed_comm_ms"),
        "memcpy_pct": share("exposed_memcpy_ms"),
        "top_bottleneck": _top_category(rows) if top else None,
        "top_kernel": top,
    }


def write_digest(digest: TraceDigest, out_dir: Path) -> DigestFiles:
    """Write the digest's files into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, ops, markdown = out_dir / DIGEST_JSON, out_dir / OPS_CSV, out_dir / DIGEST_MD
    summary.write_text(json.dumps(_summary(digest), indent=1), encoding="utf-8")
    rows = [_row_fields(name, row) for name, phase in digest.phases.items() for row in phase.rows]
    with ops.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(_row_fields("", OpRow("", "", "", "", (), 0, 0, 0, "", "", None)))
        )
        writer.writeheader()
        writer.writerows(rows)
    markdown.write_text(_markdown(digest), encoding="utf-8")
    shares = None
    if not digest.mix.degraded_reason:
        shares = out_dir / KERNEL_SHARES_FILE
        write_mix_table(digest.mix, shares)
    return DigestFiles(summary, ops, markdown, shares)


__all__ = [
    "COVERAGE_FLOORS",
    "DEGRADING_WARNINGS",
    "DIGEST_JSON",
    "DIGEST_MD",
    "OPS_CSV",
    "WHOLE",
    "Coverage",
    "DigestFiles",
    "Phase",
    "Timeline",
    "TraceDigest",
    "TraceInputError",
    "analyse",
    "HealthWarning",
    "read_rank_trace",
    "graph_launches",
    "timeline",
    "workload_summary",
    "write_digest",
]
