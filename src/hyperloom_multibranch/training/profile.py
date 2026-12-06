# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a training step's GPU time goes, read from the profiler's trace of one profiled iteration: the torch
profiler's chrome trace, or the JAX profiler's XPlane (``.xplane.pb``, which xprof converts).

Two views of the same trace, in one report:

- the kernels, from the trace's GPU events (:mod:`~hyperloom_multibranch.toolbox.tools.kernel_shares`: events with
  impossible timestamps left out, a GEMM named without its tile), each with its share of the summed kernel time and a
  category (GEMM, attention, MoE dispatch, communication, normalization, memory, elementwise and the rest);
- the operators that launched them, from TraceLens' perf report: each operator's input shapes and dtypes, its kernel
  time, and, where TraceLens models it and knows the GPU, the throughput it reached against the GPU's roofline. A JAX
  step's operators are XLA's: the report lists the ones TraceLens models (GEMMs, attention), whose kernels it times on
  every GPU of the trace, per GPU.

Kernels on concurrent streams overlap, so the shares are of the summed kernel time, not of the step's wall time.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from TraceLens import generate_perf_report_pytorch
from TraceLens.Agent.Analysis.utils.arch_utils import load_arch
from TraceLens.Reporting.generate_perf_report_jax import generate_perf_report_jax
from TraceLens.util import DataLoader

from hyperloom_multibranch.toolbox.tools.kernel_shares import (
    GpuEvent,
    KernelWindow,
    kernel_label,
    kernel_window,
    read_gpu_events,
)

#: Each category with the kernel names it takes, tried in order; the first that matches wins.
CATEGORY_PATTERNS = (
    # XLA's own kernels: its fusions (loop_*, input_*) and the single ops it wraps (wrapped_*), elementwise and data
    # movement whatever else their name holds (a loop_broadcast_fusion broadcasts no collective).
    ("elementwise", re.compile(r"^(?:loop|input|wrapped)_")),
    ("communication", re.compile(r"nccl|rccl|all_?reduce|reduce_?scatter|all_?gather|broadcast|sendrecv", re.I)),
    ("moe_dispatch", re.compile(r"deepep|deep_ep|dispatch|combine|permut|all_?to_?all|moe_align|topk|router", re.I)),
    ("attention", re.compile(r"attn|attention|flash|fmha|mha|sdpa|softmax", re.I)),
    ("gemm", re.compile(r"gemm|matmul|cijk|hipblaslt|gemv|_mm_|bgemm|grouped", re.I)),
    ("normalization", re.compile(r"norm|rms", re.I)),
    ("memory", re.compile(r"memset|memcpy", re.I)),
    (
        "elementwise",
        re.compile(r"elementwise|vectorized|unrolled|reduce|cast|copy|fill|add|mul|silu|gelu|swiglu|rope|adam", re.I),
    ),
)
#: The suffix of a JAX profiler trace.
XPLANE_SUFFIX = ".xplane.pb"
#: TraceLens' tables of the operators it models in a JAX trace, by the operator name the report gives them.
_JAX_OP_TABLES = {
    "op_gemm": "GEMM",
    "op_fa_fwd": "attention forward",
    "op_fa_bwd": "attention backward",
    "op_te": "Transformer Engine attention",
}
#: How xprof names a GPU's process and its streams' threads in a converted JAX trace.
_JAX_DEVICE = re.compile(r"/device:GPU:(\d+)")
_JAX_STREAM = "Stream #"
TOP_KERNELS = 30
TOP_OPS = 30
_INPUT_CHARS = 120
#: The short names of the dtypes the profiler records an operator's tensor inputs with.
_DTYPES = {
    "c10::BFloat16": "bf16",
    "c10::Half": "f16",
    "float": "f32",
    "double": "f64",
    "long int": "i64",
    "int": "i32",
    "bool": "bool",
    "c10::Float8_e4m3fnuz": "fp8e4m3fnuz",
    "c10::Float8_e4m3fn": "fp8e4m3fn",
}


def category(name: str) -> str:
    return next((label for label, pattern in CATEGORY_PATTERNS if pattern.search(name)), "other")


@dataclass(frozen=True)
class OpTime:
    """One operator of the profiled iteration with one set of input shapes, as TraceLens' perf report has it; the
    roofline fields are ``None`` where TraceLens has no model of the operator or no spec of the GPU."""

    name: str
    category: str
    inputs: str
    calls: int
    kernel_ms: float
    percent: float
    tflops: float | None
    roofline_percent: float | None
    bound: str
    kernel: str


@dataclass(frozen=True)
class ProfileReport:
    """The kernels of the profiled iteration and the operators that launched them."""

    kernels: KernelWindow
    ops: tuple[OpTime, ...]

    def by_category(self) -> dict[str, float]:
        """Each category's share of the summed kernel time, in percent, the largest first."""
        totals: dict[str, float] = defaultdict(float)
        for row in self.kernels.rows:
            totals[category(row.name)] += row.percent
        return dict(sorted(totals.items(), key=lambda item: -item[1]))

    def to_document(self) -> dict[str, object]:
        return {
            "kernel_ms": self.kernels.kernel_ms,
            "degraded_reason": self.kernels.degraded_reason,
            "categories": self.by_category(),
            "kernels": [vars(row) for row in self.kernels.rows],
            "ops": [vars(op) for op in self.ops],
        }

    def render(self) -> str:
        """A markdown report: the categories' shares, the top kernels, then the top operators with their shapes."""

        lines = [
            "# GPU time of one profiled training iteration (rank 0)",
            "",
            f"Summed GPU kernel, copy and fill time: {self.kernels.kernel_ms:.1f} ms. Kernels on concurrent streams "
            "overlap, so shares are of this sum, not of the step's wall time.",
        ]
        if self.kernels.degraded_reason:
            lines += ["", f"**The shares may rank wrongly:** {self.kernels.degraded_reason}."]
        lines += [
            "",
            "| category | share |",
            "|---|---|",
            *(f"| {name} | {percent:.1f}% |" for name, percent in self.by_category().items()),
            "",
            f"## Kernels (top {TOP_KERNELS} by time)",
            "",
            "| kernel | category | calls | ms | share |",
            "|---|---|---|---|---|",
            *(
                f"| `{row.name}` | {category(row.name)} | {row.count} | {row.time_ms:.2f} | {row.percent:.1f}% |"
                for row in self.kernels.rows[:TOP_KERNELS]
            ),
            "",
            f"## Operators (top {TOP_OPS} by kernel time, from TraceLens)",
            "",
            "An operator appears once per set of input shapes. TFLOP/s and % of roofline are blank where TraceLens has "
            "no model of the operator or no spec of this GPU.",
            "",
            "| operator | category | tensor inputs | calls | kernel ms | share | TFLOP/s | % roofline | bound | "
            "main kernel |",
            "|---|---|---|---|---|---|---|---|---|---|",
            *(_op_row(op) for op in self.ops[:TOP_OPS]),
        ]
        return "\n".join(lines) + "\n"


def _blank(value: float | None, spec: str) -> str:
    return "" if value is None else format(value, spec)


def _op_row(op: OpTime) -> str:
    return (
        f"| `{op.name}` | {op.category} | {op.inputs} | {op.calls} | {op.kernel_ms:.2f} | "
        f"{op.percent:.1f}% | {_blank(op.tflops, '.1f')} | {_blank(op.roofline_percent, '.0f')} | {op.bound} | "
        f"`{op.kernel}` |"
    )


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _text(value: Any, chars: int = _INPUT_CHARS) -> str:
    text = "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)
    return text if len(text) <= chars else text[: chars - 3] + "..."


def _inputs(dims: Any, types: Any) -> str:
    """The operator's tensor inputs as ``shape dtype``, its scalar arguments left out."""
    if not isinstance(dims, tuple) or not isinstance(types, tuple):
        return ""
    tensors = (f"{shape} {_DTYPES.get(dtype, dtype)}" for shape, dtype in zip(dims, types) if shape)
    return _text(", ".join(tensors))


def _main_kernel(details: Any) -> str:
    """The label of the longest kernel of TraceLens' ``kernel_details_summary``, a list of per-kernel records."""
    records = details if isinstance(details, list) else []
    longest = max(records, key=lambda record: record.get("total_duration_us", 0), default=None)
    return kernel_label(str(longest.get("name"))) if longest else ""


def gpu_arch(gpu: str) -> dict | None:
    """TraceLens' spec of ``gpu`` (``mi325x``), ``None`` for a GPU it ships no spec of."""
    try:
        return load_arch(gpu.upper())
    except KeyError:
        return None


def op_times(trace: Path, csv_dir: Path, gpu: str) -> tuple[OpTime, ...]:
    """The operators of the trace at ``trace`` by kernel time, from TraceLens' perf report, whose tables are written to
    ``csv_dir``."""

    tables = generate_perf_report_pytorch(str(trace), output_csvs_dir=str(csv_dir), gpu_arch=gpu_arch(gpu))
    table = tables["unified_perf_summary"]
    time_column = "Kernel Time (µs)_sum"
    rows = table.sort_values(time_column, ascending=False).to_dict("records")
    return tuple(
        OpTime(
            name=str(row["name"]),
            category=_text(row.get("op category"), 40),
            inputs=_inputs(row.get("Input Dims"), row.get("Input type")),
            calls=int(row.get("operation_count") or 0),
            kernel_ms=float(row[time_column]) / 1000.0,
            percent=_number(row.get("Percentage (%)")) or 0.0,
            tflops=_number(row.get("TFLOPS/s_mean")),
            roofline_percent=_number(row.get("Pct Roofline_mean")),
            bound=_text(row.get("Roofline Bound"), 20),
            kernel=_main_kernel(row.get("kernel_details_summary")),
        )
        for row in rows
    )


def jax_gpu_events(trace: Mapping[str, Any]) -> dict[int, list[GpuEvent]]:
    """The kernels of each GPU of a converted JAX trace (``traceEvents`` as xprof writes them), by the GPU's index: the
    complete events on its streams' threads."""

    names = {
        (event.get("pid"), event.get("tid")): str(event.get("args", {}).get("name", ""))
        for event in trace.get("traceEvents", ())
        if event.get("ph") == "M" and event.get("name") in ("process_name", "thread_name")
    }
    devices = {
        pid: int(found[1]) for (pid, tid), name in names.items() if tid is None and (found := _JAX_DEVICE.search(name))
    }
    kernels: dict[int, list[GpuEvent]] = defaultdict(list)
    for event in trace.get("traceEvents", ()):
        pid, tid = event.get("pid"), event.get("tid")
        if event.get("ph") != "X" or pid not in devices or not names.get((pid, tid), "").startswith(_JAX_STREAM):
            continue
        start, duration = _number(event.get("ts")), _number(event.get("dur"))
        if start is None or duration is None or duration < 0:
            continue
        correlation = event.get("args", {}).get("correlation_id")
        kernels[devices[pid]].append(
            GpuEvent(
                (str(pid), str(tid)),
                start,
                start + duration,
                str(event.get("name", "")),
                int(correlation) if str(correlation).isdigit() else None,
            )
        )
    return dict(kernels)


def jax_op_times(trace: Path, csv_dir: Path, gpu: str, gpus: int, kernel_us: float) -> tuple[OpTime, ...]:
    """The operators TraceLens models in the JAX trace at ``trace`` by kernel time per GPU (``gpus`` of them, whose
    kernels took ``kernel_us`` in all), from its perf report, whose tables are written to ``csv_dir``."""

    tables = generate_perf_report_jax(str(trace), output_csvs_dir=str(csv_dir), gpu_arch=gpu_arch(gpu))
    rows = [
        (label, row)
        for table, label in _JAX_OP_TABLES.items()
        if table in tables
        for row in tables[table].to_dict("records")
    ]
    time_column = "Kernel Time (µs)_sum"
    ops = [
        OpTime(
            name=label,
            category=label,
            inputs=_text(f"{row.get('Input Dims_first', '')} {row.get('Input type_first', '')}".strip()),
            calls=int((row.get("name_count") or 0) // max(gpus, 1)),
            kernel_ms=float(row[time_column]) / max(gpus, 1) / 1000.0,
            percent=100.0 * float(row[time_column]) / kernel_us if kernel_us > 0 else 0.0,
            tflops=_number(row.get("TFLOPS/s_mean")),
            roofline_percent=_number(row.get("Pct Roofline_mean")),
            bound=_text(row.get("Roofline Bound_first"), 20),
            kernel=kernel_label(str(row.get("name", ""))),
        )
        for label, row in rows
    ]
    return tuple(sorted(ops, key=lambda op: -op.kernel_ms))


def profile_report(trace: Path, csv_dir: Path, gpu: str) -> ProfileReport:
    """The report of the trace at ``trace`` (``.json``, ``.json.gz``, or a JAX ``.xplane.pb``) of a run on ``gpu``,
    TraceLens' tables written to ``csv_dir``; a JAX trace's kernels are GPU 0's. Raises
    :class:`~hyperloom_multibranch.toolbox.tools.kernel_shares.KernelTraceError` for a file that is not a trace and
    ``ValueError`` for one that records no GPU work."""

    if trace.name.endswith(XPLANE_SUFFIX):
        by_gpu = jax_gpu_events(DataLoader.load_data(str(trace)))
        events = by_gpu.get(min(by_gpu), []) if by_gpu else []
        if not events:
            raise ValueError(f"{trace} records no GPU work")
        total_us = sum(event.duration for kernels in by_gpu.values() for event in kernels)
        ops = jax_op_times(trace, csv_dir, gpu, len(by_gpu), total_us)
        return ProfileReport(kernel_window(events, lambda: events), ops)
    events = read_gpu_events(trace)
    if not events:
        raise ValueError(f"{trace} records no GPU work")
    return ProfileReport(kernel_window(events, lambda: events), op_times(trace, csv_dir, gpu))


__all__ = [
    "CATEGORY_PATTERNS",
    "XPLANE_SUFFIX",
    "OpTime",
    "ProfileReport",
    "category",
    "gpu_arch",
    "jax_gpu_events",
    "jax_op_times",
    "op_times",
    "profile_report",
]
