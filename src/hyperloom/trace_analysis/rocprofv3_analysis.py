# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 kernel trace analysis for native servers such as llama-server.

Parses ``rocprofv3`` output (``*_kernel_trace.csv`` or ``*_results.json``),
optionally clips dispatches to the ``profile/capture.json`` measured window,
computes per-kernel and per-family GPU time shares plus interval-merged GPU
busy percentage, and writes Hyperloom's standard ``analysis.json``,
``candidates.json``, and ``analysis.md`` artifacts for KernelForge and
specialists.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from hyperloom_common.io import atomic_write_json

ROCPROF_CSV_GLOB = "*_kernel_trace.csv"
ROCPROF_JSON_GLOB = "*_results.json"

_UTF8 = "utf-8"
_TRACE_BACKEND = "rocprofv3"
_PCT_SCALE = 100.0
_TIME_UNIT_SCALE = 1000.0
_US_DECIMALS = 3

#: Ordered (family, source_hint, regex) rules for ggml/HIP kernels.
_GGML_FAMILY_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("MMQ", "ggml/src/ggml-cuda/mmq.cuh", re.compile(r"mul_mat_q\b|mmq", re.IGNORECASE)),
    ("MMVQ", "ggml/src/ggml-cuda/mmvq.cu", re.compile(r"mul_mat_vec_q\b|mmvq", re.IGNORECASE)),
    ("MMF", "ggml/src/ggml-cuda/mmf.cuh", re.compile(r"mul_mat_f\b|mmf", re.IGNORECASE)),
    ("rocBLAS/hipBLASLt", "rocblas/hipblaslt", re.compile(r"\bcijk_|gemm|rocblas|hipblaslt|matmul", re.IGNORECASE)),
    ("FlashAttention", "ggml/src/ggml-cuda/fattn.cu", re.compile(r"flash_attn|fattn|fmha|attn", re.IGNORECASE)),
    ("GDN/LinearAttn", "ggml/src/ggml-cuda/gated_delta_net.cu", re.compile(r"gated_delta_net", re.IGNORECASE)),
    ("Norm/RoPE", "ggml/src/ggml-cuda/norm.cu", re.compile(r"rms_norm|layer_norm|norm|rope", re.IGNORECASE)),
    (
        "Elementwise/Quant",
        "ggml/src/ggml-cuda/quantize.cu",
        re.compile(
            r"quantize|dequant|silu|gelu|swiglu|add|mul|scale|cpy|copy|set_rows|get_rows|unary|binbcast", re.IGNORECASE
        ),
    ),
    (
        "Reduction/Softmax",
        "ggml/src/ggml-cuda/softmax.cu",
        re.compile(r"soft_max|softmax|reduce|sum|argmax", re.IGNORECASE),
    ),
)


@dataclass(frozen=True)
class KernelEvent:
    """One GPU kernel dispatch extracted from a rocprofv3 trace."""

    name: str
    start_ns: int
    end_ns: int

    @property
    def dur_ns(self) -> int:
        return max(0, self.end_ns - self.start_ns)


def find_rocprof_trace_files(path: Path) -> list[Path]:
    """Return rocprofv3 kernel trace files (CSV and JSON) under ``path`` (or ``[path]`` if a matching file)."""
    if path.is_file():
        return [path] if is_rocprof_trace_file(path) else []
    if not path.is_dir():
        return []
    csvs = sorted(path.rglob(ROCPROF_CSV_GLOB))
    jsons = sorted(path.rglob(ROCPROF_JSON_GLOB))
    return csvs + jsons


def is_rocprof_trace_file(path: Path) -> bool:
    return path.name.endswith(("_kernel_trace.csv", "_results.json"))


def is_rocprof_trace_input(trace_input: str | Path) -> bool:
    """Whether ``trace_input`` names a rocprofv3 trace file or a directory holding rocprofv3 outputs."""
    path = Path(trace_input)
    if path.is_file():
        return is_rocprof_trace_file(path)
    if path.is_dir():
        if path.name == "rocprof_trace":
            return True
        return bool(find_rocprof_trace_files(path))
    return False


def _pick_primary_trace(path: Path) -> Path | None:
    """Prefer ``*_kernel_trace.csv`` (largest), else ``*_results.json`` (largest)."""
    if path.is_file():
        return path if is_rocprof_trace_file(path) else None
    if not path.is_dir():
        return None
    csvs = sorted(path.rglob(ROCPROF_CSV_GLOB), key=lambda p: p.stat().st_size, reverse=True)
    if csvs:
        return csvs[0]
    jsons = sorted(path.rglob(ROCPROF_JSON_GLOB), key=lambda p: p.stat().st_size, reverse=True)
    return jsons[0] if jsons else None


def _parse_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _load_csv_events(csv_path: Path) -> list[KernelEvent]:
    """Read kernel dispatch events from a rocprofv3 ``*_kernel_trace.csv`` file."""
    events: list[KernelEvent] = []
    with csv_path.open("r", encoding=_UTF8, errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return events
        fields = {name.strip().lower(): name for name in reader.fieldnames if name}
        name_col = fields.get("kernel_name") or fields.get("name") or fields.get("kernel")
        start_col = (
            fields.get("start_timestamp") or fields.get("begin_ns") or fields.get("start_ns") or fields.get("start")
        )
        end_col = fields.get("end_timestamp") or fields.get("end_ns") or fields.get("end")
        if not (name_col and start_col and end_col):
            return events
        for row in reader:
            name = str(row.get(name_col) or "").strip()
            start_ns = _parse_int(row.get(start_col))
            end_ns = _parse_int(row.get(end_col))
            if not name or start_ns is None or end_ns is None or end_ns < start_ns:
                continue
            events.append(KernelEvent(name=name, start_ns=start_ns, end_ns=end_ns))
    return events


def _load_json_events_tracelens(json_path: Path) -> list[KernelEvent]:
    """Delegate rocprofv3 JSON parsing to ``TraceLens.util.RocprofParser`` when importable."""
    try:
        from TraceLens.util import RocprofParser

        data = RocprofParser.load_rocprof_data(str(json_path))
        raw_events = RocprofParser.extract_kernel_events(data)
    except (ImportError, OSError, ValueError, KeyError, TypeError):
        return []
    events: list[KernelEvent] = []
    for ev in raw_events:
        name = str(ev.get("name") or "").strip()
        ts = _parse_int(ev.get("ts"))
        dur = _parse_int(ev.get("dur"))
        if name and ts is not None and dur is not None and dur >= 0:
            events.append(KernelEvent(name=name, start_ns=ts, end_ns=ts + dur))
    return events


def _extract_symbol_table(run: Mapping[str, Any]) -> dict[int, str]:
    kernel_names: dict[int, str] = {}
    for entry in (run.get("strings") or {}).get("kernel_symbols") or ():
        if not isinstance(entry, Mapping):
            continue
        kid = _parse_int(entry.get("kernel_id"))
        kname = str(
            entry.get("demangled_kernel_name") or entry.get("formatted_kernel_name") or entry.get("kernel_name") or ""
        ).strip()
        if kid is not None and kname:
            kernel_names[kid] = kname
    return kernel_names


def _load_json_events_stdlib(json_path: Path) -> list[KernelEvent]:
    doc = json.loads(json_path.read_text(encoding=_UTF8, errors="replace"))
    runs = doc.get("rocprofiler-sdk-tool") if isinstance(doc, Mapping) else None
    if not isinstance(runs, list):
        return []
    events: list[KernelEvent] = []
    for run in runs:
        if not isinstance(run, Mapping):
            continue
        kernel_names = _extract_symbol_table(run)
        for rec in (run.get("buffer_records") or {}).get("kernel_dispatch") or ():
            if not isinstance(rec, Mapping):
                continue
            start_ns = _parse_int(rec.get("start_timestamp"))
            end_ns = _parse_int(rec.get("end_timestamp"))
            info = rec.get("dispatch_info") if isinstance(rec.get("dispatch_info"), Mapping) else {}
            kid = _parse_int(info.get("kernel_id"))
            name = str(rec.get("kernel_name") or (kernel_names.get(kid) if kid is not None else "") or "").strip()
            if name and start_ns is not None and end_ns is not None and end_ns >= start_ns:
                events.append(KernelEvent(name=name, start_ns=start_ns, end_ns=end_ns))
    return events


def _load_json_events(json_path: Path) -> list[KernelEvent]:
    """Read kernel dispatch events from a rocprofv3 ``*_results.json`` file."""
    return _load_json_events_tracelens(json_path) or _load_json_events_stdlib(json_path)


@dataclass(frozen=True)
class _CaptureWindow:
    boottime_ns: tuple[int, int] | None = None
    unix_ns: tuple[int, int] | None = None


def _read_capture_window_ns(capture_json: Path | None) -> _CaptureWindow | None:
    """Read ``CLOCK_BOOTTIME`` and Unix window bounds from ``profile/capture.json``."""
    if capture_json is None or not capture_json.is_file():
        return None
    try:
        doc = json.loads(capture_json.read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    boot_open = _parse_int(doc.get("window_open_boottime_ns"))
    boot_close = _parse_int(doc.get("window_close_boottime_ns"))
    boottime_ns = (
        (boot_open, boot_close)
        if boot_open is not None and boot_close is not None and boot_close > boot_open > 0
        else None
    )
    open_s = doc.get("window_open_unix")
    close_s = doc.get("window_close_unix")
    unix_ns = (
        (int(open_s * 1e9), int(close_s * 1e9))
        if isinstance(open_s, (int, float)) and isinstance(close_s, (int, float)) and close_s > open_s > 0
        else None
    )
    return None if boottime_ns is None and unix_ns is None else _CaptureWindow(boottime_ns=boottime_ns, unix_ns=unix_ns)


def _clip_to_window(
    events: Sequence[KernelEvent],
    window: _CaptureWindow | None,
) -> tuple[list[KernelEvent], list[dict[str, Any]]]:
    """Filter ``events`` to the capture window matching the trace's clock domain."""
    if not events or window is None:
        return list(events), []
    min_ts = min(e.start_ns for e in events)
    max_ts = max(e.end_ns for e in events)
    is_monotonic = max_ts < 10**17
    bounds = window.boottime_ns if is_monotonic else window.unix_ns
    if bounds is None:
        return list(events), [
            {
                "code": "rocprofv3_monotonic_clock_unclipped",
                "severity": "info",
                "message": (
                    "rocprofv3 timestamps use a monotonic clock while capture.json lacks "
                    "window_*_boottime_ns; analyzing full trace."
                ),
            }
        ]
    w_start, w_end = bounds
    clipped = [e for e in events if e.end_ns >= w_start and e.start_ns <= w_end]
    if not clipped:
        return list(events), [
            {
                "code": "rocprofv3_window_empty_fallback",
                "severity": "warning",
                "message": (
                    f"No rocprofv3 kernel events fell inside capture window [{w_start}, {w_end}] "
                    f"(trace span [{min_ts}, {max_ts}]); analyzing full trace."
                ),
            }
        ]
    return clipped, []


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def classify_ggml_kernel(name: str) -> tuple[str, str]:
    """Return ``(family, source_hint)`` for a demangled HIP/ggml kernel name."""
    for family, source_hint, pattern in _GGML_FAMILY_RULES:
        if pattern.search(name):
            return family, source_hint
    return "Other", ""


@dataclass(frozen=True)
class _AggregatedTrace:
    """Aggregated kernel and family metrics over a clipped trace window."""

    event_count: int
    hot_kernels: list[dict[str, Any]]
    top_kernels: list[dict[str, Any]]
    kernel_families: list[dict[str, Any]]
    total_kernel_us: float
    span_us: float
    gpu_busy_pct: float


@dataclass(frozen=True)
class _AnalysisArtifacts:
    """File paths written by a single rocprofv3 trace analysis."""

    analysis_json: Path
    candidates: Path
    analysis_md: Path


def _render_markdown(trace_file: Path, agg: _AggregatedTrace) -> str:
    lines = [
        "# rocprofv3 Kernel Trace Analysis (`llama-server`)",
        "",
        f"- **Trace file:** `{trace_file}`",
        f"- **Total kernel time:** {agg.total_kernel_us / _TIME_UNIT_SCALE:.2f} ms",
        f"- **Trace wall span:** {agg.span_us / _TIME_UNIT_SCALE:.2f} ms",
        f"- **GPU busy (merged kernel intervals):** {agg.gpu_busy_pct:.1f}% "
        f"(non-kernel / idle / launch overhead: {max(0.0, _PCT_SCALE - agg.gpu_busy_pct):.1f}%)",
        "",
        "## Kernel Families",
        "",
        "| Family | GPU Time (%) | Total (ms) | Calls |",
        "| --- | ---: | ---: | ---: |",
    ]
    for fam in agg.kernel_families:
        lines.append(
            f"| {fam['family']} | {fam['gpu_pct']:.2f}% | {fam['total_us'] / _TIME_UNIT_SCALE:.2f} | {fam['calls']} |"
        )
    lines.extend(
        [
            "",
            "## Top Kernels",
            "",
            "| # | Family | GPU Time (%) | Total (ms) | Calls | Avg (us) | Source Hint | Kernel |",
            "| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for idx, row in enumerate(agg.top_kernels, 1):
        lines.append(
            f"| {idx} | {row['family']} | {row['gpu_pct']:.2f}% | {row['total_us'] / _TIME_UNIT_SCALE:.2f} | "
            f"{row['calls']} | {row['avg_us']:.1f} | `{row['source_hint'] or '-'}` | `{row['name']}` |"
        )
    return "\n".join(lines) + "\n"


def _aggregate_events(events: Sequence[KernelEvent], top_k: int) -> _AggregatedTrace:
    """Aggregate kernel events into ranked kernel rows, family rows, and GPU busy/span metrics."""
    by_kernel: dict[str, dict[str, Any]] = {}
    by_family: dict[str, dict[str, Any]] = {}
    total_dur_ns = 0
    intervals: list[tuple[int, int]] = []

    for ev in events:
        dur_ns = ev.dur_ns
        total_dur_ns += dur_ns
        intervals.append((ev.start_ns, ev.end_ns))
        family, source_hint = classify_ggml_kernel(ev.name)
        krec = by_kernel.setdefault(
            ev.name,
            {"name": ev.name, "family": family, "source_hint": source_hint, "calls": 0, "total_ns": 0},
        )
        krec["calls"] += 1
        krec["total_ns"] += dur_ns
        frec = by_family.setdefault(family, {"family": family, "calls": 0, "total_ns": 0})
        frec["calls"] += 1
        frec["total_ns"] += dur_ns

    merged = _merge_intervals(intervals)
    busy_ns = sum(end - start for start, end in merged)
    span_ns = max(1, merged[-1][1] - merged[0][0]) if merged else 1
    gpu_busy_pct = round(min(_PCT_SCALE, busy_ns / span_ns * _PCT_SCALE), 2)

    ordered_kernels = sorted(by_kernel.values(), key=lambda r: r["total_ns"], reverse=True)
    hot_kernels = [
        {
            "kernel_id": f"rocprof_k{idx}",
            "name": rec["name"],
            "family": rec["family"],
            "source_hint": rec["source_hint"],
            "calls": rec["calls"],
            "total_us": round(rec["total_ns"] / _TIME_UNIT_SCALE, _US_DECIMALS),
            "avg_us": round((rec["total_ns"] / _TIME_UNIT_SCALE) / rec["calls"], _US_DECIMALS),
            "gpu_pct": round((rec["total_ns"] / total_dur_ns * _PCT_SCALE) if total_dur_ns > 0 else 0.0, 2),
        }
        for idx, rec in enumerate(ordered_kernels, 1)
    ]
    ordered_families = sorted(by_family.values(), key=lambda r: r["total_ns"], reverse=True)
    kernel_families = [
        {
            "family": rec["family"],
            "calls": rec["calls"],
            "total_us": round(rec["total_ns"] / _TIME_UNIT_SCALE, _US_DECIMALS),
            "gpu_pct": round((rec["total_ns"] / total_dur_ns * _PCT_SCALE) if total_dur_ns > 0 else 0.0, 2),
        }
        for rec in ordered_families
    ]
    return _AggregatedTrace(
        event_count=len(events),
        hot_kernels=hot_kernels,
        top_kernels=hot_kernels[:top_k],
        kernel_families=kernel_families,
        total_kernel_us=total_dur_ns / _TIME_UNIT_SCALE,
        span_us=span_ns / _TIME_UNIT_SCALE,
        gpu_busy_pct=gpu_busy_pct,
    )


def _write_analysis_artifacts(
    out_dir: Path,
    primary: Path,
    agg: _AggregatedTrace,
    warnings: Sequence[Mapping[str, Any]],
) -> _AnalysisArtifacts:
    analysis_json_file = out_dir / "analysis.json"
    candidates_file = out_dir / "candidates.json"
    analysis_md_file = out_dir / "analysis.md"

    atomic_write_json(
        analysis_json_file,
        {
            "trace_backend": _TRACE_BACKEND,
            "trace_input": str(primary),
            "event_count": agg.event_count,
            "total_kernel_us": round(agg.total_kernel_us, _US_DECIMALS),
            "trace_span_us": round(agg.span_us, _US_DECIMALS),
            "gpu_busy_pct": agg.gpu_busy_pct,
            "non_kernel_pct": round(max(0.0, _PCT_SCALE - agg.gpu_busy_pct), 2),
            "kernel_families": list(agg.kernel_families),
            "hot_kernels": list(agg.hot_kernels),
            "hot_kernels_top15": list(agg.top_kernels),
            "trace_health_warnings": list(warnings),
        },
    )
    atomic_write_json(
        candidates_file,
        {"trace_backend": _TRACE_BACKEND, "trace_input": str(primary), "hot_kernels": list(agg.top_kernels)},
    )
    analysis_md_file.write_text(_render_markdown(primary, agg), encoding=_UTF8)
    return _AnalysisArtifacts(
        analysis_json=analysis_json_file,
        candidates=candidates_file,
        analysis_md=analysis_md_file,
    )


def analyze_rocprofv3_trace(
    trace_input: str | Path,
    output_dir: str | Path,
    *,
    capture_json: Path | None = None,
    top_k: int = 15,
) -> dict[str, Any]:
    """Analyze a rocprofv3 trace directory or file and write Hyperloom's standard trace-analysis artifacts."""
    input_path = Path(trace_input)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    primary = _pick_primary_trace(input_path)
    if primary is None:
        return {
            "status": "failed",
            "error_class": "rocprofv3_trace_missing",
            "error": f"No rocprofv3 trace (*_kernel_trace.csv or *_results.json) found under {input_path}",
            "hot_kernels": [],
            "trace_health_warnings": [],
        }

    events = _load_csv_events(primary) if primary.name.endswith(".csv") else _load_json_events(primary)
    if not events:
        return {
            "status": "failed",
            "error_class": "rocprofv3_empty_trace",
            "error": f"No kernel dispatch events found in {primary}",
            "hot_kernels": [],
            "trace_health_warnings": [],
        }

    if capture_json is None:
        candidate_capture = (input_path if input_path.is_dir() else input_path.parent).parent / "capture.json"
        if candidate_capture.is_file():
            capture_json = candidate_capture
    events, warnings = _clip_to_window(events, _read_capture_window_ns(capture_json))

    agg = _aggregate_events(events, top_k)
    artifacts = _write_analysis_artifacts(out_dir, primary, agg, warnings)
    return {
        "status": "ok",
        "trace_backend": _TRACE_BACKEND,
        "trace_input": str(primary),
        "steady_state_trace": str(primary),
        "analysis_json_path": str(artifacts.analysis_json),
        "analysis_md_path": str(artifacts.analysis_md),
        "trace_report_path": str(artifacts.analysis_md),
        "candidates_path": str(artifacts.candidates),
        "gpu_busy_pct": agg.gpu_busy_pct,
        "kernel_families": agg.kernel_families,
        "hot_kernels": agg.hot_kernels,
        "hot_kernels_top15": agg.top_kernels,
        "trace_health_warnings": warnings,
    }


__all__ = [
    "KernelEvent",
    "ROCPROF_CSV_GLOB",
    "ROCPROF_JSON_GLOB",
    "analyze_rocprofv3_trace",
    "classify_ggml_kernel",
    "find_rocprof_trace_files",
    "is_rocprof_trace_file",
    "is_rocprof_trace_input",
]
