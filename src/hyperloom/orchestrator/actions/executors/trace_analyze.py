# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The trace_analyze handler: the digest of a profile's trace (:mod:`hyperloom.trace_analysis.hl_trace.digest`) and
the kernel candidates and roofline the kernel lane reads from it.

Beside the digest's files it writes ``kernel_candidates.json``, one row per op row of every phase ranked by its share of
all the stepped kernel time, and ``kernel_roofline.json``, the rows that carry a roofline. A row's ``input_shapes`` hold
one ``{"inputs": ["(M,K) dtype", ...], "call_num": calls}`` entry per distinct call shape, which is what
:func:`~hyperloom.orchestrator.kernel.gemm_shape_coverage.traced_gemm_shapes` reads. No row names a source file: the
agent that rewrites a kernel locates its source itself.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from hyperloom.common.benchmark_config import read_benchmark_point
from hyperloom.trace_analysis.hl_trace.digest import (
    DigestFiles,
    TraceDigest,
    TraceInputError,
    analyse,
    write_digest,
)
from hyperloom.trace_analysis.hl_trace.ops import OpRow
from hyperloom.trace_analysis.hl_trace.phase_mix import CONC_KEY, ISL_KEY, OSL_KEY, Workload
from hyperloom.trace_analysis.tracelens.report import (
    ReportRequest,
    report_enabled,
    session_route,
    start_report,
)
from hyperloom_common.gpu_card import session_card
from hyperloom_common.io import JsonFormat, atomic_write_json
from hyperloom_common.timeutil import now_iso

from ._kernel_agent_tool import HandlerResult

_ROUND_DIGITS = 3

log = logging.getLogger(__name__)

TOOL = "trace_digest"
KERNEL_CANDIDATES_FILE = "kernel_candidates.json"
DEFAULT_ROOFLINE_FILE = "kernel_roofline.json"
#: Where each run's files go under the workspace.
RUNS_DIR = Path("kernel-agent") / "runs" / TOOL
_COPY_REASON = "runtime copy or fill, not a kernel"
_JSON = JsonFormat(trailing_newline=True)
_WORKLOAD_ENVS = ((CONC_KEY, "CONC"), (ISL_KEY, "ISL"), (OSL_KEY, "OSL"))


def baseline_workload(config_path: str) -> Workload | None:
    """The ``CONC``, ``ISL`` and ``OSL`` of the session's baseline point YAML; ``None`` when it names not all three."""
    if not config_path or not Path(config_path).is_file():
        return None
    try:
        envs = read_benchmark_point(Path(config_path)).envs
    except (OSError, ValueError, yaml.YAMLError) as exc:
        log.warning("trace_analyze: cannot read the baseline point %s: %s", config_path, exc)
        return None
    return Workload.from_hints({key: str(envs[name]) for key, name in _WORKLOAD_ENVS if name in envs})


def _roofline_fields(row: OpRow) -> dict[str, Any]:
    roof = row.roofline
    if roof is None:
        return {"bound_type": "", "efficiency_percent": None}
    return {
        "bound_type": roof.bound,
        "efficiency_percent": roof.efficiency_percent,
        "efficiency_peak_unit": "TFLOPS" if roof.bound == "compute" else "TB/s",
        "tflops": roof.tflops,
        "tbps": roof.tbps,
        "flops_per_byte": round(roof.tflops / roof.tbps, 2) if roof.tbps else None,
    }


def candidate_row(kernel_id: str, phase: str, row: OpRow, total_ms: float) -> dict[str, Any]:
    """One ``kernel_candidates.json`` row: ``row`` of ``phase`` with its share of ``total_ms`` of kernel time."""
    tensors = row.shapes[0][0] if row.shapes else ()
    skip_reason = row.not_rewritable or (_COPY_REASON if row.category == "MemCpy" else "")
    return {
        "kernel_id": kernel_id,
        "name": row.label,
        "kernel_name": row.kernel,
        "module": row.module,
        "op": row.op,
        "phase": phase,
        "kernel_category": row.category,
        "gpu_pct": round(100.0 * row.time_ms / total_ms, 4) if total_ms > 0 else 0.0,
        "phase_pct": round(row.percent, 4),
        "call_count": row.count,
        "duration_us": round(row.time_ms * 1000.0, _ROUND_DIGITS),
        "input_shapes": [{"inputs": list(inputs), "call_num": calls} for inputs, calls in row.shapes],
        "input_dtypes": [tensor.partition(" ")[2] for tensor in tensors],
        **_roofline_fields(row),
        "reusable_native_kernel": not skip_reason,
        "skip_reason": skip_reason,
        "source_file": "",
    }


def candidate_rows(digest: TraceDigest) -> list[dict[str, Any]]:
    """Every op row of the digest's phases, the largest share of all their kernel time first."""
    rows = [(name, row) for name, phase in digest.phases.items() for row in phase.rows]
    total_ms = math.fsum(row.time_ms for _, row in rows)
    rows.sort(key=lambda pair: -pair[1].time_ms)
    return [candidate_row(f"k{index:03d}", name, row, total_ms) for index, (name, row) in enumerate(rows, 1)]


@dataclass(frozen=True)
class _RunFiles:
    """The files one analysis run wrote."""

    digest: DigestFiles
    candidates: Path
    roofline: Path


def _write_run(digest: TraceDigest, run_dir: Path, roofline_path: Path, rows: list[dict[str, Any]]) -> _RunFiles:
    files = write_digest(digest, run_dir)
    candidates = run_dir / KERNEL_CANDIDATES_FILE
    paths = {
        "trace_input": str(digest.trace),
        "analysis_md_path": str(files.markdown),
        "kernel_candidates_path": str(candidates),
    }
    atomic_write_json(candidates, {**paths, "hot_kernels": rows}, fmt=_JSON)
    roofline_rows = [row for row in rows if row["bound_type"]]
    atomic_write_json(roofline_path, {"source": TOOL, **paths, "kernels": roofline_rows}, fmt=_JSON)
    return _RunFiles(files, candidates, roofline_path)


@dataclass(frozen=True)
class _Session:
    """What the session recorded that an analysis reads: the baseline's workload, and the framework and model the optional
    TraceLens report tells its skill."""

    workload: Workload | None
    framework: str
    model_name: str


def _start_tracelens(digest: TraceDigest, session: _Session, digest_dir: Path) -> Path:
    request = ReportRequest(digest.trace, digest.capture, session.workload, session.framework, session.model_name)
    return start_report(request, digest_dir, session_route())


def _analyse(payload: dict, session_dir: Path, session: _Session) -> HandlerResult:
    started = time.monotonic()
    trace_input = Path(str(payload["trace_input"])).expanduser().resolve()
    digest = analyse(trace_input, workload=session.workload, card=session_card())
    workspace = Path(str(payload.get("workspace_path") or session_dir))
    stamp = now_iso(timespec="seconds").replace("-", "").replace(":", "").split("+")[0]
    run_dir = workspace / RUNS_DIR / f"{stamp}_{uuid.uuid4().hex[:8]}"
    roofline_name = str(payload.get("roofline_output_name") or "").strip() or DEFAULT_ROOFLINE_FILE
    rows = candidate_rows(digest)
    files = _write_run(digest, run_dir, workspace / "reports" / roofline_name, rows)
    tracelens = _start_tracelens(digest, session, files.digest.markdown.parent) if report_enabled() else None
    return {
        "status": "ok",
        "tool": TOOL,
        "trace_input": str(trace_input),
        "steady_state_trace": str(digest.trace),
        "capture_folder": str(digest.capture or ""),
        "hot_kernels": rows,
        "candidates_path": str(files.candidates),
        "kernel_roofline_path": str(files.roofline),
        "trace_report_path": str(files.digest.markdown),
        "ops_csv_path": str(files.digest.ops),
        "trace_digest_path": str(files.digest.summary),
        "tracelens_report_dir": str(tracelens or ""),
        "trace_health_warnings": [{"code": w.code, "message": w.message} for w in digest.warnings],
        "analysis_meta": {
            "tool": TOOL,
            "trace_input": str(trace_input),
            "duration_sec": round(time.monotonic() - started, _ROUND_DIGITS),
        },
    }


async def trace_analyze_handler(payload: dict, *, session_dir: Path) -> HandlerResult:
    """Digest ``payload['trace_input']`` (a trace or a directory of them) on a thread and write its kernel candidates.

    The digest's graded wave is weighted by the session baseline's ``CONC``, ``ISL`` and ``OSL``. Optional payload keys:
    ``workspace_path`` (default ``session_dir``), the root the run's files go under, and ``roofline_output_name``, the
    name of the roofline file under its ``reports/``. A trace the digest cannot read is a failed result naming why.
    """
    if not payload.get("trace_input"):
        return {"status": "failed", "error_class": "trace_input_missing", "error": "missing 'trace_input' in payload"}
    from ...state.shared_state import SharedState
    from hyperloom.frameworks.framework_registry import ProfilerBackend, profiler_backend
    from hyperloom.trace_analysis.rocprofv3_analysis import (
        analyze_rocprofv3_trace,
        is_rocprof_trace_input,
    )

    state = SharedState.load_or_init(session_dir)
    trace_input = str(payload["trace_input"])
    framework = str(payload.get("framework") or state.framework or "")
    if profiler_backend(framework) is ProfilerBackend.ROCPROF_V3 or is_rocprof_trace_input(trace_input):
        workspace_path = payload.get("workspace_path") or str(session_dir)
        out_dir = Path(workspace_path) / "kernel-agent" / "runs" / "rocprofv3_analysis"
        started = time.monotonic()
        result = await asyncio.to_thread(analyze_rocprofv3_trace, trace_input, out_dir)
        result["analysis_meta"] = {
            "tool": "rocprofv3",
            "trace_input": trace_input,
            "duration_sec": round(time.monotonic() - started, _ROUND_DIGITS),
        }
        return result
    session = _Session(
        baseline_workload(state.baseline_config_path), state.framework, state.model_name or state.model_path
    )
    try:
        return await asyncio.to_thread(_analyse, payload, session_dir, session)
    except TraceInputError as exc:
        return {"status": "failed", "tool": TOOL, "error_class": exc.error_class, "error": str(exc), "hot_kernels": []}


__all__ = [
    "KERNEL_CANDIDATES_FILE",
    "TOOL",
    "baseline_workload",
    "candidate_rows",
    "trace_analyze_handler",
]
