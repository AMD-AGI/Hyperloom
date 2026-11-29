# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One TraceLens job per PD server node, for a multi-trace analysis aggregated with ``combine_by_node``.

Each server contributes the first GPU's trace of each node. Decode traces go through the TraceLens splitter and the
decode-only steady-state chunk (else the generic one), stream-overlap clamped, is the job's trace; prefill traces are
analysed whole. Decode jobs come first, so the first decode node is the focus job. Every job uses its own server's
graph-capture folder when that folder holds a capture trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ._capture_shapes import discover_capture_folder
from ._io_utils import append_log
from ._stream_overlap_repair import clamp_or_skip_reason
from ._trace_split import DECODE_ONLY_OR_GENERIC_MODE, TraceSplitJob, default_split_num_steps, run_trace_split

_PHASE_ORDER = ("decode", "prefill")
_SPLIT_BUDGET_MINUTES = 30


@dataclass(frozen=True)
class PdSplitContext:
    """Where a PD analysis splits its decode traces: under ``output_dir``, with the TraceLens checkout at
    ``tracelens_root``, logging to ``log_path``."""

    output_dir: Path
    tracelens_root: Path
    log_path: Path


def pd_node_name(phase: str, node: int) -> str:
    """The TraceLens node id of one PD job, e.g. ``decode_0``."""
    return f"{phase}_{node}"


def pd_node_traces(role_node_traces: dict[str, list[str]]) -> dict[str, str]:
    """Each PD node's raw trace by its TraceLens node id, decode nodes first."""
    return {
        pd_node_name(phase, node): str(trace)
        for phase in _PHASE_ORDER
        for node, trace in enumerate(role_node_traces.get(phase) or [])
    }


def _decode_chunk(
    trace_path: Path,
    split: PdSplitContext,
    node_name: str,
    mode: str,
    health_warnings: list[dict[str, Any]],
) -> Path:
    """Split one decode node's trace under ``node_name`` and return its stream-overlap-clamped chunk for ``mode``."""
    log_path = split.log_path
    options = SimpleNamespace(
        split_num_steps=default_split_num_steps(),
        steady_state_mode=mode,
        budget_minutes=_SPLIT_BUDGET_MINUTES,
        split_llm_inference=False,
    )
    split_dir = split.output_dir / "trace_split" / node_name
    job = TraceSplitJob(analysis_trace_path=trace_path, split_dir=split_dir, tl_root=split.tracelens_root)
    chunk, _meta = run_trace_split(options, job, log_path, health_warnings)
    summary = clamp_or_skip_reason(chunk)
    if isinstance(summary, str):
        append_log(log_path, f"stream overlap clamp skipped for {chunk}: {summary}")
    else:
        append_log(log_path, f"stream overlap clamp: {summary['clamped_events']} event(s) in {chunk}")
    return chunk


def pd_report_jobs(
    node_traces: dict[str, list[str]],
    split: PdSplitContext,
    *,
    platform: str,
    focus_mode: str,
    health_warnings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One job per server node, decode first: decode nodes as split chunks, prefill nodes as captured.

    The first decode node's chunk is selected with ``focus_mode`` and its refusals are recorded in ``health_warnings``;
    every other decode node takes the decode-only or generic chunk.
    """
    jobs: list[dict[str, Any]] = []
    for phase in _PHASE_ORDER:
        for node, trace in enumerate(node_traces.get(phase) or []):
            trace_path = Path(trace)
            capture_folder = discover_capture_folder(trace_path.parent, [trace_path])
            if phase == "decode":
                focus = node == 0
                trace_path = _decode_chunk(
                    trace_path,
                    split,
                    pd_node_name(phase, node),
                    focus_mode if focus else DECODE_ONLY_OR_GENERIC_MODE,
                    health_warnings if focus else [],
                )
            job: dict[str, Any] = {"phase": phase, "node": node, "trace_path": str(trace_path), "platform": platform}
            if capture_folder is not None:
                job["capture_folder"] = str(capture_folder)
            jobs.append(job)
    return jobs
