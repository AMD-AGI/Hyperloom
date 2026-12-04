# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One TraceLens job per PD server node, for a multi-trace analysis aggregated with ``combine_by_node``.

Each server contributes the first GPU's trace of each node. Decode traces go through the TraceLens splitter and the
decode-only steady-state chunk (else the generic one) is the job's trace; prefill traces are analysed whole, as a copy.
Every job's trace is stream-overlap clamped. Decode jobs come first, so the first decode node is the focus job. Every
job uses its own server's graph-capture folder when that folder holds a capture trace, narrowed to the TP rank the
captured trace names.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .._capture_shapes import discover_capture_folder
from ._io_utils import append_log
from ._stream_overlap_repair import clamp_or_skip_reason
from ._trace_split import (
    DECODE_ONLY_OR_GENERIC_MODE,
    UNSPLIT_MODE,
    TraceSplitJob,
    copy_unsplit_trace,
    default_split_num_steps,
    run_trace_split,
)

_PHASE_ORDER = ("decode", "prefill")
_SPLIT_BUDGET_MINUTES = 30
_TRACE_TP_RANK_RE = re.compile(r"-TP-(\d+)(?:\D|$)")
_CAPTURE_RANK_RE = re.compile(r"_rank(\d+)\.json(?:\.gz)?$")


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


def _rank_scoped_capture_folder(cache_dir: Path, trace_path: Path, capture_folder: Path, node_name: str) -> Path:
    """Narrow ``capture_folder`` to the graph captures of the TP rank an SGLang trace names (``-TP-<n>``).

    TraceLens picks a replay's captures by the ``rank_<n>`` of its file name only, so a ``-TP-<n>`` trace is matched
    against every rank's captures. The narrowed folder is ``cache_dir/<node_name>_rank<n>``, symlinks to that rank's
    capture files.

    Returns:
        Path: The narrowed folder; ``capture_folder`` itself when the trace names no TP rank, or the folder holds
            captures of fewer than two ranks or none of the trace's.
    """
    match = _TRACE_TP_RANK_RE.search(trace_path.name)
    if match is None or not capture_folder.is_dir():
        return capture_folder
    by_rank: dict[int, list[Path]] = {}
    for entry in capture_folder.iterdir():
        rank_match = _CAPTURE_RANK_RE.search(entry.name)
        if rank_match and entry.is_file():
            by_rank.setdefault(int(rank_match.group(1)), []).append(entry)
    rank = int(match.group(1))
    if len(by_rank) < 2 or rank not in by_rank:
        return capture_folder
    scoped = cache_dir / f"{node_name}_rank{rank}"
    if scoped.exists():
        shutil.rmtree(scoped)
    scoped.mkdir(parents=True)
    for entry in by_rank[rank]:
        (scoped / entry.name).symlink_to(entry.resolve())
    return scoped


def _clamped(trace_path: Path, log_path: Path) -> Path:
    """Clamp same-stream overlaps in ``trace_path`` in place, logging the outcome; returns ``trace_path``."""
    summary = clamp_or_skip_reason(trace_path)
    if isinstance(summary, str):
        append_log(log_path, f"stream overlap clamp skipped for {trace_path}: {summary}")
    else:
        append_log(log_path, f"stream overlap clamp: {summary['clamped_events']} event(s) in {trace_path}")
    return trace_path


def _decode_chunk(
    trace_path: Path,
    split: PdSplitContext,
    split_dir: Path,
    mode: str,
    health_warnings: list[dict[str, Any]],
) -> Path:
    """Split one decode node's trace into ``split_dir`` and return its chunk for ``mode``; ``unsplit`` copies it whole."""
    if mode == UNSPLIT_MODE:
        return copy_unsplit_trace(trace_path, split_dir)
    options = SimpleNamespace(
        split_num_steps=default_split_num_steps(),
        steady_state_mode=mode,
        budget_minutes=_SPLIT_BUDGET_MINUTES,
        split_llm_inference=False,
    )
    job = TraceSplitJob(analysis_trace_path=trace_path, split_dir=split_dir, tl_root=split.tracelens_root)
    chunk, _meta = run_trace_split(options, job, split.log_path, health_warnings)
    return chunk


def pd_report_jobs(
    node_traces: dict[str, list[str]],
    split: PdSplitContext,
    *,
    platform: str,
    focus_mode: str,
    health_warnings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One job per server node, decode first: decode nodes as split chunks, prefill nodes as copies, all clamped.

    The first decode node's chunk is selected with ``focus_mode`` and its refusals are recorded in ``health_warnings``;
    every other decode node takes the decode-only or generic chunk.
    """
    jobs: list[dict[str, Any]] = []
    for phase in _PHASE_ORDER:
        for node, trace in enumerate(node_traces.get(phase) or []):
            raw = Path(trace)
            node_name = pd_node_name(phase, node)
            split_dir = split.output_dir / "trace_split" / node_name
            if phase == "decode":
                focus = node == 0
                trace_path = _decode_chunk(
                    raw,
                    split,
                    split_dir,
                    focus_mode if focus else DECODE_ONLY_OR_GENERIC_MODE,
                    health_warnings if focus else [],
                )
            else:
                trace_path = copy_unsplit_trace(raw, split_dir)
            job: dict[str, Any] = {
                "phase": phase,
                "node": node,
                "trace_path": str(_clamped(trace_path, split.log_path)),
                "platform": platform,
            }
            capture_folder = discover_capture_folder(raw.parent, [raw])
            if capture_folder is not None:
                scoped = _rank_scoped_capture_folder(split.output_dir / "cache", raw, capture_folder, node_name)
                job["capture_folder"] = str(scoped)
            jobs.append(job)
    return jobs
