# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Digest a table of dispatch times without inventing a timeline or graded phase shares.

A server that runs under no torch profiler leaves such a table: Loom prints one at shutdown, and the runner sums
llama.cpp's rocprofv3 kernel trace into one.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.measure.framework.loom_profile import HAL_TRACE
from hyperloom.measure.framework.rocprofv3_profile import KERNEL_DISPATCHES
from hyperloom.roofline.roofline_ceiling import DecodeShape, compute_theoretical_peak_output_tok_per_sec
from hyperloom.roofline.roofline_model_meta import ModelMeta
from hyperloom.trace_analysis.hl_trace.digest import TraceInputError
from hyperloom.trace_analysis.hl_trace.phase_mix import OWN_DEGRADED_KEY, Workload
from hyperloom_common.gpu_card import GpuCard

__all__ = ["dispatch_digest"]

_INVALID = "invalid_dispatch_profile"
_GZIP_SUFFIX = ".gz"
_TOP = 20


@dataclass(frozen=True)
class _Profiler:
    name: str
    scope: str


#: The profiler that left each table, by the table's file name.
_PROFILERS = {
    HAL_TRACE: _Profiler(
        "Loom HAL", "HAL times cover the whole server lifetime, not separate prefill and decode windows"
    ),
    KERNEL_DISPATCHES: _Profiler(
        "rocprofv3", "Kernel times cover the measured window, not separate prefill and decode windows"
    ),
}


@dataclass(frozen=True)
class _Row:
    name: str
    count: int
    ms: float


def _read(path: Path) -> dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rb") as stream:
            data = json.load(stream)
        if not isinstance(data, dict) or not isinstance(data.get("dispatches"), dict):
            raise ValueError("expected a dispatch table")
        return data
    except (OSError, EOFError, ValueError) as exc:
        raise TraceInputError(_INVALID, f"Cannot read {path}: {exc}") from exc


def _ranked(dispatches: dict[str, Any]) -> list[_Row]:
    rows = []
    for name, record in dispatches.items():
        if not isinstance(record, dict) or not name or not name.isprintable():
            raise TraceInputError(_INVALID, "invalid dispatch")
        count, ms = record.get("count"), record.get("total_ms")
        if type(count) is not int or count < 1 or type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
            raise TraceInputError(_INVALID, "invalid dispatch count or duration")
        rows.append(_Row(name, count, ms))
    return sorted(rows, key=lambda row: (-row.ms, row.name))


def _memory_reference(geometry: object, workload: Workload | None, card: GpuCard | None) -> str:
    """A comparison for one ordinary target decode step, never a cap on speculative output."""
    if not isinstance(geometry, dict) or workload is None or card is None:
        return ""
    keys = ("archive_bytes", "kv_layers", "kv_heads", "head_dim")
    if not all(type(geometry.get(key)) is int and geometry[key] > 0 for key in keys):
        return ""
    meta = ModelMeta(
        weight_bytes=geometry["archive_bytes"],
        num_layers=geometry["kv_layers"],
        num_kv_heads=geometry["kv_heads"],
        head_dim=geometry["head_dim"],
        weight_dtype_bytes=0,
        expert_weight_dtype_bytes=0,
    )
    shape = DecodeShape(int(workload.isl), int(workload.osl), int(workload.conc))
    reference = compute_theoretical_peak_output_tok_per_sec(meta, shape, card=card, num_gpus=1, kv_dtype_bytes=2)
    if not math.isfinite(reference) or reference <= 0:
        return ""
    return (
        f"Undrafted decode bandwidth model: {reference:.1f} tok/s at batch {shape.concurrency}, "
        f"ISL/OSL {shape.isl}/{shape.osl}, {card.memory_bandwidth_gbps} GB/s. Assumes one full target GGUF read "
        f"({meta.weight_bytes} bytes, including metadata) per step, 16-bit KV for {meta.num_layers} attention layers, "
        "one output per sequence. Excludes recurrent state, compute, prefill and drafting. Not measured TPS or a "
        "ceiling for speculative decode."
    )


def _table_file(source: Path) -> Path | None:
    """The dispatch table at ``source``, a profile directory or a file. The bundle may have compressed it."""
    names = [name + suffix for name in _PROFILERS for suffix in ("", _GZIP_SUFFIX)]
    directory = source if source.is_dir() else source.parent
    wanted = names if source.is_dir() else [name for name in names if source.name in (name, name + _GZIP_SUFFIX)]
    return next((path for name in wanted if (path := directory / name).is_file()), None)


def dispatch_digest(source: Path, out: Path, workload: Workload | None, card: GpuCard | None) -> dict[str, Any] | None:
    """Digest the dispatch table at ``source``; ``None`` when a torch profiler left the profile."""
    path = _table_file(source)
    if path is None:
        return None
    profiler = _PROFILERS[path.name.removesuffix(_GZIP_SUFFIX)]
    data = _read(path)
    rows = _ranked(data["dispatches"])
    total = sum(row.ms for row in rows)
    if not math.isfinite(total) or total <= 0:
        raise TraceInputError(_INVALID, "no positive dispatch time")
    out.mkdir(parents=True, exist_ok=True)
    table, markdown = out / "dispatches.csv", out / "digest.md"
    lines = [f"{profiler.name}: {total:.3f} ms summed dispatch time (not wall time). {profiler.scope}."]
    if reference := _memory_reference(data.get("dense_geometry"), workload, card):
        lines.append(reference)
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("dispatch", "count", "total_ms", "dispatch_percent"))
        for index, row in enumerate(rows):
            share = 100 * (row.ms / total)
            writer.writerow((row.name, row.count, row.ms, share))
            if index < _TOP:
                lines.append(f"{share:.2f}%  {row.ms:.4f} ms  {row.count} calls  {row.name}")
    text = "\n".join(lines)
    markdown.write_text(text + "\n", encoding="utf-8")
    return {
        "analysed_trace": str(path),
        "digest": text,
        "digest_md_path": str(markdown),
        "ops_csv_path": str(table),
        "dispatch_ms": total,
        OWN_DEGRADED_KEY: profiler.scope,
    }
