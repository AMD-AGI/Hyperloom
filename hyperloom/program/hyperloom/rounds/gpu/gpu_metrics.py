# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-round GPU telemetry, summarised out of the ``gpu_monitor`` blocks of the round's own report.

**Absent and zero are different findings.** A card that drew no power and a card nobody sampled must not produce the
same number, so every metric here is ``float | None`` and is never coerced.

Written per round rather than aggregated per session on purpose: a session mixes baseline, explore and roofline rounds
whose power and thermal behaviour have nothing to do with each other, and averaging them describes no round that
actually ran.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hyperloom_common.io import atomic_write_json
from inference_suite.contracts import GPU_METRIC_KEYS, GpuMonitorBlock, MetricStats

log = logging.getLogger(__name__)


__all__ = [
    "GPU_ARTIFACT_NAME",
    "gpu_metrics",
    "write_gpu_metrics",
]

#: Artifact written into the round directory that holds the round's run_dir.
GPU_ARTIFACT_NAME = "gpu_metrics.json"


def gpu_metrics(blocks: Sequence[GpuMonitorBlock]) -> dict[str, Any]:
    """Summarise one round's GPU telemetry. ``{}`` when the report carried none.

    Means are weighted by each block's ``sample_count``: unweighted a 10-sample block would pull the round's mean as hard
    as a 10,000-sample one. Only blocks that read a metric count toward ``samples``.
    """
    if not blocks:
        return {}

    def _read(key: str) -> list[tuple[MetricStats, int]]:
        return [(stats, block.sample_count) for block in blocks if (stats := getattr(block, key)) is not None]

    def _avg(key: str) -> float | None:
        read = _read(key)
        weight = sum(count for _, count in read)
        return round(sum(stats.avg * count for stats, count in read) / weight, 2) if weight else None

    def _max(key: str) -> float | None:
        read = _read(key)
        return round(max(stats.max for stats, _ in read), 2) if read else None

    contributing = [b.sample_count for b in blocks if any(getattr(b, key) is not None for key in GPU_METRIC_KEYS)]
    return {
        "schema_version": 1,
        "samples": sum(contributing),
        "blocks": len(blocks),
        "avg_power_w": _avg("power_watts"),
        "max_power_w": _max("power_watts"),
        "avg_temp_c": _avg("temperature_c"),
        "max_temp_c": _max("temperature_c"),
        "avg_clock_mhz": _avg("gpu_clock_mhz"),
        "max_clock_mhz": _max("gpu_clock_mhz"),
        "avg_mem_clock_mhz": _avg("mem_clock_mhz"),
        # Compute occupancy and memory pressure. Null, not 0.0: "the GPU sat idle" and "nobody asked" lead to opposite
        # conclusions about a round that looks slow.
        "avg_gpu_util_pct": _avg("gpu_util_pct"),
        "max_gpu_util_pct": _max("gpu_util_pct"),
        "avg_vram_pct": _avg("vram_pct"),
        "max_vram_pct": _max("vram_pct"),
    }


def write_gpu_metrics(workspace: Path | str, blocks: Sequence[GpuMonitorBlock], *, source: str) -> str | None:
    """Write ``gpu_metrics.json`` from a report's ``gpu_monitor`` blocks. Returns the path, or ``None``.

    This is the whole of the failure policy, and it draws one distinction the caller cannot draw for itself: a round
    that carried no telemetry is an ordinary outcome and stays quiet, while a round that carried telemetry this failed
    to write is a defect and says so. Reporting both at the same volume is how a broken writer goes unnoticed for as
    long as this data did.

    A failed write never raises. A round that produced a good benchmark number and no GPU artifact is a far better
    outcome than a round failed by its own telemetry, so the one guarantee lives here rather than in each caller.
    """
    payload = gpu_metrics(blocks)
    if not payload:
        return None
    payload["source"] = source
    out = Path(workspace) / GPU_ARTIFACT_NAME
    try:
        atomic_write_json(out, payload)
    except OSError:
        log.warning("gpu_metrics: telemetry was read but could not be written to %s", out, exc_info=True)
        return None
    return str(out)
