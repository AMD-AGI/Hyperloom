# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""This machine's memory and GPU use, which a live Inspector samples beside the session it watches."""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from hyperloom_common.amd_smi import AmdSmiError, gpu_rows, metric_value, read_amd_smi_json

# Short, since a sample is due every few seconds: a hung amd-smi holds the watcher's poll up this long at most.
_GPU_METRICS_TIMEOUT_SEC = 8.0
_CGROUP_MEMORY = (
    (Path("/sys/fs/cgroup/memory.current"), Path("/sys/fs/cgroup/memory.max")),
    (Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")),
)
# cgroup v1 writes a page-rounded maximum signed integer for no limit.
_NO_LIMIT_ABOVE = 1 << 60


@dataclass(frozen=True)
class MemoryReading:
    """The container's memory use and its limit in bytes, ``None`` for none."""

    used_bytes: int
    limit_bytes: int | None


@dataclass(frozen=True)
class GpuReading:
    gpu: int
    gfx_pct: float | None
    umc_pct: float | None
    vram_used_mb: float | None
    vram_total_mb: float | None


@dataclass(frozen=True)
class HostSample:
    """One reading at ``t``: ``memory`` is ``None`` where no cgroup says it, and ``gpu_problem`` says why there are no
    GPU readings when ``amd-smi`` is there and gave none."""

    t: float
    memory: MemoryReading | None
    gpus: tuple[GpuReading, ...]
    gpu_problem: str | None


def container_memory() -> MemoryReading | None:
    """cgroup v2 (or v1) memory usage and limit of this container."""
    for current, maximum in _CGROUP_MEMORY:
        try:
            used, raw_max = int(current.read_text().strip()), maximum.read_text().strip()
        except (OSError, ValueError):
            continue
        limit = None if raw_max == "max" else int(raw_max)
        return MemoryReading(used, None if limit is not None and limit > _NO_LIMIT_ABOVE else limit)
    return None


def gpu_metrics() -> tuple[GpuReading, ...]:
    """Per-GPU utilisation and VRAM from ``amd-smi metric``; none on a host without ``amd-smi``. Raises
    :class:`~hyperloom_common.amd_smi.AmdSmiError` when ``amd-smi`` is there and does not run, times out or prints no
    JSON."""
    if shutil.which("amd-smi") is None:
        return ()
    rows = gpu_rows(read_amd_smi_json("metric", "-u", "-m", timeout=_GPU_METRICS_TIMEOUT_SEC))
    return tuple(
        GpuReading(
            row["gpu"],
            metric_value((row.get("usage") or {}).get("gfx_activity")),
            metric_value((row.get("usage") or {}).get("umc_activity")),
            metric_value((row.get("mem_usage") or {}).get("used_vram")),
            metric_value((row.get("mem_usage") or {}).get("total_vram")),
        )
        for row in rows
    )


def read_host() -> HostSample:
    t, memory = time.time(), container_memory()
    try:
        return HostSample(t, memory, gpu_metrics(), None)
    except AmdSmiError as exc:
        return HostSample(t, memory, (), str(exc))
