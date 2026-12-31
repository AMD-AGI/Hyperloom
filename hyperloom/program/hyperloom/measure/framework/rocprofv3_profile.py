# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Sum a rocprofv3 kernel trace into the dispatch table a profile bundle carries, without the raw trace.

rocprofv3 traces a wrapped server from start to stop, so its trace also holds the model load and the warmup. Only the
kernels that ran inside the measured window of ``profile/capture.json`` count; both read ``CLOCK_BOOTTIME``.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from inference_suite.contracts import RunLayout

__all__ = ["KERNEL_DISPATCHES", "TraceCutError", "collect_kernel_dispatches"]

KERNEL_DISPATCHES = "kernel-dispatches.json"
_KERNEL_TRACE_SUFFIX = "_kernel_trace.csv"
_AGENT_INFO_SUFFIX = "_agent_info.csv"
_ENCODING = "utf-8"
_NS_PER_MS = 1e6


class TraceCutError(ValueError):
    """A rocprofv3 kernel trace was cut short before rocprofv3 finished writing it."""


@dataclass
class _Kernel:
    count: int = 0
    total_ms: float = 0.0


def _window(capture: Path) -> tuple[int, int] | None:
    """When the measured window opened and closed, or ``None`` when the round did not record both of its ends."""
    if not capture.is_file():
        return None
    document = json.loads(capture.read_text(encoding=_ENCODING))
    ends = document["window_open_boottime_ns"], document["window_close_boottime_ns"]
    return None if None in ends else ends


def _add_kernels(trace: Path, window: tuple[int, int], kernels: dict[str, _Kernel]) -> None:
    """Add the kernels of ``trace`` that ran inside ``window``; a kernel CSV with no sibling ``<pid>_agent_info.csv``
    (written right after the kernel CSV), or one that ends inside a row, was cut short."""
    agent_info = trace.with_name(trace.name.replace(_KERNEL_TRACE_SUFFIX, _AGENT_INFO_SUFFIX))
    if not agent_info.is_file():
        raise TraceCutError(f"{trace.name} has no {agent_info.name} beside it")
    opened, closed = window
    with trace.open(encoding=_ENCODING, newline="") as handle:
        for row in csv.DictReader(handle):
            if None in row.values():
                raise TraceCutError(f"{trace.name} ends inside a row")
            start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
            if opened <= start and end <= closed:
                kernel = kernels[row["Kernel_Name"]]
                kernel.count += 1
                kernel.total_ms += (end - start) / _NS_PER_MS


def collect_kernel_dispatches(workspace: Path, destination: Path) -> bool:
    """Write the window's kernels, summed by name over every traced process, into ``destination``.

    Deletes ``profile/rocprof_trace`` once the table is written so the bundle carries only the table.
    Raises :class:`TraceCutError` when a kernel CSV lacks its sibling ``<pid>_agent_info.csv`` or ends mid-row.
    """
    layout = RunLayout(workspace)
    window = _window(layout.profile_capture)
    if window is None:
        return False
    kernels: dict[str, _Kernel] = defaultdict(_Kernel)
    for trace in sorted(layout.profile_rocprof_trace.rglob(f"*{_KERNEL_TRACE_SUFFIX}")):
        _add_kernels(trace, window, kernels)
    if not kernels:
        return False
    destination.mkdir(parents=True, exist_ok=True)
    data = {"dispatches": {name: asdict(kernel) for name, kernel in kernels.items()}}
    (destination / KERNEL_DISPATCHES).write_text(json.dumps(data, sort_keys=True), encoding=_ENCODING)
    shutil.rmtree(layout.profile_rocprof_trace, ignore_errors=True)
    return True
