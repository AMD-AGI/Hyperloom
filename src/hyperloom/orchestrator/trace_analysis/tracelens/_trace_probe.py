# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How the TraceLens analysis probes the traces it discovered for the one with GPU work in it."""

from __future__ import annotations

from pathlib import Path

from .._trace_inputs import UNREADABLE_TRACE_ERRORS, count_gpu_kernel_events, open_json


def capture_classification_root(trace_input: Path) -> Path:
    """The root to classify the candidates discovered from ``trace_input`` against: a directory input is its own root, so
    a ``capture_traces/`` component below it counts; a file input is its parent, which leaves an unrelated ancestor
    directory out of the decision."""
    return trace_input if trace_input.is_dir() else trace_input.parent


def count_kernels_if_readable(path: Path) -> tuple[bool, int]:
    """``(readable, kernel_count)`` of a candidate trace. :func:`count_gpu_kernel_events` answers 0 both for a trace with
    no GPU work and for one it could not parse, which need different readers (a profiler problem, a truncated file); the
    parse that tells them apart runs only on a zero answer."""
    count = count_gpu_kernel_events(path)
    if count:
        return True, count
    try:
        payload = open_json(path)
    except UNREADABLE_TRACE_ERRORS:
        return False, 0
    return isinstance(payload, dict) and isinstance(payload.get("traceEvents"), list), 0
