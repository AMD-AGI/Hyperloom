# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which trace files a run reads: discovery, capture-fragment classification, and the order they are tried in."""

from __future__ import annotations

import gzip
import json
import re
import zlib
from pathlib import Path
from typing import Any, NamedTuple

# Capture-vs-workload trace classification, shared across routes so a sidecar is
# recognised identically whichever backend reads the profile.
from ._capture_shapes import is_capture_fragment

#: The rank in a trace's name: SGLang's ``TP-<n>``, vLLM's ``rank<n>``, ATOM's ``rank_<n>``.
_RANK = re.compile(r"(?:TP-|rank_?)(\d+)")
_NO_RANK = 1 << 30
#: Host runtime calls a mis-tagged trace can record under ``cat == 'kernel'``.
_RUNTIME_API_NAMES = frozenset(
    {
        "hipeventsynchronize",
        "hipdevicesynchronize",
        "hipstreamsynchronize",
        "hipgraphlaunch",
        "hiplaunchkernel",
        "hipmodulelaunchkernel",
        "hipmemcpy",
        "hipmemset",
        "cudaeventsynchronize",
        "cudadevicesynchronize",
        "cudastreamsynchronize",
    }
)


def is_kernel_event(event: dict[str, Any]) -> bool:
    """Whether a trace event is a GPU kernel: ``cat == 'kernel'`` and not a host runtime call recorded as one."""
    if str(event.get("cat") or event.get("category") or "").lower() != "kernel":
        return False
    return str(event.get("name") or event.get("kernel_name") or "").lower() not in _RUNTIME_API_NAMES


def open_json(path: Path) -> dict[str, Any]:
    """Load a JSON file, transparently handling ``.gz`` compression.

    Args:
        path (Path): JSON or gzipped-JSON file to read.

    Returns:
        dict[str, Any]: The parsed JSON payload.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        return json.load(fh)


#: What :func:`open_json` raises on a missing, truncated, or corrupt (possibly gzipped) trace.
UNREADABLE_TRACE_ERRORS: tuple[type[Exception], ...] = (OSError, EOFError, ValueError, zlib.error)


def count_gpu_kernel_events(trace_file: Path, max_events: int = 1_000_000) -> int:
    """Count GPU kernel events in a torch_profiler trace.

    Used as a pre-flight check for CPU-only traces. Counts only real GPU
    kernels via :func:`is_kernel_event`, not host-side wrappers.

    Args:
        trace_file: Path to the torch_profiler trace (JSON or ``.gz``).
        max_events: Early-exit cap on the number of events counted.

    Returns:
        The GPU kernel event count, or 0 when the trace is unreadable.
    """
    try:
        payload = open_json(trace_file)
    except UNREADABLE_TRACE_ERRORS:
        return 0
    events = payload.get("traceEvents") if isinstance(payload, dict) else None
    if not isinstance(events, list):
        return 0
    count = 0
    for ev in events:
        if isinstance(ev, dict) and is_kernel_event(ev):
            count += 1
            if count >= max_events:
                break
    return count


def _trace_file_size(path: Path) -> int:
    """Size in bytes, or 0 when it cannot be read."""
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _rank(path: Path) -> int:
    """The rank a trace's name gives (``TP-1``, ``rank0``, ``rank_2``); one past every rank when it gives none."""
    found = _RANK.search(path.name)
    return int(found.group(1)) if found else _NO_RANK


def _trace_input_sort_key(path: Path, root: Path | None = None) -> tuple[int, int, int, str]:
    """The discovery sort key of a trace: the merged annotated trace first, then the rank traces lowest rank first, then a
    phase shard, then a capture sidecar; within one, the largest first. ``root`` is the capture directory, so a capture
    sidecar's directory is looked for below it rather than anywhere in an absolute path."""
    name = path.name
    size = _trace_file_size(path)
    if name.startswith("merged-"):
        bucket = 0
    elif re.search(r"TP-\d+-DECODE\.trace\.json(?:\.gz)?$", name):
        bucket = 2
    elif is_capture_fragment(path, root):
        bucket = 3
    else:
        bucket = 1
    return (bucket, _rank(path), -size, name)


class TraceInputs(NamedTuple):
    """The trace files a trace input resolves to."""

    input_type: str
    files: list[Path]


def discover_trace_inputs(trace_input: Path) -> TraceInputs:
    """Resolve a trace input path into a list of trace files.

    Accepts either a single trace file or a capture directory; directories
    are searched recursively for known trace extensions, deduplicated, and
    ordered via :func:`_trace_input_sort_key`.

    Args:
        trace_input (Path): A trace file or a capture directory.

    Returns:
        TraceInputs: ``("file", [path])`` for a single file or
            ``("capture_dir", paths)`` for a directory.

    Raises:
        FileNotFoundError: When the path does not exist or no trace files are
            found under a supplied directory.
    """
    if trace_input.is_file():
        return TraceInputs("file", [trace_input])
    if not trace_input.is_dir():
        raise FileNotFoundError(f"trace_input does not exist: {trace_input}")

    traces: list[Path] = []
    for pattern in ("*.json", "*.json.gz", "*.trace", "*.trace.json", "*.trace.json.gz"):
        traces.extend(sorted(trace_input.rglob(pattern)))
    # Deduplicate while preserving order.
    seen: set[Path] = set()
    unique = []
    for trace in traces:
        if trace not in seen:
            seen.add(trace)
            unique.append(trace)
    unique.sort(key=lambda p: _trace_input_sort_key(p, trace_input))
    if not unique:
        raise FileNotFoundError(f"no trace files found under capture directory: {trace_input}")
    return TraceInputs("capture_dir", unique)
