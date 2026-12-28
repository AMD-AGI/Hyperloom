# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which trace files a run reads: discovery, capture-fragment classification, and the order they are tried in."""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

# Capture-vs-workload trace classification, shared across routes so a sidecar is
# recognised identically whichever backend reads the profile.
from ._capture_shapes import is_capture_fragment

#: The rank in a trace's name: SGLang's ``TP-<n>``, vLLM's ``rank<n>``, ATOM's ``rank_<n>``.
_RANK = re.compile(r"(?:TP-|rank_?)(\d+)")
_NO_RANK = 1 << 30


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
