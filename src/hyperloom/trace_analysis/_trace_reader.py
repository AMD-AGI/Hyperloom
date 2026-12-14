###############################################################################
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# See LICENSE for license information.
###############################################################################

"""Independent, low-memory reader/aggregator for Kineto torch-profiler traces."""

from __future__ import annotations

import codecs
import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


# GPU device-side event categories (Kineto ``cat`` values).
_GPU_KERNEL_CAT = "kernel"
_GPU_MEMCPY_CATS = ("gpu_memcpy", "gpu_memset")
_GPU_CATS = frozenset((_GPU_KERNEL_CAT,) + _GPU_MEMCPY_CATS)

_DECODER = json.JSONDecoder()
# The ``"traceEvents":`` member and, once buffered, the first character of its value.
_TRACE_EVENTS_OPENER = re.compile(r'"traceEvents"[ \t\r\n]*:[ \t\r\n]*([^ \t\r\n])?')
_ELEMENT_SEPARATORS = re.compile(r"[ \t\r\n,]*")

# Hard caps keep a corrupt trace from turning the streaming reader into an unbounded accumulator.
_MAX_TRACE_PREFIX_CHARS = 16 * 1024 * 1024
_MAX_EVENT_CHARS = 64 * 1024 * 1024
_MAX_BUFFERED_GPU_EVENTS = 100_000


# A graph trace is judged under-recorded when fewer than this fraction of its graph-launch correlations actually
# recorded any kernel: activity-buffer overflow drops whole replays, so recorded-launch coverage collapses toward
# ~1/launch_count, whereas a fully-recorded (merely idle) workload keeps kernels on essentially every launch.
_GRAPH_RECORDED_LAUNCH_COVERAGE_MAX = 0.5


def _open_trace_binary(path: Path):
    """Open a trace file, transparently decompressing ``.gz``."""
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rb")
    return open(path, "rb")


class _ObjectBalance:
    """Resumable brace balancer for a single ``traceEvents`` element."""

    __slots__ = ("_depth", "_escaped", "_in_string", "_scan")

    def __init__(self, start: int) -> None:
        self._scan = start
        self._depth = 0
        self._in_string = False
        self._escaped = False

    def advance(self, buf: str) -> int | None:
        """Consume newly buffered characters."""
        scan = self._scan
        depth = self._depth
        in_string = self._in_string
        escaped = self._escaped
        end: int | None = None
        while scan < len(buf):
            char = buf[scan]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = scan + 1
                    break
            scan += 1
        self._scan = scan
        self._depth = depth
        self._in_string = in_string
        self._escaped = escaped
        return end


class _TraceStructureError(Exception):
    """The ``traceEvents`` stream cannot be read past this point; the message says why."""


class _TraceEventStream:
    """Read state of one pass over a ``traceEvents`` array: the decoded text, the cursor in it, and the diagnostics."""

    def __init__(self, fileobj, chunk_size: int, errors: list[str]) -> None:
        self.errors = errors
        self._fileobj = fileobj
        self._chunk_size = chunk_size
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self._pos = 0
        self._eof = False
        self._emitted = 0

    def _refill(self, max_bytes: int) -> None:
        """Decode one bounded chunk and turn gzip failures into stream errors."""
        try:
            chunk = self._fileobj.read(min(self._chunk_size, max_bytes))
        except (EOFError, gzip.BadGzipFile) as exc:
            self.errors.append(f"trace input error: {type(exc).__name__}: {exc}")
            chunk = b""
        self._eof = not chunk
        self._buf += self._decoder.decode(chunk, final=self._eof)

    def open_array(self) -> None:
        """Consume the trace prefix through the ``[`` that opens the ``traceEvents`` array."""
        while (opener := _TRACE_EVENTS_OPENER.search(self._buf)) is None or opener.group(1) is None:
            if self._eof:
                raise _TraceStructureError(
                    "traceEvents array not found" if opener is None else "traceEvents array opener not found"
                )
            if len(self._buf) >= _MAX_TRACE_PREFIX_CHARS:
                raise _TraceStructureError(f"traceEvents prefix exceeds {_MAX_TRACE_PREFIX_CHARS} characters")
            self._refill(_MAX_TRACE_PREFIX_CHARS - len(self._buf))
        if opener.group(1) != "[":
            raise _TraceStructureError("traceEvents value is not an array")
        self._buf = self._buf[opener.end() :]

    def next_element(self) -> str:
        """Skip separators to the next array element and return its first character."""
        while True:
            # Parsed input is discarded once it exceeds one refill chunk.
            if self._pos > self._chunk_size:
                self._buf = self._buf[self._pos :]
                self._pos = 0
            self._pos = _ELEMENT_SEPARATORS.match(self._buf, self._pos).end()
            if self._pos < len(self._buf):
                return self._buf[self._pos]
            if self._eof:
                raise _TraceStructureError(f"traceEvents array unterminated after {self._emitted} event(s)")
            self._refill(self._chunk_size)

    def skip_element(self) -> None:
        """Record a non-object element as malformed and skip it through the separator that ends it."""
        start = scan = self._pos
        curly_depth = square_depth = 0
        in_string = escaped = False
        boundary: int | None = None
        while boundary is None:
            buf = self._buf
            while scan < len(buf):
                char = buf[scan]
                if in_string:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        in_string = False
                elif char == '"':
                    in_string = True
                elif char == "{":
                    curly_depth += 1
                elif char == "}":
                    curly_depth = max(0, curly_depth - 1)
                elif char == "[":
                    square_depth += 1
                elif char == "]":
                    if curly_depth == 0 and square_depth == 0:
                        boundary = scan
                        break
                    square_depth = max(0, square_depth - 1)
                elif char == "," and curly_depth == 0 and square_depth == 0:
                    boundary = scan + 1
                    break
                scan += 1
            if boundary is None:
                self._refill_element(start, "element", f"traceEvents array unterminated after {self._emitted} event(s)")
        self.errors.append(f"traceEvents element malformed after {self._emitted} event(s): expected an object")
        self._pos = boundary

    def read_object(self) -> Iterator[dict]:
        """Yield the object element at the cursor, or record it as malformed and skip it."""
        start = self._pos
        balance = _ObjectBalance(start)
        while True:
            try:
                obj, end = _DECODER.raw_decode(self._buf, start)
                break
            except json.JSONDecodeError as exc:
                # raw_decode cannot distinguish corrupt input from an object the buffer merely has not reached the end
                # of yet, so balance braces to tell the two apart.
                object_end = balance.advance(self._buf)
                if object_end is not None:
                    self.errors.append(f"traceEvents object malformed after {self._emitted} event(s): {exc.msg}")
                    self._pos = object_end
                    return
                self._refill_element(
                    start, "object", f"traceEvents object truncated after {self._emitted} event(s): unterminated object"
                )
        if end - start > _MAX_EVENT_CHARS:
            raise _TraceStructureError(
                f"traceEvents object exceeds {_MAX_EVENT_CHARS} characters after {self._emitted} event(s)"
            )
        yield obj
        self._emitted += 1
        self._pos = end

    def _refill_element(self, start: int, kind: str, eof_message: str) -> None:
        """Read more of the element at ``start``, refusing one longer than ``_MAX_EVENT_CHARS``."""
        buffered = len(self._buf) - start
        if buffered >= _MAX_EVENT_CHARS:
            raise _TraceStructureError(
                f"traceEvents {kind} exceeds {_MAX_EVENT_CHARS} characters after {self._emitted} event(s)"
            )
        if self._eof:
            raise _TraceStructureError(eof_message)
        self._refill(_MAX_EVENT_CHARS - buffered)


def stream_events(
    fileobj,
    bufsize: int = 8 * 1024 * 1024,
    *,
    errors: list[str] | None = None,
) -> Iterator[dict]:
    """Yield each object inside the ``traceEvents`` array, one at a time."""
    stream = _TraceEventStream(fileobj, max(1, int(bufsize)), [] if errors is None else errors)
    try:
        stream.open_array()
        while (first := stream.next_element()) != "]":
            if first == "{":
                yield from stream.read_object()
            else:
                stream.skip_element()
    except _TraceStructureError as exc:
        stream.errors.append(str(exc))


@dataclass
class _TraceBuffers:
    """Kernel launch correlations and attribution maps buffered in one pass over a trace."""

    # The launch correlation of each GPU kernel; a memcpy/memset only counts toward the GPU-event cap.
    kernel_corrs: list[Any] = field(default_factory=list)
    copies: int = 0
    # Kineto attribution chain: launch correlation -> external id -> framework op.
    corr_to_extid: dict[int, int] = field(default_factory=dict)
    extid_to_opname: dict[int, str] = field(default_factory=dict)
    # Correlations of CUDA/HIP graph-launch runtime events (no External id), so their replayed kernels are classified
    # graph-attributed, not (unlinked).
    graph_launch_corrs: set[int] = field(default_factory=set)
    # "gpu_events" once the GPU-event cap stopped buffering; empty while it holds.
    truncation_reason: str = ""

    def add(self, ev: dict[str, Any]) -> None:
        """Buffer one trace event, or set ``truncation_reason`` instead when buffering it would pass a cap."""
        cat = ev.get("cat", "")
        if cat == "cuda_runtime":
            args = ev.get("args") or {}
            cid = args.get("correlation")
            extid = args.get("External id")
            if cid is not None and extid is not None:
                self.corr_to_extid[cid] = extid
            if cid is not None and "GraphLaunch" in (ev.get("name", "") or ""):
                self.graph_launch_corrs.add(cid)
        elif cat == "cpu_op":
            extid = (ev.get("args") or {}).get("External id")
            if extid is not None:
                self.extid_to_opname[extid] = ev.get("name", "") or ""
        elif cat in _GPU_CATS and ev.get("ph") == "X":
            self._add_device_event(ev)

    def _add_device_event(self, ev: dict[str, Any]) -> None:
        """Buffer one GPU kernel or count one memcpy/memset, unless the GPU-event cap is reached."""
        if len(self.kernel_corrs) + self.copies >= _MAX_BUFFERED_GPU_EVENTS:
            self.truncation_reason = "gpu_events"
            return
        if ev.get("cat") != _GPU_KERNEL_CAT:
            self.copies += 1
            return
        self.kernel_corrs.append((ev.get("args") or {}).get("correlation"))

    def _graph_kernels(self) -> int:
        """Kernels replayed by a CUDA/HIP graph launch: their correlation matches a graph-launch runtime event (which
        has no External id), so they resolve to no cpu_op; a kernel that does resolve to one is that op's."""
        return sum(
            1
            for corr in self.kernel_corrs
            if not self.extid_to_opname.get(self.corr_to_extid.get(corr)) and corr in self.graph_launch_corrs
        )

    def graph_coverage(self) -> dict[str, Any]:
        """Report graph-replay recording health, flagging a trace that likely under-recorded replays.

        Under continuous graph replay roctracer's activity buffer overflows, so only ~1 replay's kernels are recorded.
        """
        launch_count = len(self.graph_launch_corrs)
        # Activity-buffer overflow drops replays across the whole run, so coverage is taken over every buffered kernel.
        launches_with_kernels = len({corr for corr in self.kernel_corrs if corr in self.graph_launch_corrs})
        return {
            "graph_mode": launch_count > 0,
            "graph_launch_count": launch_count,
            "graph_launches_with_kernels": launches_with_kernels,
            "graph_under_recorded": (
                launch_count >= 2
                and self._graph_kernels() > 0
                and launches_with_kernels / launch_count < _GRAPH_RECORDED_LAUNCH_COVERAGE_MAX
            ),
        }


def analyze_trace(trace_file: Path) -> dict[str, Any]:
    """Stream a Kineto trace file and return its graph-recording health, what the stream could not read, and whether
    the GPU-event cap cut it short."""
    buffers = _TraceBuffers()
    stream_errors: list[str] = []
    with _open_trace_binary(trace_file) as fobj:
        for ev in stream_events(fobj, errors=stream_errors):
            buffers.add(ev)
            if buffers.truncation_reason:
                break

    result: dict[str, Any] = {
        "truncated": bool(buffers.truncation_reason),
        "stream_errors": stream_errors,
        "graph_coverage": buffers.graph_coverage(),
    }
    if buffers.truncation_reason:
        result["truncation_reason"] = buffers.truncation_reason
    return result
