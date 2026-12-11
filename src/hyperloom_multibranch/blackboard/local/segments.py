# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Single-writer JSONL segments: append-only files every reader merges.

Each blackboard handle is one writer and appends to a segment of its own, so no append needs a lock on any host, and a
shared folder's lack of atomic cross-client appends never interleaves two rows. A line still being written is not
valid JSON; readers skip it and see it whole on their next read. An append that fails partway is cut back off, and a
writer that cannot tell how its segment ends cuts a torn last line before it appends, so no row is glued onto one.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import socket
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from hyperloom_common.jsonio import read_jsonl
from hyperloom_common.shared_storage import SHARED_FILE_MODE, make_shared_dirs, open_shared_append, open_shared_existing
from hyperloom_multibranch.contracts.blackboard.vocab import Role
from hyperloom_multibranch.blackboard.codec import key_sorted
from hyperloom_multibranch.blackboard.local.files import session_file_mode

log = logging.getLogger(__name__)

SEGMENT_SUFFIX = ".jsonl"
SUMMARY_LIMIT = 160
_TAIL_READ = 1 << 16
_TOKEN = re.compile(r"[A-Za-z0-9_.:@/-]{1,200}")
_HOST_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")
_HOST_LIMIT = 40


class EntryKind(str, Enum):
    """What one blackboard row records."""

    REQUEST = "request"
    RESULT = "result"
    WITHDRAWAL = "withdrawal"
    JUDGEMENT = "judgement"
    MERGE_ATTEMPT = "merge_attempt"
    LINEAGE = "lineage"
    BASELINE = "baseline"
    REGRESSION = "regression"
    QUARANTINE = "quarantine"
    BRANCH_LOG = "branch_log"
    LEARNING = "learning"
    TOOL_RESULT = "tool_result"
    CLAIM = "claim"
    SESSION_PROFILE = "session_profile"
    MANIFEST = "manifest"
    LLM_USAGE = "llm_usage"
    AGENT_MANIFEST = "agent_manifest"
    BUILD = "build"
    LEASE_START = "lease_start"
    LEASE_END = "lease_end"
    AGENT_MAP = "agent_map"


def require_token(value: str, name: str) -> str:
    """``value`` when it is a safe identifier (letters, digits, ``_.:@/-``); raises ``ValueError`` otherwise."""

    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise ValueError(f"{name} must match {_TOKEN.pattern}, got {value!r}")
    return value


def clip_summary(text: str) -> str:
    """One line of at most :data:`SUMMARY_LIMIT` characters."""

    summary = " ".join(text.split())
    return summary if len(summary) <= SUMMARY_LIMIT else summary[: SUMMARY_LIMIT - 3] + "..."


def make_writer_id(role: Role, name: str) -> str:
    """A writer id unique to one handle: ``<role>.<name>.<host>.<pid>.<random>``."""

    host = _HOST_UNSAFE.sub("-", socket.gethostname())[:_HOST_LIMIT] or "host"
    return require_token(f"{role.value}.{name}.{host}.{os.getpid()}.{secrets.token_hex(2)}", "writer id")


@dataclass(frozen=True)
class Entry:
    """One immutable blackboard row; ``entry_id`` is ``<writer>:<seq>`` and ``at`` is Unix seconds."""

    entry_id: str
    seq: int
    at: float
    writer: str
    role: Role
    actor: str
    kind: EntryKind
    branch: str
    parent: str
    summary: str
    detail: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.entry_id,
            "seq": self.seq,
            "at": self.at,
            "writer": self.writer,
            "role": self.role.value,
            "actor": self.actor,
            "kind": self.kind.value,
            "branch": self.branch,
            "parent": self.parent,
            "summary": self.summary,
            "detail": dict(self.detail),
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, object]) -> Entry:
        """Rebuild an entry; raises ``ValueError``, ``KeyError`` or ``TypeError`` on a row that is not one."""

        detail = row["detail"]
        if not isinstance(detail, dict):
            raise TypeError("entry detail must be an object")
        return cls(
            entry_id=str(row["id"]),
            seq=int(row["seq"]),
            at=float(row["at"]),
            writer=str(row["writer"]),
            role=Role(row["role"]),
            actor=str(row["actor"]),
            kind=EntryKind(row["kind"]),
            branch=str(row.get("branch") or ""),
            parent=str(row.get("parent") or ""),
            summary=str(row["summary"]),
            detail=detail,
        )


@dataclass(frozen=True)
class _SegmentRead:
    """One segment's readable entries, and how many of its rows were skipped: lines that are not a JSON object,
    including one still being written, and rows that are not an entry."""

    entries: list[Entry]
    skipped: int


def _read_segment(path: Path) -> _SegmentRead:
    errors: list[BaseException] = []
    entries: list[Entry] = []
    for row in read_jsonl(path, on_error=errors.append):
        try:
            entries.append(Entry.from_dict(row))
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("blackboard: skipping unreadable entry in %s: %s", path, exc)
            errors.append(exc)
    # An unreadable file reports an OSError: it yields no rows, so it skipped none.
    return _SegmentRead(entries, sum(1 for error in errors if not isinstance(error, OSError)))


def _cut_torn_tail(path: Path) -> None:
    """Cut a last line that does not end in a newline, so the next row is not glued onto it."""

    try:
        handle = os.fdopen(open_shared_existing(path), "r+b")  # never through a link a member of the group put there
    except FileNotFoundError:
        return
    with handle:
        end = handle.seek(0, os.SEEK_END)
        if end == 0:
            return
        handle.seek(end - 1)
        if handle.read(1) == b"\n":
            return
        cut = end
        while cut > 0:
            start = max(0, cut - _TAIL_READ)
            handle.seek(start)
            newline = handle.read(cut - start).rfind(b"\n")
            if newline >= 0:
                cut = start + newline + 1
                break
            cut = start
        log.warning("blackboard: cutting a torn line of %d bytes off %s", end - cut, path)
        handle.truncate(cut)


def _append_line(path: Path, line: bytes, mode: int) -> None:
    """Append ``line`` whole, or put the segment back as it was when the write fails partway. A new segment has
    ``mode``: ``664`` below shared storage, where the run's next leg, maybe another account of the group, appends to
    it, owner-only anywhere else."""

    fd = open_shared_append(path, mode=mode)
    try:
        size = os.fstat(fd).st_size
        try:
            written = 0
            while written < len(line):
                written += os.write(fd, line[written:])
        except OSError:
            with suppress(OSError):
                os.ftruncate(fd, size)
            raise
    finally:
        os.close(fd)


class SegmentWriter:
    """Appends one writer's entries to its own segment, numbering them from 1; the file appears with its first row."""

    def __init__(self, segments_dir: Path, writer: str) -> None:
        self.writer = require_token(writer, "writer")
        self.path = Path(segments_dir) / f"{writer}{SEGMENT_SUFFIX}"
        self._last_seq = (
            max((entry.seq for entry in _read_segment(self.path).entries), default=0) if self.path.exists() else 0
        )
        self._ends_whole = False
        self._mode = session_file_mode(self.path, SHARED_FILE_MODE)  # judged before the directories are made

    def append(self, build: Callable[[int], Entry]) -> Entry:
        """Append the entry ``build`` makes for the next sequence number, and return it."""

        entry = build(self._last_seq + 1)
        if entry.writer != self.writer or entry.seq != self._last_seq + 1:
            raise ValueError(f"segment {self.writer} expects seq {self._last_seq + 1}, got {entry.entry_id}")
        line = json.dumps(key_sorted(entry.to_dict()), ensure_ascii=True) + "\n"
        make_shared_dirs(self.path.parent)
        if not self._ends_whole:
            _cut_torn_tail(self.path)
        self._ends_whole = False
        _append_line(self.path, line.encode("ascii"), self._mode)
        self._ends_whole = True
        self._last_seq = entry.seq
        return entry


class SegmentReader:
    """Merges every segment of a blackboard, re-parsing only the segments that changed."""

    def __init__(self, segments_dir: Path) -> None:
        self.segments_dir = Path(segments_dir)
        self._cache: dict[Path, tuple[tuple[int, int], _SegmentRead]] = {}
        self._skipped = 0

    @property
    def skipped_rows(self) -> int:
        """How many rows the last :meth:`entries` skipped across the segments it read."""

        return self._skipped

    def entries(self) -> list[Entry]:
        """Every readable entry, ordered by time, then writer and sequence."""

        merged: list[Entry] = []
        skipped = 0
        for path in sorted(self.segments_dir.glob(f"*{SEGMENT_SUFFIX}")):
            segment = self._segment(path)
            merged.extend(segment.entries)
            skipped += segment.skipped
        merged.sort(key=lambda entry: (entry.at, entry.writer, entry.seq))
        self._skipped = skipped
        return merged

    def _segment(self, path: Path) -> _SegmentRead:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return _SegmentRead([], 0)
        version = (stat.st_size, stat.st_mtime_ns)
        cached = self._cache.get(path)
        if cached is not None and cached[0] == version:
            return cached[1]
        segment = _read_segment(path)
        self._cache[path] = (version, segment)
        return segment


__all__ = [
    "SEGMENT_SUFFIX",
    "SUMMARY_LIMIT",
    "Entry",
    "EntryKind",
    "SegmentReader",
    "SegmentWriter",
    "clip_summary",
    "make_writer_id",
    "require_token",
]
