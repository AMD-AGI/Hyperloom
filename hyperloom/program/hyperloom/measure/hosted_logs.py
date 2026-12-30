# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a hosted attempt keeps of its runner's files when no result lands: the logs, and where the test last was.

A hosted test that fails, is stopped or runs out of time leaves no signed result, and its sandbox, with everything the
runner wrote, ends with it. :func:`save_runner_files` copies the runner's diagnostic files from ``/out/files`` into the
attempt's output directory first: the logs, stamps and small JSON documents of every round, however deep the round's
directory sits (``variant_00_test/suite_run_0/server.log``), each at its relative path below a ``hosted-`` prefix on its
first component, so a top-level ``server.log`` stays ``hosted-server.log``. Profiler traces are left behind, a link is
never followed, and the bytes kept are bounded per file and in all, every round's ``server.log`` first; a file cut to
its tail starts with a line that says so. ``hosted-saved-files.json`` lists every file kept or cut and every entry the
walk read and left behind (a trace directory, a link, a file of another kind), and says where the walk or the copy
stopped early: at the entry bound, or at the save's wall-time deadline.

:func:`write_progress` writes the last ``progress.json`` the application read of the test as ``hosted-progress.json``:
a test the host ended says which phase it was in, whether its server had reported ready and how old its newest log line
was.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hyperloom.sandbox.socket import DirEntry, Sandbox, SandboxError, SandboxGone
from inference_suite.contracts.layout import (
    BOOT_ACTIVE_STAMP,
    PROFILE_DIR,
    PROFILE_TRACE_DIRS,
    READY_STAMP,
    SERVER_LOG,
    SERVER_PID,
)

__all__ = [
    "DEADLINE_SEC",
    "DEPTH",
    "ENTRIES",
    "FETCH_BYTES",
    "FILE_BYTES",
    "INDEX_FILE",
    "PREFIX",
    "PROGRESS_FILE",
    "TOTAL_BYTES",
    "save_runner_files",
    "write_progress",
]


PREFIX = "hosted-"
INDEX_FILE = f"{PREFIX}saved-files.json"
PROGRESS_FILE = f"{PREFIX}progress.json"
#: What a runner writes that tells why a test went the way it did: logs (``server.log``, the client's), the phase marks,
#: ``launch.json``, progress and abort documents. A trace is a ``.json`` too, so the trace directories are left out.
_KEPT_SUFFIXES = (".log", ".json", ".jsonl", ".txt", ".err", ".out")
_KEPT_NAMES = frozenset({READY_STAMP, BOOT_ACTIVE_STAMP, SERVER_PID})
_SKIPPED_DIRS = frozenset({PROFILE_DIR, *PROFILE_TRACE_DIRS})
_KIB = 1024
_MIB = _KIB * _KIB


#: The most kept of one file; a longer one keeps its tail, which is where a test that was ended was.
FILE_BYTES = 64 * _MIB
#: The most of the files' bytes kept in all (a cut file's note line aside); a file that would pass it is left behind and
#: listed, and one that grew past what was left of it since it was listed is cut to that.
TOTAL_BYTES = 256 * _MIB
#: A file listed larger than this is not fetched at all: cutting it would cost the whole transfer.
FETCH_BYTES = _KIB * _MIB
#: How many directories deep below the files root the walk goes.
DEPTH = 8
#: How many directory entries the walk reads in all.
ENTRIES = 5000
#: How long one save may take, from its start: past it, the walk and the copy stop and the index lists what was kept.
#: It runs after the attempt's own deadline and before its sandbox and cards are released.
DEADLINE_SEC = 120.0
_TOTAL_REACHED = "total_bytes reached"


def write_progress(output: Path, seen: tuple[float, Mapping[str, Any]] | None, now_unix: float) -> None:
    """Write ``hosted-progress.json``: the last progress read, when it was read and how long before this write.

    Raises:
        OSError: When the file cannot be written.
    """
    if seen is None:
        document: dict[str, Any] = {"progress": None, "note": "the application read no progress from the runner"}
    else:
        read_unix, progress = seen
        document = {"read_unix": read_unix, "read_sec_ago": round(max(0.0, now_unix - read_unix), 3)}
        document["progress"] = dict(progress)
    output.mkdir(parents=True, exist_ok=True)
    (output / PROGRESS_FILE).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def save_runner_files(handle: Sandbox, root: str, output: Path) -> None:
    """Copy the runner's diagnostic files below ``root`` into ``output`` within the module's bounds and list them.

    Every round's ``server.log`` is copied first, then the rest in path order, so a failing round's server log is not
    pushed out of the total by other rounds' client logs. A file that went missing or could not be read is listed and
    the rest are still copied; a sandbox that ends during the copy stops it, and what was kept so far is listed.

    Raises:
        FileNotFoundError: When ``root`` does not exist (the runner failed before it wrote anything).
        SandboxError: When the root cannot be listed.
        OSError: When the output directory cannot be written.
    """
    save = _Save(handle, root, output)
    found = save.walk()
    output.mkdir(parents=True, exist_ok=True)
    try:
        # Each round's ``server.log`` first, then the rest in path order.
        in_order = sorted(found, key=lambda item: (item[0].rpartition("/")[2] != SERVER_LOG, item[0]))
        for done, (relative, size) in enumerate(in_order):
            if save.past_deadline():
                save.stop(f"{len(found) - done} files found were not copied")
                break
            save.copy(relative, size)
    finally:
        save.index["saved_bytes"] = save.total
        (output / INDEX_FILE).write_text(json.dumps(save.index, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class _Save:
    """One save: the walk that finds the files to keep, their copies one at a time, and the index that lists each
    entry read as kept, cut or left behind and why."""

    def __init__(self, handle: Sandbox, root: str, output: Path) -> None:
        self.handle, self.root, self.output = handle, root, output
        self.deadline = time.monotonic() + DEADLINE_SEC
        limits = {"file_bytes": FILE_BYTES, "total_bytes": TOTAL_BYTES, "fetch_bytes": FETCH_BYTES}
        limits.update({"depth": DEPTH, "entries": ENTRIES, "deadline_sec": DEADLINE_SEC})
        self.index: dict[str, Any] = {"root": root, "limits": limits, "saved": [], "truncated": [], "skipped": []}
        self.total = 0

    def past_deadline(self) -> bool:
        return time.monotonic() >= self.deadline

    def stop(self, left_behind: str) -> None:
        """The save ran past its deadline and stopped; ``left_behind`` says what it did not reach, after what the walk
        said it did not reach when the walk stopped first."""
        said = self.index.get("stopped") or f"stopped at the {DEADLINE_SEC:g} s deadline"
        self.index["stopped"] = f"{said}; {left_behind}"

    def skip(self, path: str, reason: str, size: int | None = None) -> None:
        """An entry left behind: a file, with the ``size`` its listing (or its copy) gave, or a directory, link or
        special file the walk did not enter or copy, which has none."""
        self.index["skipped"].append({"path": path, "reason": reason} | ({} if size is None else {"size": size}))

    def walk(self) -> list[tuple[str, int]]:
        """The relative path and listed size of every kept regular file below the root, breadth first; a link is listed
        as skipped and never followed."""
        found: list[tuple[str, int]] = []
        pending, read = [("", 0)], 0
        while pending:
            relative, depth = pending.pop(0)
            if relative and self.past_deadline():
                unlisted = [relative, *(path for path, _ in pending)]
                self.stop(f"{len(unlisted)} directories were never listed: {', '.join(unlisted)}")
                break
            for entry in self._list(relative):
                read += 1
                if read > ENTRIES:
                    self.index["listing_truncated"] = f"stopped after {ENTRIES} entries"
                    return found
                if not _plain(entry.name):
                    continue
                path = f"{relative}/{entry.name}" if relative else entry.name
                reason = _passed_over(entry, depth)
                if reason is not None:
                    self.skip(path, reason, None if entry.kind != "file" else entry.size)
                elif entry.kind == "dir":
                    pending.append((path, depth + 1))
                else:
                    found.append((path, entry.size))
        return found

    def _list(self, relative: str) -> list[DirEntry]:
        """The entries of the directory ``relative`` below the root; one that cannot be listed is listed as skipped."""
        try:
            return self.handle.list_entries(f"{self.root}/{relative}" if relative else self.root)
        except (FileNotFoundError, SandboxError) as exc:
            if not relative or isinstance(exc, SandboxGone):
                raise
            self.skip(relative, f"not listed: {exc}")
            return []

    def copy(self, relative: str, size: int) -> None:
        """Copy one file found within what is left of the bounds and list it."""
        left = TOTAL_BYTES - self.total
        first, _, rest = relative.partition("/")
        if size > FETCH_BYTES:
            self.skip(relative, "larger than fetch_bytes", size)
        elif min(size, FILE_BYTES) > left:
            self.skip(relative, _TOTAL_REACHED, size)
        elif not rest and f"{PREFIX}{first}" in (INDEX_FILE, PROGRESS_FILE):
            self.skip(relative, "its saved name is reserved", size)
        else:
            # Kept at its relative path, with ``hosted-`` before its first component.
            dest = self.output / f"{PREFIX}{first}" / rest if rest else self.output / f"{PREFIX}{first}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            self._keep(relative, size, dest, left)

    def _keep(self, relative: str, size: int, dest: Path, left: int) -> None:
        try:
            copied = self.handle.copy_out(f"{self.root}/{relative}", dest)
        except SandboxGone:
            dest.unlink(missing_ok=True)
            raise
        except (SandboxError, OSError) as exc:  # FileNotFoundError too: removed since the listing
            dest.unlink(missing_ok=True)
            self.skip(relative, f"not read: {exc}", size)
            return
        kept = min(copied, FILE_BYTES, left)  # a file still growing since its listing is held to what is left
        if kept == 0 < copied:
            dest.unlink(missing_ok=True)
            self.skip(relative, _TOTAL_REACHED, copied)
        elif kept < copied:
            _keep_tail(dest, copied, kept)
            self.index["truncated"].append({"path": relative, "size": copied, "kept_bytes": kept})
        else:
            self.index["saved"].append({"path": relative, "size": copied})
        self.total += kept


def _plain(name: str) -> bool:
    """A name that is one path component, which every listing should give and a hostile one might not."""
    return bool(name) and name not in (".", "..") and "/" not in name and "\x00" not in name


def _passed_over(entry: DirEntry, depth: int) -> str | None:
    """Why the walk neither enters nor keeps ``entry``, read ``depth`` directories below the root; ``None`` for a
    directory to enter and a file to keep."""
    if entry.kind == "dir":
        if entry.name in _SKIPPED_DIRS:
            return "a profiler trace directory"
        return None if depth < DEPTH else "deeper than the depth limit"
    if entry.kind == "link":
        return "a link, not followed"
    if entry.kind != "file":
        return "not a regular file"
    kept = entry.name in _KEPT_NAMES or entry.name.endswith(_KEPT_SUFFIXES)
    return None if kept else "not a diagnostic file"


def _keep_tail(dest: Path, size: int, kept: int) -> None:
    """Cut ``dest`` to its last ``kept`` bytes, after a line that says it was cut."""
    with dest.open("rb") as source:
        source.seek(size - kept)
        tail = source.read(kept)
    note = f"[hyperloom: truncated, kept the last {kept} of {size} bytes]\n".encode()
    partial = dest.with_name(dest.name + ".partial")
    partial.write_bytes(note + tail)
    os.replace(partial, dest)
