# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Durable record of what a change writes to a live tree, made before the first write.

A change window records, per file, what the file held and what it will hold, checkpoints the batch, and only then
writes; :func:`restore_file` takes a file back to the first of the images recorded for it.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import shutil
import stat
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hyperloom_common.io import fsync_directory

log = logging.getLogger(__name__)

#: Filename of the ledger within a change window's directory.
WINDOW_LEDGER = "ledger.jsonl"

_CHECKPOINT = "prepare_complete"


#: Recorded in place of a hash when the path cannot be read.
ABSENT = ""


def file_digest(path: Path) -> str:
    """Return the lowercase sha256 of ``path``'s bytes, :data:`ABSENT` if unreadable.

    Args:
        path: File to hash.

    Returns:
        str: Hex digest, or :data:`ABSENT`.
    """
    try:
        with Path(path).open("rb") as fh:
            digest = hashlib.sha256()
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return ABSENT
    return digest.hexdigest()


def _names_absolute_path(value: Any) -> bool:
    """Whether *value* is a non-empty string naming an absolute path."""
    return isinstance(value, str) and bool(value) and Path(value).is_absolute()


def _is_sha256(value: Any) -> bool:
    """Whether *value* is a 64-character lowercase hex digest."""
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _is_file_mode(value: Any) -> bool:
    """Whether *value* is an integer in the range a file mode occupies.

    ``bool`` is a subclass of ``int`` and is not a mode, so the type is matched
    exactly rather than with ``isinstance``.
    """
    return type(value) is int and 0 <= value <= 0o7777


def _checkpoint(data: bytes) -> dict[str, Any]:
    """The row that commits ``data``, everything a ledger holds before it."""
    return {"kind": _CHECKPOINT, "byte_count": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _committed_rows(ledger: Path) -> list[dict[str, Any]]:
    """The rows of ``ledger`` its last checkpoint commits; a tail without one describes writes that never started.

    Raises:
        ValueError: The committed prefix does not match its checkpoint.
    """
    try:
        data = ledger.read_bytes()
    except FileNotFoundError:
        return []
    committed: list[dict[str, Any]] = []
    staged: list[dict[str, Any]] = []
    offset = 0
    for line in data.splitlines(keepends=True):
        try:
            row = json.loads(line)
        except ValueError:
            break
        if not isinstance(row, dict):
            break
        if row.get("kind") == _CHECKPOINT:
            if row != _checkpoint(data[:offset]):
                raise ValueError(f"{ledger} is truncated or changed")
            committed.extend(staged)
            staged.clear()
        else:
            staged.append(row)
        offset += len(line)
    if staged:
        log.warning("delivery: ignoring %d uncommitted record(s) in %s", len(staged), ledger)
    return committed


@dataclass(frozen=True)
class FileImage:
    """What a path holds: the sha256 of its bytes and its permission bits. No file is :data:`ABSENT` and no mode."""

    sha256: str = ABSENT
    mode: int | None = None


#: What reading a path raises when nothing is there: no entry, or a file where the way to it needs a directory.
_NOTHING_THERE = (FileNotFoundError, NotADirectoryError)


def image_of(path: Path) -> FileImage:
    """What ``path`` holds now. A path beyond a file holds nothing.

    Raises:
        OSError: Something other than a regular file is there, or the file cannot be read.
    """
    try:
        found = os.lstat(path)
    except _NOTHING_THERE:
        return FileImage()
    if not stat.S_ISREG(found.st_mode):
        raise OSError(errno.EINVAL, "not a regular file", str(path))
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return FileImage(digest.hexdigest(), stat.S_IMODE(found.st_mode))


@dataclass(frozen=True)
class WrittenFile:
    """One file a change window writes: ``path`` below ``root``, what it held (``pre``) and what the window makes it
    hold (``post``), either absent for a file the window creates or removes.

    ``pre_copy`` names the copy of the file as it was, below the window's directory. ``landing`` says how the content
    was arrived at; ``patch`` names the window's copy of the patch a landing came from, read at strip ``level``, and
    is empty for a file installed whole. ``made_dirs`` are the directories below ``root`` the write has to create.
    """

    root: str
    path: str
    pre: FileImage
    post: FileImage
    pre_copy: str
    landing: str
    patch: str = ""
    level: int = 0
    label: str = ""
    made_dirs: tuple[str, ...] = ()

    @property
    def target(self) -> Path:
        return Path(self.root) / self.path

    @property
    def op(self) -> str:
        """``create``, ``delete`` or ``modify``."""
        if not self.pre.sha256:
            return "create"
        return "modify" if self.post.sha256 else "delete"


def _written_file(row: Mapping[str, Any]) -> WrittenFile:
    """The write a ledger row records.

    Raises:
        ValueError: The row is not one this build wrote.
    """
    try:
        pre, post = FileImage(**row["pre"]), FileImage(**row["post"])
        write = WrittenFile(**{**row, "pre": pre, "post": post, "made_dirs": tuple(row["made_dirs"])})
    except (KeyError, TypeError) as wrong:
        raise ValueError(f"not a change window's ledger row: {wrong}") from wrong
    held = pre.sha256 == ABSENT or (_is_sha256(pre.sha256) and _is_file_mode(pre.mode) and bool(write.pre_copy))
    if not (held and _names_absolute_path(write.root) and (post.sha256 == ABSENT or _is_sha256(post.sha256))):
        raise ValueError(f"incomplete change window ledger row: {write.root}/{write.path}")
    return write


def record_writes(directory: Path, writes: Sequence[WrittenFile]) -> None:
    """Make ``writes`` durable in the window ``directory`` as one batch, before any of them is carried out.

    Raises:
        OSError: The batch did not reach disk; the ledger holds what it held, and nothing of it may be written.
    """
    ledger = directory / WINDOW_LEDGER
    for write in writes:
        if write.pre_copy:
            with (directory / write.pre_copy).open("rb") as copy:
                os.fsync(copy.fileno())
    before = ledger.read_bytes() if ledger.exists() else b""
    rows = "".join(json.dumps(asdict(write), sort_keys=True) + "\n" for write in writes).encode("utf-8")
    batch = rows + (json.dumps(_checkpoint(before + rows), sort_keys=True) + "\n").encode("utf-8")
    try:
        with ledger.open("ab") as fh:
            fh.write(batch)
            fh.flush()
            os.fsync(fh.fileno())
        fsync_directory(directory)
    except OSError:
        # Half a batch would end the ledger for every batch after it.
        if ledger.exists():
            os.truncate(ledger, len(before))
        raise


def load_writes(directory: Path) -> list[WrittenFile]:
    """Every write the window ``directory`` committed to, in the order recorded.

    Raises:
        ValueError: The ledger does not match its checkpoints, or holds a row this build did not write.
    """
    return [_written_file(row) for row in _committed_rows(directory / WINDOW_LEDGER)]


def place_file(source: Path, target: Path, temp: Path) -> None:
    """Make ``target`` hold ``source``'s bytes, permissions and modification time, by way of ``temp`` beside it: a
    reader sees the old file or the new one, never part of one.

    Raises:
        OSError: The file could not be written; ``target`` is as it was.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, temp)
    os.replace(temp, target)


def restore_file(first: WrittenFile, directory: Path, temp: Path) -> bool:
    """Take the file of ``first``, the earliest write a window recorded for it, back to what it held before the
    window, whatever it holds now. Whether anything had to be written.

    The copy is put back with the modification time the file had, so nothing keyed on the time and size of the
    content in between can match it.

    Raises:
        OSError: The file is no regular file any more, its copy in ``directory`` is gone or changed, or the write
            failed.
    """
    target = first.target
    try:
        temp.unlink()
    except _NOTHING_THERE:
        pass
    if image_of(target) == first.pre:
        return False
    if not first.pre.sha256:
        target.unlink()
        return True
    copy = directory / first.pre_copy
    if file_digest(copy) != first.pre.sha256:
        raise OSError(errno.ENOENT, "the copy of the file as it was is missing or changed", str(copy))
    place_file(copy, target, temp)
    os.chmod(target, first.pre.mode or 0)
    if image_of(target) != first.pre:
        raise OSError(errno.EIO, "the file does not hold what it held before the change", str(target))
    return True


__all__ = [
    "ABSENT",
    "WINDOW_LEDGER",
    "FileImage",
    "WrittenFile",
    "file_digest",
    "image_of",
    "load_writes",
    "place_file",
    "record_writes",
    "restore_file",
]
