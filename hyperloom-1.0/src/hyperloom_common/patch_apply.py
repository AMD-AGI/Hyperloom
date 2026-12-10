# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What applying a patch to a tree would change, computed in scratch: the tree is read and never written.

The files a patch names are copied out of the tree, the patch is applied to the copies, and whatever then differs
between the copies before and after is the change, each file with both images. A patch says how many leading
components of its paths lie above the tree only by applying at that level, so the levels of ``STRIP_LEVELS`` are
tried in order and the first that applies is the patch's.

``git apply`` is the strict reading: exact context, at any line offset. It runs on the copies as outside any
repository, so no repository's config, index or attributes decide what it does. GNU ``patch`` is the fuzzy one, for
a tree no repository tracks, where a patch written against another version of a file has nothing to be merged from.

Two refusals are the tree's and so belong to a level: a path that is, or lies beyond, a symbolic link, and a path
that holds something other than a file. The others are the patch's own.
"""

from __future__ import annotations

import errno
import os
import re
import shutil
import stat
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath

from hyperloom_common.git_safety import scratch_git
from hyperloom_common.unified_diff import named_paths

#: The numbers of leading path components a patch may carry above the tree, in the order they are tried.
STRIP_LEVELS: tuple[int, ...] = (1, 0, 2, 3, 4, 5, 6, 7, 8)

_PRE, _POST = "pre", "post"
_DEV_NULL = "/dev/null"
_GIT_DIR = ".git"
_PATCH_TIMEOUT_SEC = 120.0
#: How bytes that are no UTF-8 pass through text unchanged.
_KEEP_BYTES = "surrogateescape"
_GIT_HEADER = re.compile(r"(?m)^diff --git ")
_OLD_SIDE = re.compile(r"(?m)^--- ")
#: A header line that makes its path a symbolic link or a nested repository's commit.
_LINK_ENTRY = re.compile(
    r"(?m)^(?:(?:new file|deleted file|old|new) mode|index [0-9a-f]+\.\.[0-9a-f]+) (?:120000|160000)\r?$"
)
_ZERO_OLD_BLOB = re.compile(r"index 0+\.\.")


class Refusal(str, Enum):
    """Why a patch gave no change."""

    UNREADABLE = "unreadable"
    ESCAPES_TREE = "escapes_tree"
    UNSUPPORTED = "unsupported"
    DOES_NOT_APPLY = "does_not_apply"


@dataclass(frozen=True)
class Refused:
    """A patch that gave no change. ``detail`` is for the patch's author: the path refused, or what the tool said at
    each of ``tried_levels``, one ``-p<level>:`` entry each."""

    reason: Refusal
    detail: str
    tried_levels: tuple[int, ...] = ()


@dataclass(frozen=True)
class ChangedFile:
    """One file a patch changes: its path below the tree, and its two images in scratch. ``pre`` is ``None`` for a
    file the patch creates and ``post`` for one it removes."""

    path: str
    pre: Path | None
    post: Path | None


@dataclass(frozen=True)
class Change:
    """What a patch changes in a tree when read at ``level``: every file whose bytes or executable bit it changes."""

    level: int
    files: tuple[ChangedFile, ...]


class _NotAtThisLevel(Exception):
    """The patch does not apply to the tree at one strip level; the message says why."""


def compute_change(tree: Path, text: str, scratch: Path) -> Change | Refused:
    """What ``git apply`` of the patch ``text`` would change in ``tree``: exact context, any line offset.

    ``scratch`` is a directory of this call's own, empty or not there yet; the images of the change stay in it. A
    patch read from a file is decoded with ``surrogateescape`` and without newline translation, so the bytes git is
    given are the file's. A file the patch rewrites keeps its permissions but for the executable bit, where the patch
    changes it.

    Raises:
        GitUnavailable: Git could not be started, or did not answer in time.
        OSError: The tree could not be read, or scratch written.
    """
    return _compute(tree, text, scratch, _git_apply)


def compute_fuzzy(tree: Path, text: str, scratch: Path) -> Change | Refused:
    """What GNU ``patch`` of ``text`` would change in ``tree``, at its default fuzz: for a tree without a repository,
    whose patch may have been written against another version of a file. ``scratch`` as for :func:`compute_change`.

    Raises:
        OSError: ``patch`` could not be run or did not answer in time, the tree could not be read, or scratch written.
    """
    return _compute(tree, _without_placeholder_index_lines(text), scratch, _gnu_patch)


def already_applied(tree: Path, text: str, scratch: Path) -> bool:
    """Whether ``tree`` already holds everything the patch ``text`` adds: it reverses with exact context, at any line
    offset, as :func:`compute_change` applies. ``scratch`` as for :func:`compute_change`.

    Undoing a deletion creates the file, which succeeds wherever the stripped path is absent, so a level counts only
    when some file the patch names is there at it; a deletion already carried out leaves none, and then every level
    counts.

    Raises:
        GitUnavailable: Git could not be started, or did not answer in time.
        OSError: The tree could not be read, or scratch written.
    """
    names = _vetted_names(text)
    if isinstance(names, Refused):
        return False
    scratch = Path(os.path.abspath(scratch))
    patch_file = _patch_file(scratch, text)
    anchored = tuple(level for level in STRIP_LEVELS if any(_anchors(tree, name, level) for name in names))
    for level in anchored or STRIP_LEVELS:
        held = scratch / f"p{level}" / _PRE
        try:
            _stage(tree, names, level, held)
        except _NotAtThisLevel:
            continue
        if scratch_git(held, "apply", "-R", f"-p{level}", "--check", str(patch_file)).returncode == 0:
            return True
    return False


def named_files(tree: Path, text: str) -> tuple[str, ...]:
    """The files of ``tree`` the patch ``text`` names, as paths below it, read at the first strip level at which it
    names one that is there. None when it names none at any level, as a patch that only creates files does, or when
    it is one no level makes safe to apply. The tree is not read beyond asking what is there."""
    names = _vetted_names(text)
    if isinstance(names, Refused):
        return ()
    for level in STRIP_LEVELS:
        found = dict.fromkeys(_stripped(name, level).as_posix() for name in names if _anchors(tree, name, level))
        if found:
            return tuple(found)
    return ()


def stage_named_files(tree: Path, text: str, level: int, into: Path) -> Refused | None:
    """Copy each file of ``tree`` the patch ``text`` names when read at ``level`` to the same path under ``into``, a
    directory that is not there yet. The refusal, when the patch is one no level makes safe to apply or a path it
    names at this one is, or lies beyond, something other than a file of the tree's own.

    Raises:
        OSError: The tree could not be read, or ``into`` written.
    """
    names = _vetted_names(text)
    if isinstance(names, Refused):
        return names
    try:
        _stage(tree, names, level, Path(os.path.abspath(into)))
    except _NotAtThisLevel as why:
        return Refused(Refusal.DOES_NOT_APPLY, f"-p{level}: {why}", (level,))
    return None


def _compute(tree: Path, text: str, scratch: Path, apply: Callable[[Path, Path, int], None]) -> Change | Refused:
    names = _vetted_names(text)
    if isinstance(names, Refused):
        return names
    scratch = Path(os.path.abspath(scratch))
    patch_file = _patch_file(scratch, text)
    said: list[str] = []
    for level in STRIP_LEVELS:
        work = scratch / f"p{level}"
        try:
            _stage(tree, names, level, work / _PRE)
            shutil.copytree(work / _PRE, work / _POST)
            apply(work / _POST, patch_file, level)
            return Change(level, _changed(tree, work))
        except _NotAtThisLevel as why:
            said.append(f"-p{level}: {why}")
            shutil.rmtree(work)
    return Refused(Refusal.DOES_NOT_APPLY, "\n".join(said), STRIP_LEVELS)


def _vetted_names(text: str) -> tuple[str, ...] | Refused:
    """The header paths of ``text``, still prefixed, or the refusal of a patch no level could make safe to apply.

    Text before the first file header is skipped as git skips it: the message of a mailed patch, an ``Index:`` line.
    """
    first = _GIT_HEADER.search(text) or _OLD_SIDE.search(text)
    try:
        names = named_paths(text[first.start() :] if first else text)
    except ValueError as unreadable:
        return Refused(Refusal.UNREADABLE, str(unreadable))
    if _LINK_ENTRY.search(text):
        return Refused(Refusal.UNSUPPORTED, "the patch makes or changes a symbolic link or a nested repository")
    for name in names:
        parts = PurePosixPath(name).parts
        if name.startswith("/") or ".." in parts:
            return Refused(Refusal.ESCAPES_TREE, name)
        if any(part.lower() == _GIT_DIR for part in parts):
            return Refused(Refusal.UNSUPPORTED, f"{name} lies in a repository's own directory")
    return tuple(names)


def _patch_file(scratch: Path, text: str) -> Path:
    """``text`` as a file in ``scratch``, ending in a newline: git reads a last line without one as a corrupt patch."""
    scratch.mkdir(parents=True, exist_ok=True)
    patch_file = scratch / "patch.diff"
    patch_file.write_bytes((text if text.endswith("\n") else text + "\n").encode("utf-8", _KEEP_BYTES))
    return patch_file


def _stripped(name: str, level: int) -> PurePosixPath:
    """``name`` without its ``level`` leading components, keeping at least the last one, as GNU ``patch`` strips; git
    refuses a level that leaves nothing, so what is staged for it there is never read."""
    parts = PurePosixPath(name).parts
    return PurePosixPath(*parts[min(level, len(parts) - 1) :])


def _anchors(tree: Path, name: str, level: int) -> bool:
    """Whether ``name`` read at ``level`` is an entry of ``tree``. A bare file name left by a deep strip matches any
    tree that has a file of that name, so it anchors nothing."""
    path = _stripped(name, level)
    return (level <= 1 or len(path.parts) > 1) and os.path.lexists(tree / path)


def _holds_file(tree: Path, path: PurePosixPath) -> bool:
    """Whether ``tree`` holds a file at ``path``.

    Raises:
        _NotAtThisLevel: The way to ``path`` leads through something that is no directory of the tree's own, or what
            is there is not a regular file.
    """
    here = tree
    for part in path.parts[:-1]:
        here /= part
        try:
            mode = os.lstat(here).st_mode
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(mode):
            kind = "a symbolic link" if stat.S_ISLNK(mode) else "no directory"
            raise _NotAtThisLevel(f"{path}: {here.relative_to(tree)} is {kind}")
    try:
        mode = os.lstat(tree / path).st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise _NotAtThisLevel(f"{path}: {'a symbolic link' if stat.S_ISLNK(mode) else 'not a regular file'}")
    return True


def _stage(tree: Path, names: Sequence[str], level: int, into: Path) -> None:
    """Copy each file of ``tree`` that ``names`` name at ``level`` to the same path under ``into``."""
    into.mkdir(parents=True)
    for path in dict.fromkeys(_stripped(name, level) for name in names):
        if _holds_file(tree, path):
            (into / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tree / path, into / path)


def _git_apply(directory: Path, patch_file: Path, level: int) -> None:
    done = scratch_git(directory, "apply", f"-p{level}", "--whitespace=nowarn", str(patch_file))
    if done.returncode != 0:
        raise _NotAtThisLevel(done.stderr.strip())


def _gnu_patch(directory: Path, patch_file: Path, level: int) -> None:
    # The rejects go beside the copies, and no ``.orig`` is kept: only what the patch changes may differ in them.
    rejects = directory.parent / "rejects"
    argv = ["patch", f"-p{level}", f"--reject-file={rejects}", "--no-backup-if-mismatch", "-i", str(patch_file)]
    try:
        done = subprocess.run(
            argv,
            cwd=directory,
            env={**os.environ, "LC_ALL": "C"},
            # ``patch`` asks ("Assume -R? [n]") about a hunk that is already there, and would wait for the answer.
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors=_KEEP_BYTES,
            timeout=_PATCH_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired as late:
        raise OSError(errno.ETIMEDOUT, f"patch timed out after {late.timeout:g} s", str(directory)) from late
    if done.returncode != 0:
        said = done.stderr.strip() or done.stdout.strip()
        # The scratch the reject file lies in is gone once the refusal is read, so the hunks travel with it.
        if rejects.is_file():
            said += "\nrejected hunks:\n" + rejects.read_text(encoding="utf-8", errors=_KEEP_BYTES).strip()
        raise _NotAtThisLevel(said)


def _files_below(root: Path) -> dict[str, Path]:
    return {
        (Path(here) / name).relative_to(root).as_posix(): Path(here) / name
        for here, _dirs, names in os.walk(root)
        for name in names
    }


def _executable(path: Path) -> bool:
    return bool(path.stat().st_mode & stat.S_IXUSR)


def _changed(tree: Path, work: Path) -> tuple[ChangedFile, ...]:
    """The files that differ between the two images under ``work``, found by walking both, so a file the tool wrote
    counts whether or not the headers were read to name it.

    Raises:
        _NotAtThisLevel: The tool created a file where ``tree`` holds something.
    """
    before, after = _files_below(work / _PRE), _files_below(work / _POST)
    files: list[ChangedFile] = []
    for path in sorted(before.keys() | after.keys()):
        pre, post = before.get(path), after.get(path)
        if pre is None:
            if _holds_file(tree, PurePosixPath(path)):
                raise _NotAtThisLevel(f"{path}: already exists in the tree")
        elif post is not None:
            if _executable(pre) == _executable(post) and pre.read_bytes() == post.read_bytes():
                continue
            post.chmod(_mode_after(pre, executable=_executable(post)))
        files.append(ChangedFile(path, pre, post))
    return tuple(files)


def _mode_after(pre: Path, *, executable: bool) -> int:
    """The permissions of a file the tool rewrote: the ones it had, executable by whoever reads it or by no one where
    the patch changed that. The tool itself writes a new file under the umask."""
    mode = stat.S_IMODE(pre.stat().st_mode)
    if executable == _executable(pre):
        return mode
    readable = mode & (stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return mode | readable >> 2 if executable else mode & ~(stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _without_placeholder_index_lines(text: str) -> str:
    """``text`` without the ``index 000..`` line of each section that changes a file its ``---`` line names: GNU
    ``patch`` believes the all-zero old blob and treats the file that is there as one to create."""
    lines = text.split("\n")
    return "\n".join(
        line
        for at, line in enumerate(lines)
        if not (_ZERO_OLD_BLOB.match(line) and _old_side_after(lines, at) not in (None, _DEV_NULL))
    )


def _old_side_after(lines: Sequence[str], at: int) -> str | None:
    """The ``---`` path of the section whose header holds ``lines[at]``; ``None`` when the header has none."""
    for line in lines[at + 1 :]:
        if line.startswith("--- "):
            return line[4:].strip().split("\t")[0]
        if line.startswith(("diff --git ", "@@")):
            return None
    return None


__all__ = [
    "STRIP_LEVELS",
    "Change",
    "ChangedFile",
    "Refusal",
    "Refused",
    "already_applied",
    "compute_change",
    "compute_fuzzy",
    "named_files",
    "stage_named_files",
]
