# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What only a checkout gives a change: its uncommitted work, its blobs, and a commit of exactly the kept files.

A checkout is the repository that tracks a tree and has a commit. A repository that merely encloses the tree, one
without a commit and a ``.git`` file naming a directory that is gone are none: such a tree is a plain one, and nothing
here reads or writes a repository for it.

Every path given to or returned by a function here is relative to the checkout's top, as git names it;
:meth:`Checkout.paths` turns the paths of the tree the checkout was found for into those.

A commit is built in an index of its own, read from the commit it extends, so what the checkout's index holds for
other paths is neither committed nor needed clean, and HEAD moves by compare-and-swap. Git runs as
:func:`hyperloom_common.git_safety.checkout_git` runs it: no hook, filter or signing program starts.
"""

from __future__ import annotations

import errno
import logging
import os
import posixpath
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hyperloom.inference_optimizer.framework_paths import framework_apply_tree
from hyperloom_common.git_safety import checkout_git
from hyperloom_common.patch_apply import ChangedFile

log = logging.getLogger(__name__)

_GIT_DIR = ".git"
_GITLINK_MODE = "160000"
_INDEX_FILE = "GIT_INDEX_FILE"
_UPDATE_INDEX = "update-index"
_UPDATE_REF = "update-ref"
_HEAD = "HEAD"
_REV_PARSE = "rev-parse"
_NO_RENAMES = "--no-renames"
_NUL = "\0"
_PRE, _POST = "pre", "post"
_BATCH = 256  # paths per command: at PATH_MAX each, 1 MiB, inside the kernel's 2 MiB for arguments
_IDENTITY = {
    "GIT_AUTHOR_NAME": "Hyperloom",
    "GIT_AUTHOR_EMAIL": "hyperloom@local",
    "GIT_COMMITTER_NAME": "Hyperloom",
    "GIT_COMMITTER_EMAIL": "hyperloom@local",
}
#: Every path with uncommitted work, one entry each: an untracked directory is listed file by file, a rename as a
#: removal and a creation, and a nested repository is not looked into.
_STATUS = ("status", "--porcelain=v1", "-z", _NO_RENAMES, "--untracked-files=all", "--ignore-submodules=dirty")
_REALIZED_DIFF = (
    "diff",
    _NO_RENAMES,
    "--no-ext-diff",
    "--no-textconv",
    "--binary",
    "--src-prefix=a/",
    "--dst-prefix=b/",
)


@dataclass(frozen=True)
class Checkout:
    """The repository that tracks a tree: its top, the commit HEAD named when it was asked, and where the tree lies
    below the top (empty at the top itself)."""

    top: Path
    head: str
    below: str = ""

    def paths(self, tree_paths: Iterable[str]) -> list[str]:
        """``tree_paths``, relative to the tree this checkout was found for, as the checkout names them."""
        return list(dict.fromkeys(posixpath.normpath(posixpath.join(self.below, path)) for path in tree_paths))


@dataclass(frozen=True)
class KeptCommit:
    """The outcome of committing kept files. ``commit`` is empty when HEAD already held them all; ``left_out`` are the
    files that stay in the tree uncommitted because git would not take them."""

    commit: str
    left_out: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreparedCommit:
    """A commit of kept files that exists as an object and that HEAD does not name yet. ``commit`` is empty when HEAD
    already held ``files``; ``left_out`` as for :class:`KeptCommit`; ``subject`` is the first line of its message;
    ``index_before`` is what the checkout's index held for ``files`` when the commit was built, one
    ``<mode> <object> <stage>\t<path>`` entry each: none for a path it did not hold, several for an unmerged one."""

    commit: str
    files: tuple[str, ...]
    left_out: tuple[str, ...] = ()
    subject: str = ""
    index_before: tuple[str, ...] = ()


def checkout_of(tree: Path | str) -> Checkout | None:
    """The checkout that tracks ``tree``, or ``None`` for a plain tree.

    Raises:
        GitUnavailable: Git could not be started, or did not answer in time.
        OSError: The repository's config cannot be neutralized.
    """
    applied = framework_apply_tree(str(tree))
    if applied is None or not applied.checkout:
        return None
    head = checkout_git(applied.root, _REV_PARSE, "--verify", "--quiet", "HEAD^{commit}")
    if head.returncode != 0:
        return None
    below = applied.tree.resolve().relative_to(applied.root.resolve()).as_posix()
    return Checkout(applied.root, head.stdout.strip(), "" if below == "." else below)


def _git(checkout: Checkout, *args: str, env: Mapping[str, str] | None = None, stdin: str | None = None) -> str:
    """The output of ``git <args>`` in ``checkout``, paths taken literally.

    Raises:
        OSError: Git did not succeed; the message is what it said.
    """
    done = checkout_git(checkout.top, "--literal-pathspecs", *args, env=env, stdin=stdin)
    if done.returncode != 0:
        said = done.stderr.strip() or f"exit status {done.returncode}"
        raise OSError(errno.EIO, f"git {args[0]}: {said}", str(checkout.top))
    return done.stdout


def _batches(paths: Sequence[str]) -> Iterator[Sequence[str]]:
    for start in range(0, len(paths), _BATCH):
        yield paths[start : start + _BATCH]


def _status_paths(checkout: Checkout, files: Sequence[str] | None = None) -> list[str]:
    """The paths ``git status`` reports, in the whole checkout or among ``files``."""
    if files is None:
        listed = _git(checkout, *_STATUS)
    else:
        listed = "".join(_git(checkout, *_STATUS, "--", *batch) for batch in _batches(files))
    return [entry[3:] for entry in listed.split(_NUL) if entry]


def dirty_paths(checkout: Checkout, files: Sequence[str]) -> tuple[str, ...]:
    """Those of ``files`` that hold uncommitted work: a tracked file that differs from HEAD in the index or in the
    tree, and an untracked file that is there. A file inside a nested repository is reported as that repository.

    Raises:
        OSError: Git could not say.
    """
    return tuple(sorted(set(_status_paths(checkout, list(files)))))


def _under(path: str, roots: Sequence[str]) -> bool:
    return any(path == root or path.startswith(root.rstrip("/") + "/") for root in roots)


def _head_modes(checkout: Checkout, paths: Sequence[str], env: Mapping[str, str]) -> dict[str, str]:
    """The mode of each of ``paths`` the index of ``env`` holds."""
    modes: dict[str, str] = {}
    for batch in _batches(paths):
        for entry in _git(checkout, "ls-files", "--stage", "-z", "--", *batch, env=env).split(_NUL):
            if entry:
                meta, _, path = entry.partition("\t")
                modes[path] = meta.split(" ", 1)[0]
    return modes


def _same_file(one: Path, other: Path) -> bool:
    if one.is_symlink() or other.is_symlink():
        return one.is_symlink() and other.is_symlink() and os.readlink(one) == os.readlink(other)
    executable = [bool(path.stat().st_mode & 0o100) for path in (one, other)]
    return executable[0] == executable[1] and one.read_bytes() == other.read_bytes()


def uncommitted_change(checkout: Checkout, scratch: Path, exclude: Sequence[str] = ()) -> tuple[ChangedFile, ...]:
    """The change that sets the checkout's uncommitted work aside: each file that differs from HEAD's, with the file
    as it stands as ``pre`` and HEAD's, written as a checkout writes it, as ``post`` (``None`` where HEAD has none).

    Staged and unstaged edits, deletions and untracked files count; ignored files, nested repositories, submodules and
    anything at or below a path of ``exclude`` do not. A symbolic link is copied as one. ``scratch`` is a directory of
    this call's own, empty or not there yet; the images stay in it. The tree and the index are not written.

    Raises:
        OSError: Git could not say, the tree could not be read, or scratch written.
    """
    pre_root, post_root = scratch / _PRE, scratch / _POST
    for root in (pre_root, post_root):
        root.mkdir(parents=True)
    # A file removed from the index alone is listed twice: as deleted and as untracked.
    listed = dict.fromkeys(_status_paths(checkout))
    paths = sorted(path for path in listed if not path.endswith("/") and not _under(path, exclude))
    env = {_INDEX_FILE: str(scratch / "index")}
    _git(checkout, "read-tree", checkout.head, env=env)
    modes = _head_modes(checkout, paths, env)
    at_head = [path for path in paths if path in modes and modes[path] != _GITLINK_MODE]
    for batch in _batches(at_head):
        _git(checkout, "checkout-index", f"--prefix={post_root}{os.sep}", "--", *batch, env=env)
    files: list[ChangedFile] = []
    for path in paths:
        standing = checkout.top / path
        if modes.get(path) == _GITLINK_MODE or (standing.is_dir() and not standing.is_symlink()):
            continue
        pre = post = None
        if os.path.lexists(standing):
            pre = pre_root / path
            pre.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(standing, pre, follow_symlinks=False)
        if path in modes:
            post = post_root / path
        if (pre is None) != (post is None) or (pre is not None and post is not None and not _same_file(pre, post)):
            files.append(ChangedFile(path, pre, post))
    return tuple(files)


def read_blob(checkout: Checkout, oid: str) -> bytes | None:
    """The bytes of the blob ``oid`` (full or abbreviated), or ``None`` when the repository holds no such blob.

    Raises:
        GitUnavailable: Git could not be started, or did not answer in time.
    """
    with tempfile.TemporaryDirectory(prefix="hyperloom-blob-") as scratch:
        # Git writes the blob to a file where it runs, byte for byte: output read through a pipe is decoded as text.
        done = checkout_git(checkout.top, "-C", scratch, "unpack-file", oid)
        if done.returncode != 0:
            return None
        return (Path(scratch) / done.stdout.strip()).read_bytes()


def _within_nested_repository(checkout: Checkout, path: str) -> bool:
    return any((checkout.top / parent / _GIT_DIR).exists() for parent in Path(path).parents if parent != Path("."))


def _left_out(checkout: Checkout, files: Sequence[str]) -> tuple[str, ...]:
    """Those of ``files`` git would not take: a directory, a file inside a nested repository, and an untracked file
    an ignore rule names."""
    not_files = [
        path
        for path in files
        if _within_nested_repository(checkout, path)
        or ((checkout.top / path).is_dir() and not (checkout.top / path).is_symlink())
    ]
    askable = [path for path in files if path not in not_files]
    ignored: list[str] = []
    for batch in _batches(askable):
        listed = _git(checkout, "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "--", *batch)
        ignored += [path for path in listed.split(_NUL) if path]
    return tuple(not_files + ignored)


def _stage(checkout: Checkout, files: Sequence[str], env: Mapping[str, str] | None = None) -> None:
    """Make the index of ``env`` (the checkout's own without one) hold each of ``files`` as the tree does: its
    content, its mode, or nothing where the file is gone."""
    for batch in _batches(files):
        _git(checkout, _UPDATE_INDEX, "--add", "--remove", "--", *batch, env=env)


def prepare_commit(checkout: Checkout, files: Iterable[str], message: str) -> PreparedCommit:
    """Build the commit of ``files`` as the tree holds them, a removed file as removed, on top of ``checkout.head``,
    without moving HEAD or writing the index. A file git would not take is left out, logged and named in the result;
    when nothing is left that differs from ``checkout.head`` there is no commit.

    Raises:
        OSError: Git refused a step.
    """
    named = list(dict.fromkeys(files))
    left_out = _left_out(checkout, named)
    if left_out:
        log.warning("%s: kept but not committed, git does not take: %s", checkout.top, ", ".join(left_out))
    taken = tuple(path for path in named if path not in left_out)
    with tempfile.TemporaryDirectory(prefix="hyperloom-index-") as scratch:
        env = {_INDEX_FILE: str(Path(scratch) / "index"), **_IDENTITY}
        _git(checkout, "read-tree", checkout.head, env=env)
        _stage(checkout, taken, env)
        tree = _git(checkout, "write-tree", env=env).strip()
        if tree == _git(checkout, _REV_PARSE, f"{checkout.head}^{{tree}}").strip():
            return PreparedCommit("", taken, left_out)
        commit = _git(checkout, "commit-tree", tree, "-p", checkout.head, "-m", message, env=env).strip()
    index_before = tuple(
        entry
        for batch in _batches(taken)
        for entry in _git(checkout, "ls-files", "--stage", "-z", "--", *batch).split(_NUL)
        if entry
    )
    return PreparedCommit(commit, taken, left_out, message.splitlines()[0] if message else "", index_before)


def advance_head(checkout: Checkout, prepared: PreparedCommit) -> None:
    """Make HEAD name the commit ``prepared`` holds, built on ``checkout.head``, and the index hold its files as
    committed.

    Raises:
        OSError: HEAD no longer names ``checkout.head``, or git refused a step. HEAD and the index are then as found.
    """
    _git(checkout, _UPDATE_REF, "-m", f"commit: {prepared.subject}", _HEAD, prepared.commit, checkout.head)
    try:
        _stage(checkout, prepared.files)
    except OSError:
        _git(checkout, _UPDATE_REF, _HEAD, checkout.head, prepared.commit)
        raise


def commit_paths(checkout: Checkout, files: Iterable[str], message: str) -> KeptCommit:
    """Commit ``files`` as the tree holds them, a removed file as removed, on top of ``checkout.head``.

    The commit's tree is that commit's plus exactly those files: whatever else the index or the tree holds is neither
    committed nor changed. Afterwards the index holds the committed files as committed. A file git would not take is
    left out, logged and named in the result; when nothing is left that differs from ``checkout.head``, no commit is
    made.

    Raises:
        OSError: Git refused a step, or HEAD no longer names ``checkout.head``. HEAD and the index are then as found.
    """
    prepared = prepare_commit(checkout, files, message)
    if prepared.commit:
        advance_head(checkout, prepared)
    return KeptCommit(prepared.commit, prepared.left_out)


def uncommit(checkout: Checkout, prepared: PreparedCommit, head_before: str) -> None:
    """Take the commit ``prepared`` holds, built on ``head_before``, back, whether or not HEAD reached it: HEAD names
    ``head_before`` and the index holds for the commit's files what it held when the commit was built, a staged edit
    and an unresolved merge included. The tree is not written. This can be run again after it was cut short.

    Raises:
        OSError: HEAD names neither commit, or git refused a step.
    """
    if _git(checkout, _REV_PARSE, _HEAD).strip() != head_before:
        _git(checkout, _UPDATE_REF, "-m", "hyperloom: undo a kept commit", _HEAD, head_before, prepared.commit)
    # An entry of mode 0 removes every stage of its path; the entries as they were are then put in again.
    emptied = [f"0 {'0' * len(head_before)}\t{path}" for path in prepared.files]
    records = "".join(entry + _NUL for entry in (*emptied, *prepared.index_before))
    _git(checkout, _UPDATE_INDEX, "-z", "--index-info", stdin=records)


def realized_diff(checkout: Checkout, commit: str, dest: Path) -> bool:
    """Write what ``commit`` changed against its parent to ``dest`` as one ``-p1`` patch, byte for byte, binary files
    included and a rename as a removal and a creation. Whether there was anything to write; ``dest`` is not left
    behind when there was not.

    Raises:
        OSError: Git could not render the diff, or ``dest`` could not be written.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    _git(checkout, *_REALIZED_DIFF, f"--output={dest.resolve()}", f"{commit}^", commit)
    if dest.stat().st_size:
        return True
    dest.unlink()
    return False


__all__ = [
    "Checkout",
    "KeptCommit",
    "PreparedCommit",
    "advance_head",
    "checkout_of",
    "commit_paths",
    "dirty_paths",
    "prepare_commit",
    "read_blob",
    "realized_diff",
    "uncommit",
    "uncommitted_change",
]
