# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The change window: the one way a change is written to a live tree, and the one way it is taken back.

A window is a directory under the session, ``runtime/change_windows/<id>/``, holding a record of its phase, a ledger
and a copy of every file as it was. A write is computed in scratch first; the window then records, per file, what the
file holds and what it will hold, checkpoints the batch, and only then writes. Undoing a window restores each file to
the first image recorded for it and removes what the window created: nothing else in the tree is read or written, and
no repository is asked to reset, clean or reverse anything.

A window ends ``accepted`` (the change stays) or ``restored``. Until then it is open, and every open window can be
settled from its directory alone, by a process that never saw it opened: :func:`open_windows` lists them and
:func:`reopen_window` gives one back. A window reopened that way first asks, per root a patch landed in, whether the
tree is still the one it wrote; a tree that was replaced underneath is left alone and reported.

On a checkout a kept change is also a commit of exactly the window's files. The record names the commit before HEAD
moves, so an undo takes it back by compare-and-swap whichever side of the move a kill fell on.

A checkout's uncommitted work can be set aside first, so that what is measured is its HEAD plus the change. It is set
aside as writes of the window like any other, so an undo gives it back as it restores everything else, and accepting
the window gives it back on top of the kept change.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

from hyperloom.inference_optimizer.session.session_paths import change_windows_dir, fs_safe_id
from hyperloom_common.git_safety import scratch_git
from hyperloom_common.io import JsonFormat, WriteOptions, atomic_write_json
from hyperloom_common.patch_apply import (
    Change,
    ChangedFile,
    Refusal,
    Refused,
    already_applied,
    compute_change,
    compute_fuzzy,
)

from .checkout import (
    Checkout,
    PreparedCommit,
    advance_head,
    checkout_of,
    prepare_commit,
    uncommit,
    uncommitted_change,
)
from .ledger import FileImage, WrittenFile, image_of, load_writes, place_file, record_writes, restore_file

log = logging.getLogger(__name__)

_RECORD = "record.json"
_SCRATCH = "scratch"
_SET_ASIDE_DIR = "set_aside"
_RECORD_VERSION = 3
_DURABLE = WriteOptions(fsync=True, fsync_dir=True)

LANDED_STRICT = "strict"
LANDED_FUZZY = "fuzzy"
INSTALLED = "installed"
FOUND = "found"
SET_ASIDE = "set_aside"
GIVEN_BACK = "given_back"


class Phase(str, Enum):
    """Where a window stands. ``OPEN`` and ``COMMITTING`` still owe the tree a decision."""

    OPEN = "open"
    COMMITTING = "committing"
    ACCEPTED = "accepted"
    RESTORED = "restored"


@dataclass(frozen=True)
class HeadMove:
    """A commit a window made: the checkout's top, the commit HEAD named before, the commit holding the change, the
    files in it, and what the checkout's index held for them before (see :class:`PreparedCommit`)."""

    top: str
    head_before: str
    commit: str
    files: tuple[str, ...]
    index_before: tuple[str, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HeadMove:
        return cls(**{**data, "files": tuple(data["files"]), "index_before": tuple(data["index_before"])})


@dataclass(frozen=True)
class ChangeRecord:
    """What ``record.json`` of a window holds."""

    id: str
    owner: str
    phase: Phase
    commits: tuple[HeadMove, ...] = ()
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"version": _RECORD_VERSION, **asdict(self), "phase": self.phase.value}

    @classmethod
    def from_dict(cls, data: Any) -> ChangeRecord:
        """The record ``data`` was written from.

        Raises:
            ValueError: ``data`` is not a record this build wrote.
        """
        try:
            if data["version"] != _RECORD_VERSION:
                raise ValueError(f"change window record of version {data['version']!r}")
            return cls(
                id=str(data["id"]),
                owner=str(data["owner"]),
                phase=Phase(data["phase"]),
                commits=tuple(HeadMove.from_dict(move) for move in data["commits"]),
                message=str(data["message"]),
            )
        except (KeyError, TypeError) as wrong:
            raise ValueError(f"not a change window record: {wrong}") from wrong


@dataclass(frozen=True)
class Written:
    """Files a window wrote in one batch, and how their content was arrived at."""

    files: tuple[WrittenFile, ...]
    how: str


@dataclass(frozen=True)
class Present:
    """The tree already held everything the patch adds; nothing was written."""


@dataclass(frozen=True)
class Committed:
    """The commit holding a window's files in one checkout: empty when HEAD already held them all. ``left_out`` are
    the files that stay in the tree uncommitted because git would not take them."""

    commit: str
    left_out: tuple[str, ...] = ()


@dataclass(frozen=True)
class Undone:
    """A window taken back. ``restored`` are the files that had to be written or removed; ``untouched`` the roots
    whose files all held what they held before the window; ``replaced`` the roots found to be another tree than the
    one the window wrote, which were left as they are; ``kept_aside`` the files of uncommitted work that were set
    aside in such a tree and not written into the one that replaced it: their copies stay in the window's directory."""

    restored: tuple[str, ...] = ()
    untouched: tuple[str, ...] = ()
    replaced: tuple[str, ...] = ()
    kept_aside: tuple[str, ...] = ()


@dataclass(frozen=True)
class Unsettled:
    """A window that could not be taken back and stays open: the files or checkouts still owed, and why."""

    paths: tuple[str, ...]
    errors: tuple[str, ...]


def _read_record(directory: Path) -> ChangeRecord:
    return ChangeRecord.from_dict(json.loads((directory / _RECORD).read_text(encoding="utf-8")))


def open_window(session_dir: Path, owner: str, name: str) -> ChangeWindow:
    """Open a window for one change ``owner`` makes, ``name`` saying which.

    Raises:
        OSError: The record could not be made durable. No window exists and no tree was touched.
    """
    window_id = f"{fs_safe_id(owner)}-{fs_safe_id(name)}-{uuid.uuid4().hex[:8]}"
    window = ChangeWindow(change_windows_dir(session_dir) / window_id, ChangeRecord(window_id, owner, Phase.OPEN), [])
    window.directory.mkdir(parents=True)
    window._persist(window.record)
    return window


def reopen_window(session_dir: Path, window_id: str) -> ChangeWindow:
    """The window ``window_id`` as its directory records it, to be settled by a process that did not open it.

    Raises:
        OSError: The window's directory cannot be read.
        ValueError: The record or the ledger is not one this build wrote.
    """
    directory = change_windows_dir(session_dir) / window_id
    return ChangeWindow(directory, _read_record(directory), load_writes(directory), reopened=True)


def window_record(session_dir: Path, window_id: str) -> ChangeRecord:
    """What the window ``window_id`` records of itself.

    Raises:
        OSError: The record cannot be read.
        ValueError: The record is not one this build wrote.
    """
    return _read_record(change_windows_dir(session_dir) / window_id)


def open_windows(session_dir: Path) -> tuple[ChangeRecord, ...]:
    """The record of every window of the session that still owes its tree a decision.

    A directory without a record is one :func:`open_window` was cut short in, before anything could be written.

    Raises:
        OSError: A record cannot be read.
        ValueError: A record is not one this build wrote.
    """
    root = change_windows_dir(session_dir)
    if not root.is_dir():
        return ()
    records = [_read_record(directory) for directory in sorted(root.iterdir()) if (directory / _RECORD).is_file()]
    return tuple(record for record in records if record.phase in (Phase.OPEN, Phase.COMMITTING))


@dataclass(frozen=True)
class _Landing:
    """How the files of one batch were arrived at: the fields every ledger row of the batch shares."""

    how: str
    patch: str = ""
    level: int = 0
    label: str = ""


@dataclass(frozen=True)
class _RootRestore:
    """What putting files back came to: the files that had to be written or removed, and each file that could not be
    restored with the reason."""

    restored: list[str]
    failed: dict[str, str]


def _is_candidate(write: WrittenFile) -> bool:
    """Whether ``write`` is part of the change itself, not of setting uncommitted work aside or giving it back."""
    return write.landing not in (SET_ASIDE, GIVEN_BACK)


def _is_link(image: Path | None) -> bool:
    return image is not None and image.is_symlink()


def _parents(path: str) -> list[Path]:
    """The directories on the way to ``path``, innermost first, the root itself left out."""
    return list(Path(path).parents)[:-1]


def _made_dirs(root: Path, path: str) -> tuple[str, ...]:
    """The directories below ``root`` on the way to ``path`` that are not there yet, outermost first. One a file
    stands in the place of is not there: the batch that writes ``path`` removes that file first."""
    missing: list[str] = []
    for parent in reversed(_parents(path)):
        if not (root / parent).is_dir():
            missing.append(parent.as_posix())
    return tuple(missing)


def _refuse_links(root: Path, path: str) -> None:
    """Refuse a path that is, or lies beyond, a symbolic link: writing it would write outside ``root``."""
    for part in (path, *(parent.as_posix() for parent in _parents(path))):
        if (root / part).is_symlink():
            raise OSError(errno.ELOOP, "is, or lies beyond, a symbolic link", str(root / path))


def _remove_emptied_dirs(root: Path, path: str) -> None:
    """Remove the directories a removal of ``path`` left empty, as applying a patch removes them."""
    for parent in _parents(path):
        if any((root / parent).iterdir()):
            return
        (root / parent).rmdir()


class ChangeWindow:
    """One change to live trees, from its first write to the decision to keep it or take it back."""

    def __init__(
        self, directory: Path, record: ChangeRecord, writes: list[WrittenFile], *, reopened: bool = False
    ) -> None:
        self.directory = directory
        self._record = record
        self._writes = writes
        self._reopened = reopened

    @property
    def record(self) -> ChangeRecord:
        return self._record

    @property
    def id(self) -> str:
        return self._record.id

    def _persist(self, record: ChangeRecord) -> None:
        atomic_write_json(
            self.directory / _RECORD, record.to_dict(), fmt=JsonFormat(trailing_newline=True), options=_DURABLE
        )
        self._record = record

    def _scratch(self) -> Path:
        """A directory of one computation's own, not there yet, removed when the window is settled. One a kill left
        behind is never met again: no two computations share a name, in this process or a later one."""
        return self.directory / _SCRATCH / f"{len(self._writes):04d}-{uuid.uuid4().hex[:8]}"

    def _temp(self, target: Path) -> Path:
        """The one name a file on its way to ``target`` has, so an undo can remove a write a kill cut short."""
        return target.with_name(f".{target.name}.{self.id}.tmp")

    def set_aside_uncommitted(self, checkout: Checkout, exclude: Sequence[Path] = ()) -> Written:
        """Make every file of ``checkout`` that differs from its HEAD hold what HEAD holds, and remove each file HEAD
        does not have, so that the tree is that commit until the change lands. Staged and unstaged edits, deletions
        and untracked files are set aside; ignored files, nested repositories and anything at or below a path of
        ``exclude`` stay, and so does a symbolic link, which a window does not write. The index is not written.

        Undoing the window gives every file back as it was; accepting it gives them back on top of the kept change.
        A window sets aside once.

        Raises:
            GitUnavailable: Git could not be started, or did not answer in time.
            OSError: Git could not say, or the files could not be recorded or written. Files written before the
                failure are in the ledger, so an undo gives them back.
        """
        top = Path(os.path.realpath(checkout.top))
        kept = [
            inside.relative_to(top).as_posix()
            for inside in (Path(os.path.realpath(path)) for path in exclude)
            if inside.is_relative_to(top)
        ]
        files = uncommitted_change(checkout, self.directory / _SET_ASIDE_DIR, kept)
        links = [file.path for file in files if _is_link(file.pre) or _is_link(file.post)]
        if links:
            log.warning("change window %s: symbolic links left as they stand: %s", self.id, ", ".join(links))
        regular = [file for file in files if file.path not in links]
        return self._write(Path(os.path.abspath(checkout.top)), regular, _Landing(SET_ASIDE))

    def land(self, tree: Path, text: str, label: str) -> Written | Present | Refused:
        """Apply the patch ``text`` to ``tree``: with exact context, at the first strip level that applies; a patch
        the tree already holds writes nothing; on a tree no checkout tracks, where a patch written against another
        version of a file has nothing to be merged from, a patch that does not apply exactly is tried with fuzz.

        A refusal writes nothing. ``label`` names the landing in the ledger.

        Raises:
            GitUnavailable: Git could not be started, or did not answer in time.
            OSError: The tree could not be read, or the change could not be recorded or written. Files written before
                the failure are in the ledger, so an undo takes them back.
        """
        scratch = self._scratch()
        change, how = compute_change(tree, text, scratch / "strict"), LANDED_STRICT
        if isinstance(change, Refused):
            if change.reason is not Refusal.DOES_NOT_APPLY:
                return change
            if already_applied(tree, text, scratch / "present"):
                return Present()
            if checkout_of(tree) is not None:
                return change
            fuzzy, how = compute_fuzzy(tree, text, scratch / "fuzzy"), LANDED_FUZZY
            if isinstance(fuzzy, Refused):
                return replace(fuzzy, detail=f"git apply:\n{change.detail}\npatch:\n{fuzzy.detail}")
            change = fuzzy
        if not change.files:
            return Present()
        return self.place(tree, change, how, text, label)

    def place(self, root: Path, change: Change, how: str, text: str, label: str) -> Written:
        """Write ``change``, computed from the patch ``text`` against ``root`` as it stands, into ``root``; ``how``
        says how its content was arrived at.

        Raises:
            OSError: A file changed since the change was computed, or the change could not be recorded: nothing was
                written. Or a file could not be written: the files before it are, and the ledger holds them all.
        """
        patch = f"patches/{len(self._writes):04d}.patch"
        (self.directory / patch).parent.mkdir(exist_ok=True)
        (self.directory / patch).write_bytes(text.encode("utf-8", "surrogateescape"))
        return self._write(Path(os.path.abspath(root)), change.files, _Landing(how, patch, change.level, label))

    def install(self, source: Path, target: Path, root: Path) -> Written:
        """Make ``target``, a path below ``root``, hold the file ``source`` whole: an artifact no patch describes.

        Raises:
            OSError: ``target`` is, or lies beyond, a symbolic link or is no regular file, or the write could not be
                recorded: nothing was written. Or the file could not be written.
        """
        root, target = Path(os.path.abspath(root)), Path(os.path.abspath(target))
        path = target.relative_to(root).as_posix()
        _refuse_links(root, path)
        if image_of(target) == image_of(source):
            return Written((), INSTALLED)
        file = ChangedFile(path, target if target.exists() else None, source)
        return self._write(root, (file,), _Landing(INSTALLED, label=source.name))

    def claim(self, root: Path, paths: Sequence[str], label: str) -> Written:
        """Count the files ``paths`` of ``root``, which already hold what the change needs of them, as files of the
        change: a commit of the window holds them as they stand. Nothing is written, and undoing the window puts each
        back to what it holds now.

        Raises:
            OSError: A path is no regular file, or the files could not be recorded.
        """
        root = Path(os.path.abspath(root))
        files = [ChangedFile(path, root / path, root / path) for path in paths]
        return Written(tuple(self._enter(root, files, _Landing(FOUND, label=label))), FOUND)

    def _write(self, root: Path, files: Sequence[ChangedFile], landing: _Landing) -> Written:
        """Record the batch, checkpoint it, then write it: the removals first, so that a file gives way to a directory
        the batch puts files in."""
        rows = self._enter(root, files, landing)
        batch = list(zip(rows, files, strict=True))
        for row, file in batch:
            if file.post is None:
                row.target.unlink()
                _remove_emptied_dirs(root, row.path)
        for row, file in batch:
            if file.post is not None:
                place_file(file.post, row.target, self._temp(row.target))
        return Written(tuple(rows), landing.how)

    def _enter(self, root: Path, files: Sequence[ChangedFile], landing: _Landing) -> list[WrittenFile]:
        """Put the batch in the ledger, with a copy of each file as it stands, and checkpoint it."""
        (self.directory / "pre").mkdir(exist_ok=True)
        rows: list[WrittenFile] = []
        for file in files:
            target = root / file.path
            standing = image_of(target)
            if standing.sha256 != (image_of(file.pre) if file.pre else FileImage()).sha256:
                raise OSError(errno.EBUSY, "changed while the change to it was computed", str(target))
            copy = ""
            if standing.sha256:
                copy = f"pre/{len(self._writes) + len(rows):04d}"
                shutil.copy2(target, self.directory / copy)
            rows.append(
                WrittenFile(
                    root=str(root),
                    path=file.path,
                    pre=standing,
                    post=image_of(file.post) if file.post else FileImage(),
                    pre_copy=copy,
                    landing=landing.how,
                    patch=landing.patch,
                    level=landing.level,
                    label=landing.label,
                    made_dirs=_made_dirs(root, file.path) if file.post else (),
                )
            )
        record_writes(self.directory, rows)
        self._writes.extend(rows)
        return rows

    def written(self, root: Path | None = None) -> tuple[WrittenFile, ...]:
        """The files the change wrote, in ``root`` or everywhere, one entry each: what the file held before the
        change and what the change last made it hold. Uncommitted work set aside is no part of the change."""
        wanted = None if root is None else os.path.realpath(root)
        by_target: dict[Path, WrittenFile] = {}
        for write in filter(_is_candidate, self._writes):
            if wanted in (None, os.path.realpath(write.root)):
                first = by_target.get(write.target, write)
                by_target[write.target] = replace(write, pre=first.pre, pre_copy=first.pre_copy)
        return tuple(by_target.values())

    def commit(self, checkout: Checkout, message: str) -> Committed:
        """Commit the window's files that lie in ``checkout``, as the tree holds them, on top of ``checkout.head``:
        exactly those files, whatever else the index or the tree holds.

        Raises:
            OSError: Git refused a step, HEAD no longer names ``checkout.head``, or the record could not be made
                durable. HEAD and the index are as found; the window is still to be undone or accepted.
        """
        top = Path(os.path.realpath(checkout.top))
        files = [
            (Path(os.path.realpath(write.target.parent)) / write.target.name).relative_to(top).as_posix()
            for write in self.written()
            if Path(os.path.realpath(write.root)).is_relative_to(top)
        ]
        prepared = prepare_commit(checkout, files, message)
        if not prepared.commit:
            return Committed("", prepared.left_out)
        move = HeadMove(str(checkout.top), checkout.head, prepared.commit, prepared.files, prepared.index_before)
        self._persist(
            replace(self._record, phase=Phase.COMMITTING, commits=(*self._record.commits, move), message=message)
        )
        advance_head(checkout, prepared)
        return Committed(prepared.commit, prepared.left_out)

    def accept(self) -> None:
        """Keep the change: uncommitted work that was set aside goes back on top of it, and the window owes its trees
        nothing more. A set-aside file the change did not write is put back as it was; one the change also wrote is
        merged with what the change made of it.

        Raises:
            OSError: A set-aside file does not merge with the kept change (the message names it and the copy of it
                the window keeps), a file could not be written, or the record could not be made durable. The window
                is still open, and undoing it gives every file back.
        """
        by_target: dict[Path, list[WrittenFile]] = {}
        for write in self._writes:
            by_target.setdefault(write.target, []).append(write)
        owed = [
            writes
            for writes in by_target.values()
            if writes[0].landing == SET_ASIDE and writes[-1].landing != GIVEN_BACK
        ]
        untouched = [writes[0] for writes in owed if not any(map(_is_candidate, writes))]
        put_back = self._put_back(untouched, untouched)
        if put_back.failed:
            failures = "; ".join(f"{path}: {why}" for path, why in put_back.failed.items())
            raise OSError(errno.EIO, f"uncommitted work could not be given back: {failures}")
        conflicts: list[str] = []
        for writes in owed:
            if any(map(_is_candidate, writes)) and not self._merge_back(writes[0]):
                kept = self.directory / writes[0].pre_copy if writes[0].pre_copy else "a removal"
                conflicts.append(f"{writes[0].target} (the uncommitted work on it is kept as {kept})")
        if conflicts:
            raise OSError(errno.EBUSY, "uncommitted work does not merge with the kept change: " + "; ".join(conflicts))
        self._persist(replace(self._record, phase=Phase.ACCEPTED))
        shutil.rmtree(self.directory / _SCRATCH, ignore_errors=True)

    def _merge_back(self, aside: WrittenFile) -> bool:
        """Merge the file ``aside`` set aside with what the change made of it, into the tree. Whether they merged: a
        file one side removed, or created where the other created one, and lines both sides changed do not."""
        target = aside.target
        if image_of(target) == aside.pre:
            return True
        base = self.directory / _SET_ASIDE_DIR / "post" / aside.path
        if not (aside.pre.sha256 and aside.post.sha256 and target.is_file()):
            return False
        work = self._scratch()
        work.mkdir(parents=True)
        merged = work / "merged"
        shutil.copy2(target, merged)
        # Git rewrites the first file in place, byte for byte: output read through a pipe is decoded as text.
        done = scratch_git(work, "merge-file", merged.name, str(base), str(self.directory / aside.pre_copy))
        if done.returncode != 0:
            return False
        if aside.pre.mode != aside.post.mode:
            merged.chmod(aside.pre.mode or 0)
        self._write(Path(aside.root), (ChangedFile(aside.path, target, merged),), _Landing(GIVEN_BACK))
        return True

    def undo(self) -> Undone | Unsettled:
        """Take the change back: every commit the window made, then every file to what it held before the window.

        A file is restored whatever it holds now, so one the system itself rewrote after the window wrote it goes
        back too, and to the first image of it whichever root it was written through. Undoing again, or after a kill
        part of the way, finishes what is left.
        """
        try:
            self._take_back_commits()
        except OSError as error:
            return Unsettled(tuple(move.top for move in self._record.commits), (str(error),))
        by_root: dict[str, dict[Path, list[WrittenFile]]] = {}
        first: dict[Path, WrittenFile] = {}
        for write in self._writes:
            by_root.setdefault(write.root, {}).setdefault(write.target, []).append(write)
            first.setdefault(write.target, write)
        restored: list[str] = []
        untouched: list[str] = []
        kept_aside: list[str] = []
        failed: dict[str, str] = {}
        try:
            replaced = [root for root, targets in by_root.items() if self._reopened and self._replaced(root, targets)]
        except OSError as error:
            return Unsettled(tuple(by_root), (str(error),))
        for root, targets in by_root.items():
            if root in replaced or self._only_set_aside_around(root, targets, replaced):
                kept_aside += [str(target) for target in targets if first[target].landing == SET_ASIDE]
                continue
            every = [write for writes in targets.values() for write in writes]
            outcome = self._put_back([first[target] for target in reversed(targets)], every)
            restored += outcome.restored
            failed.update(outcome.failed)
            if not outcome.restored:
                untouched.append(root)
        if failed:
            return Unsettled(tuple(failed), tuple(f"{path}: {why}" for path, why in failed.items()))
        try:
            self._persist(replace(self._record, phase=Phase.RESTORED))
        except OSError as error:
            return Unsettled((str(self.directory / _RECORD),), (str(error),))
        shutil.rmtree(self.directory / _SCRATCH, ignore_errors=True)
        return Undone(tuple(restored), tuple(untouched), tuple(replaced), tuple(dict.fromkeys(kept_aside)))

    @staticmethod
    def _only_set_aside_around(root: str, targets: dict[Path, list[WrittenFile]], replaced: Sequence[str]) -> bool:
        """Whether ``root`` holds nothing of the window's but work set aside, around a tree that was replaced: the
        checkout's top, when the change landed in a directory below it."""
        if any(write.landing != SET_ASIDE for writes in targets.values() for write in writes):
            return False
        return any(Path(below).is_relative_to(root) for below in replaced)

    def _put_back(self, firsts: Sequence[WrittenFile], writes: Sequence[WrittenFile]) -> _RootRestore:
        """Restore each file to the image its row in ``firsts`` holds of it, and remove the directories made for
        ``writes``. The files the window created go first and the directories next, so that a file which gave way to
        a directory comes back in its place."""
        outcome = _RootRestore([], {})
        self._restore_files([first for first in firsts if not first.pre.sha256], outcome)
        made = {Path(write.root) / made for write in writes for made in write.made_dirs}
        for directory in sorted(made, key=lambda made: len(made.parts), reverse=True):
            try:
                directory.rmdir()
            except OSError:  # not empty, or already gone: nothing of the window's is left in it
                continue
        self._restore_files([first for first in firsts if first.pre.sha256], outcome)
        return outcome

    def _restore_files(self, firsts: Sequence[WrittenFile], outcome: _RootRestore) -> None:
        for first in firsts:
            try:
                if restore_file(first, self.directory, self._temp(first.target)):
                    outcome.restored.append(str(first.target))
            except OSError as error:
                outcome.failed[str(first.target)] = str(error)

    def _take_back_commits(self) -> None:
        """Move HEAD of every checkout the window committed in back to the commit it found there.

        Raises:
            OSError: A checkout is gone, HEAD names neither the window's commit nor the one before it, or git refused.
        """
        for move in reversed(self._record.commits):
            checkout = checkout_of(move.top)
            if checkout is None:
                raise OSError(errno.ENOENT, "no longer a checkout with a commit", move.top)
            if checkout.head not in (move.commit, move.head_before):
                detail = f"HEAD is {checkout.head}, neither the kept commit {move.commit} nor {move.head_before}"
                raise OSError(errno.EBUSY, detail, move.top)
            uncommit(
                checkout, PreparedCommit(move.commit, move.files, index_before=move.index_before), move.head_before
            )

    def _replaced(self, root: str, targets: dict[Path, list[WrittenFile]]) -> bool:
        """Whether ``root`` is another tree than the one this window's patches landed in: no file holds what the
        change made it hold, at least one holds no image the window recorded for it, and no patch the window landed
        there reverses. A root that only had files installed is never judged: those are restored wherever they are.
        Work set aside is no evidence the tree is the window's: the commit it was set aside to is what a replacement
        would hold too. Nor is a file the window found as it needed it, which it never wrote. A file an undo cut short
        already gave back holds an image the window recorded, so the tree it is in is not taken for another.

        Raises:
            OSError: Git gave no answer, or a patch of the window or its scratch cannot be read or written.
        """
        judged = {
            target: [write for write in writes if write.landing not in (SET_ASIDE, FOUND)]
            for target, writes in targets.items()
        }
        judged = {target: writes for target, writes in judged.items() if writes}
        patches = {(write.patch, write.label) for writes in judged.values() for write in writes if write.patch}
        if not patches:
            return False
        recorded: dict[Path, set[FileImage]] = {}
        for write in self._writes:
            recorded.setdefault(write.target, set()).update((write.pre, write.post))
        strangers = 0
        for target, writes in judged.items():
            try:
                standing = image_of(target)
            except OSError:
                strangers += 1
                continue
            if any(standing == write.post for write in writes):
                return False
            strangers += standing not in recorded[target]
        if not strangers:
            return False
        for patch, _label in sorted(patches):
            text = (self.directory / patch).read_bytes().decode("utf-8", "surrogateescape")
            if already_applied(Path(root), text, self._scratch()):
                return False
        log.warning("change window %s: %s is not the tree the change was written to; left as it is", self.id, root)
        return True


__all__ = [
    "FOUND",
    "GIVEN_BACK",
    "INSTALLED",
    "LANDED_FUZZY",
    "LANDED_STRICT",
    "ChangeRecord",
    "ChangeWindow",
    "Committed",
    "HeadMove",
    "Phase",
    "Present",
    "SET_ASIDE",
    "Undone",
    "Unsettled",
    "Written",
    "open_window",
    "open_windows",
    "reopen_window",
    "window_record",
]
