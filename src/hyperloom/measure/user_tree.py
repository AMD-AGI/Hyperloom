# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session's snapshot of an operator's checkout or Loom model package.

A session of the operator's own script takes the checkout it names once, as it starts (:func:`take_snapshot`), and
reads it nowhere else afterwards: the compile, the specialists' source base and every test read the snapshot, which
:data:`USER_TREE_ENV` names in the session's process, and a resumed session loads the one it took. The checkout must
be the top of a git checkout with a remote whose tracked files are as its ``HEAD`` has them, inside its submodules
too; the snapshot is pinned to that remote, without its userinfo, and that commit.

The snapshot holds every file git tracks there, submodules included, and the untracked build outputs a run of the
tree needs beside them (*carried*): each file the component's layout refuses (a compiled extension) and each Python
file (a generated ``_version.py``), outside build directories (``build``, ``dist``, ``*.egg-info``, ``__pycache__``)
and virtual environments. A file the layout refuses and every carried one is *linked* where the snapshot is laid out;
every other file is *copied*, writable by its owner (:meth:`UserTree.copy_file`), while every file of the snapshot is
read-only. Its manifest names each file's hash, and the manifest's own hash names the snapshot.

A Loom package (:func:`~hyperloom.measure.loom_package.take_loom_snapshot`) needs no git checkout. The snapshot holds
its sources and tokenizer but links each parameter to its resolved file. The manifest pins each file and its digest.
Timestamps are a shortcut for verifying unchanged files, not part of the pin. The package URI and the digest of the
file inventory stand in for a git remote and commit in the recipe.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath

from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.common.url_userinfo import split_url_userinfo
from hyperloom_common.fs_utils import VENV_MARKER, file_sha256, path_aliases
from hyperloom_common.git_safety import git_argv, git_env

__all__ = [
    "CARRIED_CAP_BYTES",
    "GIT_TIMEOUT_SECONDS",
    "GitRead",
    "SnapshotWriter",
    "USER_TREE_DIR",
    "USER_TREE_ENV",
    "UserTree",
    "UserTreeError",
    "check_checkout_top",
    "load_snapshot",
    "relocate",
    "remote_url",
    "session_tree",
    "stage_snapshot",
    "take_snapshot",
]

#: The snapshot directory of the session this process runs, set by the session as it starts.
USER_TREE_ENV = "HYPERLOOM_USER_TREE"
#: Where below the session's toolbox directory the snapshot is kept.
USER_TREE_DIR = "user-tree"
#: The most the carried build outputs may hold; a checkout with more is refused, naming where they lie.
CARRIED_CAP_BYTES = 8 << 30
#: How long one read-only git command may take before the checkout counts as unreadable.
GIT_TIMEOUT_SECONDS = 60.0
DEFAULT_REMOTE = "origin"
#: Runs ``git -C root args`` and answers its standard output: each reader of a checkout runs git its own way.
GitRead = Callable[..., str]
_TREE = "tree"
_MANIFEST = "manifest.json"
_WRITABLE = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
#: Untracked directories whose files are a build's intermediates or packaging, never what a run of the tree imports.
_BUILD_DIRS = frozenset({"build", "dist", "__pycache__"})
_EGG_INFO = ".egg-info"
_LARGEST_SHOWN = 3
_MIB = 1 << 20
#: Every file below a repository git does not track, ignored or not.
_UNTRACKED = ("ls-files", "-z", "--others")


class UserTreeError(RuntimeError):
    """The operator's checkout cannot be read or snapshotted, or a session's snapshot cannot be loaded."""


@dataclass(frozen=True)
class UserTree:
    """A session's snapshot at ``directory``, taken from ``origin`` and pinned by ``repo_url`` and ``ref``;
    ``sha256`` names it. ``copied`` and ``linked`` are its files, by path in the source tree (see the module)."""

    directory: Path
    origin: Path
    repo_url: str
    ref: str
    sha256: str
    copied: tuple[str, ...]
    linked: tuple[str, ...]

    @property
    def path(self) -> Path:
        """Where the snapshot's files lie, at their paths in the checkout."""
        return self.directory / _TREE

    def moves_to(self, copy: Path) -> dict[Path, Path]:
        """Where a path below the checkout or below the snapshot lies in ``copy`` of it (:func:`relocate`)."""
        return {self.origin: copy, self.path: copy}

    def copy_file(self, path: str, destination: Path) -> None:
        """Copy the snapshot's file ``path`` to ``destination``, writable by its owner, a link as a link."""
        shutil.copy2(self.path / path, destination, follow_symlinks=False)
        if not destination.is_symlink():
            destination.chmod(stat.S_IMODE(destination.stat().st_mode) | stat.S_IWUSR)

    def strays(self, envs: Mapping[str, str]) -> list[str]:
        """``NAME=path`` for each path ``envs`` name below the checkout that the snapshot does not hold (an untracked
        file it does not carry): a test, which runs a copy of the snapshot, would find nothing there."""
        moved = relocate(envs, {self.origin: self.path})
        return [
            f"{name}={original}"
            for name, value in moved.items()
            for original, element in zip(envs[name].split(os.pathsep), value.split(os.pathsep))
            if element != original and not os.path.lexists(element)
        ]


def check_checkout_top(checkout: Path, git: GitRead) -> None:
    """Refuse ``checkout`` (:class:`UserTreeError`) when it is not the top of a checkout ``git`` can read, so a session
    never roots on an enclosing repository by accident."""

    top = Path(git(checkout, "rev-parse", "--show-toplevel").strip())
    if top.resolve() != checkout.resolve():
        raise UserTreeError(f"{checkout} is not the top of its git checkout {top}")


def remote_url(root: Path, git: GitRead) -> str:
    """The URL of ``root``'s remote, ``origin`` when it has one, else its first, without its userinfo, as ``git``
    reads it; raises :class:`UserTreeError` when it has no remote."""

    remotes = git(root, "remote").split()
    if not remotes:
        raise UserTreeError(f"{root} has no git remote to pin the framework to")
    remote = DEFAULT_REMOTE if DEFAULT_REMOTE in remotes else remotes[0]
    return split_url_userinfo(git(root, "remote", "get-url", remote).strip()).url


def take_snapshot(checkout: Path, directory: Path, layout: ComponentLayoutSpec) -> UserTree:
    """Snapshot ``checkout`` into ``directory``, which must not exist, carrying and linking by ``layout``'s ``refuse``
    patterns (see the module). Raises :class:`UserTreeError` when the checkout is refused. Blocks: it copies the tree."""

    check_checkout_top(checkout, _git)
    root = checkout.resolve()
    repo_url, ref = remote_url(root, _git), _git(root, "rev-parse", "HEAD").strip()
    changed = _git(root, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=untracked").strip()
    if changed:
        raise UserTreeError(
            f"the checkout {root} has changes to tracked files ({changed.splitlines()[0]} ...); a session measures what "
            "its HEAD holds: commit or stash them"
        )
    tracked = _listed(_git(root, "ls-files", "-z", "--recurse-submodules"))
    carried = _carried(root, _untracked(root), layout)
    linked = {path for path in tracked if layout.refused_by(path)} | set(carried)
    with stage_snapshot(root, directory, repo_url, ref) as writer:
        for path in sorted({*tracked, *carried}):
            writer.copy(path, linked=path in linked)
    return load_snapshot(directory)


@dataclass
class SnapshotWriter:
    """Build one snapshot in the staging area of :func:`stage_snapshot`, recording the inventory as files are laid."""

    root: Path
    tree: Path
    _files: list[dict[str, object]] = field(default_factory=list, init=False)
    _verified: dict[str, list[int]] = field(default_factory=dict, init=False)

    def copy(self, path: str, *, linked: bool) -> None:
        """Store a read-only copy, linked into each branch if ``linked``, copied there otherwise."""
        source, target = self.root / path, self.tree / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target, follow_symlinks=False)
        if source.is_symlink():
            digest = hashlib.sha256(os.fsencode(os.readlink(source))).hexdigest()
        else:
            target.chmod(stat.S_IMODE(target.stat().st_mode) & ~_WRITABLE)
            digest = file_sha256(target)
        self._files.append({"path": path, "sha256": digest, "linked": linked})

    def link_external(self, path: str) -> None:
        """Pin one immutable external file and share it with every branch without copying it."""
        archive = _ExternalFile.read(self.root / path)
        self._verified[path] = archive.timestamps
        link = self.tree / path
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(archive.target)
        self._files.append({"path": path, "external": archive.identity, "sha256": archive.digest(), "linked": True})

    def write_manifest(self, repo_url: str, ref: str | None) -> None:
        """Seal the inventory, using its digest as the recipe pin in the absence of a git commit."""
        if ref is None:
            ref = hashlib.sha256(_canonical(self._files)).hexdigest()
        manifest = {"origin": str(self.root), "repo_url": repo_url, "ref": ref, "files": self._files}
        if self._verified:
            manifest["verified"] = self._verified
        (self.tree.parent / _MANIFEST).write_bytes(_canonical(manifest))


@contextmanager
def stage_snapshot(root: Path, directory: Path, repo_url: str, ref: str | None = None) -> Iterator[SnapshotWriter]:
    """Publish a complete tree and manifest together, never a partial copy."""
    scratch = directory.parent / f".{directory.name}.{uuid.uuid4().hex}"
    try:
        writer = SnapshotWriter(root, scratch / _TREE)
        yield writer
        writer.write_manifest(repo_url, ref)
        os.rename(scratch, directory)
    except OSError as exc:
        raise UserTreeError(f"the checkout {root} cannot be snapshotted into {directory}: {exc}") from exc
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


@dataclass(frozen=True)
class _ExternalFile:
    """One observation of the shared file. Device numbers may differ across mounts of shared storage."""

    target: Path
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def read(cls, path: Path) -> _ExternalFile:
        target = Path(os.path.realpath(path, strict=True))
        info = target.stat()
        return cls(target, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    @property
    def identity(self) -> dict[str, object]:
        return {"target": str(self.target), "inode": self.inode, "size": self.size}

    @property
    def timestamps(self) -> list[int]:
        return [self.mtime_ns, self.ctime_ns]

    @lru_cache
    def digest(self) -> str:
        """Hash once per observed state, including after a chmod or a rewrite that restored mtime."""
        digest = file_sha256(self.target)
        if self.read(self.target) != self:
            raise UserTreeError(f"external file changed while hashing: {self.target}")
        return digest


def load_snapshot(directory: Path) -> UserTree:
    """The snapshot taken into ``directory``; raises :class:`UserTreeError` when none was."""

    try:
        data = (directory / _MANIFEST).read_bytes()
        manifest = json.loads(data)
        files = manifest["files"]
        verified = manifest.pop("verified", {})
        for entry in files:
            if "external" not in entry:
                continue
            path = entry["path"]
            archive = _ExternalFile.read(directory / _TREE / path)
            if archive.identity != entry["external"] or (
                archive.timestamps != verified[path] and archive.digest() != entry["sha256"]
            ):
                raise UserTreeError(f"external file changed since the snapshot: {path}")
        return UserTree(
            directory=directory,
            origin=Path(manifest["origin"]),
            repo_url=manifest["repo_url"],
            ref=manifest["ref"],
            sha256=hashlib.sha256(_canonical(manifest) if verified else data).hexdigest(),
            copied=tuple(entry["path"] for entry in files if not entry["linked"]),
            linked=tuple(entry["path"] for entry in files if entry["linked"]),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise UserTreeError(f"{directory} holds no snapshot of a checkout: {exc}") from exc


def session_tree(environ: Mapping[str, str] = os.environ) -> UserTree:
    """The snapshot :data:`USER_TREE_ENV` names in ``environ``; raises :class:`UserTreeError` when it names none."""

    named = environ.get(USER_TREE_ENV, "").strip()
    if not named:
        raise UserTreeError(f"{USER_TREE_ENV} names no snapshot of the operator's checkout")
    return load_snapshot(Path(named))


def relocate(envs: Mapping[str, str], roots: Mapping[Path, Path]) -> dict[str, str]:
    """``envs`` with every value, and every ``os.pathsep`` element of one, that is a root of ``roots`` or lies below
    one, by its name or by the path it resolves to, moved to the same place below the root it maps to; every other
    value as it is."""

    aliased = {alias: new for old, new in roots.items() for alias in path_aliases(old)}
    ordered = sorted(aliased.items(), key=lambda item: len(item[0].parts), reverse=True)
    return {
        name: os.pathsep.join(_moved(element, ordered) for element in value.split(os.pathsep))
        for name, value in envs.items()
    }


def _moved(element: str, roots: Sequence[tuple[Path, Path]]) -> str:
    if not os.path.isabs(element):
        return element
    for path in path_aliases(element):
        for old, new in roots:
            if path.is_relative_to(old):
                return str(new / path.relative_to(old))
    return element


def _untracked(root: Path) -> list[str]:
    """Every file below ``root`` git does not track, ignored or not, in its submodules too: ``ls-files`` lists those
    of one repository only, and a repository nested in it as its directory, which is left out."""

    found = _listed(_git(root, *_UNTRACKED))
    listed = _git(root, "submodule", "foreach", "--recursive", "--quiet", 'printf "%s\\0" "$displaypath"')
    for submodule in _listed(listed):
        found += [f"{submodule}/{path}" for path in _listed(_git(root / submodule, *_UNTRACKED))]
    return [path for path in found if not path.endswith("/")]


def _carried(root: Path, untracked: Sequence[str], layout: ComponentLayoutSpec) -> list[str]:
    """The untracked files a snapshot carries (see the module); raises :class:`UserTreeError` when they hold more than
    :data:`CARRIED_CAP_BYTES`, naming the directories that hold the most."""

    venvs = [PurePosixPath(path).parent for path in untracked if PurePosixPath(path).name == VENV_MARKER]
    carried = []
    for path in untracked:
        upstream = PurePosixPath(path)
        inside = upstream.parts[:-1]
        if _BUILD_DIRS.intersection(inside) or any(part.endswith(_EGG_INFO) for part in inside):
            continue
        if any(venv in upstream.parents for venv in venvs):
            continue
        if upstream.suffix == ".py" or layout.refused_by(path):
            carried.append(path)
    try:
        sizes = Counter({path: (root / path).lstat().st_size for path in carried})
    except OSError as exc:
        raise UserTreeError(f"the untracked build outputs of {root} cannot be read: {exc}") from exc
    total = sum(sizes.values())
    if total > CARRIED_CAP_BYTES:
        by_dir: Counter[str] = Counter()
        for path, size in sizes.items():
            by_dir[str(PurePosixPath(path).parent)] += size
        largest = ", ".join(f"{name} ({size // _MIB} MiB)" for name, size in by_dir.most_common(_LARGEST_SHOWN))
        raise UserTreeError(
            f"the untracked build outputs of {root} hold {total // _MIB} MiB, more than the {CARRIED_CAP_BYTES // _MIB} MiB "
            f"a session carries; the most lie in {largest}: remove what a run does not need, or move it outside the "
            "checkout"
        )
    return carried


def _canonical(document: object) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()


def _listed(output: str) -> list[str]:
    return [entry for entry in output.split("\0") if entry]


def _git(root: Path, *args: str) -> str:
    """The standard output of ``git -C root args`` as the app runs git (:func:`~hyperloom_common.git_safety.git_argv`):
    no program the checkout's config names runs, and no operator's config is read; any account's checkout is read.
    Blocks."""

    command = git_argv("-c", "safe.directory=*", "-C", str(root), *args)
    try:
        completed = subprocess.run(
            command, env=git_env(), capture_output=True, text=True, check=True, timeout=GIT_TIMEOUT_SECONDS
        )
    except subprocess.CalledProcessError as exc:
        raise UserTreeError(f"git {' '.join(args)} in {root} failed: {exc.stderr.strip()}") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UserTreeError(f"git {' '.join(args)} in {root} failed: {exc}") from exc
    return completed.stdout
