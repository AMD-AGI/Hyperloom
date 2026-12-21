# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Rebuild the framework the candidate changed, next to the image's, and put it first on the import path.

The farm mirrors the installed package: a directory no entry touches is one symlink to the image's directory, a
directory an entry touches is real, its untouched files are symlinks, an ``upsert`` is a copied file and a ``delete`` is
absent. A directory the package itself writes into while the server runs is real too, whatever the entries touch,
so nothing a test's server writes reaches the image, where every later test on the node would load it. The image is
never written. Whether the rebuilt copy is what the server imports is then checked with the same
interpreter and the same path the server gets: a farm that exists but is not the first import location would measure
the image's framework and call it the candidate's.

A rebuilt aiter also has to be told where the image keeps the sources it imports ``csrc`` from and builds from, because
aiter looks for them around its own location, which is now the farm. ``aiter/jit/core.py`` puts that meta directory first
on ``sys.path`` of the server's process, and every worker the server spawns starts from that ``sys.path``; the image's own
meta directory of a develop install holds the image's ``aiter`` package, which then shadows the farm's in every worker. So
the farm mirrors the image's meta directory without its ``aiter`` and sets ``AITER_META_DIR`` to the mirror; a server that
inherits a meta directory holding an ``aiter`` package is refused. A patch to ``csrc`` or ``hsa`` is a root of its own
(``aiter_meta``): its patched files are laid over the same mirror, which aiter then builds its modules from.

A build that makes executables and no package (an ``executable`` root: a server built from a pinned checkout) is laid
as its outputs alone, each copied out of the store below ``<farm>/<root id>``, and the directories that hold them go
first on the server's ``PATH``, ahead of the ``PATH`` it would otherwise get, which is kept whole: nothing else on it,
ROCm's tools among them, is hidden, since those directories hold nothing but the build's executables. Whether the
server would run the farm's copy of each is checked by resolving its name on that ``PATH``. A test that does not rebuild
such a component runs its base build, which the toolbox laid where the runner reads it and names in
``HYPERLOOM_BASE_BINS``: the runner puts those directories ahead of its own ``PATH`` (:func:`prepend_base_bins`), the
one its image keeps.

A ``tree`` root (an operator's own checkout or model package) is laid as a private copy of the
session's snapshot (:mod:`~hyperloom.measure.user_tree`) at ``<farm>/<import name>``, its entries laid over it: every
file is copied, so a script may write into its tree, except the ones the snapshot links, which are links into it. It goes
on no import path (a script gets the farm's ``site`` for the runner's watch of what it reads); every server
variable that names the checkout or the snapshot, or a path below either, names the copy instead (:func:`place_farm`),
the baseline's too. For a serving framework the tree is the model package the round launches on.

Which copy each process of the server really imported is checked by the runner
(:mod:`~hyperloom.measure.runner.import_outcome`), which watches the imports from the farm's ``site`` directory.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from collections.abc import Callable, Iterable, Mapping, MutableMapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from hyperloom.common.aiter_layout import image_aiter_meta
from hyperloom.common.benchmark_config import BenchmarkPoint, is_agentx
from hyperloom.common.outside_facts import AITER_META_DIR_ENV, AITER_META_MARKER_DIR, AITER_META_WHEEL_DIR
from hyperloom.frameworks.framework_registry import serves_model_package
from hyperloom.measure.jit.key import AITER_PACKAGE
from hyperloom.measure.jit.native.laying import NativeLayError, SheetBuilds
from hyperloom.measure.jit.native.needs import EXECUTABLE_ROOT, RUNTIME_ROOT, TREE_ROOT
from hyperloom.measure.jit.native.record import BuildRecord
from hyperloom.measure.loom_package import check_loom_package
from hyperloom.measure.spec import EnvEntry, EnvRoot
from hyperloom.measure.user_tree import UserTree, relocate, session_tree
from hyperloom.rounds.agentx_point import apply_native_runtime
from hyperloom.rounds.runtime_environment import FRAMEWORK_PYTHON_ENV
from inference_suite.frameworks import Framework

__all__ = [
    "BASE_BINS_ENV",
    "BuiltRoot",
    "Farm",
    "FarmError",
    "FrameworkVersionMismatch",
    "NativeModule",
    "TreeCopy",
    "build_farm",
    "built_roots",
    "check_framework_versions",
    "inherited_environment",
    "lay_tree",
    "load_point",
    "locate_package",
    "patched_configs",
    "patches_aiter_sources",
    "place_farm",
    "prepend_base_bins",
    "prepend_pythonpath",
    "server_environment",
    "server_python",
    "verify_farm",
]

_FIND_SPEC = (
    "import importlib.util, sys\n"
    "spec = importlib.util.find_spec(sys.argv[1])\n"
    "print('\\n'.join(spec.submodule_search_locations or []) if spec else '')\n"
)
_PROBE_TIMEOUT_SEC = 120
_DEFAULT_PYTHON = "python3"
_UTF8 = "utf-8"
_CONFIGS_DIR = "configs"
_DELETE = "delete"
#: Prints the version of the distribution ``sys.argv[1]`` the interpreter has installed, or nothing when it has none.
_DIST_VERSION = (
    "import importlib.metadata as metadata, sys\n"
    "try:\n"
    "    print(metadata.version(sys.argv[1]))\n"
    "except metadata.PackageNotFoundError:\n"
    "    pass\n"
)
_IMPORT_FILE = "import importlib, sys\nprint(importlib.import_module(sys.argv[1]).__file__)\n"
_PATH = "PATH"
#: The directories of the base builds' executables, joined by ``os.pathsep``, that the runner puts ahead of its ``PATH``.
BASE_BINS_ENV = "HYPERLOOM_BASE_BINS"

#: How the farm lays a directory a package writes into at run time. ``linked``: real, its files links (a writer that
#: renames a new file over a name replaces the link, not the image's file). ``empty``: real and empty. ``linked_tree``:
#: real down to every level, its files links, and lock files left out (a lock is opened for writing). ``copied``: real
#: down to every level, its files copies (a writer that opens a file in place would write through a link).
_LINKED, _EMPTY, _LINKED_TREE, _COPIED = "linked", "empty", "linked_tree", "copied"
_WHOLE_TREE = frozenset({_LINKED_TREE, _COPIED})
_LOCK_SUFFIX = ".lock"
#: The roots :func:`build_farm` lays no package of: an executable root's outputs, and a tree (:func:`lay_tree`).
_LAID_ELSEWHERE = (EXECUTABLE_ROOT, TREE_ROOT)
#: The directories each package writes into while the server runs, by import name. aiter installs a module it built by
#: writing a temporary file in its JIT directory and renaming it over ``<module>.so`` (``atomic_copy`` of
#: ``aiter/jit/utils/jit_cache.py``), builds below ``jit/build``, keeps FlyDSL's kernel cache in ``jit/flydsl_cache``
#: (added by rename, guarded by ``<key>.lock`` files opened read-write) and, when a tuned table has duplicate rows,
#: rewrites the table in place below ``configs``.
_RUNTIME_WRITTEN: Mapping[str, Mapping[str, str]] = {
    AITER_PACKAGE: {"jit": _LINKED, "jit/build": _EMPTY, "jit/flydsl_cache": _LINKED_TREE, _CONFIGS_DIR: _COPIED},
}


class FarmError(Exception):
    """The environment cannot be rebuilt as the sheet describes, or the rebuilt one is not what is imported."""


class FrameworkVersionMismatch(FarmError):
    """A root's files were compiled against one version of its distribution, and the server's interpreter has another.

    The files of a root are whole files of the version the compile read (``EnvRoot.dist_version``). Laid over another
    version, they would mix two releases of the framework in one package: what the server then runs is neither the
    candidate's patch nor either release, so the test is refused before anything is laid. The candidate is not to blame
    and a fresh sandbox of the same image has the same version, so the runner reports it as
    ``framework_version_mismatch``, an infrastructure failure that is not retried.
    """


@dataclass(frozen=True)
class NativeModule:
    """A native module a build laid in the farm: its dotted name and the file the server must load it from."""

    name: str
    path: Path


@dataclass(frozen=True)
class TreeCopy:
    """A test's private copy, at ``path``, of the session's ``snapshot`` of the operator's checkout, the test's entries
    laid over it; ``patched`` when it has any. ``upserted`` are the paths, in the checkout, of the files an entry
    writes."""

    path: Path
    snapshot: UserTree
    framework: Framework
    patched: bool
    upserted: tuple[str, ...] = ()

    @property
    def is_model(self) -> bool:
        """A serving framework loads its tree as the model; a scriptable one runs code from it."""
        return serves_model_package(self.framework.value)


@dataclass(frozen=True)
class Farm:
    """The directory to put first on ``PYTHONPATH``, the packages rebuilt in it and, when aiter is one of them and the
    server inherits no meta directory of its own, the image's, which the server is told to read aiter's sources from.

    When the sheet patches aiter's ``csrc`` or ``hsa`` (``meta_patched``), ``aiter_meta`` is the farm's own copy of the
    meta directory instead, and the server must read that one. ``mirrored`` are the image's directories the farm mirrors
    (each package's, and the meta directory's where the farm lays one): its untouched files are links into them.

    ``executables`` are the executables the farm laid from the builds of its executable roots, and ``bin`` the
    directories that hold them, which go first on the server's ``PATH``. ``tree`` is the copy of the operator's
    checkout a ``tree`` root lays, which the server's variables are pointed at."""

    site: Path
    packages: tuple[str, ...]
    roots: tuple[EnvRoot, ...] = ()
    aiter_meta: Path | None = None
    meta_patched: bool = False
    native: tuple[NativeModule, ...] = ()
    mirrored: tuple[Path, ...] = ()
    executables: tuple[Path, ...] = ()
    bin: tuple[Path, ...] = ()
    tree: TreeCopy | None = None

    @property
    def imports(self) -> bool:
        """Whether the server imports anything from the farm's ``site``: a rebuilt package or a meta directory."""
        return bool(self.packages) or self.aiter_meta is not None

    @property
    def watched_tree(self) -> TreeCopy | None:
        """The tree whose Python reads prove the patch ran. A native model loader has no Python imports."""
        return self.tree if self.tree is not None and not self.tree.is_model else None


def locate_package(import_name: str, python: str, cwd: Path) -> Path:
    """Where ``python`` finds the package by default (``-I``: no ``PYTHONPATH``), looked up from a neutral directory."""
    try:
        done = subprocess.run(
            [python, "-I", "-c", _FIND_SPEC, import_name],
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SEC,
            cwd=cwd,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise FarmError(f"cannot ask {python} where {import_name} is: {exc}") from exc
    locations = [line for line in done.stdout.splitlines() if line.strip()]
    if done.returncode != 0 or not locations:
        raise FarmError(f"{python} cannot import {import_name}: {done.stderr.strip()[-300:]}")
    return Path(locations[0])


def installed_version(dist_name: str, python: str, cwd: Path) -> str:
    """The version of ``dist_name`` that ``python`` has installed (``-I``, as :func:`locate_package` looks), ``""`` when
    it has none."""
    try:
        done = subprocess.run(
            [python, "-I", "-c", _DIST_VERSION, dist_name],
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SEC,
            cwd=cwd,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise FarmError(f"cannot ask {python} which {dist_name} it has: {exc}") from exc
    if done.returncode != 0:
        raise FarmError(f"{python} cannot say which {dist_name} it has: {done.stderr.strip()[-300:]}")
    return done.stdout.strip()


def check_framework_versions(roots: Iterable[EnvRoot], *, python: str, cwd: Path) -> None:
    """Refuse ``roots`` when one that lays files was compiled against another version of its distribution than the one
    ``python`` has installed.

    A root lays files when it has entries or is a ``runtime`` root (which lays its build's outputs even with no entries).
    A root that lays nothing, or that names no version, or whose distribution ``python`` has no metadata for, is not
    compared: there is nothing to lay, or nothing to compare against. A ``tree`` root is no installed distribution; its
    version names the snapshot it was compiled on (:func:`build_farm` compares that).

    Raises:
        FrameworkVersionMismatch: The versions differ; the message names both.
    """
    seen: dict[str, str] = {}
    for root in roots:
        lays = root.entries or root.kind == RUNTIME_ROOT
        if root.kind == TREE_ROOT or not (lays and root.dist_name and root.dist_version):
            continue
        if root.dist_name not in seen:
            seen[root.dist_name] = installed_version(root.dist_name, python, cwd)
        installed = seen[root.dist_name]
        if installed and installed != root.dist_version:
            raise FrameworkVersionMismatch(
                f"{root.id}: its files were compiled against {root.dist_name} {root.dist_version}, but the server's "
                f"interpreter {python} has {root.dist_name} {installed}; laying them over it would mix two versions of "
                "the framework, so the test is not measured"
            )


def patches_aiter_sources(roots: Iterable[Any]) -> bool:
    """Whether ``roots`` change aiter's ``csrc`` or ``hsa`` (the root of its meta directory has an entry)."""
    return any(root.import_name == AITER_META_WHEEL_DIR and root.entries for root in roots)


def inherited_environment(
    environ: Mapping[str, str], process_env: Mapping[str, str], unset_envs: Iterable[str]
) -> dict[str, str]:
    """What a server's process inherits before its YAML's variables: the runner's environment with the test's own
    process variables over it, minus the ones the test unsets."""
    unset = set(unset_envs)
    return {name: value for name, value in {**environ, **process_env}.items() if name not in unset}


def _touched_directories(entries: Iterable[EnvEntry]) -> set[str]:
    return {
        "/".join(parts[:end]) for entry in entries for parts in [entry.path.split("/")] for end in range(len(parts))
    }


@dataclass(frozen=True)
class _Mirror:
    """What a mirror of ``base`` into ``target`` lays: ``touched`` directories are real, ``skip`` paths are absent, and
    a directory in ``written`` (relative path to how it is laid, :data:`_RUNTIME_WRITTEN`) is real whether or not an
    entry touches it."""

    base: Path
    target: Path
    touched: set[str]
    skip: set[str]
    written: Mapping[str, str] = field(default_factory=dict)


def _lay(mirror: _Mirror, relative: str, mode: str | None) -> None:
    """Symlink every file and untouched directory of ``base/relative`` into ``target/relative``, the directory laid as
    ``mode`` says (``None``: its files are links)."""
    source, destination = mirror.base / relative, mirror.target / relative
    destination.mkdir(parents=True, exist_ok=True)
    if mode == _EMPTY:
        return
    for child in sorted(source.iterdir()):
        child_rel = f"{relative}/{child.name}" if relative else child.name
        if child_rel in mirror.skip:
            continue
        if child.is_dir() and not child.is_symlink():
            inner = mirror.written.get(child_rel) or (mode if mode in _WHOLE_TREE else None)
            if inner is not None or child_rel in mirror.touched:
                _lay(mirror, child_rel, inner)
                continue
        _lay_file(child, destination / child.name, mode)


def _lay_file(source: Path, destination: Path, mode: str | None) -> None:
    """Lay one entry of a mirrored directory: a link to the image's, a copy of it, or nothing for a lock file."""
    if mode == _COPIED and source.is_file():
        shutil.copy2(source, destination)
    elif not (mode == _LINKED_TREE and source.name.endswith(_LOCK_SUFFIX)):
        destination.symlink_to(source)


def _write_upsert(entry: EnvEntry, destination: Path, read_blob: Callable[[str], bytes]) -> None:
    data = read_blob(entry.blob or "")
    if f"sha256:{hashlib.sha256(data).hexdigest()}" != entry.blob:
        raise FarmError(f"blob for {entry.path} does not hash to {entry.blob}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    destination.chmod(int(entry.mode or "0644", 8))


def _build_root(
    root: EnvRoot,
    base: Path,
    target: Path,
    read_blob: Callable[[str], bytes],
    *,
    left_out: frozenset[str] = frozenset(),
) -> None:
    """Mirror ``base`` into ``target`` with ``root``'s entries laid; ``left_out`` paths are absent (their directories
    real), for a build's outputs to be copied in."""
    deletes = {entry.path for entry in root.entries if entry.op == _DELETE}
    for path in deletes:
        if not (base / path).is_file():
            raise FarmError(f"{root.id}: {path} is to be deleted but the installed {root.import_name} has no such file")
    touched = _touched_directories(root.entries) | _touched_directories(EnvEntry(path, _DELETE) for path in left_out)
    skip = deletes | {e.path for e in root.entries if e.op == "upsert"} | left_out
    _lay(_Mirror(base, target, touched, skip, _RUNTIME_WRITTEN.get(root.import_name, {})), "", None)
    for entry in root.entries:
        if entry.op == "upsert":
            _write_upsert(entry, target / entry.path, read_blob)


@dataclass(frozen=True)
class BuiltRoot:
    """A ``runtime`` or ``executable`` root bound to the proven record of its build and the store its outputs are copied
    from."""

    root: EnvRoot
    record: BuildRecord
    builds: SheetBuilds

    @property
    def import_name(self) -> str:
        return self.root.import_name


def built_roots(roots: Iterable[EnvRoot], builds: SheetBuilds | None) -> list[EnvRoot | BuiltRoot]:
    """``roots`` with each ``runtime`` and ``executable`` root bound to the build the sheet names for it (``builds``),
    proven first: a runtime root's outputs must lie in its package, an executable root's must all be executables.

    Raises:
        FarmError: A built root and no build store, or its build is missing or not the one the sheet names.
    """
    found: list[EnvRoot | BuiltRoot] = []
    for root in roots:
        if root.kind not in (RUNTIME_ROOT, EXECUTABLE_ROOT):
            found.append(root)
            continue
        if builds is None:
            raise FarmError(f"{root.id}: its build needs the native build store, which this runner is not given")
        try:
            if root.kind == EXECUTABLE_ROOT:
                record = builds.executable_record(root.id)
            else:
                record = builds.record(root.id, root.import_name)
        except NativeLayError as exc:
            raise FarmError(str(exc)) from None
        found.append(BuiltRoot(root, record, builds))
    return found


def _plain(root: EnvRoot | BuiltRoot) -> EnvRoot:
    return root.root if isinstance(root, BuiltRoot) else root


def build_farm(
    roots: Iterable[EnvRoot | BuiltRoot],
    farm_dir: Path,
    *,
    python: str,
    read_blob: Callable[[str], bytes],
    inherited: Mapping[str, str] | None = None,
) -> Farm | None:
    """Build ``farm_dir/site/<import_name>`` for every package root and ``farm_dir/<id>`` for every executable root;
    ``None`` when the sheet changes no framework. A ``tree`` root is :func:`lay_tree`'s.

    ``read_blob`` returns the bytes of a ``sha256:<hex>`` address and raises when it is not there. ``inherited`` is what the
    server's process inherits (:func:`inherited_environment`), this process's environment when not given: a rebuilt aiter
    gets the farm's mirror of the image's meta directory only when it inherits none. A ``runtime`` root is laid like a
    package root once :func:`built_roots` bound it to its proven build, whose native outputs are copied onto local disk;
    an ``executable`` root is its build's outputs alone.

    Raises:
        FrameworkVersionMismatch: A root that changes files was compiled against another version of its distribution
            than ``python`` has (:func:`check_framework_versions`); nothing is laid.
    """
    site = farm_dir / "site"
    roots = list(roots)
    check_framework_versions((_plain(root) for root in roots), python=python, cwd=farm_dir.parent)
    meta_root = next((root for root in roots if root.import_name == AITER_META_WHEEL_DIR), None)
    executable = [root for root in roots if _plain(root).kind == EXECUTABLE_ROOT]
    packages = [root for root in roots if root is not meta_root and _plain(root).kind not in _LAID_ELSEWHERE]
    native: list[NativeModule] = []
    mirrored: list[Path] = []
    for root in packages:
        base = locate_package(root.import_name, python, farm_dir.parent)
        mirrored.append(base)
        native += _build_package_root(root, base, site, read_blob)
    executables = _lay_executables(executable, farm_dir)
    meta = None
    if meta_root is not None or any(root.import_name == AITER_PACKAGE for root in packages):
        aiter = locate_package(AITER_PACKAGE, python, farm_dir.parent)
        meta = _build_meta_root(meta_root, aiter, site, os.environ if inherited is None else inherited, read_blob)
        if meta is not None:
            mirrored.append(image_aiter_meta(aiter))
    rebuilt = tuple(_plain(root) for root in (*packages, *executable, *([meta_root] if meta_root else [])))
    if not rebuilt:
        return None
    names = tuple(root.import_name for root in packages)
    patched = meta_root is not None
    bins = tuple(dict.fromkeys(path.parent for path in executables))
    mirror = tuple(dict.fromkeys(mirrored))
    return Farm(site, names, rebuilt, meta, patched, tuple(native), mirror, tuple(executables), bins)


def lay_tree(
    farm: Farm | None,
    roots: Iterable[EnvRoot],
    farm_dir: Path,
    environ: Mapping[str, str],
    read_blob: Callable[[str], bytes],
) -> Farm | None:
    """``farm``, what :func:`build_farm` laid below ``farm_dir``, with ``farm_dir/<import_name>`` for the ``tree`` root
    of ``roots``: a copy of the session's snapshot of the operator's checkout ``environ`` names
    (:func:`~hyperloom.measure.user_tree.session_tree`), with the root's entries laid over it (see the module). ``farm``
    as it is when ``roots`` have no ``tree`` root.

    Raises:
        UserTreeError: ``environ`` names no snapshot.
        FrameworkVersionMismatch: The root was compiled on another snapshot than that one; nothing more is laid.
    """
    root = next((root for root in roots if root.kind == TREE_ROOT), None)
    if root is None:
        return farm
    tree = _lay_tree(root, session_tree(environ), farm_dir, read_blob)
    if tree.is_model:
        check_loom_package(tree.path, snapshot=tree.snapshot.path)
    laid = farm or Farm(farm_dir / "site", ())
    return replace(laid, roots=(*laid.roots, root), tree=tree)


def _lay_tree(root: EnvRoot, snapshot: UserTree, farm_dir: Path, read_blob: Callable[[str], bytes]) -> TreeCopy:
    """Lay ``root`` as a copy of ``snapshot`` below ``farm_dir`` (see the module)."""
    if root.dist_version != snapshot.sha256:
        raise FrameworkVersionMismatch(
            f"{root.id}: its files were compiled on the snapshot {root.dist_version}, but this runner reads the snapshot "
            f"{snapshot.sha256} at {snapshot.directory}; laying them over it would mix two checkouts, so the test is not "
            "measured"
        )
    files = {*snapshot.copied, *snapshot.linked}
    deletes = {entry.path for entry in root.entries if entry.op == _DELETE}
    missing = sorted(deletes - files)
    if missing:
        raise FarmError(f"{root.id}: {missing[0]} is to be deleted but the snapshot has no such file")
    target, linked = farm_dir / root.import_name, frozenset(snapshot.linked)
    for path in sorted(files - {entry.path for entry in root.entries}):
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if path in linked:
            destination.symlink_to(snapshot.path / path)
        else:
            snapshot.copy_file(path, destination)
    for entry in root.entries:
        if entry.op != _DELETE:
            _write_upsert(entry, target / entry.path, read_blob)
    upserted = tuple(entry.path for entry in root.entries if entry.op != _DELETE)
    return TreeCopy(target, snapshot, Framework(root.id), bool(root.entries), upserted)


def _build_package_root(
    root: EnvRoot | BuiltRoot, base: Path, site: Path, read_blob: Callable[[str], bytes]
) -> list[NativeModule]:
    """Lay a package root below ``site`` over the installed ``base``; the native modules of a ``runtime`` root's build."""
    if isinstance(root, BuiltRoot):
        return _build_runtime_root(root, base, site, read_blob)
    if root.kind == RUNTIME_ROOT:
        raise FarmError(f"{root.id}: a runtime root needs its build, which this runner is not given")
    _build_root(root, base, site / root.import_name, read_blob)
    return []


def _lay_executables(roots: Iterable[EnvRoot | BuiltRoot], farm_dir: Path) -> list[Path]:
    """Copy each executable root's outputs below ``farm_dir/<id>``; the executables laid, no two of one name (the first
    on ``PATH`` would hide the other)."""
    laid: list[Path] = []
    for root in roots:
        if not isinstance(root, BuiltRoot):
            raise FarmError(f"{root.id}: an executable root needs its build, which this runner is not given")
        target = farm_dir / root.root.id
        try:
            root.builds.fetch(root.record, target)
        except NativeLayError as exc:
            raise FarmError(str(exc)) from None
        laid += [target / output.path for output in root.record.outputs]
    return laid


def _build_runtime_root(
    built: BuiltRoot, base: Path, site: Path, read_blob: Callable[[str], bytes]
) -> list[NativeModule]:
    """Lay a ``runtime`` root: its package files like a package root's, its build's outputs copied in."""
    record, root = built.record, built.root
    relative = frozenset(str(PurePosixPath(*PurePosixPath(o.path).parts[1:])) for o in record.outputs)
    _build_root(root, base, site / root.import_name, read_blob, left_out=relative)
    try:
        built.builds.fetch(record, site)
    except NativeLayError as exc:
        raise FarmError(str(exc)) from None
    return [NativeModule(_module_name(output.path), site / output.path) for output in record.outputs]


def _module_name(path: str) -> str:
    """``sgl_kernel/common_ops.cpython-310-x86_64-linux-gnu.so`` is ``sgl_kernel.common_ops``."""
    parts = PurePosixPath(path).parts
    return ".".join((*parts[:-1], parts[-1].split(".", 1)[0]))


def _build_meta_root(
    root: EnvRoot | None, aiter: Path, site: Path, server_has: Mapping[str, str], read_blob: Callable[[str], bytes]
) -> Path | None:
    """Mirror the image's meta directory into ``site`` with the patched ``csrc`` and ``hsa`` of ``root`` (when there is
    one) laid over it; ``None`` when the sheet patches only aiter's Python and the server inherits a meta directory.

    The image's own ``aiter`` directory is left out, since aiter puts the meta directory first on its import path, where a
    second ``aiter`` would shadow the package of the farm in every worker. For the same reason an inherited meta directory
    that holds an ``aiter`` package is refused; one that patched sources need is refused whatever it holds, since the server
    would build the image's sources and call them the candidate's.
    """
    inherited = server_has.get(AITER_META_DIR_ENV)
    if inherited:
        if root is not None:
            raise FarmError(
                f"{root.id}: the server inherits {AITER_META_DIR_ENV}={inherited!r}, which it would read instead of the "
                "patched csrc and hsa; the test cannot be measured with it set"
            )
        if (Path(inherited) / AITER_PACKAGE).is_dir():
            raise FarmError(
                f"the server inherits {AITER_META_DIR_ENV}={inherited!r}, which holds an {AITER_PACKAGE} package: aiter "
                f"puts that directory first on the import path its workers start from, so they would import that "
                f"{AITER_PACKAGE} and not the farm's"
            )
        return None
    target, left_out = site / AITER_META_WHEEL_DIR, frozenset({AITER_PACKAGE})
    image_meta = _checked_aiter_meta(aiter)
    if root is None:
        _lay(_Mirror(image_meta, target, set(), set(left_out)), "", None)
        return target
    shadowing = next((entry.path for entry in root.entries if entry.path.split("/")[0] == AITER_PACKAGE), None)
    if shadowing is not None:
        raise FarmError(f"{root.id}: {shadowing} would put a second {AITER_PACKAGE} package ahead of the farm's")
    _build_root(root, image_meta, target, read_blob, left_out=left_out)
    return target


def _checked_aiter_meta(aiter: Path) -> Path:
    meta = image_aiter_meta(aiter)
    if not (meta / AITER_META_MARKER_DIR).is_dir():
        raise FarmError(
            f"the installed {AITER_PACKAGE} at {aiter} keeps no {AITER_META_MARKER_DIR} directory in {meta}, so a rebuilt "
            f"copy of it could not be told where to read its sources from ({AITER_META_DIR_ENV}) and would not import"
        )
    return meta


def prepend_pythonpath(envs: MutableMapping[str, Any], site: Path) -> None:
    """Put ``site`` first on the ``PYTHONPATH`` the server gets from the YAML, ahead of whatever the YAML had."""
    parts = [str(site), *str(envs.get("PYTHONPATH") or "").split(os.pathsep)]
    envs["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(part for part in parts if part))


def _prepend_path(envs: MutableMapping[str, Any], directories: Iterable[Path], inherited: Mapping[str, str]) -> None:
    """Put ``directories`` first on the ``PATH`` the server gets: the YAML's, else the one it inherits (``inherited``),
    else the default search path, kept whole behind them."""
    current = str(envs.get(_PATH) or inherited.get(_PATH) or os.defpath)
    parts = [*(str(directory) for directory in directories), *current.split(os.pathsep)]
    envs[_PATH] = os.pathsep.join(dict.fromkeys(part for part in parts if part))


def prepend_base_bins(environ: MutableMapping[str, str]) -> None:
    """Put the directories ``environ`` names in :data:`BASE_BINS_ENV` first on its ``PATH``.

    Raises:
        FarmError: A named directory is not here: its test would run whatever the rest of ``PATH`` finds.
    """
    bins = tuple(Path(part) for part in environ.get(BASE_BINS_ENV, "").split(os.pathsep) if part)
    missing = [str(directory) for directory in bins if not directory.is_dir()]
    if missing:
        raise FarmError(f"{BASE_BINS_ENV} names base builds that are not here: {', '.join(missing)}")
    if bins:
        _prepend_path(environ, bins, {})


def server_environment(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """The variables the framework server of ``config`` is launched with, read-only (:func:`launch_environment` writes).

    An AgentX server is launched from ``agentx.launch_overrides.env``, never from ``benchmark.envs``;
    any other server gets ``benchmark.envs``.
    """
    return BenchmarkPoint.from_document(config).server_envs


def named_python(config: Mapping[str, Any]) -> str:
    """The interpreter ``config`` names for its server through ``HYPERLOOM_FRAMEWORK_PYTHON``, or ``""``.

    An AgentX server's interpreter can also be the ``executable`` its launch already carries.
    """
    point = BenchmarkPoint.from_document(config)
    named = point.server_envs.get(FRAMEWORK_PYTHON_ENV)
    return str(named or (point.agentx_launch.executable if point.agentx else ""))


def server_python(config: Mapping[str, Any]) -> str:
    """The interpreter the server of ``config`` runs with: the one it names, else ``python3``, which every launcher
    starts a server with."""
    return named_python(config) or _DEFAULT_PYTHON


def load_point(config_path: Path) -> dict[str, Any]:
    """The configuration the point YAML at ``config_path`` holds; ``{}`` for an empty file."""
    return yaml.safe_load(config_path.read_text(encoding=_UTF8)) or {}


def launch_environment(config: dict[str, Any]) -> dict[str, Any]:
    """The mapping the server of ``config`` takes its variables from, created when it has none: what :func:`server_environment`
    reads, for a caller that writes."""
    bench = config.setdefault("benchmark", {})
    if not is_agentx(bench):
        return bench.setdefault("envs", {})
    return bench["agentx"].setdefault("launch_overrides", {}).setdefault("env", {})


def patched_configs(farm: Farm | None) -> dict[str, Path | None]:
    """The tuned tables the farm's aiter patches, by their path below ``configs``: the farm's copy of each, ``None`` for
    one the patch deletes. Empty when the farm rebuilds no aiter or leaves its ``configs`` as the image has them."""
    if farm is None:
        return {}
    package = farm.site / AITER_PACKAGE
    patched: dict[str, Path | None] = {}
    for root in farm.roots:
        if root.import_name != AITER_PACKAGE:
            continue
        for entry in root.entries:
            relative = entry.path.removeprefix(f"{_CONFIGS_DIR}/")
            if relative != entry.path:
                patched[relative] = None if entry.op == _DELETE else package / entry.path
    return patched


def patched_sources(farm: Farm | None) -> frozenset[str]:
    """The Python files the farm lays for the patch, by their path below the import path (``vllm/model_executor/x.py``):
    the ones it writes, not the ones it deletes or links from the image."""
    if farm is None:
        return frozenset()
    return frozenset(
        f"{root.import_name}/{entry.path}"
        for root in farm.roots
        for entry in root.entries
        if entry.op != _DELETE and entry.path.endswith(".py")
    )


def place_farm(config_path: Path, farm: Farm, inherited: Mapping[str, str]) -> Mapping[str, Any]:
    """Put the farm first on the import path and its executables first on the ``PATH`` of the server ``config_path``
    launches; return the variables it gets. ``inherited`` is what the server's process inherits
    (:func:`inherited_environment`), whose ``PATH`` the farm's goes ahead of when the YAML names none.

    An AgentX server's variables and interpreter are the launch's, so the farm goes where an overlay goes:
    ``apply_native_runtime`` writes it into ``launch_overrides.env`` and binds the rebuilt files as source
    evidence, and an interpreter the YAML names becomes the launch executable.

    A farm that pins the image's aiter meta directory sets ``AITER_META_DIR`` to it, unless the YAML already names one:
    the rebuilt aiter sits in the farm, where it finds no ``csrc`` around it. A farm with a copy of the operator's
    checkout moves every variable, and every element of a path list, that names the checkout or its snapshot, or a path
    below either, to the same place in the copy.
    """
    config = load_point(config_path)
    agentx = BenchmarkPoint.from_document(config, source=str(config_path)).agentx
    if agentx:
        python = named_python(config)
        overlay = str(farm.site) if farm.imports else ""
        apply_native_runtime(config_path, {"runtime_python_exe": python} if python else {}, overlay)
        config = load_point(config_path)
    envs = launch_environment(config)
    if tree := farm.tree:
        envs.update(relocate(_texts(envs), tree.snapshot.moves_to(tree.path)))
        if tree.is_model:
            config["benchmark"]["model"] = envs["MODEL_PATH"] = str(tree.path)
    if not agentx and (farm.imports or farm.watched_tree is not None):
        prepend_pythonpath(envs, farm.site)
    if farm.aiter_meta is not None:
        envs.setdefault(AITER_META_DIR_ENV, str(farm.aiter_meta))
    if farm.bin:
        _prepend_path(envs, farm.bin, inherited)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding=_UTF8)
    return envs


def verify_farm(farm: Farm, envs: Mapping[str, Any], *, python: str, cwd: Path) -> None:
    """Check that ``python``, given this YAML's variables, finds every rebuilt package in the farm first, that a
    rebuilt aiter is told a meta directory that holds ``csrc``, and that the YAML's ``PATH`` finds each executable the
    farm laid in the farm first."""
    environment = {**os.environ, "PYTHONPATH": str(envs.get("PYTHONPATH") or "")}
    for name in farm.packages:
        done = subprocess.run(
            [python, "-c", _FIND_SPEC, name],
            capture_output=True,
            text=True,
            timeout=_PROBE_TIMEOUT_SEC,
            cwd=cwd,
            env=environment,
        )
        found = [line for line in done.stdout.splitlines() if line.strip()]
        expected = str(farm.site / name)
        if done.returncode != 0 or not found or found[0] != expected:
            raise FarmError(f"{name} would be imported from {found[:1] or done.stderr.strip()[-200:]}, not {expected}")
    for module in farm.native:
        _verify_native(module, environment, python=python, cwd=cwd)
    if AITER_PACKAGE in farm.packages or farm.meta_patched:
        _verify_aiter_meta(farm, envs)
    for executable in farm.executables:
        _verify_executable(executable, envs)


def _texts(envs: Mapping[str, Any]) -> dict[str, str]:
    return {name: value for name, value in envs.items() if isinstance(value, str)}


def _verify_executable(executable: Path, envs: Mapping[str, Any]) -> None:
    found = shutil.which(executable.name, path=str(envs.get(_PATH) or ""))
    if found is None or os.path.realpath(found) != os.path.realpath(executable):
        raise FarmError(f"{executable.name} would be run from {found or 'nowhere on PATH'}, not {executable}")


def _verify_native(module: NativeModule, environment: Mapping[str, str], *, python: str, cwd: Path) -> None:
    """Import a native module the farm laid, as the server would, and require its ``__file__`` to be the farm's copy."""
    done = subprocess.run(
        [python, "-c", _IMPORT_FILE, module.name],
        capture_output=True,
        text=True,
        timeout=_PROBE_TIMEOUT_SEC,
        cwd=cwd,
        env=dict(environment),
    )
    loaded = done.stdout.strip().splitlines()[-1:] if done.returncode == 0 else []
    if not loaded or os.path.realpath(loaded[0]) != os.path.realpath(module.path):
        found = loaded[0] if loaded else done.stderr.strip()[-300:]
        raise FarmError(f"the native module {module.name} would be loaded from {found}, not {module.path}")


def _verify_aiter_meta(farm: Farm, envs: Mapping[str, Any]) -> None:
    """A meta directory the farm pins or the YAML names must hold ``csrc``: aiter ignores one that does not and falls back
    to the directory around the farm, which has none. A value the server inherits is its own and is not looked at."""
    named = envs.get(AITER_META_DIR_ENV)
    if named is None and farm.aiter_meta is None:
        return
    value = str(named or "")
    if farm.meta_patched and value != str(farm.aiter_meta):
        raise FarmError(
            f"the patched csrc and hsa are in the farm's meta directory {farm.aiter_meta}, but the server would be told "
            f"{AITER_META_DIR_ENV}={value!r} and would build the image's sources"
        )
    if not value or not (Path(value) / AITER_META_MARKER_DIR).is_dir():
        raise FarmError(
            f"the rebuilt aiter would be told {AITER_META_DIR_ENV}={value!r}, which holds no {AITER_META_MARKER_DIR}: "
            f"it would not find its sources and would not import"
        )
