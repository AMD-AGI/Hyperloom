# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The code a specialist edits: the installed packages, with the source beside them they build from (aiter's csrc) and,
where the host builds native code, the tree that build compiles (sgl-kernel's C++), as a git repository, one worktree
per branch. A component built from the checkout the session pins (llama.cpp) is laid out from that checkout's tracked
files instead of a package, and a framework run from the operator's own checkout from the session's snapshot of it, at
the repository's top.

The toolbox applies a recipe's patches to the packages installed in the image, so a specialist writes its change
against those same files. The session's source base commits them laid out as their upstream repositories lay them out,
and a branch's worktree is that commit with the branch head's patches applied; a change is the worktree's diff
against its head, a patch the toolbox applies where it applies every other.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TypeVar

from hyperloom.contracts.recipe import Recipe
from hyperloom.common.outside_facts.component_layout import CHECKOUT_BASE, TREE_BASE
from hyperloom.measure.compile import (
    COMPONENT_LAYOUTS,
    PackageBase,
    UnsupportedComponentError,
    locate_source,
)
from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.measure.user_tree import UserTree, session_tree
from hyperloom.contracts.sources import NativeTree, SourceRoot, laid_sections, meta_sections, source_roots
from hyperloom_common.git_safety import (
    check_session_repository,
    git_dir_umask,
    share_objects_and_refs,
    trusted_admin_dir,
)
from hyperloom_common.shared_storage import (
    SHARED_DIR_MODE,
    directory_is_shared,
    make_shared_dirs,
    parent_is_shared,
)
from hyperloom.repo.isolated_git import (
    INIT,
)
from hyperloom.specialist.upstream import (
    SKIPPED,
    Upstream,
    _checkout_upstream,
    ask_again,
    installed_upstream,
    unresolved_release,
)
from hyperloom.specialist.worktree_git import (
    _DIFF,
    _GIT_DIR,
    _HEAD,
    _QUIET,
    _REV_PARSE,
    GIT_TIMEOUT_S,
    WorktreeError,
    _git,
)

logger = logging.getLogger(__name__)

_Built = TypeVar("_Built")
#: The component every session's source base lays out beside the framework when the image has a develop install of it.
AITER = "aiter"

#: The file in a base's git directory that names the paths each worktree links rather than holds.
LINKED_PATHS = "hyperloom-third-party"
#: The file in a base's git directory that names the components the base laid out.
LAID_COMPONENTS = "hyperloom-components"
#: The upstream prefix of a tree laid out from the repository's top, which holds every path.
_TOP = "."
#: A Python extension module (``_C.abi3.so``, ``ops.cpython-312-x86_64-linux-gnu.so``): what importing the package
#: from a worktree needs of its build. Other libraries (aiter's JIT modules) stay out, so a patched source is rebuilt.
_EXTENSION = re.compile(r"\.(abi3|cpython-[^.]+)\.so$")
#: Where in a base's git directory the copies of those trees go.
THIRD_PARTY_COPY = "hyperloom-third-party-trees"
_EXCLUDE = ":(exclude)"
_DIFF_HEADER = re.compile(r'^diff --git "?a/(?P<old>.+?)"? "?b/(?P<new>.+?)"?\r?\n?$')
BASE_BRANCH = "installed"
HEAD_SUBJECT = "head "
_ADD = "add"
_STAGE = (_ADD, "--all", "--")
#: Paths per ``add -N``: at PATH_MAX each, 1 MiB, inside the kernel's 2 MiB for arguments.
_ADD_BATCH = 256
#: A repository nested in a worktree, tracked or not, is no part of a change: a diff never looks into one.
_NO_NESTED = "--ignore-submodules=all"
#: The commit the worktree's last sync made, kept apart for each worktree as ``refs/worktree/*`` is: an agent may commit
#: its change on top, and the change is everything since.
_SYNCED = "refs/worktree/hyperloom/synced"
_OWNER_DIR, _OWNER_FILE = 0o755, 0o644
_INFO_DIR = "info"
_CACHED = "--cached"
#: A diff as the toolbox applies it, whatever colour, external diff driver or text conversion a config asks for.
_PLAIN = ("--no-color", "--no-ext-diff", "--no-textconv")


def source_upstream(layout: ComponentLayoutSpec, source: PackageBase) -> Upstream | None:
    """Where the component of ``layout`` found at ``source`` (:func:`~hyperloom.measure.compile.locate_source`) came
    from: the pinned checkout's ``HEAD`` and origin for a component built from one, the remote and commit the session's
    snapshot of the operator's checkout is pinned to, else :func:`installed_upstream`."""
    if layout.source_base == CHECKOUT_BASE:
        return _checkout_upstream(source.path, _HEAD)
    if layout.source_base == TREE_BASE:
        tree = session_tree()
        return Upstream(tree.repo_url, tree.ref)
    return installed_upstream(source)


def component_upstream(component: str) -> Upstream | None:
    """Where ``component``'s source on this host came from (:func:`source_upstream`).

    Raises:
        UnsupportedComponentError: :func:`~hyperloom.measure.compile.locate_source` cannot find it.
    """
    layout = COMPONENT_LAYOUTS[component]
    return source_upstream(layout, locate_source(layout))


def source_unkept(component: str, recipe: Recipe) -> str:
    """Why no change to ``component``'s source can land on ``recipe``, ``""`` when one can: a component new on the
    recipe lands with the upstream commit its source came from (:func:`source_upstream`), which the rule gate
    requires."""

    if any(item.component == component for item in recipe.components):
        return ""
    layout = COMPONENT_LAYOUTS[component]
    try:
        package = locate_source(layout)
    except UnsupportedComponentError as error:
        return f"the recipe does not carry {component}, and its upstream commit cannot be read: {error}"
    if source_upstream(layout, package) is not None:
        return ""
    version = package.dist_version or "(no version)"
    release = unresolved_release(package)
    if release:
        return (
            f"the recipe does not carry {component}, and the image's {component} {version} names no upstream commit:"
            f" {release}, so the rule gate refuses a source change for lacking its upstream repository and commit"
        )
    return (
        f"the recipe does not carry {component}, and the image's {component} {version} names no upstream commit a"
        " checkout holds, and neither the image's reference nor its declared GitHub repository resolves the abbreviated"
        " one a wheel's version names, so the rule gate refuses a source change for lacking its upstream repository and"
        " commit"
    )


def _write_owner_file(path: Path, text: str, umask: int) -> None:
    """Write ``text`` to ``path``, ``0644`` as ``umask`` (:func:`~hyperloom_common.git_safety.git_dir_umask`) masks it:
    read by the next account, written by this one alone."""
    mode = _OWNER_FILE & ~umask
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, mode)
    with os.fdopen(descriptor, "w", encoding="utf-8") as written:
        os.fchmod(descriptor, mode)
        written.write(text)


def _commit_all(cwd: Path, message: str) -> None:
    """Commit the whole tree at ``cwd``: the source base as it builds it, before any agent writes there."""
    _whole_tree_git(cwd, *_STAGE)
    _whole_tree_git(cwd, "commit", _QUIET, "--allow-empty", "-m", message)


#: Runs of a git step over the whole source base: on network storage a slow spell, or another session building its own
#: base there at the same time, can hold one past :data:`GIT_TIMEOUT_S` while the next goes through.
WHOLE_TREE_ATTEMPTS = 3
#: What a git step killed at its timeout leaves locked in the base's git directory, which a later step refuses to take.
_STEP_LOCKS = ("index.lock", "HEAD.lock", f"refs/heads/{BASE_BRANCH}.lock")


def _whole_tree_git(cwd: Path, *args: str) -> str:
    """``git <args>`` over the whole source base ``cwd`` as it is built, run again when it times out: staging and
    committing the same tree again commits the same tree, and the objects the killed run wrote are kept. Only the
    build runs git in the base until it is committed, so the locks the killed run left are dropped before the next.

    Raises:
        WorktreeError: Every one of :data:`WHOLE_TREE_ATTEMPTS` runs timed out, or one failed.
    """
    for attempt in range(1, WHOLE_TREE_ATTEMPTS):
        try:
            return _git(cwd, *args, base=True)
        except subprocess.TimeoutExpired:
            logger.warning(
                "git %s in %s did not finish in %.0f s (attempt %d of %d); running it again",
                args[0],
                cwd,
                GIT_TIMEOUT_S,
                attempt,
                WHOLE_TREE_ATTEMPTS,
            )
        for lock in _STEP_LOCKS:
            (cwd / _GIT_DIR / lock).unlink(missing_ok=True)
    try:
        return _git(cwd, *args, base=True)
    except subprocess.TimeoutExpired as error:
        raise WorktreeError(
            f"git {args[0]} in {cwd} did not finish in {GIT_TIMEOUT_S:.0f} s, {WHOLE_TREE_ATTEMPTS} times"
        ) from error


class SourceBase:
    """The session's base repository at ``path``; its ``installed`` branch holds every component's installed package,
    and the native tree of each component in ``native``."""

    def __init__(
        self,
        path: Path,
        *,
        native: Mapping[str, NativeTree] | None = None,
    ) -> None:
        self.path = path
        self._native = dict(native or {})
        self._worktrees: dict[Path, BranchWorktree] = {}

    def build(self, components: Sequence[str]) -> None:
        """Copy each component's installed package and meta trees to their upstream paths and commit them; a session
        builds one base.

        Built files stay out of the base and, through ``info/exclude``, out of every worktree's stage.

        A component built from the checkout the session pins is laid out from that checkout alone
        (:meth:`_lay_checkout`): its trees are its native sources, so no native tree is laid over them. A framework run
        from the operator's own checkout is laid out from the session's snapshot of it (:meth:`_lay_tree`). The base
        records the components it laid out (:data:`LAID_COMPONENTS`).

        Raises:
            UnsupportedComponentError: For a component with meta trees whose upstream commit cannot be resolved
                (:func:`settled_upstream`): the one its version names, or of a release the one its install records
                or the tag of its version names; or for one :func:`~hyperloom.measure.compile.locate_source` cannot
                find.
        """
        # Judged before anything is made: below shared storage the run's next leg may be another account of the group,
        # which writes the objects and refs and nothing else. The git directory is made writable by this account alone
        # whatever the umask, and so is the base directory there, so no account renames the git directory.
        make_shared_dirs(self.path.parent)
        shared = parent_is_shared(self.path)
        umask = git_dir_umask()
        self.path.mkdir(_OWNER_DIR)
        if shared:
            self.path.chmod(0o2755)
        _git(self.path, *INIT, *(("--shared=group",) if shared else ()), f"--initial-branch={BASE_BRANCH}")
        excluded = list(SKIPPED)
        links: list[tuple[str, str]] = []
        for component in components:
            layout = self._layout(component)
            if layout.source_base == TREE_BASE:
                linked = self._lay_tree(session_tree())
                links += linked
                excluded += [f"/{path}" for path, _target in linked]
                continue
            source = locate_source(layout)
            if layout.source_base == CHECKOUT_BASE:
                self._lay_checkout(source_roots(layout, source.path), source.path)
                continue
            package, *metas = source_roots(layout, _with_checkout(component, source, layout))
            target = self.path / package.prefix
            # An earlier component's tree may hold this one's (SGLang's checkout holds sgl-kernel's); the package a test
            # loads is the installed one.
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(package.path, target, ignore=_ignore(package.path, layout.generated))
            excluded += [f"/{package.prefix}/{built}/" for built in layout.generated]
            links += _extensions(package, layout.generated)
            for meta in (meta for meta in metas if meta.path.is_dir()):
                shutil.copytree(meta.path, self.path / meta.prefix, ignore=_ignore(meta.path, ()))
            third_party = _third_party(metas)
            if third_party is not None:
                prefix, installed = third_party
                copy = self.path / _GIT_DIR / THIRD_PARTY_COPY / prefix
                shutil.copytree(installed, copy, symlinks=True, ignore=_ignore(installed, ()))
                links.append((prefix.as_posix(), str(copy)))
                excluded.append(f"/{prefix.as_posix()}")
            native = self._native.get(component)
            if native is not None:
                self._lay_native(native.root, (package, *metas))
        git_dir = self.path / _GIT_DIR
        (git_dir / _INFO_DIR).mkdir(_OWNER_DIR, exist_ok=True)
        _write_owner_file(git_dir / _INFO_DIR / "exclude", "".join(f"{line}\n" for line in excluded), umask)
        _write_owner_file(git_dir / LINKED_PATHS, "".join(f"{prefix}\t{target}\n" for prefix, target in links), umask)
        _write_owner_file(git_dir / LAID_COMPONENTS, "".join(f"{component}\n" for component in components), umask)
        if shared:
            share_objects_and_refs(git_dir)
        _commit_all(self.path, BASE_BRANCH)

    def worktree(self, branch: str, path: Path) -> BranchWorktree:
        """The worktree of ``branch`` at ``path``, added at the installed packages the first time; every call for
        ``path`` returns the same one, so all its callers share its :attr:`~BranchWorktree.lock`. The base is checked
        first (:func:`~hyperloom_common.git_safety.check_session_repository`), before what it records is read."""
        common = self.path / _GIT_DIR
        try:
            check_session_repository(common)
        except OSError as error:
            raise WorktreeError(f"the source base at {self.path} was refused: {error}") from error
        if not path.exists():
            _git(self.path, "worktree", _ADD, "-b", f"mb/{branch}", str(path), BASE_BRANCH, base=True)
        links = linked_paths(common)
        for prefix, target in links:
            _link(path, PurePosixPath(prefix), target)
        found = self._worktrees.get(path)
        if found is None:
            linked = tuple(Path(target) for _prefix, target in links)
            made = BranchWorktree(path, self._native, linked, self._admin(path, common), common=common)
            found = self._worktrees.setdefault(path, made)
        return found

    def _admin(self, worktree: Path, common: Path) -> Path | None:
        """The admin directory of ``worktree`` in this base's repository, whose git directory is ``common``: the one
        :func:`~hyperloom_common.git_safety.trusted_admin_dir` proves the app's and ``common``'s, the same decision
        every git run in the worktree is made under; ``None``, said, when it proves none."""
        try:
            return trusted_admin_dir(worktree, common)
        except OSError as error:
            logger.warning(
                "no admin directory of %s is proven the worktree %s's (%s): a sandbox shows its specialist no git "
                "metadata there",
                self.path,
                worktree,
                error,
            )
            return None

    def _lay_checkout(self, roots: Sequence[SourceRoot], checkout: Path) -> None:
        """Copy the files ``checkout`` tracks under each of ``roots`` to the root's upstream path: what a build of its
        ``HEAD`` compiles, which the toolbox refuses to start on when tracked files differ from it. Its ``.git``, its
        build directories and anything else untracked stay out, as do :data:`SKIPPED`."""
        skipped = shutil.ignore_patterns(*SKIPPED)
        for root in roots:
            inside = root.path.relative_to(checkout).as_posix()
            for name in filter(None, _git(checkout, "ls-files", "-z", "--", inside).split("\0")):
                source = checkout / name
                if skipped(str(source.parent), [source.name]) or not (source.is_file() or source.is_symlink()):
                    continue
                target = self.path / root.prefix / PurePosixPath(name).relative_to(inside)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target, follow_symlinks=False)

    def _lay_tree(self, tree: UserTree) -> list[tuple[str, str]]:
        """Copy the files the snapshot ``tree`` copies to their paths, and name those it links, ``(path, file in the
        snapshot)``: compiled files and build outputs no branch edits, which each worktree links as a test lays them."""
        for path in tree.copied:
            target = self.path / path
            target.parent.mkdir(parents=True, exist_ok=True)
            tree.copy_file(path, target)
        return [(path, str(tree.path / path)) for path in tree.linked]

    def _lay_native(self, native: SourceRoot, laid: Sequence[SourceRoot]) -> None:
        """Copy ``native`` to its upstream path, but for what ``laid`` already put there: the package a test loads is
        the installed one, whatever the checkout holds at its path."""
        inside = PurePosixPath(native.prefix)
        held = [PurePosixPath(root.prefix) for root in laid]
        kept = [path.relative_to(inside).as_posix() for path in held if inside in path.parents]
        shutil.copytree(native.path, self.path / native.prefix, ignore=_ignore(native.path, kept), dirs_exist_ok=True)

    def _layout(self, component: str) -> ComponentLayoutSpec:
        layout = COMPONENT_LAYOUTS.get(component)
        if layout is None:
            raise UnsupportedComponentError(f"{component} has no package layout; its source cannot be laid out")
        return layout


_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
#: What of a repository the app's git reads and obeys: never the group's to write, though git makes it under umask
#: ``002`` below shared storage.
OWN_GIT_ENTRIES = ("config", "hooks", _INFO_DIR)
_NO_WRITE_BUT_OWNER = ~(stat.S_IWGRP | stat.S_IWOTH)


def keep_git_files_own(git_dir: Path) -> None:
    """Take the write of the group and of others from ``git_dir``'s :data:`OWN_GIT_ENTRIES` and all below them, which
    this account just made; a link among them is left as it is, never followed."""
    for name in OWN_GIT_ENTRIES:
        _keep_own(git_dir / name)
        for directory, subdirectories, files in os.walk(git_dir / name):
            for entry in (*subdirectories, *files):
                _keep_own(Path(directory) / entry)


def _keep_own(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ELOOP):
            return
        raise
    try:
        os.fchmod(fd, stat.S_IMODE(os.fstat(fd).st_mode) & _NO_WRITE_BUT_OWNER)
    finally:
        os.close(fd)


def _link(worktree: Path, prefix: PurePosixPath, target: str) -> None:
    """Link ``target`` at ``prefix`` in ``worktree`` unless something is there, making the directories on the way.

    The agent writes the worktree and may have made a directory on the way a symlink to somewhere else: each directory
    is opened without following one, and the next made and opened relative to it, so nothing is made outside. Below
    shared storage a directory made here is the group's (``2775``, set on its descriptor), as the dev sandboxes and the
    next leg write it (:func:`~hyperloom_common.shared_storage.directory_is_shared`, judged at the first one made).

    Raises:
        WorktreeError: A directory on the way is a symlink or no directory.
    """
    fd = os.open(worktree, _DIRECTORY_FLAGS)
    try:
        _link_below(fd, worktree / prefix, prefix.parts[:-1], target)
    finally:
        os.close(fd)


def _link_below(dir_fd: int, link: Path, parts: tuple[str, ...], target: str, widen: bool | None = None) -> None:
    """Link ``target`` at ``link``, whose directories still to make and open below ``dir_fd`` are ``parts``; a
    directory made here is the group's (``2775``, set on its descriptor) when ``widen``, decided at the first one made
    (``None``: none made yet) by whether ``dir_fd`` is shared storage.

    Raises:
        WorktreeError: A directory on the way is a symlink or no directory.
    """
    if not parts:
        with contextlib.suppress(FileExistsError):
            os.symlink(target, link.name, dir_fd=dir_fd)
        return
    part = parts[0]
    made = False
    with contextlib.suppress(FileExistsError):
        os.mkdir(part, SHARED_DIR_MODE, dir_fd=dir_fd)
        made = True
        widen = directory_is_shared(dir_fd) if widen is None else widen
    try:
        fd = os.open(part, _DIRECTORY_FLAGS, dir_fd=dir_fd)
    except OSError as error:
        raise WorktreeError(f"{link} cannot be linked: {part} is no directory: {error}") from error
    try:
        if made and widen:
            os.fchmod(fd, SHARED_DIR_MODE)
        _link_below(fd, link, parts[1:], target, widen)
    finally:
        os.close(fd)


def _file_sections(patch: str) -> list[tuple[tuple[str, ...], str]]:
    """``patch`` cut at each ``diff --git`` header: each file's paths (old, new) and its text, line ends kept."""
    sections: list[tuple[tuple[str, ...], list[str]]] = []
    for line in patch.splitlines(keepends=True):
        header = _DIFF_HEADER.match(line)
        if header:
            sections.append(((header["old"], header["new"]), [line]))
        elif sections:
            sections[-1][1].append(line)
    return [(names, "".join(lines)) for names, lines in sections]


def _within(path: str, trees: Sequence[str]) -> bool:
    return any(tree == _TOP or path == tree or path.startswith(f"{tree}/") for tree in trees)


def linked_paths(common: Path) -> list[tuple[str, str]]:
    """The paths each worktree of the source base whose git directory is ``common`` links rather than holds, as the
    base recorded them: ``3rdparty`` trees from the base's copies (:func:`_third_party`) and compiled extensions from
    the installed package (:func:`_extensions`). Read from the base, never from where a worktree's gitfile points."""
    links = common / LINKED_PATHS
    lines = links.read_text().splitlines() if links.exists() else []
    return [(prefix, target) for prefix, target in (line.split("\t") for line in lines)]


def _extensions(package: SourceRoot, generated: Sequence[str]) -> list[tuple[str, str]]:
    """``package``'s compiled Python extensions, ``(path in a worktree, installed file)``: the worktree holds none, as a
    patch never carries a build, and without them its package cannot be imported (vLLM's ``_C``). They are binaries a
    branch never edits, so each links the installed file."""
    built = [package.path / path for path in generated]
    return [
        (f"{package.prefix}/{path.relative_to(package.path).as_posix()}", str(path))
        for path in sorted(package.path.rglob("*.so"))
        if _EXTENSION.search(path.name) and not any(root in path.parents for root in built)
    ]


def _third_party(metas: Sequence[SourceRoot]) -> tuple[PurePosixPath, Path] | None:
    """The checkout's ``3rdparty`` tree (CK and its kind), the headers a JIT build of the meta trees includes:
    ``(path in a worktree, installed tree)``, or ``None`` without one. A worktree links a copy the base keeps, never
    the installed tree, which every test builds against: an edit through the link must stay in the session. It is
    linked, not laid out, as it is large, never patched, and a patch must not see it."""
    if not metas:
        return None
    tree = metas[0].path.parent / "3rdparty"
    return (PurePosixPath(metas[0].prefix).parent / "3rdparty", tree) if tree.is_dir() else None


def _ignore(root: Path, built: Sequence[str]) -> Callable[[str, list[str]], set[str]]:
    """The copy filter that leaves out :data:`SKIPPED` and the directories ``built`` under ``root``."""
    skipped = shutil.ignore_patterns(*SKIPPED)
    built_dirs = {root / path for path in built}

    def ignore(directory: str, names: list[str]) -> set[str]:
        return set(skipped(directory, names)) | {name for name in names if Path(directory, name) in built_dirs}

    return ignore


#: How often the build of a source base asks a repository that does not answer, and how long it waits in between.
BASE_ASKS = 3
BASE_PAUSE_S = 5.0


def settled_upstream(package: PackageBase) -> Upstream | None:
    """:func:`installed_upstream` for the build of the source base, which decides for the session and every resume of
    it whether a component is laid out: a release whose repository does not answer is asked again at once,
    :data:`BASE_ASKS` times in all and :data:`BASE_PAUSE_S` apart, before it is left without an upstream."""
    for _ask in range(BASE_ASKS - 1):
        upstream = installed_upstream(package)
        if upstream is not None or not ask_again(package):
            return upstream
        time.sleep(BASE_PAUSE_S)
    return installed_upstream(package)


def _with_checkout(component: str, package: PackageBase, layout: ComponentLayoutSpec) -> Path:
    """Where ``package`` is installed, refused for a component whose meta trees the base lays out when its upstream
    commit cannot be resolved (:func:`settled_upstream`): a recipe pins a component to a full upstream commit. The
    refusal says why: of a release, what its install and its repository settled, or that the repository did not
    answer."""
    if not meta_sections(layout) or settled_upstream(package) is not None:
        return package.path
    release = unresolved_release(package)
    if release:
        raise UnsupportedComponentError(
            f"{component} {package.dist_version} at {package.path} names no upstream commit: {release}, so no recipe"
            " can pin where its sources came from"
        )
    raise UnsupportedComponentError(
        f"{component} at {package.path} is installed with no git checkout that holds the commit its version "
        f"{package.dist_version!r} names, and neither the image's reference nor its declared GitHub repository "
        "resolves it, so no recipe can pin where its sources came from"
    )


def with_optional_aiter(
    build: Callable[[tuple[str, ...]], _Built], source: Path, framework: str, native: Sequence[str]
) -> _Built:
    """What ``build`` makes over a source base laid out at ``source`` from ``framework``, aiter and the ``native``
    components, or without aiter when the base refuses it: not installed in the image, or installed with an upstream
    commit that cannot be resolved (:func:`settled_upstream`), which of a release is also so when its repository did
    not answer any of the build's asks. The base is built once, so aiter then stays out for the session and every
    resume of it; the warning carries the refusal's reason. The session's start checked the framework, and the
    toolbox's build preflight the native checkouts, so a refusal is aiter's. The native components come last: one may
    lie inside the framework's tree."""
    try:
        return build((framework, AITER, *native))
    except UnsupportedComponentError as refused:
        logger.warning("the specialists' source base leaves aiter out, so they cannot change it: %s", refused)
        shutil.rmtree(source)
        return build((framework, *native))


@dataclass(frozen=True)
class Changes:
    """The files a worktree's change writes and deletes, relative to the worktree's root."""

    written: tuple[str, ...]
    deleted: tuple[str, ...]


class BranchWorktree:
    """One branch's checkout of the source base; the experiment commit it was last synced to is named in the subject of
    the commit that sync made.

    Whoever runs git in it or reads its files as a change holds :attr:`lock` for the whole of that work: a sync's
    reset, apply and commit, and a diff's marking of new files, all go through the worktree's one tree and index.

    The agent writes the worktree, its gitfile included, so git runs in it only against an admin directory of the
    source base's repository, ``common`` (:func:`_git`), and never stages it whole: an ``add`` of a path the index
    tracks runs git in a repository nested there, under that repository's own config.
    """

    def __init__(
        self,
        path: Path,
        native: Mapping[str, NativeTree] | None = None,
        linked: Sequence[Path] = (),
        admin: Path | None = None,
        *,
        common: Path,
    ) -> None:
        self.path = path
        self._native = dict(native or {})
        #: The installed files and trees the worktree's links point at, as its source base recorded them: a sandbox
        #: that binds the worktree binds them too, so the links resolve inside.
        self.linked = tuple(linked)
        #: The worktree's admin directory, as the source base's repository records it (``None`` when unknown): a
        #: sandbox shows that repository read-only, so git works in the worktree there.
        self.admin = admin
        self._common = common
        self.lock = threading.Lock()

    def _git(self, *args: str, index: Path | None = None) -> str:
        return _git(self.path, *args, index=index, common=self._common)

    def holds(self, component: str) -> bool:
        """Whether the source base laid out ``component``; a recipe's patches to any other component are not here. A
        tree lies at the worktree's top and holds every path there, a directory named as another component's too, so
        the base's record answers for a tree and, in a worktree that holds one, for every component."""
        layout = COMPONENT_LAYOUTS.get(component)
        if layout is None:
            return False
        if layout.source_base == TREE_BASE or self._holds_tree:
            return component in self._laid
        return (self.path / layout.upstream_prefix).is_dir()

    def source_dir(self, component: str) -> Path:
        """The directory a Python imports ``component``'s package in the worktree from: the one holding its tree."""
        return self.path / PurePosixPath(COMPONENT_LAYOUTS[component].upstream_prefix).parent

    @functools.cached_property
    def _holds_tree(self) -> bool:
        return any(COMPONENT_LAYOUTS[name].source_base == TREE_BASE for name in self._laid)

    @functools.cached_property
    def _laid(self) -> frozenset[str]:
        """The components the source base recorded it laid out (:data:`LAID_COMPONENTS`), which it wrote once, before
        any worktree."""
        record = self._common / LAID_COMPONENTS
        return frozenset(record.read_text().split()) if record.exists() else frozenset()

    def laid_otherwise(self, component: str, package: Path, paths: Sequence[str]) -> dict[str, str]:
        """Each of ``paths``, files below ``package``, an install of ``component``, that differs from the file the
        source base laid out at that path from the image as the session found it, with the text the base holds there,
        ``""`` where it laid out none; a path with no file below ``package`` is left out."""
        prefix = f"{COMPONENT_LAYOUTS[component].upstream_prefix}/"
        present = [path for path in paths if (package / path).is_file()]
        if not present:
            return {}
        listed = self._git(
            "--literal-pathspecs", "ls-tree", "-r", "-z", BASE_BRANCH, "--", *(prefix + p for p in present)
        )
        laid = {
            name.removeprefix(prefix): meta.split()[2]
            for meta, name in (entry.split("\t", 1) for entry in listed.split("\0") if entry)
        }
        now = self._git("hash-object", "--no-filters", "--", *(str(package / path) for path in present)).split()
        return {
            path: self._git("cat-file", "blob", laid[path]) if path in laid else ""
            for path, blob in zip(present, now, strict=True)
            if laid.get(path) != blob
        }

    def native_upstream(self, component: str) -> Upstream | None:
        """The commit ``component``'s native tree was laid out from, which a change to it is a diff against; ``None``
        when the base laid none."""
        native = self._native.get(component)
        return None if native is None else Upstream(native.upstream_repo, native.upstream_ref)

    def head(self) -> str | None:
        """The experiment commit the worktree was last synced to, or ``None`` before its first sync."""
        synced = self._synced()
        return None if synced is None else self._git("log", "-1", "--format=%s", synced).strip()[len(HEAD_SUBJECT) :]

    def sync(self, head: str, patches: Sequence[bytes]) -> tuple[str, ...]:
        """Make the worktree ``head``: the installed packages with its ``patches`` applied in order; returns the
        commits made in the worktree since its last sync, which it drops, the oldest first.

        Uncommitted edits are dropped too, so a change made against an older head never reaches a diff against this one.
        """
        dropped = tuple(self._git("rev-list", "--reverse", f"{self._since()}..{_HEAD}").split())
        if self.head() == head:
            self._reset(_SYNCED)
            return dropped
        self._reset(BASE_BRANCH)
        with tempfile.TemporaryDirectory(prefix="mb-sync-") as scratch:
            for index, patch in enumerate(patches):
                patch_file = Path(scratch) / f"{index:04d}.patch"
                patch_file.write_bytes(patch)
                self._git("apply", "--index", "--whitespace=nowarn", str(patch_file))
        # The patches went to the index as they were applied: nothing is staged from the tree, which may hold a
        # repository the agent nested in it.
        self._git("commit", _QUIET, "--allow-empty", "-m", f"{HEAD_SUBJECT}{head}")
        self._git("update-ref", _SYNCED, _HEAD)
        return dropped

    def diff(self, component: str) -> str:
        """The worktree's change to ``component`` against its head, committed in the worktree or not, as the patch the
        toolbox applies; empty when none."""
        return self._diff_since(component, *_PLAIN)

    def commit(self) -> str:
        """The git commit the worktree's HEAD is at."""
        return self._git(_REV_PARSE, _HEAD).strip()

    def diff_from(self, commit: str, component: str) -> str:
        """The worktree's files of ``component`` against its git commit ``commit``, whatever was committed on top of it
        since, as the patch the toolbox applies; empty when none.

        It is read through an index of its own: whoever edits the worktree (a third-party agent) may be using the
        worktree's index, and a stage there would race its commits.
        """
        paths = self._paths(component)
        with tempfile.TemporaryDirectory(prefix="mb-diff-") as scratch:
            index = Path(scratch) / "index"
            self._git("read-tree", commit, index=index)
            return self._change(commit, paths, *_PLAIN, index=index)

    def diff_between(self, commit: str, before: Sequence[str], after: str, component: str) -> str:
        """The patch that takes ``component``'s files from ``commit`` with the patches ``before`` applied in order to
        ``commit`` with the patch ``after`` applied, as the patch the toolbox applies; empty when both are the same.

        Both are built in indexes of their own, so the worktree's files and index are left as they are.
        """
        paths = self._paths(component)
        with tempfile.TemporaryDirectory(prefix="mb-between-") as scratch:
            start = self._tree(commit, before, Path(scratch) / "before")
            end = self._tree(commit, (after,), Path(scratch) / "after")
            return self._git(_DIFF, *_PLAIN, start, end, "--", *paths)

    def diff_applied(self, commit: str, patches: Sequence[str], component: str) -> str:
        """The patch that takes ``component``'s files from ``commit`` to ``commit`` with ``patches`` applied in order,
        as the patch the toolbox applies; empty when they change nothing. The worktree's files and index are left as
        they are."""
        paths = self._paths(component)
        with tempfile.TemporaryDirectory(prefix="mb-applied-") as scratch:
            end = self._tree(commit, patches, Path(scratch) / "after")
            return self._git(_DIFF, *_PLAIN, commit, end, "--", *paths)

    def _tree(self, commit: str, patches: Sequence[str], scratch: Path) -> str:
        """The git tree of ``commit`` with ``patches`` applied in order, written through the index under ``scratch``."""
        scratch.mkdir()
        index = scratch / "index"
        self._git("read-tree", commit, index=index)
        for number, patch in enumerate(text for text in patches if text):
            patch_file = scratch / f"{number:04d}.patch"
            patch_file.write_text(patch, encoding="utf-8")
            self._git("apply", _CACHED, "--whitespace=nowarn", str(patch_file), index=index)
        return self._git("write-tree", index=index).strip()

    def changed(self, component: str) -> Changes:
        """The files the worktree's change to ``component`` writes and deletes against its head."""
        listing = self._diff_since(component, "--no-renames", "--name-status")
        rows = [line.split("\t", 1) for line in listing.splitlines() if line.strip()]
        return Changes(
            written=tuple(path for status, path in rows if status != "D"),
            deleted=tuple(path for status, path in rows if status == "D"),
        )

    def _reset(self, commit: str) -> None:
        self._git("reset", "--hard", commit)
        kept = [f"--exclude=/{prefix}" for prefix, _target in linked_paths(self._common)]
        # Twice forced: a repository the agent nested in the tree goes too, or it would outlive the sync.
        self._git("clean", "-ffdx", _QUIET, *kept)

    def source_only(self, component: str, patch: str) -> tuple[str, tuple[str, ...]]:
        """``patch`` less its files outside ``component``'s paths, and the paths it left out: an agent's scratch (logs,
        probes, core dumps) committed beside its change never reaches a recipe, nor the apply that builds one."""
        paths = self._paths(component)
        own = [path for path in paths if not path.startswith(_EXCLUDE)]
        nested = [path.removeprefix(_EXCLUDE) for path in paths if path.startswith(_EXCLUDE)]
        kept, outside = [], []
        for names, section in _file_sections(patch):
            if any(_within(name, own) and not _within(name, nested) for name in names):
                kept.append(section)
            else:
                outside.append(names[-1])
        return "".join(kept), tuple(outside)

    def _diff_since(self, component: str, *options: str) -> str:
        return self._change(self._since(), self._paths(component), *options)

    def _change(self, since: str, paths: Sequence[str], *options: str, index: Path | None = None) -> str:
        """The diff of the worktree's files under ``paths`` against ``since``, a new file shown as created: each
        untracked one is marked intent-to-add by name (:data:`_ADD_BATCH` at a time), never by an ``add`` over a path
        the index tracks. A repository nested in the tree is neither marked (``ls-files`` lists one as its directory)
        nor looked into by the diff (:data:`_NO_NESTED`)."""
        listed = self._git("ls-files", "--others", "--exclude-standard", "-z", "--", *paths, index=index)
        untracked = [path for path in listed.split("\0") if path and not path.endswith("/")]
        for start in range(0, len(untracked), _ADD_BATCH):
            batch = untracked[start : start + _ADD_BATCH]
            self._git("--literal-pathspecs", _ADD, "-N", "--", *batch, index=index)
        return self._git(_DIFF, *options, _NO_NESTED, since, "--", *paths, index=index)

    def _synced(self) -> str | None:
        return self._git("for-each-ref", "--format=%(objectname)", _SYNCED).strip() or None

    def _since(self) -> str:
        """The commit a change in the worktree is made on: its last sync's, or the installed packages before one."""
        return self._synced() or BASE_BRANCH

    def _paths(self, component: str) -> tuple[str, ...]:
        """``component``'s package, the meta trees the source base laid out beside it (or every tree of its checkout),
        and its native tree, less the trees of other components inside them."""
        layout = COMPONENT_LAYOUTS.get(component)
        if layout is None:
            raise UnsupportedComponentError(f"{component} has no package layout")
        native = self._native.get(component)
        trees = [section.prefix for section in laid_sections(layout)] + ([native.root.prefix] if native else [])
        # A pathspec that names nothing fails the stage, and an install may ship no meta tree.
        held = self._git("ls-tree", "--name-only", BASE_BRANCH, "--", *trees).splitlines() if trees else []
        own = (layout.upstream_prefix, *held)
        return (*own, *(f"{_EXCLUDE}{tree}" for tree in self._nested(component, own)))

    def _nested(self, component: str, own: Sequence[str]) -> list[str]:
        """The trees of the other components that lie inside ``own``: a change there is theirs. A tree holds every
        path, so only the components the base laid out lie inside one."""
        names = [name for name in COMPONENT_LAYOUTS if name != component]
        if COMPONENT_LAYOUTS[component].source_base == TREE_BASE:
            names = [name for name in names if name in self._laid]
        others = [COMPONENT_LAYOUTS[name].upstream_prefix for name in names]
        others += [tree.root.prefix for name, tree in self._native.items() if name != component]
        inside = [PurePosixPath(path) for path in own]
        return [tree for tree in others if any(root in PurePosixPath(tree).parents for root in inside)]


__all__ = [
    "BASE_BRANCH",
    "HEAD_SUBJECT",
    "SKIPPED",
    "THIRD_PARTY_COPY",
    "LINKED_PATHS",
    "LAID_COMPONENTS",
    "OWN_GIT_ENTRIES",
    "BranchWorktree",
    "Changes",
    "SourceBase",
    "Upstream",
    "WorktreeError",
    "component_upstream",
    "installed_upstream",
    "keep_git_files_own",
    "source_unkept",
    "linked_paths",
    "with_optional_aiter",
]
