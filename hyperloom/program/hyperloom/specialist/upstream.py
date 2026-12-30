# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where an installed package's sources came from: the upstream repository and the full commit, which a recipe pins a
component to. A source build's version names the commit, which the checkout the package is installed from or, for a
wheel, the image's reference or the repository resolves; a release's version names none, and its commit is the ``HEAD``
of the checkout it is installed in place from or the one the tag of its version names, once the installed files are
shown to be that commit's.
"""

from __future__ import annotations

import functools
import hashlib
import http.client
import importlib.metadata
import logging
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.contracts.sources import SourceRoot, source_roots
from hyperloom.measure.compile import COMPONENT_LAYOUTS, PackageBase
from hyperloom.measure.pins import ImagePinError, active_image
from hyperloom.repo.isolated_git import INIT
from hyperloom.specialist.worktree_git import WorktreeError, _git
from hyperloom_common.git_safety import git_argv, git_env

logger = logging.getLogger(__name__)

#: Built files a text patch can never change.
SKIPPED = ("__pycache__", "*.pyc", "*.pyo", "*.so", "*.a", "*.o", "*.co", "*.hsaco")
#: The commit a source build's version names, as setuptools-scm writes it: ``0.5.21.dev20261008+g11b1fb21de``.
_BUILT_FROM = re.compile(r"\+g([0-9a-f]{7,40})")
_HEAD = "HEAD"
_REV_PARSE = "rev-parse"
_QUIET = "--quiet"


@dataclass(frozen=True)
class Upstream:
    """The repository and the full commit an installed package was built from."""

    repo: str
    commit: str


def installed_upstream(package: PackageBase) -> Upstream | None:
    """Where ``package`` was built from: the commit its version names, resolved in the checkout it is installed from,
    and that checkout's origin; for a wheel, which has no checkout and ships no full commit, see
    :func:`_wheel_upstream`; for an install whose version names no commit (a release), see :func:`_release`.
    ``None`` when the package has no version or none of them resolves a commit."""
    named = _BUILT_FROM.search(package.dist_version or "")
    if named is None:
        return _release(package).upstream if package.dist_version else None
    abbreviated = named.group(1)
    return _checkout_upstream(package.path, abbreviated) or _wheel_upstream(
        package.path, package.dist_name, abbreviated
    )


def _checkout_upstream(path: Path, abbreviated: str) -> Upstream | None:
    # The image's checkout may belong to another user, and the system or global config that trusted it is not read.
    trusted = ("-c", "safe.directory=*")
    try:
        commit = _git(path, *trusted, _REV_PARSE, _VERIFY, _QUIET, f"{abbreviated}^{{commit}}").strip()
        repo = _git(path, *trusted, "remote", "get-url", "origin").strip()
    except WorktreeError:
        return None
    return Upstream(repo, commit) if commit and repo else None


#: A full commit standing alone in an image reference (``vllm-openai-rocm:nightly-rocm100-<commit>``), not inside a
#: longer hex run such as a digest.
_FULL_COMMIT = re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])")
_GITHUB_REPO = re.compile(r"https://github\.com/[\w.-]+/[\w.-]+")
#: The first line of a commit's ``.patch`` on GitHub, as ``git format-patch`` writes it.
_PATCH_FROM = re.compile(r"From (?P<commit>[0-9a-f]{40}) ")
PATCH_TIMEOUT_S = 10.0
_PATCH_HEAD_BYTES = 128
_VERIFY = "--verify"
#: How bytes that are no text are decoded: lossily, never refused.
_LOSSY = "replace"


#: Each wheel's upstream once resolved, by :func:`_wheel_upstream`'s arguments.
_RESOLVED: dict[tuple[Path, str | None, str], Upstream] = {}


def _wheel_upstream(path: Path, dist_name: str | None, abbreviated: str) -> Upstream | None:
    """The upstream of the wheel installed at ``path``: the GitHub repository its metadata declares, at the full commit
    the active image's reference names when it starts with ``abbreviated``, else the one that repository resolves
    ``abbreviated`` to. Kept once resolved, as the image and the wheel stay the same for the process and the lookup is
    a network call; one that failed is made again at the next call, as GitHub may answer it then."""
    key = (path, dist_name, abbreviated)
    if key in _RESOLVED:
        return _RESOLVED[key]
    repo = _declared_repo(path, dist_name)
    if repo is None:
        return None
    commit = _image_commit(abbreviated) or _github_commit(repo, abbreviated)
    if commit is None:
        return None
    _RESOLVED[key] = Upstream(repo, commit)
    return _RESOLVED[key]


def _declared_repo(path: Path, dist_name: str | None) -> str | None:
    """The GitHub repository the distribution ``dist_name`` beside ``path`` declares as a project URL."""
    found = _distribution(path, dist_name)
    if found is None:
        return None
    declared = [entry.split(",", 1)[-1].strip().rstrip("/") for entry in found.metadata.get_all("Project-URL") or []]
    return next((url for url in declared if _GITHUB_REPO.fullmatch(url)), None)


def _distribution(path: Path, dist_name: str | None) -> importlib.metadata.Distribution | None:
    """The distribution ``dist_name`` installed beside ``path``; ``None`` when its metadata is not there."""
    if dist_name is None:
        return None
    return next(iter(importlib.metadata.distributions(name=dist_name, path=[str(path.parent)])), None)


def _image_commit(abbreviated: str) -> str | None:
    try:
        reference = active_image().ref
    except ImagePinError:
        return None
    return next((commit for commit in _FULL_COMMIT.findall(reference) if commit.startswith(abbreviated)), None)


def _github_commit(repo: str, abbreviated: str) -> str | None:
    named = _PATCH_FROM.match(_patch_head(f"{repo}/commit/{abbreviated}.patch") or "")
    return named["commit"] if named and named["commit"].startswith(abbreviated) else None


def _patch_head(url: str) -> str | None:
    """The first line of the patch at ``url``, ``None`` when it cannot be read."""
    try:
        with urllib.request.urlopen(url, timeout=PATCH_TIMEOUT_S) as reply:
            return reply.readline(_PATCH_HEAD_BYTES).decode("ascii", _LOSSY)
    except (OSError, http.client.HTTPException) as error:
        logger.warning("cannot read %s, so its commit stays unresolved: %s", url, error)
        return None


#: How long one git command may take to read a release's tag from its repository.
TAG_TIMEOUT_S = 30.0
#: How often a release's tag is read from its repository before a failure to read it stands, and the wait in between;
#: a read that ran out of :data:`TAG_TIMEOUT_S` stands at once.
TAG_ATTEMPTS = 3
TAG_PAUSE_S = 2.0
#: What git says of a repository that asks who is reading, as GitHub does of one that does not exist or is not public.
_LOGIN_ASKED = "could not read Username"
_LS_TREE = ("ls-tree", "-r", "-z")


@dataclass(frozen=True)
class _Release:
    """What is settled of an install whose version names no commit: its upstream, or ``why`` it has none."""

    upstream: Upstream | None
    why: str = ""


class _NoUpstream(Exception):
    """Why a release names no upstream commit, as its install, its repository and this host settle it."""


class _Unanswered(_NoUpstream):
    """A git command that read a release's tag ran out of its time."""


#: Each release by its package's path and version.
_RELEASES: dict[tuple[Path, str], _Release] = {}
_RELEASE_LOCK = threading.Lock()


def _release(package: PackageBase) -> _Release:
    """What is settled of the install ``package``, whose version names no commit (``0.35.0+rocm101``): the upstream
    of the checkout it is installed in place from (:func:`_in_place_upstream`), else the one the tag of its version
    names (:func:`_tagged_upstream`), else why it has none, which is logged. An install that cannot be read has none
    either, and the error is the reason: a file of it or its checkout's git that fails or runs out of its time, a
    listing of the checkout that is no text. Settled once for the process and under a lock, so a session's specialists
    ask the repository once between them, whatever it answered."""
    key = (package.path, package.dist_version or "")
    with _RELEASE_LOCK:
        if key not in _RELEASES:
            try:
                layout = _layout(package)
                found = _Release(_in_place_upstream(layout, package) or _tagged_upstream(layout, package))
            except _NoUpstream as none:
                found = _Release(None, f"its version names none, and {none}")
            except (OSError, UnicodeDecodeError, subprocess.SubprocessError) as error:
                unread = f"{type(error).__name__}: {error}"
                found = _Release(None, f"its version names none, and its install cannot be read ({unread})")
            if found.upstream is None:
                logger.warning("%s names no upstream commit: %s", package.path, found.why)
            _RELEASES[key] = found
        return _RELEASES[key]


def unresolved_release(package: PackageBase) -> str:
    """Why :func:`installed_upstream` names no upstream of ``package`` when its version names no commit, for a refusal
    to say; ``""`` for a package with no version or one whose version names a commit, of which the caller says its
    own."""
    if not package.dist_version or _BUILT_FROM.search(package.dist_version):
        return ""
    return _release(package).why


def _layout(package: PackageBase) -> ComponentLayoutSpec:
    """The layout of the component ``package`` is an install of.

    Raises:
        _NoUpstream: No component's layout describes it.
    """
    layout = next((known for known in COMPONENT_LAYOUTS.values() if known.import_name == package.import_name), None)
    if layout is None:
        raise _NoUpstream("no component's layout describes it")
    return layout


def _in_place_upstream(layout: ComponentLayoutSpec, package: PackageBase) -> Upstream | None:
    """The ``HEAD`` and origin of the checkout ``package`` is installed in place from. A checkout counts only when its
    ``HEAD`` holds source files of every tree the source base lays out of it and each is there unchanged
    (:func:`_unlike`): an environment inside some other repository is none, and a changed tree is not that commit's.
    The files are read against the blobs of ``HEAD``'s tree, so nothing is written in the checkout, its index
    included."""
    try:
        listed = _git(package.path, "-c", "safe.directory=*", *_LS_TREE, "--full-tree", _HEAD)
        unlike = _unlike(layout, package, _blobs(listed), "the checkout's HEAD")
    except (WorktreeError, subprocess.TimeoutExpired, _NoUpstream):
        return None
    return None if unlike else _checkout_upstream(package.path, _HEAD)


def _tagged_upstream(layout: ComponentLayoutSpec, package: PackageBase) -> Upstream:
    """The upstream of the release wheel ``package`` by the tag of its public version (``v0.35.0``) in its repository
    (:func:`_repository`): the tag's commit, taken only when every tree the source base lays out of the package holds
    source files of the tag and every one of them is installed unchanged (:func:`_unlike`). That proves the commit's
    sources are the installed ones, not that the installed files are all the commit's: a tuned file may be the image's
    own, which the base lays out as the image has it, and a wheel also holds files its build made or pulled in (a
    generated version file, third-party sources), which the base lays out too and the commit does not hold.

    Raises:
        _NoUpstream: There is no repository to ask (:func:`_repository`), it has no such tag or the tag cannot be
            read (:func:`_tag_tree`), or a tree laid out is not the tag's.
    """
    repo = _repository(layout, package)
    tag = "v" + (package.dist_version or "").partition("+")[0]
    held = _tag_tree(repo, tag)
    if held is None:
        raise _NoUpstream(f"{repo} has no tag {tag}")
    commit, blobs = held
    differing = _unlike(layout, package, blobs, f"tag {tag} of {repo}")
    if differing:
        some = ", ".join(differing[:5])
        raise _NoUpstream(f"{len(differing)} source files of tag {tag} of {repo} are not installed unchanged ({some})")
    return Upstream(repo, commit)


def _unlike(layout: ComponentLayoutSpec, package: PackageBase, blobs: Mapping[str, str], named: str) -> list[str]:
    """The upstream paths of the source files ``blobs``, the tree ``named`` of the upstream repository, holds of the
    trees the source base lays out of ``package`` that are not installed unchanged: the package's directory and each
    meta tree the install has (aiter's ``csrc`` and ``hsa``), the files ``layout`` names as tuned aside
    (:func:`_changed`).

    Raises:
        _NoUpstream: ``blobs`` holds no source file of one of those trees, so nothing of it would be compared.
    """
    installed, *metas = source_roots(layout, package.path)
    laid = (installed, *(meta for meta in metas if meta.path.is_dir()))
    return sorted(path for root in laid for path in _differing(layout, root, blobs, named))


def _differing(layout: ComponentLayoutSpec, root: SourceRoot, blobs: Mapping[str, str], named: str) -> list[str]:
    """The upstream paths of the source files ``blobs`` holds under ``root`` that are not installed there unchanged,
    the files ``layout`` names as tuned aside.

    Raises:
        _NoUpstream: ``blobs``, the tree ``named``, holds no source file under ``root``, so nothing would be compared.
    """
    prefix = f"{root.prefix}/"
    sources = _sources({path[len(prefix) :]: blob for path, blob in blobs.items() if path.startswith(prefix)})
    if not sources:
        raise _NoUpstream(f"{named} holds no source file under {root.prefix}")
    return [prefix + path for path in _changed(layout, root, sources)]


def _repository(layout: ComponentLayoutSpec, package: PackageBase) -> str:
    """The repository to ask the tag of the release wheel ``package`` of: the GitHub repository its metadata declares,
    or the one ``layout`` names for a component whose wheel declares none.

    Raises:
        _NoUpstream: The package has no metadata beside it, or neither names a repository.
    """
    if _distribution(package.path, package.dist_name) is None:
        raise _NoUpstream("its metadata is not installed beside it")
    repo = _declared_repo(package.path, package.dist_name) or layout.repository
    if not repo:
        raise _NoUpstream("its metadata declares no GitHub repository")
    return repo


def _sources(blobs: Mapping[str, str]) -> dict[str, str]:
    """The files of ``blobs`` that are sources. Built files (:data:`SKIPPED`) are none: the runtime builds them again,
    and no patch changes one."""
    built = shutil.ignore_patterns(*SKIPPED)
    return {path: blob for path, blob in blobs.items() if not built("", list(PurePosixPath(path).parts))}


def _changed(layout: ComponentLayoutSpec, root: SourceRoot, sources: Mapping[str, str]) -> list[str]:
    """The paths of ``sources`` whose file in the tree ``root`` is not that blob: changed, or not there. The files
    ``layout`` names as tuned (aiter's tuned tables) are left out, and how many differ is logged: tuning and an
    image's build rewrite them in place, and a table reaches a test as a kernel artifact, so one that is not the
    commit's says nothing of the sources."""
    changed = [path for path, blob in sources.items() if _blob(root.path / path) != blob]
    rewritten = {path for path in changed if layout.tuned_by(f"{root.prefix}/{path}")}
    if rewritten:
        logger.info(
            "%d tuned files below %s are not the commit's and are left out of the comparison with it",
            len(rewritten),
            root.path,
        )
    return [path for path in changed if path not in rewritten]


def _blobs(listed: str) -> dict[str, str]:
    """The blob of every regular file a ``git ls-tree -r -z`` listed, by path. A regular file's mode is 100644 or
    100755; a link or a submodule is no file an install holds."""
    entries = (entry.partition("\t") for entry in listed.split("\0") if entry)
    return {path: mode.split()[2] for mode, _tab, path in entries if mode.startswith("100")}


def _blob(path: Path) -> str | None:
    """The id git gives the contents of the file at ``path``; ``None`` when it cannot be read."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _tag_tree(repo: str, tag: str) -> tuple[str, dict[str, str]] | None:
    """The commit the tag ``tag`` of the repository ``repo`` names and the blob of every regular file its tree holds,
    by path; ``None`` when ``repo`` has no such tag (:func:`_read_tag`). A read that fails is made again from its
    start after :data:`TAG_PAUSE_S`, :data:`TAG_ATTEMPTS` reads in all: what git says does not tell a network that
    failed for a moment from a repository that refuses, and the caller keeps the outcome for the process. A read whose
    git command ran out of its time is not made again: a host that does not answer would hold the session's start
    that long for every read.

    Raises:
        _Unanswered: A read ran out of its time.
        _NoUpstream: Every read failed; why the last one did is the reason.
    """
    for _read in range(TAG_ATTEMPTS - 1):
        try:
            return _read_tag(repo, tag)
        except _Unanswered:
            raise
        except _NoUpstream as failed:
            logger.info("tag %s of %s is read again in %.0f s: %s", tag, repo, TAG_PAUSE_S, failed)
            time.sleep(TAG_PAUSE_S)
    return _read_tag(repo, tag)


def _read_tag(repo: str, tag: str) -> tuple[str, dict[str, str]] | None:
    """One read of the tag ``tag`` of ``repo`` (:func:`_tag_tree`). The tag is fetched without its blobs into a
    scratch repository of this read's own, as a git command stopped at its timeout leaves its locks behind; the
    scratch repository is dropped, and one that cannot be dropped is left.

    Raises:
        _NoUpstream: A git command failed (:func:`_upstream_git`): ``repo`` did not answer, is no repository or not
            public, or the tag names no commit; or no scratch repository could be made.
    """
    ref = f"refs/tags/{tag}"
    try:
        with tempfile.TemporaryDirectory(prefix="hyperloom-tag-", ignore_cleanup_errors=True) as scratch:
            git = functools.partial(_upstream_git, Path(scratch), repo)
            if not git("ls-remote", repo, ref).strip():
                return None
            git(*INIT, _QUIET, "--bare")
            git("fetch", _QUIET, "--depth", "1", "--filter=blob:none", repo, ref)
            commit = git(_REV_PARSE, _VERIFY, _QUIET, "FETCH_HEAD^{commit}").strip()
            return commit, _blobs(git(*_LS_TREE, commit))
    except OSError as error:
        raise _NoUpstream(f"no scratch repository to read {ref} of {repo} into: {error}") from error


def _upstream_git(cwd: Path, repo: str, *args: str) -> str:
    """``git <args>`` in the scratch directory ``cwd``, allowed the one transport the URL of ``repo`` names and no
    question to a terminal.

    Raises:
        _Unanswered: It took longer than :data:`TAG_TIMEOUT_S`.
        _NoUpstream: It could not run on this host, or failed: what git said is the reason.
    """
    env = git_env(GIT_ALLOW_PROTOCOL=urllib.parse.urlsplit(repo).scheme, GIT_TERMINAL_PROMPT="0")
    argv, limit = git_argv(*args), TAG_TIMEOUT_S
    try:
        done = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, timeout=limit, check=False)
    except subprocess.TimeoutExpired as error:
        raise _Unanswered(f"git {args[0]} of {repo} did not finish in {limit:.0f} s") from error
    except (OSError, subprocess.SubprocessError) as error:
        raise _NoUpstream(f"git {args[0]} of {repo} did not run on this host: {error}") from error
    if done.returncode != 0:
        detail = " ".join(done.stderr.decode(errors=_LOSSY).split())
        failed = f"git {args[0]} of {repo} exited {done.returncode}: {detail}"
        raise _NoUpstream(f"{failed} (it does not exist or is not public)" if _LOGIN_ASKED in detail else failed)
    return done.stdout.decode(errors=_LOSSY)
