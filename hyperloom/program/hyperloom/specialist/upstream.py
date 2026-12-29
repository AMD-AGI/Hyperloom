# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where an installed package's sources came from: the upstream repository and the full commit, which a recipe pins a
component to. A source build's version names the commit, which the checkout the package is installed from or, for a
wheel, the image's reference or the repository resolves; a release's version names none, and its commit is the one its
install records or the tag of its version names, once the installed files are shown to be that tag's.
"""

from __future__ import annotations

import functools
import hashlib
import http.client
import importlib.metadata
import json
import logging
import math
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

from hyperloom.build_runtime.targeted_build import AITER_DEFAULT_REPO
from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.contracts.sources import SourceRoot, source_roots
from hyperloom.measure.compile import COMPONENT_LAYOUTS, PackageBase
from hyperloom.measure.framework.base import image_configs
from hyperloom.measure.pins import ImagePinError, active_image
from hyperloom.repo.isolated_git import INIT
from hyperloom.specialist.worktree_git import _HEAD, _QUIET, _REV_PARSE, WorktreeError, _git
from hyperloom_common.git_safety import git_argv, git_env

logger = logging.getLogger(__name__)

#: Built files a text patch can never change.
SKIPPED = ("__pycache__", "*.pyc", "*.pyo", "*.so", "*.a", "*.o", "*.co", "*.hsaco")
#: The commit a source build's version names, as setuptools-scm writes it: ``0.5.21.dev20261008+g11b1fb21de``.
_BUILT_FROM = re.compile(r"\+g([0-9a-f]{7,40})")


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
#: How long a release whose repository did not answer stays unresolved before the repository is asked again.
TAG_RETRY_S = 300.0
#: What git says of a repository it did not reach, by name, by connection or through the transfer: a failure of the
#: network. Whatever else it fails with is an answer: the repository's (it is none, or not public) or this host's.
_UNREACHED = re.compile(
    r"unable to access|Could not resolve host|Failed to connect|Connection (?:timed out|refused|reset)"
    r"|hung up unexpectedly|early EOF|RPC failed|unexpected disconnect"
)
#: What git says of a repository that asks who is reading, as GitHub does of one that does not exist or is not public.
_LOGIN_ASKED = "could not read Username"
_LS_TREE = ("ls-tree", "-r", "-z")
#: The repository of a package whose wheel declares none, by the package's import name.
_UNDECLARED_REPOS = {"aiter": AITER_DEFAULT_REPO}


@dataclass(frozen=True)
class _Release:
    """What is settled of an install whose version names no commit: its upstream, or ``why`` it has none. ``asked`` is
    when its repository failed to answer, ``inf`` once the install or the repository settled it, which holds for the
    process."""

    upstream: Upstream | None
    why: str = ""
    asked: float = math.inf


class _NoUpstream(Exception):
    """Why a release names no upstream commit, as its install, its repository and this host settle it."""


class _Unanswered(Exception):
    """How the repository of a release was not reached: a failure of the network, which settles nothing."""


#: Each release by its package's path and version.
_RELEASES: dict[tuple[Path, str], _Release] = {}
_RELEASE_LOCK = threading.Lock()


def _release(package: PackageBase) -> _Release:
    """What is settled of the install ``package``, whose version names no commit (``0.35.0+rocm101``): the upstream
    its install records (:func:`_recorded_upstream`), else that of the checkout it is installed in place from
    (:func:`_in_place_upstream`), else the one the tag of its version names (:func:`_tagged_upstream`), else why it
    has none, which is logged. Settled once for the process and under a lock,
    so a session's specialists ask the repository once between them. A repository the network did not reach settles
    nothing: it leaves the release without an upstream and is asked again only after :data:`TAG_RETRY_S`."""
    key = (package.path, package.dist_version or "")
    with _RELEASE_LOCK:
        found = _RELEASES.get(key)
        if found is not None and time.monotonic() - found.asked < TAG_RETRY_S:
            return found
        try:
            recorded = _recorded_upstream(package) or _in_place_upstream(package)
            found = _Release(recorded or _tagged_upstream(package))
        except _NoUpstream as none:
            found = _Release(None, f"its version names none, its install records none, and {none}")
        except _Unanswered as error:
            why = f"its repository did not answer, which is a failure of the network and says nothing of the install: {error}"
            found = _Release(None, why, time.monotonic())
        if found.upstream is None:
            logger.warning("%s names no upstream commit: %s", package.path, found.why)
        _RELEASES[key] = found
        return found


def unresolved_release(package: PackageBase) -> str:
    """Why :func:`installed_upstream` names no upstream of ``package`` when its version names no commit, for a refusal
    to say; ``""`` for a package with no version or one whose version names a commit, of which the caller says its
    own."""
    if not package.dist_version or _BUILT_FROM.search(package.dist_version):
        return ""
    return _release(package).why


def ask_again(package: PackageBase) -> bool:
    """Forget that the repository of the release ``package`` did not answer, so the next lookup asks it again;
    whether it had not answered."""
    key = (package.path, package.dist_version or "")
    with _RELEASE_LOCK:
        unanswered = key in _RELEASES and _RELEASES[key].asked != math.inf
        if unanswered:
            del _RELEASES[key]
        return unanswered


def _recorded_upstream(package: PackageBase) -> Upstream | None:
    """What the install of ``package`` itself records: the GitHub repository and commit pip installed it from (PEP 610
    ``vcs_info``). A commit pip recorded of anything but a GitHub repository (a path, another host) is not taken, as
    no other source of a wheel's repository names one (:func:`_declared_repo`). The hash of the archive a wheel was
    installed from (``archive_info``) is no commit."""
    found = _distribution(package.path, package.dist_name)
    try:
        direct = json.loads((found.read_text("direct_url.json") if found else None) or "{}")
    except (OSError, ValueError):
        direct = {}
    direct = direct if isinstance(direct, dict) else {}
    vcs = direct.get("vcs_info")
    commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
    repo = str(direct.get("url")).rstrip("/")
    if isinstance(commit, str) and _FULL_COMMIT.fullmatch(commit) and _GITHUB_REPO.fullmatch(repo):
        return Upstream(repo, commit)
    return None


def _in_place_upstream(package: PackageBase) -> Upstream | None:
    """The ``HEAD`` and origin of the checkout ``package`` is installed in place from. A checkout counts only when its
    ``HEAD`` holds source files of the package's directory and each is there unchanged, aiter's tuned tables aside
    (:func:`_changed`): an environment inside some other repository is none, and a changed tree is not that
    commit's. The files are read against the blobs of ``HEAD``'s tree, so nothing is written in the checkout, its
    index included."""
    try:
        listed = _git(package.path, "-c", "safe.directory=*", *_LS_TREE, _HEAD)
    except (WorktreeError, subprocess.TimeoutExpired):
        return None
    sources = _sources(_blobs(listed))
    if not sources or _changed(package.path, sources):
        return None
    return _checkout_upstream(package.path, _HEAD)


def _tagged_upstream(package: PackageBase) -> Upstream:
    """The upstream of the release wheel ``package`` by the tag of its public version (``v0.35.0``) in its repository
    (:func:`_repository`): the tag's commit, taken only when the package's directory, and each meta tree the source
    base lays out beside it, holds source files of the tag and every one of them is installed unchanged, aiter's
    tuned tables aside (:func:`_changed`). That proves the commit's sources are the installed ones, not that the
    installed files are all the commit's: the tables may be the image's own, which the base lays out as the image has
    them, and a wheel also holds files its build made or pulled in (a generated version file, third-party sources),
    which the base lays out too and the commit does not hold.

    Raises:
        _NoUpstream: There is no repository to ask (:func:`_repository`), it has no such tag or the tag cannot be
            read (:func:`_tag_tree`), or a tree laid out is not the tag's.
        _Unanswered: The network did not reach the repository (:func:`_tag_tree`).
    """
    layout, repo = _repository(package)
    tag = "v" + (package.dist_version or "").partition("+")[0]
    held = _tag_tree(repo, tag)
    if held is None:
        raise _NoUpstream(f"{repo} has no tag {tag}")
    commit, blobs = held
    installed, *metas = source_roots(layout, package.path)
    laid = (installed, *(meta for meta in metas if meta.path.is_dir()))
    differing = sorted(path for root in laid for path in _differing(root, blobs, f"tag {tag} of {repo}"))
    if differing:
        some = ", ".join(differing[:5])
        raise _NoUpstream(f"{len(differing)} source files of tag {tag} of {repo} are not installed unchanged ({some})")
    return Upstream(repo, commit)


def _differing(root: SourceRoot, blobs: Mapping[str, str], named: str) -> list[str]:
    """The upstream paths of the source files ``blobs`` holds under ``root`` that are not installed there unchanged.

    Raises:
        _NoUpstream: ``blobs``, the tree ``named``, holds no source file under ``root``, so nothing would be compared.
    """
    prefix = f"{root.prefix}/"
    sources = _sources({path[len(prefix) :]: blob for path, blob in blobs.items() if path.startswith(prefix)})
    if not sources:
        raise _NoUpstream(f"{named} holds no source file under {root.prefix}")
    return [prefix + path for path in _changed(root.path, sources)]


def _repository(package: PackageBase) -> tuple[ComponentLayoutSpec, str]:
    """The layout of the release wheel ``package`` and the GitHub repository to ask its tag of: the one its metadata
    declares, or :data:`_UNDECLARED_REPOS` names for one that declares none.

    Raises:
        _NoUpstream: The package has no layout, no metadata beside it, or no repository.
    """
    layout = next((known for known in COMPONENT_LAYOUTS.values() if known.import_name == package.import_name), None)
    if layout is None:
        raise _NoUpstream("no component's layout describes it")
    if _distribution(package.path, package.dist_name) is None:
        raise _NoUpstream("its metadata is not installed beside it")
    repo = _declared_repo(package.path, package.dist_name) or _UNDECLARED_REPOS.get(package.import_name)
    if repo is None:
        raise _NoUpstream("its metadata declares no GitHub repository")
    return layout, repo


def _sources(blobs: Mapping[str, str]) -> dict[str, str]:
    """The files of ``blobs`` that are sources. Built files (:data:`SKIPPED`) are none: the runtime builds them again,
    and no patch changes one."""
    built = shutil.ignore_patterns(*SKIPPED)
    return {path: blob for path, blob in blobs.items() if not built("", list(PurePosixPath(path).parts))}


def _changed(directory: Path, sources: Mapping[str, str]) -> list[str]:
    """The paths of ``sources`` whose file in ``directory`` is not that blob: changed, or not there. The tuned tables
    of the image's aiter (:func:`~hyperloom.measure.framework.base.image_configs`) are left out, and how many differ
    is logged: tuning and an image's build rewrite them in place, and a table reaches a test as a kernel artifact, so
    one that is not the commit's says nothing of the sources."""
    changed = [path for path, blob in sources.items() if _blob(directory / path) != blob]
    tables = image_configs().resolve()
    rewritten = {path for path in changed if (directory / path).resolve().is_relative_to(tables)}
    if rewritten:
        logger.info(
            "%d tuned table files below %s are not the commit's and are left out of the comparison of %s with it",
            len(rewritten),
            tables,
            directory,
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
    by path; ``None`` when ``repo`` has no such tag. The tag is fetched without its blobs into a scratch repository,
    which is dropped; one that cannot be dropped is left.

    Raises:
        _NoUpstream: ``repo`` or this host refused (:func:`_upstream_git`): it is no repository or not public, the
            tag names no commit, or no scratch repository could be made.
        _Unanswered: The network did not reach ``repo`` (:func:`_upstream_git`).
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
        _NoUpstream: It could not run on this host, or failed with anything but the network's failure: what git
            said is the reason.
        _Unanswered: It took longer than :data:`TAG_TIMEOUT_S`, or failed saying it did not reach the repository
            (:data:`_UNREACHED`).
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
        if _UNREACHED.search(detail):
            raise _Unanswered(failed)
        raise _NoUpstream(f"{failed} (it does not exist or is not public)" if _LOGIN_ASKED in detail else failed)
    return done.stdout.decode(errors=_LOSSY)
