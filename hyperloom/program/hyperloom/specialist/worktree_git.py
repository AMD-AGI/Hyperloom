# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Git in the trees a specialist's change is made in and read from: the session's source base, a branch's worktree of
it, and an image's checkout. Each is run as :mod:`hyperloom.repo.isolated_git` describes; a branch's worktree, which
the agent writes, by :func:`~hyperloom_common.git_safety.app_git` alone.
"""

from __future__ import annotations

import stat
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from hyperloom_common.git_safety import (
    NO_EXCLUDES_FILE,
    app_git,
    check_session_repository,
    check_shared_repository,
    git_argv,
    git_dir_umask,
    git_env,
    trusted_admin_dir,
)
from hyperloom_common.shared_storage import SHARED_CHILD_UMASK
from hyperloom.repo.isolated_git import (
    SESSION_IDENTITY,
    INIT,
    blank_driver_programs,
    leading_options,
    trusting,
)

GIT_TIMEOUT_S = 300.0
# The bytes must reach the patch as they are on disk.
_FIXED_CONFIG = (
    "-c",
    "core.autocrlf=false",
    "-c",
    "core.safecrlf=false",
    "-c",
    "diff.noprefix=false",
    "-c",
    "diff.mnemonicPrefix=false",
)
_HEAD = "HEAD"
_REV_PARSE = "rev-parse"
_GIT_DIR = ".git"
_QUIET = "--quiet"
_DIFF = "diff"


class WorktreeError(RuntimeError):
    """A git command on the source base or a worktree failed."""


def _git(cwd: Path, *args: str, index: Path | None = None, common: Path | None = None, base: bool = False) -> str:
    """``git <args>`` in ``cwd``.

    With ``common``, ``cwd`` is a branch's worktree, which the agent writes, made from the repository whose git
    directory is ``common``: git runs by :func:`~hyperloom_common.git_safety.app_git`, against the worktree's admin
    directory only once it is proven the app's and ``common``'s, never against one the worktree's gitfile was pointed
    at. Otherwise ``cwd`` is the source base or an image's checkout: every driver program its config defines is blanked
    (:func:`~hyperloom.repo.isolated_git.blank_driver_programs`) and the tree is trusted whoever owns it
    (``safe.directory``), as an earlier leg that made it may have been another account; when ``cwd`` holds a shared
    repository (:func:`~hyperloom_common.git_safety.check_shared_repository`), what git reads besides objects and refs
    must be its maker's alone, or nothing runs, and git is pinned to that git directory (``GIT_COMMON_DIR``) and runs
    under the shared child umask, so the admin directory of a worktree it adds is the group's. With ``base``, ``cwd``
    is the source base, which below shared storage must be such a repository
    (:func:`~hyperloom_common.git_safety.check_session_repository`). Either way no program the config names runs. An
    ``init`` runs under :func:`~hyperloom_common.git_safety.git_dir_umask`, any other command under this process's
    umask, or the shared child umask there."""
    pinned = SESSION_IDENTITY if index is None else {**SESSION_IDENTITY, "GIT_INDEX_FILE": str(index)}
    if common is not None:
        return _worktree_git(cwd, common, args, pinned)
    umask = git_dir_umask() if tuple(args[: len(INIT)]) == INIT else -1
    shared = _base_is_shared if base else _shared_git_dir
    try:
        if shared(cwd):
            pinned = {**pinned, "GIT_COMMON_DIR": str(cwd / _GIT_DIR)}
            umask = SHARED_CHILD_UMASK
    except OSError as error:
        raise WorktreeError(f"git in {cwd} was refused: {error}") from error
    env = git_env(**pinned)
    trusted = trusting(cwd)
    try:
        blanked = blank_driver_programs(cwd, env, *trusted, *leading_options(args))
    except (OSError, subprocess.SubprocessError) as error:
        raise WorktreeError(f"git config in {cwd} cannot be read to blank its filter drivers: {error}") from error
    done = subprocess.run(
        git_argv(*trusted, *_FIXED_CONFIG, *blanked, *args),
        cwd=cwd,
        env=env,
        umask=umask,
        capture_output=True,
        timeout=GIT_TIMEOUT_S,
        check=False,
    )
    if done.returncode != 0:
        raise WorktreeError(f"git {args[0]} in {cwd} exited {done.returncode}: {done.stderr.decode(errors='replace')}")
    return done.stdout.decode()


def _base_is_shared(cwd: Path) -> bool:
    """Whether the source base ``cwd`` holds a shared repository, checked before git runs there as a session's
    (:func:`~hyperloom_common.git_safety.check_session_repository`).

    Raises:
        OSError: It holds state another account could have written, or lies below shared storage and is not laid out
            shared or has a ``.git`` that is no directory.
    """
    return check_session_repository(cwd / _GIT_DIR) is not None


def _shared_git_dir(cwd: Path) -> bool:
    """Whether ``cwd`` holds the git directory of a shared repository, checked before git runs there
    (:func:`~hyperloom_common.git_safety.check_shared_repository`).

    Raises:
        OSError: It holds state another account could have written.
    """
    try:
        info = (cwd / _GIT_DIR).lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(info.st_mode) and check_shared_repository(cwd / _GIT_DIR) is not None


def _worktree_git(worktree: Path, common: Path, args: Sequence[str], pinned: Mapping[str, str]) -> str:
    """``git <args>`` in the branch worktree ``worktree`` by ``app_git``; raises :class:`WorktreeError` when it fails
    or is refused, the worktree's git metadata not being the app's. ``app_git`` allows no transport, so a promisor
    remote's lazy fetch starts nothing either."""
    env = {**pinned, "LC_ALL": "C"}
    try:
        admin = trusted_admin_dir(worktree, common)
        done = app_git(worktree, *NO_EXCLUDES_FILE, *_FIXED_CONFIG, *args, timeout=GIT_TIMEOUT_S, env=env, admin=admin)
    except (OSError, subprocess.SubprocessError) as error:
        raise WorktreeError(f"git {args[0]} in {worktree} was refused: {error}") from error
    if done.returncode != 0:
        raise WorktreeError(
            f"git {args[0]} in {worktree} exited {done.returncode}: {done.stderr.strip()}{_blanked(worktree, common)}"
        )
    return done.stdout


def _blanked(worktree: Path, common: Path) -> str:
    """What a failed command in ``worktree`` was not allowed to run: the driver programs the repository's config names,
    which ``app_git`` ran as empty, so a command that needs one (a required filter) fails; ``""`` when it names none."""
    try:
        admin = trusted_admin_dir(worktree, common)
        pairs = blank_driver_programs(
            worktree, git_env(GIT_COMMON_DIR=str(admin.parent.parent)), "--git-dir", str(admin)
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    keys = sorted({setting.partition("=")[0] for setting in pairs[1::2]})
    if not keys:
        return ""
    return f" (the app runs no program a repository's config names; it ran these as empty: {', '.join(keys)})"
