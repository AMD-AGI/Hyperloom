# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The baseline of a session whose framework checkout is the model its server loads (a Loom package).

A session commits each source patch it keeps on the checkout and records the commit as its stack entry's
``base_sha``, so the checkout before the first of them is what the baseline served. The sweep checks that commit out
as a detached worktree in its workspace and links local package artifacts into it (ignored weights and untracked
Hugging Face tokenizer files), so its baseline arm serves the session's base while its optimized arm serves the
checkout as the session left it.
"""

from __future__ import annotations

import os
import subprocess  # nosec B404 - git on the session's own framework checkout
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Mapping

_SOURCE_PATCH = "source_patch"
_GIT_TIMEOUT_SEC = 120.0
_HF_TOKENIZER_FILES = frozenset(
    {
        "added_tokens.json",
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "spiece.model",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "vocab.json",
        "vocab.txt",
    }
)
#: The baseline worktree's directory in the sweep's workspace.
BASELINE_SOURCE_DIR = "baseline_source"


class ServedSourceError(RuntimeError):
    """The session's baseline package could not be prepared."""


def _normalized_root(root: object) -> Path | None:
    if not isinstance(root, str) or not root.strip():
        return None
    try:
        return Path(root.strip()).resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def kept_source_commits(stack: Sequence[Mapping[str, Any]], root: str) -> list[str]:
    """The commits of the source patches the session kept on the checkout at ``root``, in the order it kept them."""
    normalized = _normalized_root(root)
    if normalized is None:
        return []
    return [
        str(entry["base_sha"])
        for entry in stack
        if entry.get("lever_kind") == _SOURCE_PATCH
        and entry.get("base_sha")
        and _normalized_root(entry.get("framework_root")) == normalized
    ]


def _git(root: Path, *args: str) -> str:
    try:
        done = subprocess.run(  # nosec B603 B607 - fixed git subcommands on a path the session owns
            ["git", "-C", str(root), *args], capture_output=True, timeout=_GIT_TIMEOUT_SEC, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ServedSourceError(f"git {' '.join(args)} in {root}: {exc}") from exc
    if done.returncode != 0:
        raise ServedSourceError(
            f"git {' '.join(args)} in {root} exited {done.returncode}: {os.fsdecode(done.stderr).strip()[-400:]}"
        )
    return os.fsdecode(done.stdout)


def _link_package_artifacts(root: Path, checkout: Path) -> None:
    # Link individual entries so a directory link cannot expose later tracked files to the baseline.
    ignored = _git(root, "ls-files", "-z", "--others", "--ignored", "--exclude-standard")
    tokenizer = _git(root, "ls-files", "-z", "--others", "--exclude-standard", "--", *sorted(_HF_TOKENIZER_FILES))
    for name in ignored.split("\0"):
        if name and not name.endswith("/"):
            _link_artifact(root, checkout, Path(name))
    for name in tokenizer.split("\0"):
        if name in _HF_TOKENIZER_FILES:
            _link_artifact(root, checkout, Path(name))


def _link_artifact(root: Path, checkout: Path, entry: Path) -> None:
    target = checkout / entry
    # A tracked path in the baseline wins, including symlinks, which must not be followed when creating a link.
    if target.is_symlink() or target.exists():
        return
    if any((checkout / parent).is_symlink() or (checkout / parent).is_file() for parent in entry.parents):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(root / entry)


def baseline_checkout(root: Path, first_keep: str, workspace: Path) -> Path:
    """The checkout at ``root`` as it stood before the commit ``first_keep``, as a detached worktree in ``workspace``
    with ``root``'s git-ignored artifacts and untracked Hugging Face tokenizer files linked in.

    Raises:
        ServedSourceError: When the worktree cannot be created or its local package artifacts cannot be linked.
    """
    root = root.absolute()
    path = (workspace / BASELINE_SOURCE_DIR).absolute()
    base = _git(root, "rev-parse", "--verify", f"{first_keep}^{{commit}}~1").strip()
    _git(root, "worktree", "add", "--detach", str(path), base)
    try:
        _link_package_artifacts(root, path)
    except (OSError, ServedSourceError) as exc:
        detail = f"could not link local package artifacts in {path}: {exc}"
        try:
            _git(root, "worktree", "remove", "--force", str(path))
        except ServedSourceError as cleanup:
            raise ServedSourceError(f"{detail}; could not remove the incomplete worktree: {cleanup}") from exc
        raise ServedSourceError(detail) from exc
    return path


__all__ = ["BASELINE_SOURCE_DIR", "ServedSourceError", "baseline_checkout", "kept_source_commits"]
