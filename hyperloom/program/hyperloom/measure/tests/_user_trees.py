# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An operator's own checkout for the tests: a git repository with a remote and, when asked, a submodule."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path

from hyperloom.common.outside_facts import component_layouts
from hyperloom.measure.tests._recipes import write_tree
from hyperloom.measure.user_tree import UserTree, take_snapshot

REMOTE = "https://example.invalid/operator/tree.git"
CUSTOM = "custom"


def git(root: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "protocol.file.allow=always")
    done = subprocess.run(["git", "-C", str(root), *identity, *args], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _committed(root: Path, files: Mapping[str, str]) -> Path:
    write_tree(root, files)
    git(root, "init", "-q")
    git(root, "add", "-A", "-f")
    git(root, "commit", "-q", "-m", "first")
    return root


def operator_checkout(
    parent: Path, files: Mapping[str, str], *, submodule: Mapping[str, str] | None = None, remote: str = REMOTE
) -> Path:
    """``parent/tree`` holding ``files``, committed, with ``submodule``'s files in a submodule at ``lib`` and an
    ``origin`` at ``remote`` unless it is empty."""

    root = _committed(parent / "tree", files)
    if submodule is not None:
        library = _committed(parent / "library", submodule)
        git(root, "submodule", "add", "-q", str(library), "lib")
        git(root, "commit", "-q", "-m", "library")
    if remote:
        git(root, "remote", "add", "origin", remote)
    return root


def snapshot(checkout: Path, directory: Path) -> UserTree:
    return take_snapshot(checkout, directory, component_layouts()[CUSTOM])
