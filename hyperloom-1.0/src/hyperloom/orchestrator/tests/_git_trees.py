# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Real trees for tests of what a change leaves behind: git as a test runs it, files written in bulk, the whole
state of a tree for comparing before and after, and the exception that stands for the process dying."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
from pathlib import Path

GIT_ENV = {
    **{key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


class Kill(BaseException):
    """The process dying at a seam: nothing between the seam and the test catches it."""


def git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, env=GIT_ENV, capture_output=True, text=True, check=True)
    return done.stdout


def fill(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def tree_state(root: Path) -> dict[str, object]:
    """Everything an undo has to give back: each file's bytes and mode, each directory and symbolic link, and what
    git says of the repository the tree lies in, if any (status with ignored files, HEAD, the index, the stashes)."""
    found: dict[str, object] = {}
    for here, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if name != ".git"]
        found[os.path.relpath(here, root) + "/"] = "dir"
        for name in [*names, *(name for name in dirs if (Path(here) / name).is_symlink())]:
            path = Path(here) / name
            if path.is_symlink():
                found[str(path.relative_to(root))] = ("link", os.readlink(path))
            elif name != ".git":
                mode = stat.S_IMODE(path.lstat().st_mode)
                found[str(path.relative_to(root))] = (hashlib.sha256(path.read_bytes()).hexdigest(), mode)
    inside = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=root, env=GIT_ENV, capture_output=True)
    if inside.returncode == 0:
        head = subprocess.run(
            ["git", "rev-parse", "-q", "--verify", "HEAD"], cwd=root, env=GIT_ENV, capture_output=True
        )
        found["git"] = (
            git(root, "status", "--porcelain=v1", "-z", "--ignored"),
            head.stdout,
            git(root, "ls-files", "-s"),
            git(root, "stash", "list"),
        )
    return found


def tree_files(root: Path) -> dict[str, object]:
    """:func:`tree_state` without what git says."""
    found = tree_state(root)
    found.pop("git", None)
    return found
