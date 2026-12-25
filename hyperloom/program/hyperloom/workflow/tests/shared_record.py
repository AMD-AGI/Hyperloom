# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""For the tests of a flow's record on shared storage: a directory set up as one, under the umask a plain account
has, and what below a folder is not the group's to write."""

from __future__ import annotations

import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from hyperloom.cli.workflow import fixed
from hyperloom_common.shared_storage import SHARED_DIR_MODE, SHARED_FILE_MODE
from hyperloom_common.tests.fs_modes import setgid_dir, umasked

#: The umask of a plain account: what it makes is its own to write, and the group's and the others' to read.
PLAIN_UMASK = 0o022


@contextmanager
def on_shared_storage(tmp_path: Path) -> Iterator[Path]:
    """A directory set up as shared storage is (setgid, the group's to write, closed to others), and
    :data:`PLAIN_UMASK` for as long as the block runs."""
    shared = setgid_dir(tmp_path / "shared")
    with umasked(PLAIN_UMASK):
        yield shared


@contextmanager
def on_storage_of_its_own(tmp_path: Path) -> Iterator[Path]:
    """A directory only its owner writes, and :data:`PLAIN_UMASK` for as long as the block runs."""
    own = tmp_path / "own"
    own.mkdir()
    own.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    with umasked(PLAIN_UMASK):
        yield own


def _modes(root: Path) -> Iterator[tuple[Path, int]]:
    for path in (root, *sorted(root.rglob("*"))):
        yield path, stat.S_IMODE(path.lstat().st_mode)


def _on_shared_storage(path: Path) -> int:
    """The mode ``path`` has on shared storage: a folder ``2775`` and a file ``664``, but a step's script, which
    is executed: the group reads it and never writes it (``644``)."""
    if path.is_dir():
        return SHARED_DIR_MODE
    return fixed.SCRIPT_MODE if path.name == fixed.SCRIPT else SHARED_FILE_MODE


def not_the_groups(root: Path) -> list[str]:
    """What at or below ``root`` another account of the group could not carry on with: every folder that is not
    ``2775`` and every file that is not ``664`` (a step's script: ``644``), each with the mode it has."""
    return [
        f"{path.relative_to(root.parent)} {mode:o}" for path, mode in _modes(root) if mode != _on_shared_storage(path)
    ]


def not_a_plain_create_s(root: Path) -> list[str]:
    """What at or below ``root`` is not as a plain create leaves it under :data:`PLAIN_UMASK`: every folder that
    is not ``755`` and every file that is not ``644``, each with the mode it has."""
    return [
        f"{path.relative_to(root.parent)} {mode:o}"
        for path, mode in _modes(root)
        if mode != (stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO if path.is_dir() else 0o666) & ~PLAIN_UMASK
    ]
