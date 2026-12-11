# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Change files of this environment in place, keeping what each replaced so the change can be undone.

Two things reach the environment this way, since no recipe a later session reads carries them: the whole files a round
delivers, and, once the combo is enabled, the files its accepted patches leave different from the installed packages.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileChange:
    """``target`` as it is to be: its ``content`` and, when one is named, its ``mode``; no content removes the file."""

    target: Path
    content: bytes | None
    mode: int | None = None


@dataclass(frozen=True)
class Replaced:
    """A changed file and the copy of what was there before; no copy when nothing was."""

    target: Path
    copy: Path | None


def change_in_place(changes: Sequence[FileChange], backups: Path) -> tuple[Replaced, ...]:
    """Make each of ``changes``, keeping what it replaces under ``backups``.

    Raises:
        OSError: A file cannot be read or written; what was changed before is put back.
    """
    replaced: list[Replaced] = []
    try:
        for index, change in enumerate(changes):
            copy = None
            if change.target.exists():
                copy = backups / f"{index:04d}-{change.target.name}"
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(change.target, copy)
            replaced.append(Replaced(change.target, copy))
            if change.content is None:
                change.target.unlink(missing_ok=True)
                continue
            change.target.parent.mkdir(parents=True, exist_ok=True)
            change.target.write_bytes(change.content)
            if change.mode is not None:
                change.target.chmod(change.mode)
    except OSError:
        restore(replaced)
        raise
    return tuple(replaced)


def restore(replaced: Sequence[Replaced]) -> None:
    """Undo :func:`change_in_place`, the last change first: a copy goes back, a file that replaced none is removed."""
    for each in reversed(replaced):
        if each.copy is None:
            each.target.unlink(missing_ok=True)
        else:
            shutil.copy2(each.copy, each.target)


__all__ = ["FileChange", "Replaced", "change_in_place", "restore"]
