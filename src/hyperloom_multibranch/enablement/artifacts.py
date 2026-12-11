# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The whole files a round delivers, each held to where it may come from and where it may be written.

A whole file is no patch: no recipe carries it, so it is written where the server reads it, inside one of the source
trees the session pinned, from a file the specialist left in its worktree or workspace.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hyperloom_multibranch.enablement.deliverable import ArtifactRequest
from hyperloom_multibranch.enablement.in_place import FileChange


class ArtifactRefused(ValueError):
    """A whole file cannot be installed as asked; the message says which and why."""


def _within(path: Path, roots: Sequence[Path]) -> bool:
    return any(path.is_relative_to(root.resolve()) for root in roots)


def _change(request: ArtifactRequest, sources: Sequence[Path], targets: Sequence[Path]) -> FileChange:
    named = Path(request.source)
    candidates = [named] if named.is_absolute() else [root / named for root in sources]
    source = next((found.resolve() for found in candidates if found.is_file()), None)
    if source is None or not _within(source, sources):
        raise ArtifactRefused(f"the artifact {request.source} is no file of the specialist's worktree or workspace")
    target = Path(request.target)
    if not target.is_absolute() or not _within(target.resolve(), targets) or target.is_dir():
        raise ArtifactRefused(
            f"the artifact target {request.target} is not a file path inside a source tree of the session"
        )
    return FileChange(target.resolve(), source.read_bytes(), source.stat().st_mode & 0o777)


def artifact_changes(
    requests: Sequence[ArtifactRequest], *, sources: Sequence[Path], targets: Sequence[Path]
) -> tuple[FileChange, ...]:
    """The file each of ``requests`` writes: read from ``sources``, the trees a file may come from, to a path inside
    ``targets``, the trees one may be written into.

    Raises:
        ArtifactRefused: A source or a target lies outside its trees.
        OSError: A source cannot be read.
    """
    return tuple(_change(request, sources, targets) for request in requests)


__all__ = ["ArtifactRefused", "artifact_changes"]
