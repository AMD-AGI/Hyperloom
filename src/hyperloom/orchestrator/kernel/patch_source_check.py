# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Checks that a whole-file kernel patch is a source file of its target's kind."""

from __future__ import annotations

import py_compile
from pathlib import Path

TEXT_ARTIFACT_SUFFIXES = {".txt", ".md", ".markdown", ".log", ".patch", ".diff"}


def validate_patch_source(patch: Path, target: Path) -> None:
    """Validate that ``patch`` is a source file that can replace ``target``.

    Checks that the patch is not a text artifact, that its suffix matches the
    target's, and that Python patches compile.

    Args:
        patch (Path): The candidate replacement source file.
        target (Path): The file that would be replaced.

    Raises:
        ValueError: If the patch is a text artifact or of another suffix.
    """
    patch_suffix = patch.suffix.lower()
    target_suffix = target.suffix.lower()
    if patch_suffix in TEXT_ARTIFACT_SUFFIXES:
        raise ValueError(f"patch_path is not a complete source file: {patch}")
    if patch_suffix != target_suffix:
        raise ValueError(
            f"patch suffix {patch_suffix or '<none>'} does not match target suffix {target_suffix or '<none>'}"
        )
    if target_suffix == ".py":
        py_compile.compile(str(patch), doraise=True)
