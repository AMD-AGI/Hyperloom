# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unified-diff parsing (stdlib-only, no framework-agent imports)."""

from __future__ import annotations

_DEV_NULL = "/dev/null"
_OLD_FILE = "--- "
_NEW_FILE = "+++ "


def _section_paths(patch_text: str) -> list[str]:
    """The path of each per-file section of a unified diff; a deletion keeps its old path.

    A ``diff --git`` header seeds the section's path, so binary, mode-only and
    pure-rename sections, which carry no ``---``/``+++`` pair, still name their file.
    """
    paths: list[str] = []
    for raw in (patch_text or "").splitlines():
        if raw.startswith("diff --git"):
            header = raw.split()
            paths.append(strip_diff_path(header[3]) if len(header) >= 4 else "")
            continue
        if not paths:
            # Tolerate a diff with no leading "diff --git".
            if not raw.startswith((_OLD_FILE, _NEW_FILE)):
                continue
            paths.append("")
        if raw.startswith(_NEW_FILE):
            new_path = strip_diff_path(raw[4:])
            if new_path != _DEV_NULL:
                paths[-1] = new_path
        elif raw.startswith(_OLD_FILE):
            old_path = strip_diff_path(raw[4:])
            if old_path and old_path != _DEV_NULL and not paths[-1]:
                paths[-1] = old_path
    return [path for path in paths if path and path != _DEV_NULL]


def touched_paths(patch_text: str) -> list[str]:
    """Return the distinct paths a unified diff touches, in diff order (a deletion by its old path)."""
    return list(dict.fromkeys(_section_paths(patch_text)))


def strip_diff_path(token: str) -> str:
    """Normalize a diff path token (strip ``a/``/``b/`` prefix + tab suffix)."""
    token = token.strip().split("\t", 1)[0].strip()
    if token in (_DEV_NULL, ""):
        return token
    if token.startswith(("a/", "b/")):
        return token[2:]
    return token


__all__ = [
    "strip_diff_path",
    "touched_paths",
]
