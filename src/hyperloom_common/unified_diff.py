# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unified-diff parsing (stdlib-only, no framework-agent imports)."""

from __future__ import annotations

from dataclasses import dataclass

_DEV_NULL = "/dev/null"
_OLD_FILE = "--- "
_NEW_FILE = "+++ "


@dataclass
class FileChange:
    """One file's section of a unified diff."""

    path: str
    is_deleted: bool = False


def parse_unified_diff(patch_text: str) -> list[FileChange]:
    """Parse a unified diff into its per-file sections.

    A ``diff --git`` header seeds the section's path, so binary, mode-only and
    pure-rename sections, which carry no ``---``/``+++`` pair, still name their file.
    """
    changes: list[FileChange] = []
    current: FileChange | None = None
    for raw in (patch_text or "").splitlines():
        if raw.startswith("diff --git"):
            header = raw.split()
            current = FileChange(path=strip_diff_path(header[3]) if len(header) >= 4 else "")
            changes.append(current)
            continue
        if current is None:
            # Tolerate a diff with no leading "diff --git".
            if not raw.startswith((_OLD_FILE, _NEW_FILE)):
                continue
            current = FileChange(path="")
            changes.append(current)
        if raw.startswith("deleted file mode"):
            current.is_deleted = True
            continue
        if raw.startswith(_NEW_FILE):
            new_path = strip_diff_path(raw[4:])
            if new_path == _DEV_NULL:
                current.is_deleted = True
            else:
                current.path = new_path
            continue
        if raw.startswith(_OLD_FILE):
            old_path = strip_diff_path(raw[4:])
            if old_path and old_path != _DEV_NULL and not current.path:
                current.path = old_path
    # Drop empty/placeholder sections.
    return [c for c in changes if c.path and c.path != _DEV_NULL]


def touched_paths(patch_text: str) -> list[str]:
    """Return the distinct paths a unified diff touches, in diff order (a deletion by its old path)."""
    return list(dict.fromkeys(change.path for change in parse_unified_diff(patch_text)))


def strip_diff_path(token: str) -> str:
    """Normalize a diff path token (strip ``a/``/``b/`` prefix + tab suffix)."""
    token = token.strip().split("\t", 1)[0].strip()
    if token in (_DEV_NULL, ""):
        return token
    if token.startswith(("a/", "b/")):
        return token[2:]
    return token


__all__ = [
    "FileChange",
    "parse_unified_diff",
    "strip_diff_path",
    "touched_paths",
]
