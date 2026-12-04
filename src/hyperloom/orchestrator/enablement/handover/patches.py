# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Sort the patches an enablement kept into per-component stacks relative to each component's upstream repository.

A kept patch names its files from wherever its round applied it: the top of the upstream repository
(``python/sglang/srt/a.py``), the directory the package is installed in (``sglang/srt/a.py``) or the package itself
(``srt/a.py``). A component's layout says where its upstream paths lie, so each file section of a patch is placed by
it and renamed to its upstream path. A section no layout places (a file of the specialist's workspace that rode along)
is left out; a patch with no placed section, or with sections of two components, is not sorted at all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from hyperloom.common.outside_facts import component_layouts
from hyperloom.common.outside_facts.component_layout import PACKAGE_BASE, ComponentLayoutSpec

_DIFF_HEADER = re.compile(r"^diff --git a/(?P<old>\S+) b/(?P<new>\S+)$")
_BINARY_MARKERS = ("GIT binary patch", "Binary files ")
_HUNK = "@@"
#: The header lines of a file section that name a path, and the prefix git writes before it.
_PATH_LINES = (
    ("--- ", "a/"),
    ("+++ ", "b/"),
    ("rename from ", ""),
    ("rename to ", ""),
    ("copy from ", ""),
    ("copy to ", ""),
)


@dataclass(frozen=True)
class NamedPatch:
    """A patch by the file name its round archived it under."""

    name: str
    text: str


@dataclass(frozen=True)
class SortedPatches:
    """Each component's patches in the order they were applied, and the names of the patches that were not sorted."""

    stacks: Mapping[str, tuple[NamedPatch, ...]]
    unsorted: tuple[str, ...]


def _upstream_path(path: str, spec: ComponentLayoutSpec, package_dir: str) -> str | None:
    """``path`` as ``spec``'s upstream repository names it, ``None`` when the layout does not place it.

    ``package_dir`` is the name of the package the patch was applied in, which makes a path inside that package one
    of ``spec`` when it is ``spec``'s package.
    """
    package = next((section.prefix for section in spec.sections if section.base == PACKAGE_BASE), None)
    candidates = [path]
    if package is not None:
        parts = PurePosixPath(path).parts
        if len(parts) > 1 and parts[0] == spec.import_name:
            candidates.append(str(PurePosixPath(package, *parts[1:])))
        if package_dir == spec.import_name:
            candidates.append(str(PurePosixPath(package, path)))
    return next((found for found in candidates if spec.place(found) and not spec.refused_by(found)), None)


def _placed(path: str, package_dir: str) -> tuple[str, str] | None:
    """The component whose layout places ``path`` and the path its upstream names the file by."""
    if path.startswith("/") or ".." in PurePosixPath(path).parts:
        return None
    for component, spec in component_layouts().items():
        upstream = _upstream_path(path, spec, package_dir)
        if upstream is not None:
            return component, upstream
    return None


def _file_sections(text: str) -> list[list[str]]:
    """The file sections of a git patch, each from its ``diff --git`` line; what precedes the first is no section."""
    sections: list[list[str]] = []
    for line in text.splitlines(keepends=True):
        if line.startswith("diff --git "):
            sections.append([line])
        elif sections:
            sections[-1].append(line)
    return sections


def _renamed(section: Sequence[str], old: tuple[str, str], new: tuple[str, str]) -> str:
    """``section`` with the old and new path of its header replaced; hunks are left as they are."""
    renames = dict((old, new))
    lines = [f"diff --git a/{old[1]} b/{new[1]}\n"]
    in_header = True
    for line in section[1:]:
        in_header = in_header and not line.startswith(_HUNK)
        for lead, side in _PATH_LINES if in_header else ():
            named = line.rstrip("\n")[len(lead) + len(side) :]
            if line.startswith(lead + side) and named in renames:
                line = f"{lead}{side}{renames[named]}\n"
                break
        lines.append(line)
    return "".join(lines)


def _component_section(section: Sequence[str], package_dir: str) -> tuple[str, str] | None:
    """The component a file section belongs to and the section relative to its upstream; ``None`` when it has none."""
    header = _DIFF_HEADER.match(section[0].rstrip("\n"))
    if header is None or any(line.startswith(_BINARY_MARKERS) for line in section):
        return None
    old, new = _placed(header["old"], package_dir), _placed(header["new"], package_dir)
    if old is None or new is None or old[0] != new[0]:
        return None
    return old[0], _renamed(section, (header["old"], old[1]), (header["new"], new[1]))


def sort_patches(patches: Sequence[NamedPatch], package_dir: str = "") -> SortedPatches:
    """``patches``, in the order they were applied, as per-component stacks relative to each upstream repository.

    Args:
        patches: The kept patches.
        package_dir: The name of the directory the patches were applied in when that directory is itself a package;
            empty for any other directory, a checkout named like its package included.
    """
    stacks: dict[str, list[NamedPatch]] = {}
    unsorted: list[str] = []
    for patch in patches:
        placed = [
            found for section in _file_sections(patch.text) if (found := _component_section(section, package_dir))
        ]
        components = {component for component, _ in placed}
        if len(components) != 1:
            unsorted.append(patch.name)
            continue
        text = "".join(section for _, section in placed)
        stacks.setdefault(components.pop(), []).append(NamedPatch(patch.name, text))
    return SortedPatches({component: tuple(stack) for component, stack in stacks.items()}, tuple(unsorted))


__all__ = ["NamedPatch", "SortedPatches", "sort_patches"]
