# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Sort the patches an enablement kept into per-component stacks relative to each component's upstream repository.

A kept patch names its files from wherever its round applied it: the top of the upstream repository
(``python/sglang/srt/a.py``), the directory the package is installed in (``sglang/srt/a.py``) or the package itself
(``srt/a.py``). A component's layout says where its upstream paths lie, so each file section of a patch is placed by
it and renamed to its upstream path. A section no layout places (a file of the specialist's workspace that rode along)
is left out; so is every path to a layout over the operator's own checkout (``tree``), which places any path and
lies over a session's snapshot no enablement has. A patch is not sorted at all when no section of it is placed, when its sections are of two components, or
when a placed section cannot be handed over as text: a binary change, a file the layout refuses, or a rename that
leaves the component.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from hyperloom.common.outside_facts import component_layouts
from hyperloom.common.outside_facts.component_layout import PACKAGE_BASE, TREE_BASE, ComponentLayoutSpec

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
    return next((found for found in candidates if spec.place(found)), None)


def _placed(path: str, package_dir: str) -> tuple[str, str] | None:
    """The component whose layout places ``path`` and the path its upstream names the file by."""
    if path.startswith("/") or ".." in PurePosixPath(path).parts:
        return None
    for component, spec in component_layouts().items():
        if spec.source_base == TREE_BASE:
            continue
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


def _carried(section: Sequence[str], old: tuple[str, str], new: tuple[str, str]) -> bool:
    """Whether a section placed at ``old`` and ``new`` is a text change inside one component."""
    spec = component_layouts()[new[0]]
    return (
        old[0] == new[0]
        and not any(spec.refused_by(path) for path in (old[1], new[1]))
        and not any(line.startswith(_BINARY_MARKERS) for line in section)
    )


def _component_patch(text: str, package_dir: str) -> tuple[str, str] | None:
    """The one component the patch ``text`` changes and the patch relative to its upstream, without the sections no
    layout places; ``None`` for a patch that is not sorted."""
    components: set[str] = set()
    sections: list[str] = []
    for section in _file_sections(text):
        header = _DIFF_HEADER.match(section[0].rstrip("\n"))
        if header is None:
            return None
        old, new = _placed(header["old"], package_dir), _placed(header["new"], package_dir)
        if old is None and new is None:
            continue
        if old is None or new is None or not _carried(section, old, new):
            return None
        components.add(new[0])
        sections.append(_renamed(section, (header["old"], old[1]), (header["new"], new[1])))
    return (components.pop(), "".join(sections)) if len(components) == 1 else None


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
        sorted_patch = _component_patch(patch.text, package_dir)
        if sorted_patch is None:
            unsorted.append(patch.name)
            continue
        component, text = sorted_patch
        stacks.setdefault(component, []).append(NamedPatch(patch.name, text))
    return SortedPatches({component: tuple(stack) for component, stack in stacks.items()}, tuple(unsorted))


__all__ = ["NamedPatch", "SortedPatches", "sort_patches"]
