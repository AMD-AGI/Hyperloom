# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a component's editable sources lie: its installed package, the meta trees beside it that its runtime
compiles (aiter's ``csrc`` and ``hsa``), as the rule pack's component layout names them, and, on a host that builds
native code, the tree its native build compiles (sgl-kernel's C++), in a checkout of the commit the image installs. A
component built from the checkout the session pins (llama.cpp) has no package: its sources are that checkout's trees.

A patch names each file by its path in the component's upstream repository. The specialist's source base lays the
sources out at those paths, and the experiment repository applies a patch to the tree each path falls in.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from hyperloom.common.aiter_layout import image_aiter_meta
from hyperloom.common.outside_facts.component_layout import (
    CHECKOUT_BASE,
    META_BASE,
    ComponentLayoutSpec,
    LayoutSection,
)


@dataclass(frozen=True)
class SourceRoot:
    """One tree of a component's sources: ``prefix``, its path in the upstream repository, and ``path``, where the
    install keeps it."""

    prefix: str
    path: Path


@dataclass(frozen=True)
class NativeTree:
    """The tree a component's native build compiles, in a checkout of ``upstream_repo`` at ``upstream_ref``.

    A stack that changes it is built from that commit, so a patch to it is a diff against that checkout and names that
    commit.
    """

    root: SourceRoot
    upstream_repo: str
    upstream_ref: str


def meta_sections(layout: ComponentLayoutSpec) -> tuple[LayoutSection, ...]:
    """The layout's sections that lie over the meta trees beside the package, not over the package itself."""
    return tuple(section for section in layout.sections if section.base == META_BASE)


def laid_sections(layout: ComponentLayoutSpec) -> tuple[LayoutSection, ...]:
    """The layout's sections laid out beside its first: the meta trees beside a package, or every other tree of a
    checkout."""
    if layout.source_base == CHECKOUT_BASE:
        return layout.sections[1:]
    return meta_sections(layout)


def source_roots(layout: ComponentLayoutSpec, source: Path, native: NativeTree | None = None) -> tuple[SourceRoot, ...]:
    """The trees of the component found at ``source`` (:func:`~hyperloom.measure.compile.locate_source`), then
    ``native``'s tree: the package installed there first, then each meta tree, in the meta directory the install
    reads it from (:func:`~hyperloom.common.aiter_layout.image_aiter_meta`: the checkout around a develop install, a
    wheel's ``aiter_meta``); or each tree of the checkout ``source`` a component built from one names.

    The native tree may hold the package's upstream path too; a path is in the first root that holds it, so the
    package is read as installed.
    """
    if layout.source_base == CHECKOUT_BASE:
        laid = tuple(SourceRoot(section.prefix, source / section.into) for section in layout.sections)
    else:
        laid = (SourceRoot(layout.upstream_prefix, source), *_meta_roots(layout, source))
    return (*laid, *((native.root,) if native else ()))


def _meta_roots(layout: ComponentLayoutSpec, package: Path) -> tuple[SourceRoot, ...]:
    """Each meta tree of ``layout``, where the install of ``package`` keeps it; none for a layout without one."""
    sections = meta_sections(layout)
    if not sections:
        return ()
    meta = image_aiter_meta(package)
    return tuple(SourceRoot(section.prefix, meta / section.into) for section in sections)


__all__ = ["NativeTree", "SourceRoot", "laid_sections", "meta_sections", "source_roots"]
