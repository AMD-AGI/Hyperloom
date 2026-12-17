# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a checkout of the repository holds this app's packages, and where a process imports them from.

The app is three import packages (:data:`PACKAGES`). A checkout holds each in a folder of packages: ``src``,
``examples/multi-run``, or a folder one or two levels below ``hyperloom`` at the checkout's root
(``hyperloom/<folder>/<package>``, ``hyperloom/<folder>/<folder>/<package>``). ``examples/multi-run`` is asked by
its name: no other folder of ``examples`` is a folder of packages. An installed copy holds the three side by side
in one folder, and so does a checkout that keeps them all in ``src``.

Code that starts a process which must import the app from the tree this process runs gives it
:func:`import_roots`, not the one folder its own package is in: that folder need not hold the others.

This module imports nothing of the app, so every package of it may use it. It asks where a package's folder is,
never what importing a package's name gives: a folder named like a package is not always the package.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

#: The packages the app is made of, each by the name it is imported under.
PACKAGES = ("hyperloom", "hyperloom_common", "inference_suite")
#: The file a checkout has at its root.
ROOT_FILE = "pyproject.toml"
_SOURCE = "src"
#: The one folder of ``examples`` that holds packages, as the folders from the checkout's root down.
_EXAMPLE = ("examples", "multi-run")
_FRAME = "hyperloom"
_PACKAGE_FILE = "__init__.py"


def package_dir(tree: Path, name: str) -> Path | None:
    """The folder of the package ``name`` in the checkout ``tree``: ``src/<name>``, else
    ``examples/multi-run/<name>``, else the first ``hyperloom/<folder>/<name>``, else the first
    ``hyperloom/<folder>/<folder>/<name>``; ``None`` when the checkout holds no such package. Only a folder with
    an ``__init__.py`` is a package, so the folder ``hyperloom`` at a checkout's root is none."""
    for folder in _places(Path(tree)):
        if (folder / name / _PACKAGE_FILE).is_file():
            return folder / name
    return None


def _places(tree: Path) -> Iterator[Path]:
    """Where the checkout ``tree`` may keep a package, in the order they are asked: ``src``,
    ``examples/multi-run``, each folder of ``hyperloom``, then each folder of those."""
    yield tree / _SOURCE
    yield tree.joinpath(*_EXAMPLE)
    below = _folders(tree / _FRAME)
    yield from below
    for folder in below:
        yield from _folders(folder)


def _folders(parent: Path) -> list[Path]:
    """The folders in ``parent`` that may hold packages, by name. A folder that is a package itself is not one,
    and ``parent`` has none when it is a package or no folder: what is inside a package is never taken for a
    package of its own."""
    if (parent / _PACKAGE_FILE).is_file():
        return []
    try:
        return sorted(entry for entry in parent.iterdir() if entry.is_dir() and not (entry / _PACKAGE_FILE).is_file())
    except OSError:
        return []


def package_roots(tree: Path) -> tuple[Path, ...]:
    """The folders the checkout ``tree`` holds the app's packages in, in the order of :data:`PACKAGES`, each
    once: what a process puts on its import path to import the app from that checkout."""
    found = (package_dir(tree, name) for name in PACKAGES)
    return tuple(dict.fromkeys(place.parent for place in found if place is not None))


def checkout_of(package: Path) -> Path | None:
    """The checkout the package folder ``package`` is in: the nearest folder above it that has a
    ``pyproject.toml`` and holds that very folder where a checkout holds a package (:func:`package_dir`).
    ``None`` for a package that is in no checkout: an installed copy, also one installed below some other
    project's root."""
    package = Path(package).resolve()
    for candidate in package.parents:
        if not (candidate / ROOT_FILE).is_file():
            continue
        found = package_dir(candidate, package.name)
        if found is not None and found.resolve() == package:
            return candidate
    return None


def checkout_root() -> Path | None:
    """The checkout this module is in; ``None`` where it is installed."""
    return checkout_of(Path(__file__).parent)


def import_roots(package: Path) -> tuple[Path, ...]:
    """The folders a process imports the app from when it imports the package folder ``package``: the folder
    that holds ``package`` first, then every other folder its checkout holds packages in. One folder for an
    installed copy and for a checkout that keeps every package in one place."""
    package = Path(package).resolve()
    tree = checkout_of(package)
    others = () if tree is None else (root.resolve() for root in package_roots(tree))
    return tuple(dict.fromkeys((package.parent, *others)))


__all__ = ["PACKAGES", "ROOT_FILE", "checkout_of", "checkout_root", "import_roots", "package_dir", "package_roots"]
