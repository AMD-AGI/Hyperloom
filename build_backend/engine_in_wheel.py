# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``build_py`` for a wheel: the packages, and the engine as files beside them.

The engine, the folder ``hyperloom/campaign``, is run as files, from a copy a session makes of it. It is no package
of the build, so no package-data glob can name it: :class:`BuildPy`, which ``[tool.setuptools.cmdclass]`` names for
``build_py``, copies it into the build at the path it has in the tree, and an installed package looks for it there
(``hyperloom.common.engine_location``). Its tests and Python's bytecode stay out. An sdist carries the same files
(``MANIFEST.in``), so a wheel built from one has them too. An editable install copies nothing: there the clone's
own folder is the engine.

Like the backend beside it, this module needs only the standard library and setuptools.
"""

from __future__ import annotations

import os
import shutil
import stat
from collections.abc import Iterator
from pathlib import Path

from setuptools.command.build_py import build_py as _build_py

_ROOT = Path(__file__).resolve().parent.parent
#: The engine's folder, from the tree's root and from the folder a wheel's packages are installed in.
_ENGINE_DIR = Path("hyperloom", "campaign")
#: What makes a folder the engine's. ``hyperloom.common.engine_location`` owns the list; a build cannot import it.
_ENGINE_MARKERS = ("arbor/__main__.py", "arbor/component.py", "docs/hosts.md")
_LEFT_OUT = frozenset({"tests", "__pycache__"})
_BYTECODE = (".pyc", ".pyo")


def _carried(engine: Path) -> Iterator[Path]:
    """The files of ``engine`` a wheel carries, as paths below it: every file but its tests and Python's bytecode."""
    for folder, names, files in os.walk(engine):
        names[:] = [name for name in names if name not in _LEFT_OUT]
        below = Path(folder).relative_to(engine)
        yield from (below / name for name in files if not name.endswith(_BYTECODE))


def place_engine(build_lib: Path) -> None:
    """Copy the engine into ``build_lib`` at the path it has in the tree."""
    engine = _ROOT / _ENGINE_DIR
    missing = [marker for marker in _ENGINE_MARKERS if not (engine / marker).is_file()]
    if missing:
        where = _ENGINE_DIR.as_posix()
        raise RuntimeError(f"the engine: {where} lacks {', '.join(missing)}, so the wheel would carry no engine")
    for name in _carried(engine):
        placed = build_lib / _ENGINE_DIR / name
        placed.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(engine / name, placed)
        # As setuptools leaves package data: a read-only checkout must not make a build tree its owner cannot clean.
        placed.chmod(placed.stat().st_mode | stat.S_IWUSR)


class BuildPy(_build_py):
    """``build_py`` plus the engine's files, which belong to no package."""

    def run(self) -> None:
        super().run()
        if not self.editable_mode:
            place_engine(Path(self.build_lib))
