#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Reject commands in agent-facing docs that name a module, subcommand or script that does not exist.

SKILL.md files are read by LLM agents, which run the commands in them verbatim. A renamed module there fails
only at runtime, inside an agent turn.
Every ``<python> -m <module>`` must be a hyperloom/kernelforge module in the source tree
with a ``__main__`` entry (``hyperloom`` itself with a known command) or an allowed external/framework module
prefix, and every script a page names by its path in the tree (``<a folder of packages>/<package>/...py``) must
exist. General ``docs/`` pages and ``*.sh`` comments are out of scope; see ``docs/reference/upgrade.md`` for
launchers and second-tier entry points.

A module is looked for in each folder the build finds packages in (``[tool.setuptools.packages.find] where`` of the
tree's ``pyproject.toml``), so the check follows a package to another folder with no change here.

A page may also start a program of one of the tree's vendored copies (``hyperloom/VENDOR.md``), which the build
does not carry. Where the copy is in the tree, a module of its program must be in the copy and run with ``-m``;
where it is not, the module is none of this tree's and is reported as before.

Usage:
    python scripts/check_cli_references.py [REPO_ROOT]

Exit code 1 when a reference does not resolve.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - py3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

_THIS_REPO = Path(__file__).resolve().parents[1]
_ENCODING = "utf-8"


def _places(root: Path) -> list[Path]:
    """The folders that hold the packages under ``root``: ``[tool.setuptools.packages.find] where`` of its
    ``pyproject.toml``, and ``src`` when it has none (a tree a test builds)."""
    try:
        config = tomllib.loads((root / "pyproject.toml").read_text(encoding=_ENCODING))
        where = config["tool"]["setuptools"]["packages"]["find"]["where"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        where = ["src"]
    return [root / place for place in where]


for _place in reversed(_places(_THIS_REPO)):
    sys.path.insert(0, str(_place))

from hyperloom.cli import main as hyperloom_cli  # noqa: E402

_DOC_GLOBS = ("**/SKILL.md",)
# ``-m`` after an interpreter token (python3, /venv/bin/python, "$PYTHON", ${PYTHON}); ``git commit -m`` is not.
_MODULE_RE = re.compile(r"(?:python[\d.]*|PYTHON\w*\}?)\"?\s+-m\s+([\w.]+)(?:\s+([a-z][\w-]*))?")
_SCRIPT_PACKAGES = r"(?:hyperloom|kernelforge)/[\w/.-]+\.py"
#: The folder a page named a script in before the packages had folders of their own; a path there is still read.
_OLD_PLACE = "src"
_MAIN_GUARD_RE = re.compile(r"^if __name__ == ['\"]__main__['\"]:", re.MULTILINE)
_EXTERNAL_MODULES = frozenset({"pip"})
# Framework entrypoints installed outside the Hyperloom tree (e.g. ATOM in setup).
_EXTERNAL_MODULE_PREFIXES = ("atom.entrypoints.",)
_RUNNABLE_TOP_LEVEL = frozenset({"hyperloom", "kernelforge"})
#: The programs of the tree's vendored copies (``hyperloom/VENDOR.md``) that a page may start with ``-m``: each
#: one's top-level module, and the folder of this tree it is imported from. Where that folder holds the program,
#: a module of it is held to the copy's files as a hyperloom module is to the tree's: it must run with ``-m``.
#: Where it does not, the module is none of this tree's, as before.
_COPY_PROGRAMS = {"arbor": "hyperloom/campaign", "ruppell": "hyperloom/tools/ruppell/python"}
# ``arbor`` is where a checkout of the engine may lie, with skills of its own: its commands are not this tree's.
_SKIPPED_TOP_DIRS = frozenset({".git", ".venv", "arbor", "build", "node_modules"})


def _doc_files(root: Path) -> list[Path]:
    found = {
        p for pattern in _DOC_GLOBS for p in root.glob(pattern) if p.relative_to(root).parts[0] not in _SKIPPED_TOP_DIRS
    }
    return sorted(found)


def _runs_from(places: list[Path], module: str) -> bool:
    """Whether ``module`` runs with ``-m`` from the first of ``places`` that holds it."""
    for place in places:
        base = place / Path(*module.split("."))
        if (base / "__main__.py").is_file():
            return True
        source = base.with_suffix(".py")
        if source.is_file():
            return _MAIN_GUARD_RE.search(source.read_text(encoding=_ENCODING, errors="replace")) is not None
    return False


def _copy_place(root: Path, module: str) -> Path | None:
    """The folder a vendored copy's program is imported from, when ``module`` is of one and this tree holds it."""
    program = module.split(".")[0]
    if program not in _COPY_PROGRAMS:
        return None
    place = root / _COPY_PROGRAMS[program]
    return place if (place / program).is_dir() else None


def _external_module_ok(module: str) -> bool:
    if module in _EXTERNAL_MODULES:
        return True
    return any(module.startswith(prefix) for prefix in _EXTERNAL_MODULE_PREFIXES)


def _runnable(places: list[Path], module: str) -> str | None:
    return None if _runs_from(places, module) else f"module {module} is not runnable with -m"


def _check_module(root: Path, module: str, command: str | None) -> str | None:
    copy = _copy_place(root, module)
    if copy is not None:
        return _runnable([copy], module)
    if module.split(".")[0] not in _RUNNABLE_TOP_LEVEL:
        return None if _external_module_ok(module) else f"module {module} is not a hyperloom/kernelforge module"
    if module != "hyperloom":
        return _runnable(_places(root), module)
    if command is None or command in hyperloom_cli.COMMANDS:
        return None
    return f"`hyperloom {command}` is not a hyperloom command"


def _script_re(root: Path) -> re.Pattern[str]:
    """What matches a script a page names by its path in the tree: one of the folders the build finds packages in
    (and ``src``, so that a path a move left behind is still read and reported), then the package and the file."""
    places = {place.relative_to(root).as_posix() for place in _places(root)} | {_OLD_PLACE}
    folders = "|".join(re.escape(place) for place in sorted(places, key=len, reverse=True))
    return re.compile(rf"(?<![\w.-])((?:{folders})/{_SCRIPT_PACKAGES})\b")


def check(root: Path) -> list[str]:
    """Return ``path:line: message`` for every reference that does not resolve under ``root``."""
    problems: list[str] = []
    scripts = _script_re(root)
    for path in _doc_files(root):
        rel = path.relative_to(root)
        for lineno, line in enumerate(path.read_text(encoding=_ENCODING, errors="replace").splitlines(), 1):
            for match in _MODULE_RE.finditer(line):
                message = _check_module(root, *match.groups())
                if message:
                    problems.append(f"{rel}:{lineno}: {message}")
            for match in scripts.finditer(line):
                if not (root / match.group(1)).is_file():
                    problems.append(f"{rel}:{lineno}: script {match.group(1)} does not exist")
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]).resolve() if args else _THIS_REPO
    problems = check(root)
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
