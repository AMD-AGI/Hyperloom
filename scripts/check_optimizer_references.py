#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Hold what still names the two optimizer packages from outside them to lists that only shrink.

``hyperloom.orchestrator`` and ``hyperloom.inference_optimizer`` are being removed. The
``optimizer-not-imported`` contract in ``.importlinter`` sees the runtime imports of the packages that
stay; this check sees what an import graph cannot: imports under ``TYPE_CHECKING``, tests, module names
in strings and ``-m`` arguments, paths, shell, YAML and docs. It counts, in every tracked text file
outside the two packages, the places that name either package by dotted name or by path, and compares
the counts with two lists in ``scripts/optimizer_references/``, each of ``<path> <count>`` lines sorted
by path: ``tests.txt`` for test files and ``production.txt`` for everything else. A count above its
line, or a file with no line, fails: move the code out of the package instead. A count below its line
fails as well, so a change that clears a reference lowers the list in the same commit, which
``--shrink`` does. The two packages can be deleted when both lists are empty.

Usage:
    python scripts/check_optimizer_references.py            # exit code 1 when a count and its line differ
    python scripts/check_optimizer_references.py --shrink   # lower the lists to the tree; never raises one
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from typing import NamedTuple

_THIS_REPO = Path(__file__).resolve().parents[1]
_PACKAGE_DIRS = ("src/hyperloom/orchestrator/", "src/hyperloom/inference_optimizer/")
LISTS_DIR = "scripts/optimizer_references"
PRODUCTION_LIST = "production.txt"
TESTS_LIST = "tests.txt"
# The release history names what each release had; the contracts carry their own baseline; the rest is this check.
_EXEMPT = frozenset(
    {
        "docs/reference/upgrade.md",
        "docs/release-notes.md",
        ".importlinter",
        "scripts/check_optimizer_references.py",
        "scripts/tests/test_check_optimizer_references.py",
        f"{LISTS_DIR}/{PRODUCTION_LIST}",
        f"{LISTS_DIR}/{TESTS_LIST}",
    }
)
# ``inference_optimizer`` names the package wherever it stands alone; the distribution
# (``hyperloom-inference_optimizer``) and the ``INFERENCE_OPTIMIZER_*`` variables are not the package.
# ``orchestrator`` is also an English word, so it counts under ``hyperloom`` or leading a path or dotted name.
_REFERENCE = re.compile(
    r"(?<![\w-])inference_optimizer(?!\w)|hyperloom[./]orchestrator(?!\w)|(?<![\w-])orchestrator[./]\w"
)
_TEST_DIRS = frozenset({"tests", "test"})
_ENCODING = "utf-8"


def _is_test(path: str) -> bool:
    *dirs, name = path.split("/")
    return bool(_TEST_DIRS & set(dirs)) or name.startswith("test_") or name == "conftest.py"


def count_references(root: Path) -> dict[str, dict[str, int]]:
    """The references each tracked text file outside the two packages holds, by the list that owns the file."""
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True).stdout
    counts: dict[str, dict[str, int]] = {PRODUCTION_LIST: {}, TESTS_LIST: {}}
    for path in tracked.decode(_ENCODING).split("\0"):
        file = root / path
        if not path or path.startswith(_PACKAGE_DIRS) or path in _EXEMPT or not file.is_file():
            continue
        data = file.read_bytes()
        if b"\0" in data:
            continue
        found = len(_REFERENCE.findall(data.decode(_ENCODING, errors="replace")))
        if found:
            counts[TESTS_LIST if _is_test(path) else PRODUCTION_LIST][path] = found
    return counts


def read_list(path: Path) -> dict[str, int]:
    """The ``<path> <count>`` lines of one list."""
    entries = (line.rsplit(" ", 1) for line in path.read_text(encoding=_ENCODING).splitlines())
    return {name: int(count) for name, count in entries}


class Drift(NamedTuple):
    """Where the tree and the lists differ, one line per file."""

    grown: list[str]
    stale: list[str]


def check(root: Path) -> Drift:
    """The files that hold more references than their line allows (``grown``) and fewer (``stale``)."""
    grown: list[str] = []
    stale: list[str] = []
    for name, counts in count_references(root).items():
        listed = read_list(root / LISTS_DIR / name)
        for path in sorted(counts.keys() | listed.keys()):
            found, allowed = counts.get(path, 0), listed.get(path, 0)
            if found > allowed:
                grown.append(f"{path}: {found} references to the optimizer packages, {allowed} in {name}")
            elif found < allowed:
                stale.append(f"{path}: {found} references to the optimizer packages, {allowed} in {name}")
    return Drift(grown, stale)


def shrink(root: Path) -> None:
    """Rewrite both lists as the tree's counts."""
    for name, counts in count_references(root).items():
        lines = [f"{path} {count}\n" for path, count in sorted(counts.items())]
        (root / LISTS_DIR / name).write_text("".join(lines), encoding=_ENCODING)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shrink", action="store_true", help="lower the lists to what the tree holds")
    args = parser.parse_args(argv)
    grown, stale = check(_THIS_REPO)
    for line in grown:
        print(line)
    if grown:
        print(
            "A package that stays takes nothing new from hyperloom.orchestrator or hyperloom.inference_optimizer: "
            f"move the code out of them. The lists in {LISTS_DIR}/ are never raised."
        )
        return 1
    if args.shrink:
        shrink(_THIS_REPO)
        return 0
    for line in stale:
        print(line)
    if stale:
        print(
            f"Lower the lists in {LISTS_DIR}/ in the same commit: python scripts/check_optimizer_references.py --shrink"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
