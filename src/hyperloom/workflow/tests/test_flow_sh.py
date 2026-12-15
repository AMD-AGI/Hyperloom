# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where ``snakemake/flow.sh`` takes its import path from, in a tree it is copied into.

The script is copied into a made tree and run with a stand-in for Python that notes the path each call is given.
So the script's own lines are held: where it looks for the shared package, what it asks, and what it hands on.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "snakemake" / "flow.sh"
#: A stand-in for Python: it notes the path it was given and its first and last word, answers the question about
#: the folders with ``STUB_ROOTS`` (and fails when that is empty), and any other call with a word.
STUB = """#!/bin/sh
for last in "$@"; do :; done
printf '%s|%s|%s\\n' "${PYTHONPATH-}" "$1" "$last" >> "$STUB_LOG"
if [ "$1" = -c ]; then
  [ -n "${STUB_ROOTS-}" ] || exit 1
  printf '%s\\n' "$STUB_ROOTS"
  exit 0
fi
echo here
"""
INHERITED = "/inherited"
#: Each layout: the folder this package is in, and the folder the shared package is in (none: it is nowhere).
IN_ONE_FOLDER = ("src", "src")
IN_FOLDERS_OF_THEIR_OWN = ("hyperloom/scheduler", "hyperloom/libs")
SHARED_NOWHERE = ("hyperloom/scheduler", None)


def _tree(tmp_path: Path, own: str, shared: str | None) -> Path:
    """A checkout at ``tmp_path/tree`` with the script in this package's place under ``own``, and the shared
    package under ``shared``; the script's path."""
    tree = tmp_path / "tree"
    script = tree / own / "hyperloom" / "workflow" / "snakemake" / "flow.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(SCRIPT, script)
    (tree / "pyproject.toml").write_text("", encoding="utf-8")
    if shared is not None:
        package = tree / shared / "hyperloom_common"
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
    return script


def _status(tmp_path: Path, script: Path, roots: str) -> list[list[str]]:
    """What each call of the stand-in was given when ``flow.sh status`` ran: its path, its first and last word."""
    stub, log = tmp_path / "python", tmp_path / "calls.log"
    stub.write_text(STUB, encoding="utf-8")
    stub.chmod(0o755)
    spec = tmp_path / "flow.json"
    spec.write_text("{}", encoding="utf-8")
    env = {**os.environ, "PYTHON": str(stub), "PYTHONPATH": INHERITED, "STUB_LOG": str(log), "STUB_ROOTS": roots}
    done = subprocess.run(["bash", str(script), "status", str(spec)], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return [line.split("|") for line in log.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(("own", "shared"), [IN_ONE_FOLDER, IN_FOLDERS_OF_THEIR_OWN], ids=["one-folder", "own-folders"])
def test_the_script_asks_with_the_shared_package_s_folder_and_hands_on_what_it_is_told(
    tmp_path: Path, own: str, shared: str
) -> None:
    script = _tree(tmp_path, own, shared)
    tree = tmp_path / "tree"
    told = f"{tree / own}:{tree / 'elsewhere'}"

    asked, *later = _status(tmp_path, script, told)

    assert asked == [f"{tree / shared}:{INHERITED}", "-c", str(tree / own / "hyperloom")], "about this package's folder"
    assert [call[0] for call in later] == [f"{told}:{INHERITED}"] * 2, "the steps and the status get every folder"


def test_a_tree_whose_shared_package_is_found_nowhere_gets_this_package_s_folder_as_before(tmp_path: Path) -> None:
    own, shared = SHARED_NOWHERE
    script = _tree(tmp_path, own, shared)
    folder = tmp_path / "tree" / own

    asked, *later = _status(tmp_path, script, "")  # the stand-in cannot say: the question fails

    assert asked[0] == f"{folder}:{INHERITED}"
    assert [call[0] for call in later] == [f"{folder}:{INHERITED}"] * 2
