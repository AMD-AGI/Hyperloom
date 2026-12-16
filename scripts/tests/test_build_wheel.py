# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What ``scripts/build_wheel.sh`` cleans before it builds."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "build_wheel.sh"


def _would_clean(tree: Path) -> str:
    """The line a dry run of the script prints for what it would clean, run from a copy of it in ``tree``."""
    (tree / "scripts").mkdir()
    shutil.copy(SCRIPT, tree / "scripts" / "build_wheel.sh")
    (tree / "pyproject.toml").write_text('[project]\nname = "made"\nversion = "1.2.3"\n', encoding="utf-8")
    done = subprocess.run(
        ["bash", str(tree / "scripts" / "build_wheel.sh"), "--dry-run"], capture_output=True, text=True, check=True
    )
    (line,) = [line for line in done.stdout.splitlines() if "would clean:" in line]
    return line


def test_a_build_cleans_the_egg_info_at_the_root_and_the_one_below_src(tmp_path: Path) -> None:
    """setuptools writes the egg-info at the root when the build finds packages in more than one folder, and below
    ``src`` when that is the only one. A stale ``SOURCES.txt`` in either re-attaches what the build leaves out."""
    at_root, below_src = tmp_path / "made.egg-info", tmp_path / "src" / "made.egg-info"
    at_root.mkdir()
    below_src.mkdir(parents=True)

    line = _would_clean(tmp_path)

    assert str(tmp_path / "build") in line
    assert str(at_root) in line
    assert str(below_src) in line
