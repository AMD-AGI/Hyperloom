# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What ``scripts/build_wheel.sh`` cleans before it builds."""

from __future__ import annotations

import configparser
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


def test_a_build_cleans_the_egg_info_where_setup_cfg_puts_it(tmp_path: Path) -> None:
    """A stale ``SOURCES.txt`` there re-attaches what the build leaves out."""
    config = configparser.ConfigParser()
    config.read(SCRIPT.parents[1] / "setup.cfg", encoding="utf-8")
    egg_info = tmp_path / config["egg_info"]["egg_base"] / "made.egg-info"
    egg_info.mkdir(parents=True)

    line = _would_clean(tmp_path)

    assert str(tmp_path / "build") in line
    assert str(egg_info) in line
