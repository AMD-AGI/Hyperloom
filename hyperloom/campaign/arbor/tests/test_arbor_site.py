# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""ARBOR_SITE: packages installed for Arbor alone are importable by Arbor's
processes, and by no process it starts that does not import Arbor, such as a server."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(code: str, site: Path | None, cwd: Path = ROOT) -> str:
    env = {k: v for k, v in os.environ.items() if k not in ("ARBOR_SITE", "PYTHONPATH")}
    if site is not None:
        env["ARBOR_SITE"] = str(site)
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env, capture_output=True, text=True,
                          check=True).stdout.strip()


def _site(tmp_path: Path) -> Path:
    site = tmp_path / "site"
    (site / "only_for_arbor").mkdir(parents=True)
    (site / "only_for_arbor" / "__init__.py").write_text("WHERE = 'site'\n")
    return site


def test_arbor_imports_from_its_site(tmp_path):
    site = _site(tmp_path)
    assert _run("import arbor, only_for_arbor; print(only_for_arbor.WHERE)", site) == "site"
    # The checkout (the working directory, sys.path[0]) stays ahead of the site.
    assert _run(f"import sys, arbor; print(sys.path.index({str(site)!r}))", site) == "1"


def test_a_child_that_imports_no_arbor_module_does_not_see_it(tmp_path):
    site = _site(tmp_path)
    code = ("import arbor, subprocess, sys; print(subprocess.run([sys.executable, '-c', "
            "'import importlib.util; print(importlib.util.find_spec(\"only_for_arbor\") is None)'], "
            "capture_output=True, text=True).stdout.strip())")
    assert _run(code, site) == "True"


def test_no_site_or_a_missing_one_changes_nothing(tmp_path):
    before = _run("import sys; print(len(sys.path))", None)
    assert _run("import sys, arbor; print(len(sys.path))", None) == before
    assert _run("import sys, arbor; print(len(sys.path))", tmp_path / "missing") == before
