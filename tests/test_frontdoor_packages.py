# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where this tree's packages are imported from: here, where they are installed, and in a checkout that keeps them
in several folders."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom.frontdoor import packages
from hyperloom_common.checkout import import_roots, package_dir, package_roots

ROOT = Path(__file__).resolve().parent.parent
#: A checkout that keeps the three packages a campaign runs, each in a folder of its own.
PLACES = {
    "hyperloom": "examples/multi-run",
    "hyperloom_common": "hyperloom/libs",
    "inference_suite": "hyperloom/workload/agentx",
}
#: An environment that names no module path.
BARE = {"PATH": "/usr/bin:/bin"}


@pytest.fixture(scope="module")
def spread(tmp_path_factory) -> Path:
    """Such a checkout: copies of this tree's own packages, without their tests."""
    tree = (tmp_path_factory.mktemp("spread") / "tree").resolve()
    for name, folder in PLACES.items():
        here = package_dir(ROOT, name)
        assert here is not None, f"this checkout holds {name}"
        shutil.copytree(here, tree / folder / name, ignore=shutil.ignore_patterns("__pycache__", "tests", "*.pyc"))
    (tree / "pyproject.toml").write_text("", encoding="utf-8")
    return tree


def _folders(tree: Path) -> list[str]:
    return [str(tree / folder) for folder in PLACES.values()]


def _python(tree: Path, *argv: str, module_path: bool = False) -> subprocess.CompletedProcess[str]:
    """Run this Python on ``argv`` from outside ``tree``, with the tree's folders as its module path when asked."""
    env = {**BARE, "PYTHONPATH": os.pathsep.join(_folders(tree))} if module_path else dict(BARE)
    return subprocess.run(
        [sys.executable, *argv], cwd=tree.parent, env=env, capture_output=True, text=True, check=False
    )


def test_here_the_packages_are_imported_from_the_folders_this_checkout_keeps_them_in():
    assert packages.checkout() == ROOT and packages.beside() == ROOT
    assert packages.folders()[0] == packages.PACKAGE.parent
    assert sorted(packages.folders()) == sorted(folder.resolve() for folder in package_roots(ROOT))


def test_a_module_path_has_the_tree_s_folders_before_what_the_environment_names():
    assert packages.module_path({}) == packages.joined()
    assert packages.module_path({"PYTHONPATH": "/elsewhere"}) == packages.joined() + os.pathsep + "/elsewhere"


def test_an_installed_package_is_imported_from_its_one_folder_and_looks_beside_itself(tmp_path, monkeypatch):
    site = (tmp_path / "site-packages").resolve()
    (site / "hyperloom").mkdir(parents=True)
    monkeypatch.setattr(packages, "PACKAGE", site / "hyperloom")

    assert packages.checkout() is None
    assert packages.folders() == (site,) and packages.beside() == site


def test_in_a_checkout_of_several_folders_the_package_names_them_all_its_own_first(spread):
    done = _python(spread, "-c", "from hyperloom.frontdoor import packages; print(packages.joined())", module_path=True)

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().split(os.pathsep) == _folders(spread)


def test_the_command_line_starts_there_from_those_folders(spread):
    done = _python(spread, "-m", "hyperloom", "--help", module_path=True)

    assert done.returncode == 0, done.stderr


def test_the_bench_s_file_runs_by_its_path_there_with_the_folders_its_command_names(spread):
    script = str(spread / PLACES["hyperloom"] / "hyperloom" / "frontdoor" / "bench.py")

    named = _python(spread, script, "--import-path", os.pathsep.join(_folders(spread)), "--help")
    assert named.returncode == 0 and "Measure one round of inference_suite" in named.stdout, named.stderr
    # A command that names none gives the file one folder, which there does not hold the other packages.
    alone = _python(spread, script, "--help")
    assert alone.returncode != 0 and "hyperloom_common" in alone.stderr


def test_the_suite_s_eval_is_given_the_suite_s_folder_and_the_one_of_what_it_imports_there(spread):
    asked = "from inference_suite.eval import definition; print(*definition._SOURCE_ROOTS, sep='\\n')"
    done = _python(spread, "-c", asked, module_path=True)

    assert done.returncode == 0, done.stderr
    given = done.stdout.split()
    suite, common = (str(spread / PLACES[name]) for name in ("inference_suite", "hyperloom_common"))
    assert given[0] == suite and common in given


def test_the_suite_s_install_script_gives_its_python_the_folders_the_suite_imports_from(spread, tmp_path):
    shown = tmp_path / "python"
    shown.write_text('#!/bin/sh\nprintf "%s\\n" "$PYTHONPATH"\n', encoding="utf-8")
    shown.chmod(0o755)

    def given_by(script: Path) -> list[str]:
        done = subprocess.run(
            ["bash", str(script), str(tmp_path / "cache")],
            env={**BARE, "PYTHON": str(shown)}, capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        return done.stdout.strip().split(os.pathsep)

    # In a checkout that keeps the two apart, both; where they are side by side, as here today, the one folder.
    suite, common = (spread / PLACES[name] for name in ("inference_suite", "hyperloom_common"))
    assert given_by(suite / "inference_suite" / "install.sh") == [str(suite), str(common)]
    here, beside = (package_dir(ROOT, name) for name in ("inference_suite", "hyperloom_common"))
    assert here is not None and beside is not None
    assert given_by(here / "install.sh") == list(dict.fromkeys([str(here.parent), str(beside.parent)]))
    # The suite at a checkout's root and what it imports elsewhere in that checkout: the root is a place too, and
    # the script answers as the rule does.
    apart = (tmp_path / "apart").resolve()
    for package in (apart / "inference_suite", apart / "hyperloom" / "libs" / "hyperloom_common"):
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(here / "install.sh", apart / "inference_suite" / "install.sh")
    (apart / "pyproject.toml").write_text("", encoding="utf-8")
    assert given_by(apart / "inference_suite" / "install.sh") == [str(apart), str(apart / "hyperloom" / "libs")]
    assert [str(folder) for folder in import_roots(apart / "inference_suite")] == [
        str(apart),
        str(apart / "hyperloom" / "libs"),
    ]


def test_the_engine_is_looked_for_at_the_checkout_s_root_there(spread):
    asked = (
        "from hyperloom.frontdoor import Refused, engine\n"
        "try:\n    print(engine.root({}))\nexcept Refused:\n    print('refused')\n"
    )
    # Two folders above the engine's module is no place of the engine in such a checkout.
    decoy = spread / PLACES["hyperloom"] / "arbor" / "arbor"
    decoy.mkdir(parents=True)
    (decoy / "__main__.py").write_text("", encoding="utf-8")
    assert _python(spread, "-c", asked, module_path=True).stdout.strip() == "refused"

    (spread / "arbor" / "arbor").mkdir(parents=True)
    (spread / "arbor" / "arbor" / "__main__.py").write_text("", encoding="utf-8")
    assert _python(spread, "-c", asked, module_path=True).stdout.strip() == str(spread / "arbor")
