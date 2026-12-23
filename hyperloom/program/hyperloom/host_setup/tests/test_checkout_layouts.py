# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The installer's shell finds the checkout and the shared helpers by where they are, not by a count of folders.

A checkout keeps its packages in folders of its own folder ``hyperloom/``. These tests make such a tree, and the trees
of an installed copy, and hold ``runtime_env.sh`` to two things on each: the root
it works from, and the folder it imports the shared helpers from before anything is installed. What is a checkout is
asked of ``hyperloom_common.checkout`` too: the shell has a copy of its rule.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom_common.checkout import checkout_of, checkout_root, import_roots, package_dir

RUNTIME_ENV_SH = Path(__file__).resolve().parents[1] / "assets" / "runtime_env.sh"
ASSETS_IN_PACKAGE = Path("hyperloom", "host_setup", "assets")


def _assets(holder: Path) -> Path:
    """The installer's shell, copied into a package ``hyperloom`` that ``holder`` holds."""
    assets = holder / ASSETS_IN_PACKAGE
    assets.mkdir(parents=True)
    (holder / "hyperloom" / "__init__.py").write_text("", encoding="utf-8")
    (assets / RUNTIME_ENV_SH.name).write_text(RUNTIME_ENV_SH.read_text(encoding="utf-8"), encoding="utf-8")
    return assets


def _checkout(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[build-system]\n", encoding="utf-8")
    return root


def _asked(assets: Path, function: str, **extra: str) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key not in ("REPO_ROOT", "PYTHONPATH")}
    return subprocess.run(
        ["bash", "-c", f'. "$1" && {function}', "bash", str(assets / RUNTIME_ENV_SH.name)],
        text=True,
        capture_output=True,
        env={**env, **extra},
        check=False,
    )


def _root_of(assets: Path, **extra: str) -> str:
    return _asked(assets, "runtime_env_repo_root", **extra).stdout.strip()


def test_the_shell_finds_the_packages_of_this_checkout_where_python_does() -> None:
    tree = checkout_root()
    for package in ("hyperloom", "hyperloom_common"):
        asked = _asked(RUNTIME_ENV_SH.parent, f"runtime_env_package_dir '{tree}' {package}")
        assert asked.stdout.strip() == str(package_dir(tree, package))


def test_the_root_of_a_checkout(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "clone")
    assets = _assets(root / "hyperloom" / "program")
    assert _root_of(assets) == str(root)
    assert _asked(assets, "runtime_env_checkout").stdout.strip() == str(root)


def test_a_folder_named_hyperloom_above_a_workspace_makes_no_checkout_without_its_pyproject(tmp_path: Path) -> None:
    workspace = tmp_path / "hyperloom" / "workspace"
    assert _root_of(_assets(workspace)) == str(workspace)


def test_the_callers_repo_root_is_taken_as_given(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "clone")
    assert _root_of(_assets(root / "hyperloom" / "program"), REPO_ROOT="/elsewhere") == "/elsewhere"


def _common(holder: Path) -> Path:
    """A stand-in for the shared helpers' package in ``holder``: its one query says which copy answered."""
    llm = holder / "hyperloom_common" / "llm"
    llm.mkdir(parents=True)
    (holder / "hyperloom_common" / "__init__.py").write_text("", encoding="utf-8")
    (llm / "__init__.py").write_text("", encoding="utf-8")
    (llm / "llm_config.py").write_text("def answered_from():\n    return __file__\n", encoding="utf-8")
    return holder


def test_the_credential_check_imports_the_helpers_from_where_the_checkout_holds_them(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "clone")
    assets = _assets(root / "hyperloom" / "program")
    common = _common(root / "hyperloom" / "libs")
    _common(root / "src")  # what an earlier checkout left there is not the checkout's

    assert _asked(assets, "runtime_env_common_dir").stdout.strip() == str(common)
    # With nothing installed: the child has the folder the shell gives it and no other of this tree.
    answered = _asked(assets, "runtime_env_llm_config answered_from", PYTHON=sys.executable)
    assert answered.stdout.strip() == str(common / "hyperloom_common" / "llm" / "llm_config.py"), answered.stderr


@pytest.mark.parametrize("around", ["project", "checkout"])
@pytest.mark.parametrize(
    "place",
    [
        ".",
        "workspace",
        "src",
        "hyperloom",
        "hyperloom/a-workspace",
        "hyperloom/below/workspace",
        ".venv/lib/python3.12/site-packages",
    ],
)
def test_an_installed_copy_is_its_own_root_wherever_it_lies(tmp_path: Path, around: str, place: str) -> None:
    # Around it is somebody's project, or a checkout of this repository, which has to stay one.
    root = _checkout(tmp_path / "around")
    own = root / "hyperloom" / "program"
    if around == "checkout":
        own_assets, libs = _assets(own), _common(root / "hyperloom" / "libs")
    copy = _common(root / place)
    assets = _assets(copy)

    asked = _asked(assets, "runtime_env_checkout")
    assert (asked.returncode, asked.stdout) == (1, "")
    assert checkout_of(copy / "hyperloom") is None
    assert (_root_of(assets), import_roots(copy / "hyperloom")) == (str(copy), (copy,))
    assert _asked(assets, "runtime_env_common_dir").stdout.strip() == str(copy)
    if around == "checkout":
        assert (_root_of(own_assets), checkout_of(own / "hyperloom")) == (str(root), root)
        assert import_roots(own / "hyperloom") == (own, libs)
        assert _asked(own_assets, "runtime_env_common_dir").stdout.strip() == str(libs)


@pytest.mark.parametrize("place", ["hyperloom", "hyperloom/a-clone", "hyperloom/below/clone", "src"])
def test_a_project_with_a_clone_in_it_is_no_checkout(tmp_path: Path, place: str) -> None:
    project = _checkout(tmp_path / "project")
    clone = _checkout(project / place)
    assets = _assets(clone / "hyperloom" / "program")
    libs = _common(clone / "hyperloom" / "libs")

    for package in ("hyperloom", "hyperloom_common"):
        assert package_dir(project, package) is None
        asked = _asked(assets, f"runtime_env_package_dir '{project}' {package}")
        assert (asked.returncode, asked.stdout) == (1, "")
    assert (_root_of(assets), checkout_of(libs / "hyperloom_common")) == (str(clone), clone)


@pytest.mark.parametrize("other", ["hyperloom", "hyperloom/client"])
def test_a_package_of_another_project_is_not_the_checkout_s(tmp_path: Path, other: str) -> None:
    project = _checkout(tmp_path / "project")
    _checkout(project / other)
    assets = _assets(project / "hyperloom" / "client")

    assert package_dir(project, "hyperloom") is None
    asked = _asked(assets, f"runtime_env_package_dir '{project}' hyperloom")
    assert (asked.returncode, asked.stdout) == (1, "")


def test_helpers_found_nowhere_leave_the_folder_beside_the_package(tmp_path: Path) -> None:
    # As before: the import that follows then says what is missing.
    root = _checkout(tmp_path / "clone")
    program = root / "hyperloom" / "program"
    assert _asked(_assets(program), "runtime_env_common_dir").stdout.strip() == str(program)
