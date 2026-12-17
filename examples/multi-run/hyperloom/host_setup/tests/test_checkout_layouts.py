# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The installer's shell finds the checkout and the shared helpers by where they are, not by a count of folders.

A checkout may keep its packages in ``src/``, in ``examples/multi-run/``, in folders of its own folder ``hyperloom/``,
or in several of these at once. These tests make such trees, and the trees of an installed copy, and hold
``runtime_env.sh`` to two things on each: the root it works from, and the folder it imports the shared helpers from
before anything is installed.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

RUNTIME_ENV_SH = Path(__file__).resolve().parents[1] / "assets" / "runtime_env.sh"
ASSETS_IN_PACKAGE = Path("hyperloom", "host_setup", "assets")


def _assets(holder: Path) -> Path:
    """The installer's shell, copied into a package ``hyperloom`` that ``holder`` holds."""
    assets = holder / ASSETS_IN_PACKAGE
    assets.mkdir(parents=True)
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


def test_the_root_of_a_checkout_that_keeps_its_packages_in_src(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "clone")
    assert _root_of(_assets(root / "src")) == str(root)


def test_the_root_of_a_checkout_that_keeps_its_packages_in_folders_of_its_folder_hyperloom(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "clone")
    assets = _assets(root / "hyperloom" / "program")
    assert _root_of(assets) == str(root)
    assert _asked(assets, "runtime_env_checkout").stdout.strip() == str(root)


def test_the_root_of_a_checkout_that_keeps_its_package_in_examples_multi_run(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "clone")
    assets = _assets(root / "examples" / "multi-run")
    assert _root_of(assets) == str(root)
    assert _asked(assets, "runtime_env_checkout").stdout.strip() == str(root)


@pytest.mark.parametrize("holder", ["examples", "examples/custom-workload", "other/multi-run"])
def test_no_other_folder_of_examples_and_no_multi_run_elsewhere_makes_a_checkout(tmp_path: Path, holder: str) -> None:
    # examples/multi-run is asked by both its names: what else holds a package there is a workspace at most.
    root = _checkout(tmp_path / "clone")
    asked = _asked(_assets(root / holder), "runtime_env_checkout")
    assert (asked.returncode, asked.stdout) == (1, "")


def test_a_workspace_in_a_folder_examples_multi_run_makes_no_checkout_without_its_pyproject(tmp_path: Path) -> None:
    workspace = tmp_path / "examples" / "multi-run"
    assets = _assets(workspace)
    assert _root_of(assets) == str(workspace)
    assert _asked(assets, "runtime_env_checkout").returncode == 1


def test_a_workspace_is_its_own_root_and_no_checkout(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    assets = _assets(workspace)
    assert _root_of(assets) == str(workspace)
    asked = _asked(assets, "runtime_env_checkout")
    assert (asked.returncode, asked.stdout) == (1, "")


def test_a_workspace_directly_inside_a_folder_with_a_pyproject_has_that_folder_for_its_root_as_before(
    tmp_path: Path,
) -> None:
    outer = _checkout(tmp_path / "outer")
    assets = _assets(outer / "target")
    assert _root_of(assets) == str(outer)
    assert _asked(assets, "runtime_env_checkout").returncode == 1


def test_a_project_that_holds_the_environment_is_not_taken_for_the_checkout(tmp_path: Path) -> None:
    # The usual place of a virtual environment is inside the project that uses it, and that project has a
    # pyproject.toml of its own: a walk up to the first one would hand the installer somebody else's project.
    project = _checkout(tmp_path / "project")
    site_packages = project / ".venv" / "lib" / "python3.12" / "site-packages"
    assert _root_of(_assets(site_packages)) == str(site_packages)


def test_a_folder_named_hyperloom_above_a_workspace_makes_no_checkout_without_its_pyproject(tmp_path: Path) -> None:
    workspace = tmp_path / "hyperloom" / "workspace"
    assert _root_of(_assets(workspace)) == str(workspace)


def test_the_callers_repo_root_is_taken_as_given(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "clone")
    assert _root_of(_assets(root / "src"), REPO_ROOT="/elsewhere") == "/elsewhere"


def _common(holder: Path) -> Path:
    """A stand-in for the shared helpers' package in ``holder``: its one query says which copy answered."""
    llm = holder / "hyperloom_common" / "llm"
    llm.mkdir(parents=True)
    (holder / "hyperloom_common" / "__init__.py").write_text("", encoding="utf-8")
    (llm / "__init__.py").write_text("", encoding="utf-8")
    (llm / "llm_config.py").write_text("def answered_from():\n    return __file__\n", encoding="utf-8")
    return holder


LAYOUTS = {
    "both in src": ("src", "src"),
    "the session's package in src, the helpers moved": ("src", "hyperloom/libs"),
    "both in folders of the folder hyperloom": ("hyperloom/program", "hyperloom/libs"),
    "the session's package in examples/multi-run, the helpers moved": ("examples/multi-run", "hyperloom/libs"),
}


@pytest.mark.parametrize(("package_in", "common_in"), LAYOUTS.values(), ids=LAYOUTS.keys())
def test_the_credential_check_imports_the_helpers_from_where_the_checkout_holds_them(
    tmp_path: Path, package_in: str, common_in: str
) -> None:
    root = _checkout(tmp_path / "clone")
    assets = _assets(root / package_in)
    common = _common(root / common_in)

    assert _asked(assets, "runtime_env_common_dir").stdout.strip() == str(common)
    # With nothing installed: the child has the folder the shell gives it and no other of this tree.
    answered = _asked(assets, "runtime_env_llm_config answered_from", PYTHON=sys.executable)
    assert answered.stdout.strip() == str(common / "hyperloom_common" / "llm" / "llm_config.py"), answered.stderr


def test_the_credential_check_in_a_workspace_imports_the_helpers_beside_the_package(tmp_path: Path) -> None:
    workspace = _common(tmp_path / "workspace")
    assert _asked(_assets(workspace), "runtime_env_common_dir").stdout.strip() == str(workspace)


def test_helpers_found_nowhere_leave_the_folder_beside_the_package(tmp_path: Path) -> None:
    # As before: the import that follows then says what is missing.
    root = _checkout(tmp_path / "clone")
    assert _asked(_assets(root / "src"), "runtime_env_common_dir").stdout.strip() == str(root / "src")
