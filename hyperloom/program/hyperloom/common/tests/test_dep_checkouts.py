# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A process finds the dependency checkouts install.sh made, wherever it was started."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.common import dep_checkouts
from hyperloom_common.checkout import checkout_of


@pytest.fixture(autouse=True)
def _no_inherited_roots(monkeypatch):
    for name in ("HYPERLOOM_CACHE_DIR", "REPO_ROOT", "INFERENCE_SUITE_TOOL_CACHE"):
        monkeypatch.delenv(name, raising=False)
    # Coverage decides once in a process whether it records a file, at the first call into it, and names the file
    # by the module's ``__file__`` at that moment. Tests here replace that name with a file of a made tree: were
    # one of them the first to call into the module in its process, no line of the module would be recorded there.
    # So every test calls it once under its own name first.
    dep_checkouts.repo_root()


def test_the_cache_defaults_to_the_repo_root_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_ROOT", str(tmp_path / "repo"))
    assert dep_checkouts.deps_cache_root() == tmp_path / "repo" / ".cache"


def test_without_repo_root_it_is_install_sh_s_root_not_the_working_directory(tmp_path, monkeypatch):
    # install.sh resolves REPO_ROOT from its own location: the source checkout the package is in, wherever in it the
    # package sits, else the directory holding the installed package (or the one above it when that has a
    # pyproject.toml). A process started from another directory must find the same .cache.
    monkeypatch.chdir(tmp_path)
    package = Path(dep_checkouts.__file__).resolve().parents[1]
    package_parent = package.parent
    source_root = package_parent.parent
    installed = source_root if (source_root / "pyproject.toml").is_file() else package_parent
    expected = checkout_of(package) or installed
    assert dep_checkouts.deps_cache_root() == expected / ".cache"
    assert dep_checkouts.deps_cache_root() != tmp_path / ".cache"


def test_the_cache_of_a_packaged_install_is_beside_the_package(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    fake = site / "hyperloom" / "common" / "dep_checkouts.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("", encoding="utf-8")
    monkeypatch.setattr(dep_checkouts, "__file__", str(fake))
    assert dep_checkouts.deps_cache_root() == site / ".cache"


def _module_in(package: Path) -> str:
    """An empty stand-in for this module in the ``hyperloom`` package folder ``package``, by its path."""
    module = package / "common" / "dep_checkouts.py"
    module.parent.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    module.write_text("", encoding="utf-8")
    return str(module)


@pytest.mark.parametrize("folder", ["src", "hyperloom/program", "examples/multi-run"])
def test_the_root_of_a_checkout_is_found_wherever_the_package_sits_in_it(tmp_path, monkeypatch, folder):
    checkout = tmp_path / "checkout"
    monkeypatch.setattr(dep_checkouts, "__file__", _module_in(checkout / folder / "hyperloom"))
    (checkout / "pyproject.toml").write_text("", encoding="utf-8")
    assert dep_checkouts.repo_root() == checkout


def test_a_wheel_below_another_project_s_root_is_not_that_project_s_checkout(tmp_path, monkeypatch):
    project = tmp_path / "project"
    site = project / ".venv" / "lib" / "site-packages"
    monkeypatch.setattr(dep_checkouts, "__file__", _module_in(site / "hyperloom"))
    (project / "pyproject.toml").write_text("", encoding="utf-8")
    assert dep_checkouts.repo_root() == site


def test_a_workspace_right_inside_a_folder_with_a_pyproject_has_that_folder_for_its_root(tmp_path, monkeypatch):
    # As it has always been: the directory above the one holding the package counts when it has a pyproject.toml,
    # whether or not it is a checkout.
    outer = tmp_path / "outer"
    monkeypatch.setattr(dep_checkouts, "__file__", _module_in(outer / "workspace" / "hyperloom"))
    (outer / "pyproject.toml").write_text("", encoding="utf-8")
    assert dep_checkouts.repo_root() == outer


def test_an_explicit_cache_dir_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("HYPERLOOM_CACHE_DIR", str(tmp_path / "custom"))
    monkeypatch.setenv("REPO_ROOT", str(tmp_path / "repo"))
    assert dep_checkouts.deps_cache_root() == tmp_path / "custom"


def test_the_exported_checkout_variable_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("HYPERLOOM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("INFERENCE_SUITE_TOOL_CACHE", str(tmp_path / "operator-tools"))
    assert (
        dep_checkouts.resolve_dep_dir("inference-suite-tools", "INFERENCE_SUITE_TOOL_CACHE")
        == tmp_path / "operator-tools"
    )


def test_without_the_exported_variable_it_is_the_name_under_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HYPERLOOM_CACHE_DIR", str(tmp_path / "cache"))
    assert (
        dep_checkouts.resolve_dep_dir("inference-suite-tools", "INFERENCE_SUITE_TOOL_CACHE")
        == tmp_path / "cache" / "inference-suite-tools"
    )
