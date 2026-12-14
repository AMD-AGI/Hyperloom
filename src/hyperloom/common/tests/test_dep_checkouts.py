# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A process finds the dependency checkouts install.sh made, wherever it was started."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hyperloom.common import dep_checkouts


@pytest.fixture(autouse=True)
def _no_inherited_roots(monkeypatch):
    for name in ("HYPERLOOM_CACHE_DIR", "REPO_ROOT", "INFERENCE_SUITE_TOOL_CACHE"):
        monkeypatch.delenv(name, raising=False)


def test_the_cache_defaults_to_the_repo_root_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_ROOT", str(tmp_path / "repo"))
    assert dep_checkouts.deps_cache_root() == tmp_path / "repo" / ".cache"


def test_without_repo_root_it_is_install_sh_s_root_not_the_working_directory(tmp_path, monkeypatch):
    # install.sh resolves REPO_ROOT from its own location: the source checkout holding pyproject.toml, else the
    # directory holding the installed package. A process started from another directory must find the same .cache.
    monkeypatch.chdir(tmp_path)
    package_parent = Path(dep_checkouts.__file__).resolve().parents[2]
    source_root = package_parent.parent
    expected = source_root if (source_root / "pyproject.toml").is_file() else package_parent
    assert dep_checkouts.deps_cache_root() == expected / ".cache"
    assert dep_checkouts.deps_cache_root() != tmp_path / ".cache"


def test_the_cache_of_a_packaged_install_is_beside_the_package(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    fake = site / "hyperloom" / "common" / "dep_checkouts.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("", encoding="utf-8")
    monkeypatch.setattr(dep_checkouts, "__file__", str(fake))
    assert dep_checkouts.deps_cache_root() == site / ".cache"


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


def test_the_pinned_checkout_is_found_without_the_exported_variable(tmp_path, monkeypatch):
    # install.sh clones <name>@<sha>; a process that did not inherit the exported variable must still find that
    # checkout, not the bare path the installer never created.
    monkeypatch.setenv("HYPERLOOM_CACHE_DIR", str(tmp_path / "cache"))
    pinned = tmp_path / "cache" / "inference-suite-tools@deadbeef"
    pinned.mkdir(parents=True)
    assert dep_checkouts.resolve_dep_dir("inference-suite-tools", "INFERENCE_SUITE_TOOL_CACHE") == pinned


def test_the_newest_pinned_checkout_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("HYPERLOOM_CACHE_DIR", str(tmp_path / "cache"))
    old = tmp_path / "cache" / "inference-suite-tools@1111111"
    new = tmp_path / "cache" / "inference-suite-tools@2222222"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    os.utime(old, (1_000_000, 1_000_000))
    os.utime(new, (2_000_000, 2_000_000))
    assert dep_checkouts.resolve_dep_dir("inference-suite-tools", "INFERENCE_SUITE_TOOL_CACHE") == new


def test_without_a_pinned_checkout_it_is_the_bare_name(tmp_path, monkeypatch):
    monkeypatch.setenv("HYPERLOOM_CACHE_DIR", str(tmp_path / "cache"))
    assert (
        dep_checkouts.resolve_dep_dir("inference-suite-tools", "INFERENCE_SUITE_TOOL_CACHE")
        == tmp_path / "cache" / "inference-suite-tools"
    )
