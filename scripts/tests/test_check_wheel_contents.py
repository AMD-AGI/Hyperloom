# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for scripts/check_wheel_contents.py: where it looks for the data a package declares."""

from __future__ import annotations

from pathlib import Path

import pytest

import check_wheel_contents as wheel


def _config(where: list[str], package_data: dict[str, list[str]]) -> dict:
    return {"tool": {"setuptools": {"packages": {"find": {"where": where}}, "package-data": package_data}}}


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout with one package in one folder and another in a second folder the build finds packages in."""
    monkeypatch.setattr(wheel, "_REPO_ROOT", tmp_path)
    (tmp_path / "hyperloom" / "program" / "one").mkdir(parents=True)
    (tmp_path / "hyperloom" / "program" / "one" / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "hyperloom" / "libs" / "two" / "sub").mkdir(parents=True)
    (tmp_path / "hyperloom" / "libs" / "two" / "sub" / "b.yaml").write_text("x: 1\n", encoding="utf-8")
    return tmp_path


def test_declared_data_is_looked_for_in_the_folder_that_holds_the_package(tree: Path) -> None:
    """The wheel names a file by its path below the folder its package was found in, whichever folder that is."""
    config = _config(["hyperloom/program", "hyperloom/libs"], {"one": ["*.json"], "two.sub": ["*.yaml"]})
    assert wheel.package_place(config, "one") == tree / "hyperloom" / "program"
    assert wheel.package_place(config, "two.sub") == tree / "hyperloom" / "libs"
    assert wheel._check_declared_package_data_is_present(config, ["one/a.json", "two/sub/b.yaml"]) == []
    assert wheel._check_declared_package_data_is_present(config, ["one/a.json"]) == [
        "two.sub: declared 'two/sub/b.yaml' is missing from the wheel"
    ]


def test_a_package_in_none_of_the_folders_is_an_error_by_its_name(tree: Path) -> None:
    """A package that moved to a folder the build is not told of ships nothing, and setuptools says nothing: the
    declaration is then an error here, and not a glob that matches no file."""
    config = _config(["hyperloom/program"], {"one": ["*.json"], "two.sub": ["*.yaml"]})
    assert wheel.package_place(config, "two.sub") is None
    assert wheel._check_declared_package_data_is_present(config, ["one/a.json"]) == [
        "two.sub: its folder is in none of the places packages are found in (packages.find where)"
    ]
