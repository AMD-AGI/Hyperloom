# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a checkout holds the app's packages, and where a process imports them from."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import pytest

from hyperloom_common.checkout import (
    PACKAGES,
    ROOT_FILE,
    checkout_of,
    checkout_root,
    import_roots,
    package_dir,
    package_roots,
)

try:  # tomllib is in the standard library from 3.11; the ``ci`` extra pins tomli for 3.10.
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

#: Every package in a folder below ``hyperloom``, three of them in the same one.
IN_FRAME = {
    "hyperloom": "hyperloom/program",
    "hyperloom_common": "hyperloom/libs",
    "inference_suite": "hyperloom/tools",
    "kernelforge": "hyperloom/libs",
}
#: One package two folders below ``hyperloom``, the others one folder below it.
IN_DEEPER = {**IN_FRAME, "inference_suite": "hyperloom/workload/agentx"}
LAYOUTS = pytest.mark.parametrize("places", [IN_FRAME, IN_DEEPER], ids=["frame", "deeper"])


def _packages(tree: Path, places: Mapping[str, str]) -> Path:
    """``tree`` with each package of ``places`` in the folder named for it."""
    for name, folder in places.items():
        package = tree / folder / name
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
    return tree


def _checkout(tree: Path, places: Mapping[str, str]) -> Path:
    """A checkout at ``tree``: its root file, a page in the folder ``hyperloom``, and the packages of ``places``."""
    (tree / "hyperloom").mkdir(parents=True)
    (tree / "hyperloom" / "README.md").write_text("what is where\n", encoding="utf-8")
    (tree / ROOT_FILE).write_text("", encoding="utf-8")
    return _packages(tree, places)


@pytest.mark.skipif(os.geteuid() == 0, reason="root enters every directory")
def test_a_folder_this_process_may_not_enter_hides_no_package_beside_it(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_FRAME)
    expected = package_roots(tree)
    (tree / "hyperloom" / "closed").mkdir(mode=0o000)

    assert package_roots(tree) == expected


def test_a_checkout_names_each_folder_of_packages_once_in_the_order_of_the_packages(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_FRAME)
    frame = tree / "hyperloom"

    assert package_roots(tree) == (frame / "program", frame / "libs", frame / "tools")
    assert package_dir(tree, "kernelforge") == frame / "libs" / "kernelforge"


def test_the_folder_named_like_a_package_at_the_root_is_not_the_package(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_FRAME)

    assert package_dir(tree, "hyperloom") == tree / "hyperloom" / "program" / "hyperloom"
    assert tree not in package_roots(tree)


def test_a_package_the_checkout_does_not_hold_has_no_folder(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", {"hyperloom": "hyperloom/program", "hyperloom_common": "hyperloom/libs"})

    assert package_dir(tree, "kernelforge") is None
    assert package_roots(tree) == (tree / "hyperloom" / "program", tree / "hyperloom" / "libs")


def test_a_package_two_folders_below_hyperloom_is_found_after_the_nearer_place(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_DEEPER)
    frame = tree / "hyperloom"

    assert package_dir(tree, "inference_suite") == frame / "workload" / "agentx" / "inference_suite"
    assert package_roots(tree) == (frame / "program", frame / "libs", frame / "workload" / "agentx")
    # A package of that name one folder below hyperloom is the nearer one.
    _packages(tree, {"inference_suite": "hyperloom/tools"})
    assert package_dir(tree, "inference_suite") == frame / "tools" / "inference_suite"


def test_what_is_three_folders_down_or_inside_a_package_is_no_package_of_the_checkout(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", {"hyperloom": "hyperloom/program"})
    deep = _packages(tree, {"inference_suite": "hyperloom/workload/agentx/more"})
    inside = _packages(tree, {"hyperloom_common": "hyperloom/program/hyperloom"})

    assert package_dir(deep, "inference_suite") is None
    assert package_dir(inside, "hyperloom_common") is None
    assert checkout_of(tree / "hyperloom/program/hyperloom/hyperloom_common") is None
    assert package_roots(tree) == (tree / "hyperloom" / "program",)


@pytest.mark.parametrize(
    "folder", ["src", "examples", "examples/agentx", "examples/program/custom-workload", "examples/agentx/more"]
)
def test_no_folder_outside_hyperloom_is_a_folder_of_packages(tmp_path: Path, folder: str) -> None:
    # What examples holds is no package of the checkout, nor what an earlier checkout left in src.
    tree = _checkout(tmp_path / "tree", {"hyperloom_common": "hyperloom/libs"})
    _packages(tree, {"hyperloom": folder})

    assert package_dir(tree, "hyperloom") is None
    assert checkout_of(tree / folder / "hyperloom") is None
    assert package_roots(tree) == (tree / "hyperloom" / "libs",)


def test_a_folder_that_holds_other_packages_is_no_folder_of_the_app_s(tmp_path: Path) -> None:
    # The engine's folder holds the engine's package and a tool's folder its own: the app's packages are asked
    # for by their names, so a process that imports the app is given neither folder.
    tree = _checkout(tmp_path / "tree", {**IN_FRAME, "inference_suite": "hyperloom/tools/bench"})
    _packages(tree, {"arbor": "hyperloom/campaign", "probe": "hyperloom/tools/tracer"})
    frame = tree / "hyperloom"

    assert package_roots(tree) == (frame / "program", frame / "libs", frame / "tools" / "bench")
    assert import_roots(frame / "program" / "hyperloom") == package_roots(tree)


@LAYOUTS
def test_every_package_of_a_checkout_finds_the_checkout(tmp_path: Path, places: Mapping[str, str]) -> None:
    tree = _checkout(tmp_path / "tree", places)

    assert {checkout_of(tree / folder / name) for name, folder in places.items()} == {tree}


@LAYOUTS
def test_a_process_imports_from_its_packages_folder_first_and_then_the_checkouts_others(
    tmp_path: Path, places: Mapping[str, str]
) -> None:
    tree = _checkout(tmp_path / "tree", places)

    for name, folder in places.items():
        roots = import_roots(tree / folder / name)
        assert roots[0] == tree / folder
        assert sorted(roots) == sorted(package_roots(tree))


def test_an_installed_copy_is_in_no_checkout_and_is_imported_from_its_one_folder(tmp_path: Path) -> None:
    site = _packages(tmp_path / "site-packages", dict.fromkeys(PACKAGES, "."))

    assert {checkout_of(site / name) for name in PACKAGES} == {None}
    assert {import_roots(site / name) for name in PACKAGES} == {(site,)}


@LAYOUTS
@pytest.mark.parametrize("place", [".", "workspace", "hyperloom", "hyperloom/a-workspace", "hyperloom/a/workspace"])
def test_a_copy_installed_below_a_checkout_is_not_that_checkouts(
    tmp_path: Path, places: Mapping[str, str], place: str
) -> None:
    tree = _checkout(tmp_path / "tree", places)
    own = package_roots(tree)
    site = _packages(tree / place, dict.fromkeys(PACKAGES, "."))
    assert package_roots(tree) == own

    assert {checkout_of(site / name) for name in PACKAGES} == {None}
    assert {import_roots(site / name) for name in PACKAGES} == {(site,)}


def test_a_folder_with_a_root_file_that_holds_the_package_elsewhere_is_not_its_checkout(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_FRAME)
    copy = _packages(tree / "vendored" / "libs", {"hyperloom_common": "."})

    assert checkout_of(copy / "hyperloom_common") is None


def test_this_checkout_holds_every_package_in_the_folders_the_build_finds_packages_in() -> None:
    tree = checkout_root()
    assert tree is not None, "the tests run from a checkout"
    assert [name for name in PACKAGES if package_dir(tree, name) is None] == []

    build = tomllib.loads((tree / ROOT_FILE).read_text(encoding="utf-8"))
    listed = [tree / folder for folder in build["tool"]["setuptools"]["packages"]["find"]["where"]]
    with_packages = [folder for folder in listed if any((folder / name / "__init__.py").is_file() for name in PACKAGES)]
    assert sorted(package_roots(tree)) == sorted(with_packages)
