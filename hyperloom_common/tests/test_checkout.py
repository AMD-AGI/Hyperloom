# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a checkout holds the tree's packages, and where a process imports them from."""

from __future__ import annotations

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

try:  # tomllib is in the standard library from 3.11; the development extra pins tomli for 3.10.
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

#: Every package at the checkout's root.
AT_ROOT = dict.fromkeys(PACKAGES, ".")
#: Every package in ``src``.
IN_SRC = dict.fromkeys(PACKAGES, "src")
#: Three packages, each in a folder below ``hyperloom``.
IN_FRAME = {
    "hyperloom": "hyperloom/program",
    "hyperloom_common": "hyperloom/libs",
    "inference_suite": "hyperloom/tools",
}
#: Some packages in ``src`` and the others below ``hyperloom``.
IN_BOTH = {**IN_FRAME, "hyperloom": "src"}
#: One package two folders below ``hyperloom``, the others one folder below it or in ``src``.
IN_DEEPER = {
    "hyperloom": "hyperloom/program",
    "hyperloom_common": "src",
    "inference_suite": "hyperloom/workload/agentx",
}
#: One package in ``examples/multi-run``, the others below ``hyperloom``, two still at the root.
IN_EXAMPLE = {
    "hyperloom": "examples/multi-run",
    "hyperloom_common": "hyperloom/libs",
    "inference_suite": "hyperloom/workload/agentx",
    "kernelforge": ".",
    "hyperloom_kb": ".",
}
LAYOUTS = pytest.mark.parametrize(
    "places",
    [AT_ROOT, IN_SRC, IN_FRAME, IN_BOTH, IN_DEEPER, IN_EXAMPLE],
    ids=["root", "src", "frame", "both", "deeper", "example"],
)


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


def test_a_checkout_that_keeps_every_package_at_its_root_has_one_folder_of_packages(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", AT_ROOT)

    assert package_roots(tree) == (tree,)
    assert [package_dir(tree, name) for name in PACKAGES] == [tree / name for name in PACKAGES]


def test_a_checkout_that_keeps_every_package_in_src_has_one_folder_of_packages(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_SRC)

    assert package_roots(tree) == (tree / "src",)
    assert [package_dir(tree, name) for name in PACKAGES] == [tree / "src" / name for name in PACKAGES]


def test_a_checkout_names_each_folder_of_packages_once_in_the_order_of_the_packages(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_FRAME)
    frame = tree / "hyperloom"

    assert package_roots(tree) == (frame / "program", frame / "libs", frame / "tools")
    assert package_dir(tree, "hyperloom_common") == frame / "libs" / "hyperloom_common"


def test_a_checkout_between_two_layouts_names_both_kinds_of_folder(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_BOTH)
    frame = tree / "hyperloom"

    assert package_roots(tree) == (tree / "src", frame / "libs", frame / "tools")


def test_a_folder_named_like_a_package_at_the_root_that_is_no_package_is_not_it(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_FRAME)

    assert package_dir(tree, "hyperloom") == tree / "hyperloom" / "program" / "hyperloom"
    assert tree not in package_roots(tree)


def test_a_package_the_checkout_does_not_hold_has_no_folder(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", {"hyperloom": "src", "hyperloom_common": "hyperloom/libs"})

    assert package_dir(tree, "inference_suite") is None
    assert package_roots(tree) == (tree / "src", tree / "hyperloom" / "libs")


def test_a_package_two_folders_below_hyperloom_is_found_after_the_nearer_places(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_DEEPER)
    frame = tree / "hyperloom"

    assert package_dir(tree, "inference_suite") == frame / "workload" / "agentx" / "inference_suite"
    assert package_roots(tree) == (frame / "program", tree / "src", frame / "workload" / "agentx")
    # A package of that name one folder below hyperloom is the nearer one, one in src nearer still, and one at
    # the root the nearest.
    _packages(tree, {"inference_suite": "hyperloom/tools"})
    assert package_dir(tree, "inference_suite") == frame / "tools" / "inference_suite"
    _packages(tree, {"inference_suite": "src"})
    assert package_dir(tree, "inference_suite") == tree / "src" / "inference_suite"
    _packages(tree, {"inference_suite": "."})
    assert package_dir(tree, "inference_suite") == tree / "inference_suite"


def test_what_is_three_folders_down_or_inside_a_package_is_no_package_of_the_checkout(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", {"hyperloom": "hyperloom/program"})
    deep = _packages(tree, {"inference_suite": "hyperloom/workload/agentx/more"})
    inside = _packages(tree, {"hyperloom_common": "hyperloom/program/hyperloom"})

    assert package_dir(deep, "inference_suite") is None
    assert package_dir(inside, "hyperloom_common") is None
    assert checkout_of(tree / "hyperloom/program/hyperloom/hyperloom_common") is None
    assert package_roots(tree) == (tree / "hyperloom" / "program",)


def test_nothing_below_a_package_at_the_root_is_a_package_of_the_checkout(tmp_path: Path) -> None:
    # The folder hyperloom at the root is the package itself here: what lies in folders below it is part of it.
    tree = _packages(tmp_path / "tree", {"hyperloom": ".", "hyperloom_common": "."})
    (tree / ROOT_FILE).write_text("", encoding="utf-8")
    _packages(tree, {"inference_suite": "hyperloom/workload/agentx", "kernelforge": "hyperloom/libs"})

    assert package_dir(tree, "inference_suite") is None
    assert package_dir(tree, "kernelforge") is None
    assert checkout_of(tree / "hyperloom/libs/kernelforge") is None
    assert package_roots(tree) == (tree,)


def test_a_package_in_examples_multi_run_is_asked_after_src_and_before_hyperloom_s_folders(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_EXAMPLE)
    example, frame = tree / "examples" / "multi-run", tree / "hyperloom"

    assert package_dir(tree, "hyperloom") == example / "hyperloom"
    assert package_roots(tree) == (example, frame / "libs", frame / "workload" / "agentx", tree)
    # A package of that name one folder below hyperloom is asked after it, and one in src before it.
    _packages(tree, {"hyperloom": "hyperloom/program"})
    assert package_dir(tree, "hyperloom") == example / "hyperloom"
    _packages(tree, {"hyperloom": "src"})
    assert package_dir(tree, "hyperloom") == tree / "src" / "hyperloom"


@pytest.mark.parametrize(
    "folder", ["examples", "examples/custom-workload", "examples/multi-run/more", "other/multi-run"]
)
def test_no_other_folder_of_examples_is_a_folder_of_packages(tmp_path: Path, folder: str) -> None:
    # examples/multi-run is asked by its name: what else examples holds is no package of the checkout.
    tree = _checkout(tmp_path / "tree", {"hyperloom_common": "hyperloom/libs"})
    _packages(tree, {"hyperloom": folder})

    assert package_dir(tree, "hyperloom") is None
    assert checkout_of(tree / folder / "hyperloom") is None
    assert package_roots(tree) == (tree / "hyperloom" / "libs",)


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
        assert roots[0] == (tree / folder).resolve()
        assert sorted(roots) == sorted(root.resolve() for root in package_roots(tree))


@pytest.mark.parametrize("places", [AT_ROOT, IN_SRC], ids=["root", "src"])
def test_a_checkout_with_one_folder_of_packages_gives_a_process_that_folder_alone(
    tmp_path: Path, places: Mapping[str, str]
) -> None:
    tree = _checkout(tmp_path / "tree", places)
    folder = (tree / places["hyperloom"]).resolve()

    assert {import_roots(folder / name) for name in PACKAGES} == {(folder,)}


def test_an_installed_copy_is_in_no_checkout_and_is_imported_from_its_one_folder(tmp_path: Path) -> None:
    site = _packages(tmp_path / "site-packages", AT_ROOT)

    assert {checkout_of(site / name) for name in PACKAGES} == {None}
    assert {import_roots(site / name) for name in PACKAGES} == {(site,)}


def test_a_copy_installed_into_a_folder_with_a_root_file_is_imported_from_that_folder_alone(tmp_path: Path) -> None:
    # It reads as a checkout that keeps every package at its root: the import path is the same one folder.
    site = _packages(tmp_path / "workspace", AT_ROOT)
    (site / ROOT_FILE).write_text("", encoding="utf-8")

    assert {checkout_of(site / name) for name in PACKAGES} == {site}
    assert {import_roots(site / name) for name in PACKAGES} == {(site,)}


@LAYOUTS
def test_a_copy_installed_below_a_checkout_is_not_that_checkouts(tmp_path: Path, places: Mapping[str, str]) -> None:
    tree = _checkout(tmp_path / "tree", places)
    site = _packages(tree / "workspace", AT_ROOT)

    assert {checkout_of(site / name) for name in PACKAGES} == {None}
    assert {import_roots(site / name) for name in PACKAGES} == {(site,)}


def test_a_folder_with_a_root_file_that_holds_the_package_elsewhere_is_not_its_checkout(tmp_path: Path) -> None:
    tree = _checkout(tmp_path / "tree", IN_SRC)
    copy = _packages(tree / "vendored" / "src", {"hyperloom_common": "."})

    assert checkout_of(copy / "hyperloom_common") is None


def test_this_checkout_holds_every_package_in_the_folders_the_build_finds_packages_in() -> None:
    tree = checkout_root()
    assert tree is not None, "the tests run from a checkout"
    assert [name for name in PACKAGES if package_dir(tree, name) is None] == []

    build = tomllib.loads((tree / ROOT_FILE).read_text(encoding="utf-8"))
    # A build that names no folder finds its packages at the root.
    listed = [tree / folder for folder in build["tool"]["setuptools"]["packages"]["find"].get("where", ["."])]
    with_packages = [folder for folder in listed if any((folder / name / "__init__.py").is_file() for name in PACKAGES)]
    assert sorted(package_roots(tree)) == sorted(with_packages)
