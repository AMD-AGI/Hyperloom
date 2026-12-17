# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``scripts/package_folders.py``, the folder rule a script asks before it can import the app."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import package_folders
from hyperloom_common.checkout import package_roots

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _checkout(root: Path, *packages: str) -> Path:
    """A stand-in checkout at ``root`` with an empty package in each of ``packages``."""
    for package in packages:
        (root / package).mkdir(parents=True)
        (root / package / "__init__.py").write_text("", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "packages",
    [
        ("src/hyperloom", "src/hyperloom_common", "src/inference_suite"),
        ("hyperloom/program/hyperloom", "hyperloom/libs/hyperloom_common", "hyperloom/workload/agentx/inference_suite"),
        (
            "examples/multi-run/hyperloom",
            "hyperloom/libs/hyperloom_common",
            "hyperloom/workload/agentx/inference_suite",
        ),
    ],
    ids=["src", "below-hyperloom", "examples-multi-run"],
)
def test_the_folders_are_the_ones_the_checkout_rule_names(tmp_path, packages):
    """``hyperloom_common.checkout`` holds the rule, and this module says it again for a script that cannot
    import that one yet. On a checkout in each layout the two name the same folders: the ones the packages are
    in."""
    tree = _checkout(tmp_path / "checkout", *packages)

    found = package_folders.package_folders(tree)

    assert sorted(found) == sorted({(tree / package).parent for package in packages})
    assert sorted(found) == sorted(package_roots(tree))


def test_a_package_in_a_folder_that_is_no_place_of_packages_is_not_taken(tmp_path):
    """Another folder of ``examples``, a folder below ``examples/multi-run``, a ``multi-run`` elsewhere, and a
    package inside a package hold none of the app's packages."""
    tree = _checkout(
        tmp_path / "checkout",
        "examples/multi-run/hyperloom",
        "hyperloom/libs/hyperloom_common",
        "examples/other/hyperloom_common",
        "examples/multi-run/below/inference_suite",
        "tools/multi-run/hyperloom",
        "hyperloom/libs/hyperloom_common/inner",
    )

    found = package_folders.package_folders(tree)

    assert sorted(found) == [tree / "examples" / "multi-run", tree / "hyperloom" / "libs"]
    assert sorted(found) == sorted(package_roots(tree))


def test_the_folders_of_this_checkout_are_the_ones_the_checkout_rule_names():
    assert sorted(package_folders.package_folders(_REPO_ROOT)) == sorted(package_roots(_REPO_ROOT))


def test_the_folders_are_put_first_on_the_import_path_each_once(tmp_path, monkeypatch):
    tree = _checkout(tmp_path / "checkout", "examples/multi-run/hyperloom", "hyperloom/libs/hyperloom_common")
    monkeypatch.setattr(sys, "path", ["elsewhere"])

    first = package_folders.put_on_path(tree)
    again = package_folders.put_on_path(tree)

    assert first == again == {tree / "examples" / "multi-run", tree / "hyperloom" / "libs"}
    assert sys.path == [str(tree / "examples" / "multi-run"), str(tree / "hyperloom" / "libs"), "elsewhere"]
