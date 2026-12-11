# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The scaffold holds: each part imports and has a page, and the tree has the three places its README names."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PARTS = ("workflow", "plugins", "orchestration", "frontdoor")


@pytest.mark.parametrize("part", PARTS)
def test_each_part_is_a_package_with_a_page_of_its_own(part):
    module = importlib.import_module(f"hyperloom.{part}")
    assert module.__doc__, f"hyperloom.{part} says what it is"
    assert (ROOT / "hyperloom" / part / "README.md").is_file()


def test_the_tree_has_its_three_places_and_the_reference_is_not_a_package():
    import hyperloom

    assert hyperloom.__version__.startswith("2.")
    assert (ROOT / "hyperloom-1.0").is_dir(), "Hyperloom 1.x, the reference"
    assert not (ROOT / "hyperloom-1.0" / "__init__.py").exists(), "the reference is read, never imported"
    assert "arbor" in (ROOT / ".gitmodules").read_text(), "the engine is a submodule"
