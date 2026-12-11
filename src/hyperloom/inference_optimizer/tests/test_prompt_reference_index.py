# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the on-demand reactor reference index and read_reference tool."""

from __future__ import annotations


import pytest

from hyperloom.inference_optimizer.session.paths import asset_prompt_references_dir
from hyperloom.inference_optimizer.protocol.action_surfaces import ACTION_CATALOGUE


@pytest.fixture(scope="module")
def refs_dir():
    return asset_prompt_references_dir()


@pytest.fixture(scope="module")
def registry() -> dict:
    return ACTION_CATALOGUE


# Reference directory contract


def test_all_reference_files_have_when_tag(refs_dir):
    """Every shipped reference doc must carry a <!-- when: ... --> tag."""
    files = sorted(refs_dir.glob("*.md"))
    assert files, "no reference docs found"
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        has_when = any(line.strip().startswith("<!-- when:") for line in lines[:5])
        assert has_when, f"{path.name} is missing a <!-- when: ... --> header tag"


# Phase filtering


# Orchestration prompt integration


# read_reference tool
