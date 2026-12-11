# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Conformance tests for local KB recipe snapshot requirements (one test per requirement bullet)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.recipe_kb.identity import RecipeIdentity
from hyperloom.orchestrator.knowledge.recipe_kb import (
    RecipeUpsert,
    LocalRecipeStore,
    cid_to_path_components,
    recipe_canonical_id,
)




def test_item1_canonical_id_keyword_only_no_positional_drift() -> None:
    """Positional args must raise so a future caller can't re-order the identity dimensions."""
    # Splat a runtime-built arg list so the positional drift stays a runtime check.
    bad_positional_args = ["m", "h", "fw", "v", "p"]
    with pytest.raises(TypeError):
        RecipeIdentity(*bad_positional_args)  # type: ignore[misc]














