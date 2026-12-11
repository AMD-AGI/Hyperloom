# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the config.json-derived KB architecture tags (``_load_model_config_tags`` loader + T0 anchor stamping)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from hyperloom.orchestrator.knowledge.recipe_kb_t0 import T0AnchorRequest, run_t0_anchor
from hyperloom.inference_optimizer.recipe_snapshot_constants import RecipeIdentity
from hyperloom.orchestrator.knowledge.recipe_kb import (
    LocalRecipeStore,
    RecipeKB,
    recipe_canonical_id,
)


# 2. T0 anchor stamps the tags into the recipe extras
@dataclass
class _FakeSharedState:
    recipe_kb_session_id: str = ""
    warm_start_ts: str = ""
    warm_start_recipe: dict[str, Any] = field(default_factory=dict)
    warm_start_pitfalls: list[Any] = field(default_factory=list)
    warm_start_lessons: list[Any] = field(default_factory=list)
    framework: str = "sglang"
    framework_version: str = "0.4.5"
    precision: str = "fp8"
    tp: int = 8
    ep: int = 0
    conc: int = 0
    isl: int = 0
    osl: int = 0
    max_model_len: int = 0
    model_class: str = ""
    model_architectures: list[str] = field(default_factory=list)
    model_type: str = ""

    def save(self, _path: Path) -> None:
        """No-op save — these tests don't assert on disk persistence."""


@pytest.fixture
def kb(tmp_path: Path) -> RecipeKB:
    return RecipeKB(local=LocalRecipeStore(root=tmp_path / "kb"))


def _cid(state: _FakeSharedState, workload: str, hw: str) -> str:
    return recipe_canonical_id(
        RecipeIdentity(
            model=workload,
            hardware=hw,
            framework_name=state.framework,
            framework_version=state.framework_version,
            precision=state.precision,
            model_type=str(getattr(state, "model_type", "") or ""),
            architectures=getattr(state, "model_architectures", None) or [],
        )
    )


def test_t0_anchor_stamps_architecture_tags(kb: RecipeKB, tmp_path: Path) -> None:
    sd = tmp_path / "session"
    sd.mkdir()
    state = _FakeSharedState(
        model_architectures=["LlamaForCausalLM"],
        model_type="llama",
    )
    run_t0_anchor(
        kb,
        state,
        T0AnchorRequest(workload="Llama-3.1-8B-MyFinetune", hw="MI300X", extra_attrs={"framework_name": "sglang"}),
        session_dir=sd,
    )
    row = kb.get_recipe(
        canonical_id=_cid(state, "Llama-3.1-8B-MyFinetune", "MI300X"),
    )
    assert row is not None
    assert row.get("architectures") == ["LlamaForCausalLM"]
    assert row.get("model_type") == "llama"


def test_t0_anchor_skips_empty_architecture_tags(
    kb: RecipeKB,
    tmp_path: Path,
) -> None:
    sd = tmp_path / "session"
    sd.mkdir()
    state = _FakeSharedState()  # no config.json tags
    run_t0_anchor(
        kb, state, T0AnchorRequest(workload="m", hw="mi300x", extra_attrs={"framework_name": "sglang"}), session_dir=sd
    )
    row = kb.get_recipe(canonical_id=_cid(state, "m", "mi300x"))
    assert row is not None
    assert "architectures" not in row
    assert "model_type" not in row
