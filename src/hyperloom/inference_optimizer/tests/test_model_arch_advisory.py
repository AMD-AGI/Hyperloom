# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Advisory ``model_arch`` profile: loader, serialization, renderer, warm-param injection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hyperloom.orchestrator.loop.coordinator import Coordinator
from hyperloom.orchestrator.state._shared_state.render import render_model_arch_compact
from hyperloom.orchestrator.state.shared_state import SharedState


_VALID_ARCH = {
    "model_name": "DeepSeek-R1-0528",
    "source": "gallery",
    "decoder_type": "Sparse MoE",
    "attention": "MLA",
    "layer_mix": "61 MLA",
    "kv_cache_per_token": "68.6 KiB",
    "active_params": "37B active / 671B total",
    "num_experts": 256,
    "experts_per_tok": 8,
    "mtp": True,
    "swa_window": None,
    "norm": "RMSNorm",
    "notes": "DeepSeek V3-style: dense prefix + shared expert + MTP-1 path",
}


# 2. SharedState serialization round-trip
def test_model_arch_round_trips_through_dict():
    state = SharedState(model_name="DeepSeek-R1-0528", model_arch=dict(_VALID_ARCH))
    revived = SharedState.from_dict(state.to_dict())
    assert revived.model_arch == _VALID_ARCH


def test_model_arch_defaults_to_empty_dict():
    state = SharedState(model_name="m")
    assert state.model_arch == {}
    revived = SharedState.from_dict(state.to_dict())
    assert revived.model_arch == {}


# 3. render_model_arch_compact
def test_render_empty_inputs_return_blank():
    assert render_model_arch_compact({}) == ""
    assert render_model_arch_compact(None) == ""
    assert render_model_arch_compact("not a dict") == ""  # type: ignore[arg-type]


def test_render_drops_empty_fields_and_trails_notes():
    line = render_model_arch_compact(_VALID_ARCH)
    assert "attention=MLA" in line
    assert "experts=256" in line
    assert "swa_window" not in line  # None -> dropped
    assert "model_name=" not in line  # not a structured render field
    assert line.strip().endswith(_VALID_ARCH["notes"])
    assert line.index("decoder=") < line.index("notes=")


def test_render_skips_blank_notes():
    line = render_model_arch_compact({"attention": "MLA", "notes": "   "})
    assert line == "attention=MLA"


# 4. to_prompt_summary block
def test_prompt_summary_renders_block_when_set():
    state = SharedState(model_name="m", model_arch=dict(_VALID_ARCH))
    text = state.to_prompt_summary()
    assert "model_arch(advisory; subordinate to the trace digest)=" in text
    assert "attention=MLA" in text


def test_prompt_summary_omits_block_when_empty():
    state = SharedState(model_name="m")
    text = state.to_prompt_summary()
    assert "model_arch" not in text


# 5. SpecialistDispatchCollaborator.warm_specialist_params -> arch_notes
def _make_coord(tmp_path: Path, *, state: SharedState) -> Coordinator:
    c = Coordinator.__new__(Coordinator)
    c.session_dir = tmp_path
    c.shared_state = state
    c.knowledge_plane = None
    return c


@pytest.mark.asyncio
async def test_warm_populates_arch_notes_from_model_arch(tmp_path: Path):
    coord = _make_coord(tmp_path, state=SharedState(model_arch=dict(_VALID_ARCH)))
    params: dict[str, Any] = {"domain": "serving_specialist"}
    await coord.specialist_dispatch.warm_specialist_params(params)
    assert "arch_notes" in params
    assert "attention=MLA" in params["arch_notes"]


@pytest.mark.asyncio
async def test_warm_omits_arch_notes_when_model_arch_empty(tmp_path: Path):
    coord = _make_coord(tmp_path, state=SharedState(model_arch={}))
    params: dict[str, Any] = {"domain": "serving_specialist"}
    await coord.specialist_dispatch.warm_specialist_params(params)
    assert "arch_notes" not in params


@pytest.mark.asyncio
async def test_warm_respects_caller_supplied_arch_notes(tmp_path: Path):
    """``setdefault`` semantics: a caller-supplied value wins."""
    coord = _make_coord(tmp_path, state=SharedState(model_arch=dict(_VALID_ARCH)))
    params: dict[str, Any] = {"domain": "serving_specialist", "arch_notes": "PRESET"}
    await coord.specialist_dispatch.warm_specialist_params(params)
    assert params["arch_notes"] == "PRESET"
