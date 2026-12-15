# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The workload read from a recipe: which files define it, in what order they merge, and the target layout."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom_multibranch.training.proxy import build_proxy, layout_args, moe_layers
from hyperloom_multibranch.training.workload import config_files, recipe_layout, recipe_settings

RECIPE = "examples/megatron/configs/MI355X/inkling_large-FP8-pretrain.yaml"
STAGES = "Et*3|t*3|t*3|t*3|t*3|t*4|t*4|t*4|t*4|t*4|t*5|t*5|t*5|t*5|t*6|t*5,L"
FILES = {
    RECIPE: f"""
modules:
  pre_trainer:
    framework: megatron
    config: pre_trainer.yaml
    model: ${{PRIMUS_MODEL:inkling_large}}.yaml
    overrides:
      micro_batch_size: ${{PRIMUS_MBS:1}}
      global_batch_size: ${{PRIMUS_GBS:1024}}
      pipeline_model_parallel_size: 16
      pipeline_model_parallel_layout: "{STAGES}"
      expert_model_parallel_size: ${{PRIMUS_EP:8}}
""",
    "primus/configs/models/megatron/inkling_large.yaml": """
extends:
  - inkling_base.yaml
num_layers: 66
moe_layer_freq: "([0]*2+[1]*64)"
""",
    "primus/configs/models/megatron/inkling_base.yaml": "extends:\n  - llama_base.yaml\nnum_layers: 24\n",
    "primus/configs/models/megatron/llama_base.yaml": "num_layers: 32\nseq_length: 4096\n",
    "primus/configs/modules/megatron/pre_trainer.yaml": """
tensor_model_parallel_size: 1
pipeline_model_parallel_size: 1
virtual_pipeline_model_parallel_size: null
pipeline_model_parallel_layout: null
micro_batch_size: 2
""",
}


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    for path, text in FILES.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    return tmp_path


def test_a_recipe_s_files_are_its_model_and_what_each_extends(checkout):
    assert config_files(checkout, RECIPE) == [
        RECIPE,
        "primus/configs/models/megatron/inkling_large.yaml",
        "primus/configs/models/megatron/inkling_base.yaml",
        "primus/configs/models/megatron/llama_base.yaml",
    ]


def test_the_recipe_s_overrides_win_over_its_model_which_wins_over_what_it_extends_and_the_module(checkout):
    settings = recipe_settings(checkout, RECIPE, {"PRIMUS_GBS": "512"})
    assert settings["num_layers"] == 66 and settings["seq_length"] == 4096
    assert settings["micro_batch_size"] == 1 and settings["global_batch_size"] == 512
    assert settings["tensor_model_parallel_size"] == 1 and settings["pipeline_model_parallel_layout"] == STAGES


def test_the_target_layout_carries_the_recipe_s_pipeline_split_and_moe_pattern(checkout):
    target = recipe_layout(recipe_settings(checkout, RECIPE, {}), 16, 8)
    assert (target.pp, target.ep, target.dp, target.microbatches, target.num_layers) == (16, 8, 8, 128, 66)
    args = layout_args(target)
    assert f"--pipeline_model_parallel_layout {STAGES}" in args
    assert "--moe_layer_freq ([0]*2+[1]*64)" in args and "decoder_first" not in args
    with pytest.raises(ValueError, match="not 16 stages of 64 layers"):
        recipe_layout({**recipe_settings(checkout, RECIPE, {}), "num_layers": 64}, 16, 8)


def test_a_stage_proxy_of_the_target_runs_its_fullest_stage_s_moe_layers_on_one_node_at_a_fraction_of_the_batch(
    checkout,
):
    target = recipe_layout(recipe_settings(checkout, RECIPE, {}), 16, 8)
    proxy = build_proxy(target, 1, num_layers=6, microbatches=16)
    assert (proxy.proxy.pp, proxy.proxy.dp, proxy.proxy.global_batch, proxy.proxy.pipeline_layout) == (1, 8, 128, "")
    args = layout_args(proxy.proxy)
    assert "--pipeline_model_parallel_layout None" in args and "--moe_layer_freq ([0]*1+[1]*5)" in args
    said = " ".join(proxy.deviations)
    assert "16 of the target's 128 micro-batches per rank" in said and "not the target's pipeline layout" in said


def test_a_moe_pattern_cut_to_a_shallower_depth_keeps_its_last_layers_and_one_of_each_kind():
    assert moe_layers("([0]*2+[1]*64)", 66) == "([0]*2+[1]*64)"
    assert moe_layers("([0]*2+[1]*64)", 65) == "([0]*1+[1]*64)"
    # The last 6 layers are all MoE: the first of them is given to a dense layer, so the proxy runs both kinds.
    assert moe_layers("([0]*2+[1]*64)", 6) == "([0]*1+[1]*5)"
    assert moe_layers("([1]*48)", 6) == "([1]*6)"
    assert moe_layers("([0]+[1]*3)", 4) == "([0]*1+[1]*3)"
    with pytest.raises(ValueError, match="cannot hold one of each"):
        moe_layers("([0]*2+[1]*64)", 1)
    with pytest.raises(ValueError, match="7 layers from a pattern of 4"):
        moe_layers("([0]+[1]*3)", 7)
    with pytest.raises(ValueError, match="not a per-layer MoE pattern"):
        moe_layers("([0]*2+[1,0]*4)", 4)
