# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The shape-faithful proxy: what it keeps, what it cuts, and what it says it does not show."""

from __future__ import annotations

import pytest

from hyperloom_multibranch.training.proxy import (
    Layout,
    build_proxy,
    gain_at_target,
    layers_that_fit,
    layout_args,
    stage_layers,
)

#: Qwen3-235B-A22B FP8 on MI325X at 8 nodes: TP1 PP1 EP8, micro batch 1, 4 micro-batches a rank.
TARGET = Layout(nodes=8, gpus_per_node=8, tp=1, pp=1, ep=8, cp=1, micro_batch=1, global_batch=256, num_layers=94)


def test_a_one_node_proxy_keeps_each_rank_s_work_and_cuts_the_data_parallel_width_and_the_depth():
    proxy = build_proxy(TARGET, 1, num_layers=12)
    assert (proxy.proxy.dp, proxy.proxy.microbatches, proxy.proxy.global_batch) == (8, 4, 32)
    assert (proxy.proxy.ep, proxy.proxy.micro_batch, proxy.target.microbatches) == (8, 1, 4)
    assert proxy.overrides == {"num_layers": 12, "global_batch_size": 32}
    said = " ".join(proxy.deviations)
    assert "data-parallel width 8 for 64" in said and "8x the target's optimizer state" in said
    assert "12 of 94 layers" in said and "spans nodes" not in said


def test_a_two_node_proxy_has_cross_node_gradient_sync_but_not_the_target_s_width():
    proxy = build_proxy(TARGET, 2, num_layers=12)
    assert (proxy.proxy.dp, proxy.proxy.global_batch) == (16, 64)


def test_an_expert_group_that_spans_nodes_is_named():
    wide = Layout(8, 8, 1, 1, 16, 1, 1, 256, 94)
    with pytest.raises(ValueError, match="does not divide a pipeline stage's 8 GPUs"):
        build_proxy(wide, 1)
    assert any("spans nodes" in d for d in build_proxy(wide, 2, num_layers=12).deviations)


@pytest.mark.parametrize(
    "target,nodes,layers,says",
    [
        (TARGET, 16, None, "no smaller"),
        (Layout(8, 8, 1, 1, 8, 1, 1, 256, 94), 1, 0, "cannot fill"),
        (Layout(8, 8, 1, 1, 8, 1, 1, 100, 94), 1, None, "not a multiple"),
    ],
)
def test_a_proxy_that_cannot_be_built_says_why(target, nodes, layers, says):
    with pytest.raises(ValueError, match=says):
        build_proxy(target, nodes, num_layers=layers)


def test_the_layers_that_fit_and_a_proxy_gain_at_the_target():
    assert layers_that_fit(12.0, 5.3, 200.0) == 35
    assert layers_that_fit(12.0, 5.3, 200.0, multiple=4) == 32
    with pytest.raises(ValueError, match="no layer fits"):
        layers_that_fit(190.0, 20.0, 200.0)
    assert gain_at_target(10.0, 1.0) == pytest.approx(10.0)
    assert gain_at_target(10.0, 0.9) == pytest.approx(8.91, abs=0.01)


def test_a_pipelined_target_runs_one_stage_on_a_node_and_its_pipeline_where_the_proxy_holds_it():
    target = Layout(8, 8, 1, 2, 8, 1, 1, 1024, 94)
    assert (target.dp, target.microbatches) == (32, 32)
    one = build_proxy(target, 1, num_layers=12)
    assert (one.proxy.pp, one.proxy.dp, one.proxy.global_batch) == (1, 8, 256)
    assert any("one stage of the target's 2-stage pipeline" in d for d in one.deviations)
    two = build_proxy(target, 2, num_layers=12)
    assert (two.proxy.pp, two.proxy.dp, two.proxy.global_batch) == (2, 8, 256)
    assert any("pipeline stages span nodes" in d for d in two.deviations)
    # Four stages of an expert group of 8 need 32 GPUs: on 2 nodes, one stage.
    assert build_proxy(Layout(8, 8, 1, 4, 8, 1, 1, 1024, 94), 2, num_layers=12).proxy.pp == 1


def test_an_uneven_pipeline_gives_its_first_and_last_stages_fewer_layers():
    assert stage_layers(94, 2) is None and stage_layers(94, 4) == (23, 23)
    assert stage_layers(10, 4) == (2, 2)
    with pytest.raises(ValueError):
        stage_layers(95, 2)
    args = layout_args(Layout(8, 8, 1, 4, 8, 1, 1, 1024, 94))
    assert "--pipeline_model_parallel_size 4" in args and "--global_batch_size 1024" in args
    assert args.endswith("--decoder_first_pipeline_num_layers 23 --decoder_last_pipeline_num_layers 23")


def test_virtual_pipeline_stages_need_an_even_split_and_go_where_the_pipeline_goes():
    # GPT-OSS-120B at 8 nodes: 36 layers, two stages of two virtual stages each.
    target = Layout(8, 8, 1, 2, 8, 1, 8, 1024, 36, vpp=2)
    target.check()
    assert "--virtual_pipeline_model_parallel_size 2" in layout_args(target)
    assert "--virtual_pipeline_model_parallel_size None" in layout_args(Layout(8, 8, 1, 1, 8, 1, 8, 1024, 36))
    with pytest.raises(ValueError, match="virtual stages"):
        Layout(8, 8, 1, 4, 8, 1, 8, 1024, 36, vpp=2).check()
    assert build_proxy(target, 1, num_layers=12).proxy.vpp == 1
    assert build_proxy(target, 2, num_layers=10).proxy.vpp == 1
    assert build_proxy(target, 2, num_layers=12).proxy.vpp == 2
