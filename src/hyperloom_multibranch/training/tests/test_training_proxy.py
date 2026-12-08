# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The shape-faithful proxy: what it keeps, what it cuts, and what it says it does not show."""

from __future__ import annotations

import pytest

from hyperloom_multibranch.training.proxy import Layout, build_proxy, gain_at_target, layers_that_fit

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
    with pytest.raises(ValueError, match="larger than the GPUs"):
        build_proxy(wide, 1)
    assert any("spans nodes" in d for d in build_proxy(wide, 2, num_layers=12).deviations)


@pytest.mark.parametrize(
    "target,nodes,layers,says",
    [
        (TARGET, 16, None, "no smaller"),
        (Layout(8, 8, 1, 4, 8, 1, 1, 256, 94), 1, 10, "do not divide into 4 pipeline stages"),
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
