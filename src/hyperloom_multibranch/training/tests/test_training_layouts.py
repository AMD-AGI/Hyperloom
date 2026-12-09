# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Choosing a target's parallel layout: the layouts tried, how projections rank them, which a window can measure,
and the choice, through a search on the fake cluster (its projections in fake_bench.sh)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from hyperloom_multibranch.training.layouts import (
    LayoutSearch,
    LayoutSpace,
    Projected,
    candidates,
    choose,
    layout_of,
    name_of,
    rank,
    search_layouts,
    window_arms,
)
from hyperloom_multibranch.training.proxy import Layout
from hyperloom_multibranch.training.windows import WindowState, run_window

#: Qwen3-235B-A22B FP8 at 8 nodes as the MI325X recipe ships it.
RECIPE = Layout(8, 8, 1, 1, 8, 1, 1, 1024, 94)


def test_every_layout_the_target_admits_is_tried_the_recipe_s_first():
    layouts = candidates(RECIPE, LayoutSpace())
    names = [name_of(layout) for layout in layouts]
    assert names[0] == "tp1-pp1-ep8-cp1-mb1" and len(names) == len(set(names))
    assert "tp1-pp4-ep8-cp1-mb1" in names and "tp2-pp4-ep16-cp1-mb2" in names
    # Four stages of 16 GPUs cannot hold an expert group of 32.
    assert "tp1-pp4-ep32-cp1-mb1" not in names


def _ranked():
    projected = [
        Projected(RECIPE, 241.0, 4072.0),
        Projected(dataclasses.replace(RECIPE, pp=2), 172.0, 4068.0),
        Projected(dataclasses.replace(RECIPE, pp=4), 143.0, 4082.0),
        Projected(dataclasses.replace(RECIPE, ep=16), 197.0, 3572.0),
        Projected(dataclasses.replace(RECIPE, ep=32), 188.0, 2558.0),
        Projected(dataclasses.replace(RECIPE, tp=2), None, None, "projection failed"),
    ]
    return rank(projected, 256.0)


def test_layouts_whose_simulated_memory_fits_rank_first_by_projected_speed():
    ranked = _ranked()
    assert [r.name for r in ranked][:5] == [
        "tp1-pp4-ep8-cp1-mb1",
        "tp1-pp1-ep8-cp1-mb1",
        "tp1-pp2-ep8-cp1-mb1",
        "tp1-pp1-ep16-cp1-mb1",
        "tp1-pp1-ep32-cp1-mb1",
    ]
    assert not ranked[-1].fits and ranked[-1].error == "projection failed"


def test_a_window_measures_the_recipe_and_the_best_layouts_its_nodes_express(tmp_path):
    arms = window_arms(_ranked(), RECIPE, 2, 12, tmp_path, best=3)
    # Four stages of an expert group of 8, or one group of 32, need 4 nodes: on 2 those layouts are not measured.
    assert [arm.name for arm, _, _ in arms] == [
        "tp1-pp1-ep8-cp1-mb1",
        "tp1-pp2-ep8-cp1-mb1",
        "tp1-pp1-ep16-cp1-mb1",
    ]
    pp2 = arms[1][0].envs["HL_SCALE_ARGS"]
    assert "--pipeline_model_parallel_size 2" in pp2 and "--global_batch_size 256 --num_layers 12" in pp2


def test_the_fastest_measured_layout_that_fits_is_chosen_else_the_best_projected(tmp_path):
    ranked = _ranked()
    arms = window_arms(ranked, RECIPE, 2, 12, tmp_path, best=2)
    proxies = {f"2n-{name_of(proxy)}": Projected(proxy, 100.0, 1.0) for _, _, proxy in arms}
    record = {
        "status": "measured",
        "readings": {"tp1-pp1-ep8-cp1-mb1": [17000.0, 17100.0], "tp1-pp2-ep8-cp1-mb1": [16900.0, 16950.0],
                     "tp1-pp1-ep16-cp1-mb1": [15000.0, None]},
        "peaks": {"tp1-pp1-ep8-cp1-mb1": 130.0, "tp1-pp2-ep8-cp1-mb1": 120.0, "tp1-pp1-ep16-cp1-mb1": 110.0},
    }  # fmt: skip
    decision = choose(ranked, arms, record, proxies, 256.0)
    # The recipe's layout is fastest but its estimate, 241 + 30 GB, does not fit: two stages do (172 + 20).
    assert decision["chosen"] == "tp1-pp2-ep8-cp1-mb1"
    assert {row["name"]: row["fits"] for row in decision["measured"]} == {
        "tp1-pp1-ep8-cp1-mb1": False,
        "tp1-pp2-ep8-cp1-mb1": True,
        "tp1-pp1-ep16-cp1-mb1": True,
    }
    assert layout_of(decision) == dataclasses.replace(RECIPE, pp=2)
    assert choose(ranked, arms, None, proxies, 256.0)["chosen"] == "tp1-pp4-ep8-cp1-mb1"
    assert choose([r for r in ranked if not r.fits], arms, None, proxies, 256.0)["chosen"] is None


def test_a_search_projects_on_one_node_measures_on_the_window_s_and_records_its_choice(cluster, tmp_path):
    space = LayoutSpace(tp=(1,), pp=(1, 2, 4), ep=(8, 16), micro_batch=(1,))
    search = LayoutSearch(RECIPE, space, 256.0, cluster["root"], cluster["config"], 2, 12, best=2)
    state = WindowState.at(tmp_path / "state")
    booked = []

    def book(plan, config, hours):
        booked.append((plan, hours))
        return run_window(plan, config, state, tmp_path / "t0" / plan.name)

    record = search_layouts(search, tmp_path / "t0", book)
    plan, hours = booked[0]
    assert (
        plan.nodes == 2
        and not plan.loss_check
        and [arm.name for arm in plan.arms]
        == [
            "tp1-pp1-ep8-cp1-mb1",
            "tp1-pp2-ep8-cp1-mb1",
            "tp1-pp1-ep16-cp1-mb1",
        ]
    )
    warmup = json.loads((tmp_path / "t0" / "t0-layouts" / "warmup" / "perf" / "result.json").read_text())
    assert warmup["scale"] == plan.arms[0].envs["HL_SCALE_ARGS"]
    # The fake's pipelined proxy runs 1000 tokens/s/GPU faster and fits: it is chosen.
    assert record["chosen"] == "tp1-pp2-ep8-cp1-mb1" and record["window"]["status"] == "measured"
    assert [row["name"] for row in record["projected"]][0] == "tp1-pp4-ep8-cp1-mb1"
    assert json.loads((tmp_path / "t0" / "layout.json").read_text()) == record
    # Recorded, the search is not run again.
    assert search_layouts(search, tmp_path / "t0", lambda *_: pytest.fail("booked again")) == record


def test_a_window_the_budget_refuses_leaves_the_choice_to_the_projections(cluster, tmp_path):
    space = LayoutSpace(tp=(1,), pp=(1, 2), ep=(8,), micro_batch=(1,))
    search = LayoutSearch(RECIPE, space, 256.0, cluster["root"], cluster["config"], 2, 12)
    record = search_layouts(search, tmp_path / "t0", lambda *_: "over budget")
    assert record["window_skipped"] == "over budget" and record["chosen"] == "tp1-pp2-ep8-cp1-mb1"
    assert Path(tmp_path / "t0" / "target" / "projection" / "projections").is_dir()
