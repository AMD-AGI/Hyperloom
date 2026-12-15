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
    choose_from_trials,
    trial_arms,
    at_depth,
    gap_at,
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


def test_a_window_measures_the_recipe_and_the_best_layouts_its_nodes_express_at_two_depths(tmp_path):
    arms = window_arms(_ranked(), RECIPE, 2, (12, 24), tmp_path, best=3)
    # Four stages of an expert group of 8, or one group of 32, need 4 nodes: on 2 those layouts are not measured.
    assert [arm.arm.name for arm in arms] == [
        "tp1-pp1-ep8-cp1-mb1@12",
        "tp1-pp1-ep8-cp1-mb1@24",
        "tp1-pp2-ep8-cp1-mb1@12",
        "tp1-pp2-ep8-cp1-mb1@24",
        "tp1-pp1-ep16-cp1-mb1@12",
        "tp1-pp1-ep16-cp1-mb1@24",
    ]
    pp2 = arms[3].arm.envs["HL_SCALE_ARGS"]
    assert "--pipeline_model_parallel_size 2" in pp2 and "--expert_tensor_parallel_size 1" in pp2
    assert "--global_batch_size 256 --num_layers 24" in pp2


def test_a_pipeline_s_ratio_is_carried_to_the_target_s_depth():
    # Measured 15% slower at 12 layers and 8% at 24: the one-sided stages weigh 1/depth, so about 2% at 94.
    assert at_depth({12: 0.85, 24: 0.92}, 94) == pytest.approx(0.972, abs=1e-3)
    assert at_depth({12: 1.05}, 94) == 1.05
    assert at_depth({12: 1.0, 24: 1.0}, 94) == pytest.approx(1.0)


def test_a_memory_gap_that_grows_with_depth_is_carried_to_the_target_s():
    # 20 GB over the simulation at 12 layers and 45 at 24: about 2 GB a layer the simulation leaves out.
    assert gap_at({12: 20.0, 24: 45.0}, 94) == pytest.approx(190.8, abs=0.1)
    assert gap_at({24: 30.0}, 94) == 30.0


def test_the_fastest_layout_at_the_target_s_depth_that_fits_is_chosen_else_the_best_projected(tmp_path):
    ranked = _ranked()
    arms = window_arms(ranked, RECIPE, 2, (12, 24), tmp_path, best=2)
    proxies = {f"2n-{name_of(arm.proxy)}-l{arm.depth}": Projected(arm.proxy, 100.0, 1.0) for arm in arms}
    readings = {
        "tp1-pp1-ep8-cp1-mb1@12": [17000.0, 17000.0], "tp1-pp1-ep8-cp1-mb1@24": [16000.0, 16000.0],
        "tp1-pp2-ep8-cp1-mb1@12": [14450.0, 14450.0], "tp1-pp2-ep8-cp1-mb1@24": [14720.0, None],
        "tp1-pp1-ep16-cp1-mb1@12": [15000.0, None], "tp1-pp1-ep16-cp1-mb1@24": [14000.0, 14000.0],
    }  # fmt: skip
    peaks = {"tp1-pp1-ep8-cp1-mb1@24": 130.0, "tp1-pp2-ep8-cp1-mb1@24": 120.0, "tp1-pp1-ep16-cp1-mb1@24": 110.0}
    decision = choose(ranked, arms, {"status": "measured", "readings": readings, "peaks": peaks}, proxies, 256.0)
    rows = {row["name"]: row for row in decision["measured"]}
    # The recipe's layout does not fit (241 + 30 GB); two stages, 15% and 8% slower at 12 and 24 layers, are about
    # 2% slower at 94 and fit (172 + 20); EP16 fits but is 12% slower.
    assert not rows["tp1-pp1-ep8-cp1-mb1"]["fits"] and rows["tp1-pp1-ep8-cp1-mb1"]["ratio_at_target"] == 1.0
    assert rows["tp1-pp2-ep8-cp1-mb1"]["ratio_at_target"] == pytest.approx(0.972, abs=1e-3)
    assert decision["chosen"] == "tp1-pp2-ep8-cp1-mb1"
    assert layout_of(decision) == dataclasses.replace(RECIPE, pp=2)
    assert choose(ranked, arms, None, proxies, 256.0)["chosen"] == "tp1-pp4-ep8-cp1-mb1"
    assert choose([r for r in ranked if not r.fits], arms, None, proxies, 256.0)["chosen"] is None


def test_a_search_projects_on_one_node_measures_on_the_window_s_and_records_its_choice(cluster, tmp_path):
    space = LayoutSpace(tp=(1,), pp=(1, 2, 4), ep=(8, 16), micro_batch=(1,))
    search = LayoutSearch(RECIPE, space, 256.0, cluster["root"], cluster["config"], 2, (12, 24), best=2)
    state = WindowState.at(tmp_path / "state")
    booked = []

    def book(plan, config, hours, run):
        booked.append((plan, hours))
        assert run is run_window
        return run(plan, config, state, tmp_path / "t0" / plan.name)

    record = search_layouts(search, tmp_path / "t0", book)
    plan, hours = booked[0]
    assert (
        plan.nodes == 2
        and not plan.loss_check
        and [arm.name for arm in plan.arms]
        == [
            f"{layout}@{depth}"
            for layout in ("tp1-pp1-ep8-cp1-mb1", "tp1-pp2-ep8-cp1-mb1", "tp1-pp1-ep16-cp1-mb1")
            for depth in (12, 24)
        ]
    )
    warmup = json.loads((tmp_path / "t0" / "t0-layouts" / "warmup" / "try1" / "perf" / "result.json").read_text())
    assert warmup["scale"] == plan.arms[0].envs["HL_SCALE_ARGS"]
    # The fake's pipelined proxy runs 1000 tokens/s/GPU faster and fits: it is chosen.
    assert record["chosen"] == "tp1-pp2-ep8-cp1-mb1" and record["window"]["status"] == "measured"
    assert [row["name"] for row in record["projected"]][0] == "tp1-pp4-ep8-cp1-mb1"
    assert json.loads((tmp_path / "t0" / "layout.json").read_text()) == record
    # Recorded, the search is not run again.
    assert search_layouts(search, tmp_path / "t0", lambda *_: pytest.fail("booked again")) == record


def test_a_window_the_budget_refuses_leaves_the_choice_to_the_projections(cluster, tmp_path):
    space = LayoutSpace(tp=(1,), pp=(1, 2), ep=(8,), micro_batch=(1,))
    search = LayoutSearch(RECIPE, space, 256.0, cluster["root"], cluster["config"], 2, (12, 24))
    record = search_layouts(search, tmp_path / "t0", lambda *_: "over budget")
    assert record["window_skipped"] == "over budget" and record["chosen"] == "tp1-pp2-ep8-cp1-mb1"
    assert Path(tmp_path / "t0" / "target" / "projection" / "projections").is_dir()
    # Searched again, the layouts already projected are not projected again.
    (tmp_path / "t0" / "layout.json").unlink()
    runs = [json.loads(line)["args"][0] for line in (cluster["home"] / "calls.jsonl").read_text().splitlines()]
    search_layouts(search, tmp_path / "t0", lambda *_: "over budget")
    again = [json.loads(line)["args"][0] for line in (cluster["home"] / "calls.jsonl").read_text().splitlines()]
    assert again.count("run") == runs.count("run")


def test_a_search_on_the_target_s_own_nodes_tries_each_layout_whole_and_keeps_the_fastest_that_fits(
    cluster, tmp_path, monkeypatch
):
    # A micro-batch of 2 runs out of memory at the target: that layout is tried once and the rest go on.
    monkeypatch.setenv("FAKE_OOM_MB2", "1")
    recipe = Layout(2, 8, 1, 1, 8, 1, 1, 256, 12)
    space = LayoutSpace(tp=(1,), pp=(1, 2), ep=(8,), micro_batch=(1, 2))
    search = LayoutSearch(recipe, space, 256.0, cluster["root"], cluster["config"], 2, (12, 24), best=3)
    assert search.at_target
    state = WindowState.at(tmp_path / "state")
    record = search_layouts(
        search, tmp_path / "t0", lambda plan, config, hours, run: run(plan, config, state, tmp_path / plan.name)
    )
    rows = {row["name"]: row for row in record["measured"]}
    # One stage at a micro-batch of 2 is projected past the target's memory: not tried.
    assert set(rows) == {"tp1-pp1-ep8-cp1-mb1", "tp1-pp2-ep8-cp1-mb2", "tp1-pp2-ep8-cp1-mb1"}
    assert (
        rows["tp1-pp2-ep8-cp1-mb2"]["failure"].startswith("change: training_failed")
        and not rows["tp1-pp2-ep8-cp1-mb2"]["fits"]
    )
    assert record["chosen"] == "tp1-pp2-ep8-cp1-mb1" and record["how"].startswith(
        "the fastest layout measured at the target"
    )
    scale = json.loads(
        (tmp_path / "t0-layouts" / "runs" / "r1-tp1-pp2-ep8-cp1-mb1" / "perf" / "result.json").read_text()
    )["scale"]
    assert "--num_layers 12" in scale and "--global_batch_size 256" in scale


def test_a_search_whose_every_projection_failed_stops_and_records_nothing(cluster, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PROJECTION_FAILS", "1")
    search = LayoutSearch(RECIPE, LayoutSpace(tp=(1,), pp=(1, 2), ep=(8,), micro_batch=(1,)), 256.0, cluster["root"],
                          cluster["config"], 2, (12, 24))  # fmt: skip
    with pytest.raises(RuntimeError, match="no layout could be projected"):
        search_layouts(search, tmp_path / "t0", lambda *_: pytest.fail("booked"))
    assert not (tmp_path / "t0" / "layout.json").exists()


def test_of_layouts_the_noise_cannot_tell_apart_the_one_that_leaves_the_most_memory_is_chosen():
    # GPT-OSS-120B FP8 at 8 MI355X nodes: one stage at a micro-batch of 4 was 1.7% faster than the recipe's
    # interleaved pipeline, inside the recipe's own 3% spread, and left 14 GB of 288 against the recipe's 54.
    recipe = Layout(8, 8, 1, 2, 8, 1, 8, 1024, 36, vpp=2)
    one_stage = Layout(8, 8, 1, 1, 8, 1, 4, 1024, 36)
    ranked = rank([Projected(recipe, 156.0, 16072.0), Projected(one_stage, 147.0, 19010.0)], 288.0)
    arms = trial_arms(ranked, recipe, Path("/tree"), best=1)
    record = {
        "status": "measured",
        "readings": {name_of(recipe): [11692.1, 12078.45], name_of(one_stage): [12055.9, 12113.95]},
        "peaks": {name_of(recipe): 234.4, name_of(one_stage): 273.53},
    }
    decision = choose_from_trials(ranked, arms, record, 288.0)
    assert decision["chosen"] == name_of(recipe) and decision["how"].startswith("within the trial's noise")
    # Faster by more than the noise, the fastest is chosen whatever memory it leaves.
    record["readings"][name_of(one_stage)] = [13100.0, 13150.0]
    assert choose_from_trials(ranked, arms, record, 288.0)["chosen"] == name_of(one_stage)


def test_a_pipelined_target_s_other_splits_even_out_its_stages_time_the_last_holding_the_output_layer():
    from hyperloom_multibranch.training.layouts import pipeline_splits
    from hyperloom_multibranch.training.proxy import pipeline_stages

    # Inkling Large's 16-stage recipe: its slowest stages hold 6 layers, or 5 and the output layer.
    stages = "Et*3|t*3|t*3|t*3|t*3|t*4|t*4|t*4|t*4|t*4|t*5|t*5|t*5|t*5|t*6|t*5,L"
    recipe = Layout(16, 8, 1, 16, 8, 1, 1, 1024, 66, pipeline_layout=stages)
    splits = pipeline_splits(recipe, 2.0, 3)
    assert len(splits) == 3 and all(pipeline_stages(s.pipeline_layout) == (16, 66) for s in splits)
    # The most even: twelve stages of 4, three of 5 and the last of 3 beside the output layer, all within 5 layers.
    assert splits[0].pipeline_layout == "Et*4|" + "t*4|" * 11 + "t*5|t*5|t*5|t*3,L"
    assert len({name_of(s) for s in [recipe, *splits]}) == 4
    assert pipeline_splits(Layout(8, 8, 1, 1, 8, 1, 1, 1024, 36), 2.0, 3) == []
