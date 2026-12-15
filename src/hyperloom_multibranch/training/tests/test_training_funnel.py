# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The funnel past its search: what it promotes, the window it books for it, what it records and reports, and what it
leaves alone when resumed. The search's outputs are laid down as the Arbor launcher writes them."""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path

import pytest

from hyperloom_multibranch.training.funnel import (
    CALIBRATION_MIN_PAIRS,
    calibration,
    main,
    promotion,
    rank_correlation,
    record_pair,
)
from hyperloom_multibranch.training.proxy import Layout, layout_args
from hyperloom_multibranch.training.runner import RunnerConfig

TARGET = Layout(8, 8, 1, 1, 8, 1, 1, 1024, 94)


def _scale(nodes: int, layers: int, batch: int) -> str:
    return layout_args(Layout(nodes, 8, 1, 1, 8, 1, 1, batch, layers))


#: A canary that passed: the funnel's tests start past it.
PASSED_CANARY = {"ok": True, "problems": [], "warnings": []}
ROOT = {"bar_pct": 1.0, "mean": 4000.0, "perf_seconds": 300.0, "loss_seconds": 200.0, "target_peak_gb": 273.5}


def _final(gain=13.7, passed=True):
    return {"gain_pct": gain, "check": {"passed": passed, "reason": ""}, "hours": 5.0, "llm_usd": 40.0, "kept": "abc"}


def test_a_kept_tree_is_promoted_when_its_check_passed_and_its_gain_clears_the_bar_at_the_proxy_and_the_target():
    assert promotion(_final(), ROOT, None, False)["promote"]
    assert promotion(_final(passed=False), ROOT, None, False)["reasons"][0].startswith("its final check did not pass")
    assert promotion(_final(gain=0.5), ROOT, None, False)["reasons"] == ["its gain 0.50% is under the bar 1.00%"]
    # 1.5% on a step whose compute is half the target's step is 0.74% there.
    held = promotion(_final(gain=1.5), ROOT, 0.5, False)
    assert held["predicted_target_pct"] == pytest.approx(0.744, abs=1e-3) and not held["promote"]
    assert promotion(_final(), ROOT, None, True)["reasons"] == ["the cluster's calibration paused promotion"]


def test_calibration_pauses_promotion_once_enough_pairs_rank_the_tiers_differently(tmp_path):
    path = tmp_path / "calibration.jsonl"
    assert rank_correlation([(1, 2), (2, 4), (3, 9)]) == pytest.approx(1.0)
    assert rank_correlation([(1, 3), (2, 2), (3, 1)]) == pytest.approx(-1.0)
    assert rank_correlation([(1, 1), (2, 1), (3, 1)]) is None
    for n in range(CALIBRATION_MIN_PAIRS - 1):
        record_pair(path, "T1->T2", "r", float(n), float(-n))
    assert not calibration(path, "T1->T2")["paused"]
    record_pair(path, "T1->T2", "r", 9.0, -9.0)
    assert calibration(path, "T1->T2") == {
        "tiers": "T1->T2",
        "pairs": CALIBRATION_MIN_PAIRS,
        "rank_correlation": pytest.approx(-1.0),
        "paused": True,
    }
    assert calibration(path, "T2->T3")["pairs"] == 0


def _searched(c: dict, session: Path) -> None:
    t1 = session / "t1"
    t1.mkdir(parents=True)
    (t1 / "root-tree").symlink_to(c["root"])
    (t1 / "workspace").symlink_to(c["kept"])
    config = c["config"]
    envs = {"HL_SCALE_ARGS": "--num_layers 12 --global_batch_size 128", "HL_TARGET_NODES": "8", "HL_CONFIG": "r.yaml"}
    RunnerConfig(**{**config.__dict__, "envs": envs, "memory_gb": 256.0}).dump(t1 / "runner.json")
    (t1 / "final.json").write_text(json.dumps(_final()))
    (t1 / "root.json").write_text(json.dumps(ROOT))
    (session / "t0").mkdir()
    (session / "t0" / "canary.json").write_text(json.dumps(PASSED_CANARY))


def _recipe(checkout: Path) -> Path:
    """Qwen3-235B's recipe at the target's layout: EP 8, micro batch 1, global batch 1024, 94 layers."""

    model = checkout / "primus/configs/models/megatron/qwen3_235B.yaml"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text("num_layers: 94\n")
    (checkout / "r.yaml").write_text(
        "modules:\n  pre_trainer:\n    model: qwen3_235B.yaml\n    overrides:\n"
        "      expert_model_parallel_size: 8\n      micro_batch_size: 1\n      global_batch_size: 1024\n"
    )
    return checkout


def _argv(session: Path, state: Path, *extra: str) -> list[str]:
    return [
        "--foreground",
        "--session", str(session),
        "--state", str(state),
        "--recipe", "qwen3-235b",
        "--checkout", str(_recipe(session.parent / "checkout")), "--bench", "unused", "--arbor", "unused",
        "--cluster", "cluster-b",
        "--env", "HL_CONFIG=r.yaml",
        "--net-env", "NCCL_IB_HCA=mlx5",
        "--target-nodes", "8", "--proxy-layers", "12", "--memory-gb", "256",
        *extra,
    ]  # fmt: skip


def _runs(home: Path) -> list[list[str]]:
    calls = [json.loads(line)["args"] for line in (home / "calls.jsonl").read_text().splitlines()]
    return [call for call in calls if call[0] == "run"]


def test_a_promoted_tree_is_confirmed_in_a_window_at_the_window_proxy_s_scale(cluster, tmp_path):
    session, state = tmp_path / "funnel", tmp_path / "state"
    _searched(cluster, session)
    assert main(_argv(session, state)) == 0
    report = json.loads((session / "funnel.json").read_text())
    assert report["promotion"]["promote"] and report["t2"]["status"] == "measured"
    assert report["t2"]["verdicts"] == {"kept": "faster"} and report["t3"] is None
    assert report["proxy"]["window"]["global_batch"] == 256 and report["memory"]["fits"] is False
    launcher = sorted((cluster["root"] / ".hyperloom-launch").glob("*.sh"))[-1].read_text()
    assert f"export HL_SCALE_ARGS='{_scale(2, 12, 256)}'" in launcher
    assert "export NCCL_IB_HCA=mlx5" in launcher and "HL_TARGET_NODES" not in launcher
    assert calibration(state / "calibration.jsonl", "T1->T2")["pairs"] == 1
    assert report["gpu_hours"]["t1"] == 40.0 and report["hold_target_gpu_hours"] == 320.0
    assert "| T2 window (2 nodes) |" in (session / "funnel.md").read_text()
    # Resumed, the funnel books nothing more and records the pair once.
    runs = len(_runs(cluster["home"]))
    assert main(_argv(session, state)) == 0
    assert len(_runs(cluster["home"])) == runs
    assert calibration(state / "calibration.jsonl", "T1->T2")["pairs"] == 1


def test_a_window_the_budget_cannot_pay_for_is_not_booked(cluster, tmp_path):
    session = tmp_path / "funnel"
    _searched(cluster, session)
    assert main(_argv(session, tmp_path / "state", "--budget-gpu-hours", "1")) == 0
    report = json.loads((session / "funnel.json").read_text())
    assert report["t2"] is None and report["t2_skipped"].endswith("exceed the budget's 1")
    assert not (cluster["home"] / "calls.jsonl").exists()


def test_a_window_at_a_scale_its_runs_were_measured_at_is_reckoned_from_them(cluster, tmp_path):
    session, state = tmp_path / "funnel", tmp_path / "state"
    _searched(cluster, session)
    state.mkdir()
    (state / "run-lengths.json").write_text(json.dumps({f"2|{_scale(2, 12, 256)}": [36000.0]}))
    assert main(_argv(session, state)) == 0
    report = json.loads((session / "funnel.json").read_text())
    assert report["t2"] is None and report["t2_skipped"].endswith("exceed the budget's 64")


def test_a_tree_the_window_confirmed_goes_to_the_target_window_at_full_scale(cluster, tmp_path):
    session = tmp_path / "funnel"
    _searched(cluster, session)
    extra = ("--t3-cluster", "cluster-b-large", "--t3-charge", "2", "--budget-gpu-hours", "10000")
    assert main(_argv(session, tmp_path / "state", *extra)) == 0
    report = json.loads((session / "funnel.json").read_text())
    assert report["t3"]["status"] == "measured" and report["t3"]["nodes"] == 8
    t3_alloc = [json.loads(line)["args"] for line in (cluster["home"] / "calls.jsonl").read_text().splitlines()]
    assert ["alloc", "cluster-b-large", "--nodes", "8"] == [a for a in t3_alloc if a[0] == "alloc"][-1][:4]
    launcher = sorted((cluster["root"] / ".hyperloom-launch").glob("*.sh"))[-1].read_text()
    assert f"export HL_SCALE_ARGS='{layout_args(TARGET)}'" in launcher


def test_the_search_runs_the_arbor_launcher_at_the_search_proxy_s_scale_with_the_target_s_memory_gate(
    tmp_path, monkeypatch
):
    from hyperloom_multibranch.training import arbor, funnel

    (tmp_path / "funnel" / "t0").mkdir(parents=True)
    (tmp_path / "funnel" / "t0" / "canary.json").write_text(json.dumps(PASSED_CANARY))
    seen = {}
    monkeypatch.setattr(arbor, "run_campaign", lambda options: seen.setdefault("options", options) and 0)
    real_run = subprocess.run
    monkeypatch.setattr(
        funnel.subprocess,
        "run",
        lambda command, **kw: (
            arbor.main(command[command.index("--foreground") :])
            if "--foreground" in command
            else real_run(command, **kw)
        ),
    )
    with pytest.raises(FileNotFoundError):
        main(_argv(tmp_path / "funnel", tmp_path / "state"))
    options = seen["options"]
    assert options.memory_gb == 256.0 and options.session == tmp_path / "funnel" / "t1"
    assert options.rgpu_hours == 7.0
    assert options.env == [
        "HL_CONFIG=r.yaml",
        f"HL_SCALE_ARGS={_scale(1, 12, 128)}",
        "HL_TARGET_NODES=8",
        f"HL_TARGET_ARGS={layout_args(TARGET)}",
    ]
    assert options.directive[0].startswith("Host rule: every run measures a shape-faithful proxy of a 8-node")
    assert "16 micro-batches" in options.directive[0]


def test_a_chosen_layout_is_the_target_every_tier_runs_and_its_search_proxy_holds_one_stage(tmp_path, monkeypatch):
    from hyperloom_multibranch.training import arbor, funnel

    chosen = Layout(8, 8, 1, 2, 8, 1, 1, 1024, 94)
    record = {"chosen": "tp1-pp2-ep8-cp1-mb1", "layout": dataclasses.asdict(chosen), "projected": [], "window": None}
    checkout = _recipe(tmp_path / "checkout")
    for args in (
        ["init", "-q"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "r"],
    ):
        subprocess.run(["git", "-C", str(checkout), *args], check=True)
    (tmp_path / "funnel" / "t0").mkdir(parents=True)
    (tmp_path / "funnel" / "t0" / "layout.json").write_text(json.dumps(record))
    (tmp_path / "funnel" / "t0" / "canary.json").write_text(json.dumps(PASSED_CANARY))
    seen = {}
    monkeypatch.setattr(arbor, "run_campaign", lambda options: seen.setdefault("options", options) and 0)
    real_run = subprocess.run
    monkeypatch.setattr(
        funnel.subprocess,
        "run",
        lambda command, **kw: (
            arbor.main(command[command.index("--foreground") :])
            if "--foreground" in command
            else real_run(command, **kw)
        ),
    )
    with pytest.raises(FileNotFoundError):
        main([*_argv(tmp_path / "funnel", tmp_path / "state", "--search-layouts"), "--checkout", str(checkout)])
    envs = dict(env.split("=", 1) for env in seen["options"].env)
    assert envs["HL_TARGET_ARGS"] == layout_args(chosen)
    # The memory gate projects the fullest of its two stages, each by its first rank.
    assert envs["HL_TARGET_STAGE_RANKS"] == "0,32"
    # Two stages of 32 micro-batches a rank: one node runs one stage's layers at 32 micro-batches a rank.
    assert envs["HL_SCALE_ARGS"] == _scale(1, 12, 256)
    proxy = json.loads((tmp_path / "funnel" / "proxy.json").read_text())
    assert proxy["window"]["proxy"]["pp"] == 2 and proxy["search"]["proxy"]["pp"] == 1


def test_a_window_whose_nodes_cannot_be_booked_is_reported_and_booked_again_when_resumed(
    cluster, tmp_path, monkeypatch
):
    session = tmp_path / "funnel"
    _searched(cluster, session)
    monkeypatch.setenv("FAKE_RGPU_ALLOC_FAILS", "rgpu: cluster-b: at most 4 node(s) per session")
    assert main(_argv(session, tmp_path / "state")) == 0
    report = json.loads((session / "funnel.json").read_text())
    assert report["t2"] is None and "at most 4 node(s) per session" in report["t2_skipped"]
    assert not (session / "t2" / "window.json").exists()
    monkeypatch.delenv("FAKE_RGPU_ALLOC_FAILS")
    assert main(_argv(session, tmp_path / "state")) == 0
    assert json.loads((session / "funnel.json").read_text())["t2"]["status"] == "measured"


def test_a_host_variant_the_sweep_finds_faster_goes_to_the_target_window_with_the_kept_tree(cluster, tmp_path):
    session = tmp_path / "funnel"
    _searched(cluster, session)
    sweep = tmp_path / "sweep.json"
    sweep.write_text(
        json.dumps({"same": {"envs": {"KNOB": "1"}}, "faster": {"args": "--pipeline_model_parallel_size 2"}})
    )
    extra = ("--sweep", str(sweep), "--t3-cluster", "cluster-b-large", "--budget-gpu-hours", "10000")
    assert main(_argv(session, tmp_path / "state", *extra)) == 0
    report = json.loads((session / "funnel.json").read_text())
    assert report["sweep"]["verdicts"] == {"same": "same", "faster": "faster"}
    assert report["host_settings"]["name"] == "faster" and report["t3"]["status"] == "measured"
    t3_kept = json.loads((session / "t3" / "runs" / "r1-kept" / "perf" / "result.json").read_text())["scale"]
    assert t3_kept == f"{layout_args(TARGET)} --pipeline_model_parallel_size 2"


def test_a_confirmed_tree_trains_beside_the_root_at_the_target_and_converges_with_it(cluster, tmp_path):
    session = tmp_path / "funnel"
    _searched(cluster, session)
    assert main(_argv(session, tmp_path / "state", "--convergence-iters", "500", "--budget-gpu-hours", "10000")) == 0
    report = json.loads((session / "funnel.json").read_text())
    assert report["convergence"]["status"] == "measured" and report["convergence"]["iters"] == 500
    assert report["convergence"]["convergence"] == {"kept": {"delta": 0.0, "allowed": 0.05, "passed": True}}
    assert [len(runs) for runs in report["convergence"]["tail_loss"].values()] == [2, 2]
    launchers = [path.read_text() for path in (cluster["kept"] / ".hyperloom-launch").glob("*loss*.sh")]
    assert any("export HL_ITERS=500" in text for text in launchers)


def test_a_confirmed_tree_can_converge_beside_the_root_on_the_search_proxy_s_one_node(cluster, tmp_path):
    session = tmp_path / "funnel"
    _searched(cluster, session)
    extra = ("--convergence-iters", "500", "--convergence-at", "search", "--budget-gpu-hours", "10000")
    assert main(_argv(session, tmp_path / "state", *extra)) == 0
    report = json.loads((session / "funnel.json").read_text())
    assert report["convergence"]["status"] == "measured" and report["convergence"]["nodes"] == 1
    launchers = [path.read_text() for path in (cluster["kept"] / ".hyperloom-launch").glob("*loss*.sh")]
    assert any(f"export HL_SCALE_ARGS='{_scale(1, 12, 128)}'" in text for text in launchers)


def test_a_window_its_preflight_refused_is_booked_again_without_the_failing_node(cluster, tmp_path, monkeypatch):
    session = tmp_path / "funnel"
    _searched(cluster, session)
    # The first booking's second node fails its smoke check; the next leaves it out (the fake's next nodes pass).
    marker = tmp_path / "failed-once"
    monkeypatch.setenv("FAKE_RGPU_FAIL_HOST", "fabric-8")
    monkeypatch.setenv("FAKE_RGPU_FAIL_HOST_ONCE", str(marker))
    assert main(_argv(session, tmp_path / "state")) == 0
    report = json.loads((session / "funnel.json").read_text())
    assert report["t2"]["status"] == "measured"
    assert not json.loads((session / "t2.refused-1" / "window.json").read_text())["preflight"]["ok"]
    allocs = [json.loads(line)["args"] for line in (cluster["home"] / "calls.jsonl").read_text().splitlines()]
    second = [args for args in allocs if args[0] == "alloc"][1]
    assert second[second.index("--exclude") + 1] == "fabric-8"


def test_a_window_whose_root_could_not_run_its_loss_check_hands_the_numerics_to_the_convergence_run():
    from hyperloom_multibranch.training.funnel import _confirmed

    faster = {"status": "measured", "verdicts": {"kept": "faster"}}
    root_failed = {**faster, "loss": {"error": "the root's loss runs failed: out of memory"}}
    assert _confirmed(root_failed, converges_later=True) and not _confirmed(root_failed, converges_later=False)
    kept_failed = {**faster, "loss": {"kept": {"passed": False, "reason": "loss_diverged"}}}
    assert not _confirmed(kept_failed, converges_later=True)


def test_a_canary_that_refuses_stops_the_funnel_before_it_books_anything(cluster, tmp_path):
    session = tmp_path / "funnel"
    _searched(cluster, session)
    refused = {"ok": False, "problems": ["HL_ROOT is not shared between runs"], "warnings": []}
    (session / "t0" / "canary.json").write_text(json.dumps(refused))
    assert main(_argv(session, tmp_path / "state")) == 0
    assert json.loads((session / "funnel.json").read_text())["canary"] == refused
    assert "- HL_ROOT is not shared between runs" in (session / "funnel.md").read_text()
    assert not (cluster["home"] / "calls.jsonl").exists()


def test_a_window_s_runs_scale_the_root_s_steps_by_each_gpu_s_work_and_keep_its_startup():
    from hyperloom_multibranch.training.funnel import at_scale, work

    # Inkling at 16 nodes, PP16 over 66 layers at 128 micro-batches a rank, against a 1-node proxy of 6 layers at 16.
    target = Layout(16, 8, 1, 16, 8, 1, 1, 1024, 66)
    search = Layout(1, 8, 1, 1, 8, 1, 1, 128, 6)
    assert work(target, search) == pytest.approx(66 / 16 * 143 / 96)
    assert work(search, search) == 1.0
    root = {"perf_seconds": 400.0, "loss_seconds": 300.0, "startup_seconds": 200.0}
    assert at_scale(root, 3.0) == {**root, "perf_seconds": 800.0, "loss_seconds": 500.0}
    # A root recorded before its startup was is taken as half startup.
    assert at_scale({"perf_seconds": 400.0, "loss_seconds": 300.0}, 3.0)["perf_seconds"] == 800.0
