# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A multi-node window through the rgpu command line (a fake that runs the fake bench script on each node in turn):
what its preflight lets it measure, what it measures, and what it records."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from hyperloom_multibranch.training.preflight import NetBaseline, Quarantine
from hyperloom_multibranch.training.windows import (
    FASTER,
    MEASURED,
    NOT_MEASURED,
    SAME,
    Arm,
    RunLengths,
    WindowPlan,
    paired_gains,
    rounds,
    run_window,
)

HERE = Path(__file__).parent


def _plan(c: dict, **kwargs) -> WindowPlan:
    arms = (Arm("root", c["root"]), Arm("kept", c["kept"]), Arm("knob", c["root"], {"KNOB": "1"}))
    return WindowPlan(name="w", nodes=2, cluster="cluster-b", arms=arms, **kwargs)


def _released(home: Path) -> bool:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if json.loads((home / "sessions" / "do-test.json").read_text())["state"] == "ended":
            return True
        time.sleep(0.05)
    return False


def _modes(home: Path) -> list[str]:
    modes = []
    for call in (json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()):
        if call["args"][0] == "run":
            modes.append(call["args"][call["args"].index("--tag") + 1].split("-")[1])
    return modes


def test_a_window_measures_its_arms_interleaved_on_the_nodes_it_books_and_gives_them_back(cluster, tmp_path):
    record = run_window(_plan(cluster, charge=2.0), cluster["config"], cluster["state"], tmp_path / "w1")
    assert record["status"] == MEASURED and record["preflight"]["ok"]
    assert record["hosts"] == ["fabric-7", "fabric-8"] and record["queue_seconds"] == 60.0
    assert record["preflight"]["passing"] == ["fabric-7", "fabric-8"]
    assert record["gains_pct"]["kept"] == pytest.approx(100 * (20000 / 17584 - 1))
    assert record["verdicts"] == {"kept": FASTER, "knob": SAME}
    assert record["loss"] == {"kept": {"passed": True, "reason": ""}, "knob": {"passed": True, "reason": ""}}
    assert _modes(cluster["home"]) == ["smoke", "netcheck", "perf"] + ["perf"] * 9 + ["loss"] * 4
    alloc = json.loads((cluster["home"] / "calls.jsonl").read_text().splitlines()[0])["args"]
    assert alloc[alloc.index("--nodes") + 1] == "2"
    assert record["gpu_hours"] == pytest.approx(record["held_hours"] * 2 * 8 * 2.0)
    assert json.loads((tmp_path / "w1" / "window.json").read_text()) == record
    assert NetBaseline(tmp_path / "state" / "net-baseline.json").values()[("allreduce", 2, 1024)] == 354.73
    assert _released(cluster["home"])


def test_a_node_that_fails_its_smoke_check_leaves_the_window_unmeasured_and_is_quarantined(
    cluster, tmp_path, monkeypatch
):
    monkeypatch.setenv("FAKE_RGPU_FAIL_HOST", "fabric-8")
    record = run_window(_plan(cluster), cluster["config"], cluster["state"], tmp_path / "w2")
    assert record["status"] == NOT_MEASURED and "readings" not in record
    assert record["preflight"]["reasons"] == ["fabric-8: node smoke failed (xgmi link down)"]
    assert Quarantine(tmp_path / "state" / "quarantine.json").hosts() == {"fabric-8"}
    assert _modes(cluster["home"]) == ["smoke"]
    assert _released(cluster["home"])
    # The next window's booking leaves the quarantined node out.
    run_window(_plan(cluster), cluster["config"], cluster["state"], tmp_path / "w2b")
    allocs = [json.loads(line)["args"] for line in (cluster["home"] / "calls.jsonl").read_text().splitlines()]
    second = [args for args in allocs if args[0] == "alloc"][1]
    assert second[second.index("--exclude") + 1] == "fabric-8"


def test_a_window_whose_network_is_below_the_cluster_s_baseline_is_not_measured(cluster, tmp_path, monkeypatch):
    run_window(_plan(cluster, loss_check=False), cluster["config"], cluster["state"], tmp_path / "w3")
    monkeypatch.setenv("FAKE_NET_SCALE", "0.5")
    record = run_window(_plan(cluster), cluster["config"], cluster["state"], tmp_path / "w4")
    assert record["status"] == NOT_MEASURED
    assert any(reason.startswith("allreduce over 2 nodes at 1024 MB") for reason in record["preflight"]["reasons"])


def test_each_round_runs_every_arm_once_rotated_and_gains_pair_runs_of_the_same_round():
    assert rounds(["root", "a", "b"], 4) == [
        ["root", "a", "b"],
        ["a", "b", "root"],
        ["b", "root", "a"],
        ["root", "a", "b"],
    ]
    gains = paired_gains({"root": [100.0, 110.0, None], "a": [105.0, 110.0, 200.0], "b": [None, None, None]}, "root")
    assert gains == {"a": pytest.approx(2.5), "b": None}


def test_a_window_needs_the_root_and_another_arm_and_two_rounds(tmp_path):
    with pytest.raises(ValueError):
        WindowPlan("w", 2, "c", (Arm("root", tmp_path),))
    with pytest.raises(ValueError):
        WindowPlan("w", 2, "c", (Arm("root", tmp_path), Arm("a", tmp_path)), repeats=1)


def test_a_run_the_nodes_failed_is_run_again_and_its_round_still_pairs(cluster, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL_ONCE", str(tmp_path / "failed-once"))
    record = run_window(_plan(cluster, loss_check=False), cluster["config"], cluster["state"], tmp_path / "w5")
    # The root's first measured run found its port held (the node's failure): the runner ran it once more, and its
    # round still has every arm.
    assert record["status"] == MEASURED and all(None not in values for values in record["readings"].values())
    assert record["failures"] == {} and _perf_runs(cluster["home"]) == 1 + 9 + 1


def _perf_runs(home: Path) -> int:
    return _modes(home).count("perf")


def test_a_root_that_fails_its_warm_up_stops_the_window_before_any_measured_run(cluster, tmp_path):
    arms = (Arm("root", cluster["root"], {"FAKE_PERF_FAIL": "oom"}), Arm("kept", cluster["kept"]))
    plan = WindowPlan(name="w", nodes=2, cluster="cluster-b", arms=arms)
    record = run_window(plan, cluster["config"], cluster["state"], tmp_path / "w6")
    assert record["status"] == NOT_MEASURED and record["stopped"].startswith("the root's warm-up failed")
    assert _perf_runs(cluster["home"]) == 2 and "readings" not in record


def test_an_arm_that_fails_is_measured_no_more_and_the_window_goes_on(cluster, tmp_path):
    arms = (Arm("root", cluster["root"]), Arm("kept", cluster["kept"], {"FAKE_PERF_FAIL": "oom"}))
    plan = WindowPlan(name="w", nodes=2, cluster="cluster-b", arms=arms, loss_check=False)
    record = run_window(plan, cluster["config"], cluster["state"], tmp_path / "w7")
    # The warm-up, the root's three runs, and the kept arm's one run: an out-of-memory is the arm's, not run again.
    assert record["dropped"] == ["kept"] and _perf_runs(cluster["home"]) == 1 + 3 + 1
    assert record["status"] == MEASURED and record["verdicts"] == {"kept": None}


def test_a_window_past_its_cap_starts_no_more_runs(cluster, tmp_path):
    plan = WindowPlan(name="w", nodes=2, cluster="cluster-b", arms=_plan(cluster).arms, max_gpu_hours=0.0)
    record = run_window(plan, cluster["config"], cluster["state"], tmp_path / "w8")
    assert record["stopped"] == "the window reached its cap of 0 charged GPU-hours"
    assert record["status"] == NOT_MEASURED and _perf_runs(cluster["home"]) == 1


def test_a_window_s_run_lengths_are_kept_for_its_scale_and_one_that_cannot_finish_stops_after_its_first_run(
    cluster, tmp_path
):
    record = run_window(_plan(cluster), cluster["config"], cluster["state"], tmp_path / "w9")
    scale = RunLengths.scale(2, cluster["config"].envs.get("HL_SCALE_ARGS", ""))
    assert record["status"] == MEASURED and cluster["state"].lengths.seconds(scale) is not None
    # A window allocated for less time than its runs take stops once its first run says so, not when it is cut off.
    short = WindowPlan(name="w", nodes=2, cluster="cluster-b", arms=_plan(cluster).arms, hours=1e-6)
    record = run_window(short, cluster["config"], cluster["state"], tmp_path / "w10")
    assert "runs left would end the window" in record["stopped"] and "past their 1e-06 h" in record["stopped"]
    assert record["status"] == NOT_MEASURED


def test_run_lengths_keep_the_most_recent_of_each_scale(tmp_path):
    lengths = RunLengths(tmp_path / "run-lengths.json")
    assert lengths.seconds("16|x") is None
    for seconds in range(1, 13):
        lengths.add("16|x", float(seconds))
    lengths.add("1|x", 99.0)
    assert lengths.seconds("16|x") == 7.5 and lengths.seconds("1|x") == 99.0


def test_a_tail_loss_is_the_mean_of_a_curve_s_last_tenth():
    from hyperloom.contracts.measurement import LossCurve

    from hyperloom_multibranch.training.windows import tail_loss

    curve = LossCurve(tuple(range(1, 21)), tuple(float(n) for n in range(20, 0, -1)), (1.0,) * 20)
    assert tail_loss(curve) == pytest.approx(1.5)


def test_a_convergence_gap_is_held_to_the_tolerance_or_the_runs_own_spread():
    from hyperloom_multibranch.training.windows import convergence_verdict

    # GPT-OSS-120B's 1-node proxy at 300 iterations: one tree's runs spread 0.39.
    noise, checked = convergence_verdict({"root": [5.70, 5.76], "kept": [5.94, 5.55]}, "root")
    assert noise == pytest.approx(0.39) and checked["kept"]["passed"]
    noise, checked = convergence_verdict({"root": [4.75, 4.76], "kept": [4.99, 5.00]}, "root")
    assert checked["kept"] == {"delta": pytest.approx(0.24), "allowed": 0.05, "passed": False}
    assert not convergence_verdict({"root": [4.75], "kept": [None]}, "root")[1]["kept"]["passed"]
