# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

"""The serving pack's power summary, and a power cap held as a guard.

The readings are made up, in the shape such a pair takes: a 900 W-capped pass at 850 W per GPU
average and 60% PPT-limited, and the same config uncapped at 880 W and 2%. The point of the pair is
that a cap binding hard is visible in the counter, not in the mean.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from arbor.measure import guards

_SPEC = importlib.util.spec_from_file_location(
    "serving_power", Path(__file__).resolve().parents[2] / "packs" / "serving" / "validator" / "power.py"
)
power = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(power)


def _window(cards: dict[int, tuple[list[float], float, float]], seconds: float = 100.0) -> dict:
    """Summarise ``{gpu: ([watt samples], ppt ticks, total ticks)}`` as the sampler would."""
    first, last, peak, total, n = {}, {}, {}, {}, {}
    for c, (watts, ppt, acc) in cards.items():
        first[c] = {"gpu": c, "acc": 0.0, "ppt_acc": 0.0}
        last[c] = {"gpu": c, "acc": acc, "ppt_acc": ppt}
        peak[c] = max(watts)
        total[c] = sum(watts)
        n[c] = len(watts)
    return power.summarise(power.Window(first, last, peak, total, n), seconds)


def test_the_mean_is_per_gpu_not_per_node() -> None:
    """``--max-power-w`` caps a card, so the guard's metric must be one card's draw."""
    out = _window({0: ([800.0, 900.0], 0, 1000), 1: ([700.0, 800.0], 0, 1000)})
    assert out["avg_power_w"] == 800.0  # the mean of the two cards' means
    assert out["total_power_w"] == 1600.0  # the node's draw is its own field
    assert out["peak_power_w"] == 900.0
    assert out["power_num_gpus"] == 2


def test_a_binding_cap_shows_in_the_counter_not_the_mean() -> None:
    """Under a 900 W cap the mean falls a little while PPT-limited time goes 2% to 60%."""
    uncapped = _window({0: ([880.0], 20, 1000)})
    capped = _window({0: ([850.0], 600, 1000)})
    assert capped["avg_power_w"] < uncapped["avg_power_w"]
    assert uncapped["ppt_limited_pct"] == 2.0
    assert capped["ppt_limited_pct"] == 60.0


def test_a_card_the_campaign_does_not_own_is_not_averaged_in() -> None:
    """Seven idle cards of eight would understate a one-card campaign eightfold."""
    gpu_data = {
        "gpu_data": [
            {"gpu": i, "power_w": 0, "power": {"socket_power": 900.0 if i == 0 else 140.0}, "throttle": {}}
            for i in range(8)
        ]
    }

    def fake_run(*_a, **_k):
        class R:
            stdout = json.dumps(gpu_data)

        return R()

    import subprocess

    real, subprocess.run = subprocess.run, fake_run
    try:
        assert [r["gpu"] for r in power.sample({0})] == [0]
        assert len(power.sample(None)) == 8
    finally:
        subprocess.run = real


def test_a_window_with_no_readings_summarises_to_nothing() -> None:
    """No amd-smi means no fields, not zeros: a zero would pass a cap the run never measured."""
    assert power.summarise(power.Window({}, {}, {}, {}, {}), 10.0) == {}


CAP = {"guards": [{"metric": "avg_power_w", "max_pct": 900.0, "unit": "W"}]}


def test_the_gate_reverts_a_keep_that_broke_the_watt_cap() -> None:
    """A cap guard is absolute, so a watt budget is expressed directly, and breaking it REVERTs."""
    held = guards.check(CAP, {"avg_power_w": 850.0}, {}, None)
    assert held["broken"] == [] and len(held["held"]) == 1

    broke = guards.check(CAP, {"avg_power_w": 950.0}, {}, None)
    assert len(broke["broken"]) == 1
    # The line is what the row shows a person: it must not call watts a percentage.
    assert broke["broken"][0] == "avg_power_w 950.00 W against the 900 W cap"


def test_a_cap_without_a_unit_still_reads_as_a_percentage() -> None:
    """Every guard written before this change keeps its message exactly."""
    out = guards.check(
        {"guards": [{"metric": "request_error_rate", "max_pct": 2.0}]}, {"request_error_rate": 5.0}, {}, None
    )
    assert out["broken"] == ["request_error_rate 5.00 % against the 2 % cap"]


def test_a_power_metric_the_bench_never_reported_is_not_checked() -> None:
    """Arbor leaves an unreported guard unchecked; a missing sampler must not fail an iteration."""
    out = guards.check(CAP, {"output_throughput": 100.0}, {}, None)
    assert out["broken"] == [] and out["held"] == []
    assert out["unchecked"] == ["avg_power_w: the bench did not report it"]


# ── through the gate: a watt cap must REVERT a change that cleared the bar ──────────

OBJ = {
    "kind": "maximize_perf",
    "metric": "tput",
    "direction": "max",
    "measurement": {
        "threshold_rel": 1.01,
        "noise_band_pct": 1.0,
        "guards": [{"metric": "avg_power_w", "max_pct": 900.0, "unit": "W"}],
    },
}


def _gate(bench):
    """The gate as the loop calls it, with the guards already checked (arbor/policy/claude_loop/)."""
    from arbor.measure.gate import Evidence, Kept, Reading, run_gate

    return run_gate(
        OBJ,
        Reading(bench, {"passed": True}, True),
        Kept(100.0),
        evidence=Evidence(guards=guards.check(OBJ["measurement"], bench, {}, None)),
    )


def test_a_gain_bought_with_watts_is_reverted() -> None:
    """+12% throughput at 950 W under a 900 W cap: the throughput bar is not the only bar."""
    g = _gate({"status": "ok", "tput": 112.0, "avg_power_w": 950.0})
    assert g.decision == "REVERT"
    assert "avg_power_w" in g.reason and "900 W cap" in g.reason


def test_the_same_gain_inside_the_cap_is_kept() -> None:
    g = _gate({"status": "ok", "tput": 112.0, "avg_power_w": 850.0})
    assert g.decision == "KEEP"


def test_a_run_that_measured_no_power_still_decides_on_throughput() -> None:
    """Hyperloom's lesson: never fail an iteration because the instrument was missing."""
    g = _gate({"status": "ok", "tput": 112.0})
    assert g.decision == "KEEP"


# ── idle and loaded readings (made-up figures, of the shape amd-smi gives) ─────────
#
# Idle and under a sustained bf16 GEMM load. Readings like the load's are what
# first proved the throttle counter is read at all: the sampler originally asked
# amd-smi for `-t`, which is TEMPERATURE and carries no accumulators, so this field
# was silently absent on every real run while the synthetic tests passed.
IDLE = {"avg_power_w": 200.0, "peak_power_w": 205.0, "ppt_limited_pct": 0.0}
LOAD = {"avg_power_w": 650.0, "peak_power_w": 1200.0, "ppt_limited_pct": 8.0}


def test_the_measured_idle_and_load_readings_are_told_apart() -> None:
    assert LOAD["avg_power_w"] > 2.9 * IDLE["avg_power_w"]
    assert IDLE["ppt_limited_pct"] == 0.0 and LOAD["ppt_limited_pct"] > 0.0


def test_a_card_at_its_ceiling_is_caught_though_its_average_is_in_budget() -> None:
    """The average is not enough. At 650 W under a 700 W budget the watt guard holds,
    and the card is still spending 8% of its ticks wanting more power than it has."""
    both = {
        "guards": [
            {"metric": "avg_power_w", "max_pct": 700.0, "unit": "W"},
            {"metric": "ppt_limited_pct", "max_pct": 5.0, "unit": "%"},
        ]
    }
    out = guards.check(both, {"status": "ok", **LOAD}, {}, None)
    assert out["held"] == ["avg_power_w 650.00 W against the 700 W cap"]
    assert out["broken"] == ["ppt_limited_pct 8.00 % against the 5 % cap"]


# ── the wrong card: a guard's worst failure is the one that passes ─────────────────
#
# Seen on an MI355X node: with ROCR_VISIBLE_DEVICES=0 set for the server, the work landed on
# card amd-smi numbers 3. ROCr's enumeration inside the container is not amd-smi's. A sampler
# told "card 0" read an idle card's watts through a whole bench, and every watt cap would
# have passed on it forever without a word.


def _two_windows(idle_ticks: int, total: int = 1000, xcds: int = 8):
    """A one-card window whose low-utilisation counter advanced ``idle_ticks`` of ``total``."""
    first = {0: {"gpu": 0, "acc": 0.0, "ppt_acc": 0.0, "low_acc": 0.0, "xcds": xcds}}
    last = {0: {"gpu": 0, "acc": float(total), "ppt_acc": 0.0, "low_acc": float(idle_ticks * xcds), "xcds": xcds}}
    return power.summarise(power.Window(first, last, {0: 205.0}, {0: 2000.0}, {0: 10}), 100.0)


def test_a_card_idle_through_the_whole_bench_reports_no_power_at_all() -> None:
    """Withhold the verdict, keep the evidence: no field here is one a watt cap can read."""
    out = _two_windows(idle_ticks=1000)
    assert "avg_power_w" not in out and "peak_power_w" not in out
    assert out["gpu_idle_pct"] == 100.0
    assert "not the cards this bench ran on" in out["power_error"]
    assert "ROCR_VISIBLE_DEVICES" in out["power_error"]


def test_a_working_card_reports_its_power_as_before() -> None:
    out = _two_windows(idle_ticks=30)  # 3% idle: a card at work
    assert out["avg_power_w"] == 200.0 and out["gpu_idle_pct"] == 3.0
    assert "power_error" not in out


def test_an_idle_reading_leaves_the_guard_unchecked_rather_than_passing_it() -> None:
    """The whole point: the gate must not read a cap as held when nothing was measured."""
    out = _two_windows(idle_ticks=1000)
    checked = guards.check(CAP, {"status": "ok", **out}, {}, None)
    assert checked["held"] == [] and checked["broken"] == []
    assert checked["unchecked"] == ["avg_power_w: the bench did not report it"]


# A reading of the shape arbor.execute.bench.run_bench gives against a live server (made-up
# figures): the full path's fields, not a simulation's.
SERVED = {
    "avg_power_w": 800.0,
    "peak_power_w": 1000.0,
    "ppt_limited_pct": 2.0,
    "gpu_idle_pct": 0.1,
    "j_per_output_token": 0.12,
}


def test_the_served_reading_decides_a_watt_budget_both_ways() -> None:
    bench = {"status": "ok", "output_throughput": 7000.0, **SERVED}
    over = guards.check({"guards": [{"metric": "avg_power_w", "max_pct": 700.0, "unit": "W"}]}, bench, {}, None)
    under = guards.check({"guards": [{"metric": "avg_power_w", "max_pct": 1100.0, "unit": "W"}]}, bench, {}, None)
    assert over["broken"] == ["avg_power_w 800.00 W against the 700 W cap"]
    assert under["held"] == ["avg_power_w 800.00 W against the 1100 W cap"]


# ── off unless asked for ───────────────────────────────────────────────────────────


def test_the_pack_samples_no_power_unless_a_campaign_asks() -> None:
    """A campaign that did not ask for power must get the bench it had: no second process
    beside it, no extra fields in its result. The default lives in one shell expansion, which
    is exactly the kind of thing that flips back by accident."""
    bench = (Path(__file__).resolve().parents[2] / "packs" / "serving" / "validator" / "bench.sh").read_text()
    assert '"${POWER_SAMPLE:-0}" = "1"' in bench, "power sampling must default to off"
    assert '"${POWER_SAMPLE:-1}"' not in bench


# ── through the parser a campaign's config goes through ────────────────────────────
#
# The gate tests above build their guards by hand. That is not the path a config takes: a start
# reads opt_objective through objective.structured, which refuses a metric it does not know and
# drops keys it does not carry. A watt budget that only works when the guard is hand-built is a
# watt budget nobody can turn on, and every test here passed while that was true.

DOCUMENTED = {
    "metric": "output_throughput",
    "direction": "max",
    "bar_pct": 3.0,
    "guards": [{"metric": "avg_power_w", "max_pct": 900, "unit": "W"}, {"metric": "ppt_limited_pct", "max_pct": 10}],
}


def test_the_documented_config_is_accepted_as_written() -> None:
    from arbor import objective

    out = objective.structured(DOCUMENTED)
    assert out["metric"] == "output_throughput" and out["direction"] == "max"
    assert out["guards"] == [
        {"metric": "avg_power_w", "max_pct": 900.0, "unit": "W"},
        {"metric": "ppt_limited_pct", "max_pct": 10.0},
    ]


def test_every_power_field_the_bench_writes_may_be_named_by_a_guard() -> None:
    """A guard on any of them, or the objective itself, must resolve: the bench writes them all."""
    from arbor import objective

    for key in (
        "avg_power_w",
        "peak_power_w",
        "total_power_w",
        "energy_kwh",
        "j_per_output_token",
        "ppt_limited_pct",
        "gpu_idle_pct",
    ):
        metric, direction, unit = objective.resolve(key)
        assert metric == key and direction == "min", key
        assert unit, key


def test_a_cap_carries_its_metric_s_unit_without_being_told() -> None:
    """`unit` is for a metric Arbor does not know; one it knows brings its own."""
    from arbor import objective

    out = objective.structured(
        {"metric": "output_throughput", "bar_pct": 1.0, "guards": [{"metric": "avg_power_w", "max_pct": 900}]}
    )
    assert out["guards"] == [{"metric": "avg_power_w", "max_pct": 900.0, "unit": "W"}]


def test_a_percentage_cap_keeps_its_line_as_it_was() -> None:
    """Carrying no unit for a percentage is what keeps every guard written before this byte-identical."""
    from arbor import objective

    out = objective.structured(
        {"metric": "output_throughput", "bar_pct": 1.0, "guards": [{"metric": "request_error_rate", "max_pct": 10}]}
    )
    assert out["guards"] == [{"metric": "request_error_rate", "max_pct": 10.0}]


def test_the_parsed_objective_gates_the_measured_reading_both_ways() -> None:
    """End to end: parse the documented config, then judge a reading with what it built."""
    from arbor import objective
    from arbor.measure.gate import Evidence, Kept, Reading, run_gate

    parsed = objective.structured(DOCUMENTED)
    m = {"threshold_rel": 1.0 + parsed["bar_pct"] / 100, "noise_band_pct": 1.0, "guards": parsed["guards"]}
    obj = {"kind": "maximize_perf", "metric": "output_throughput", "direction": "max", "measurement": m}

    inside = {"status": "ok", "output_throughput": 7000.0, **SERVED}
    g = run_gate(
        obj,
        Reading(inside, {"passed": True}, True),
        Kept(6000.0),
        evidence=Evidence(guards=guards.check(m, inside, {}, None)),
    )
    assert g.decision == "KEEP"

    over = {**inside, "avg_power_w": 950.0}
    chk = guards.check(m, over, {}, None)
    g = run_gate(obj, Reading(over, {"passed": True}, True), Kept(6000.0), evidence=Evidence(guards=chk))
    assert g.decision == "REVERT"
    assert chk["broken"] == ["avg_power_w 950.00 W against the 900 W cap"]


# ── what the agent is told the guards are ──────────────────────────────────────────


def test_the_program_gives_a_watt_budget_its_own_unit(tmp_path) -> None:
    """The guards are rendered into the program the agent reads. Printing every cap as a
    percentage told it `avg_power_w at most 900 %`, which is a budget it cannot act on."""
    from arbor import objective
    from arbor.pack import load_campaign, render_program
    from arbor.state import CampaignState
    from arbor.tests.test_pack import _make_campaign

    raw = _make_campaign(tmp_path)
    campaign = load_campaign(raw, tmp_path)
    parsed = objective.structured(
        {
            "metric": "output_throughput",
            "direction": "max",
            "bar_pct": 3.0,
            "guards": [
                {"metric": "avg_power_w", "max_pct": 900, "unit": "W"},
                {"metric": "request_error_rate", "max_pct": 10},
                {"metric": "p90_interactivity", "band_pct": 5},
            ],
        }
    )
    campaign.pack.objective["measurement"]["guards"] = parsed["guards"]

    doc = render_program(campaign, CampaignState(), tmp_path)
    assert "avg_power_w at most 900 W" in doc
    assert "avg_power_w at most 900 %" not in doc
    # the two kinds written before this keep their lines
    assert "request_error_rate at most 10 %" in doc
    assert "p90_interactivity within 5 % of the kept tree" in doc


def test_a_power_guard_with_the_sampler_off_is_said_at_the_start(tmp_path) -> None:
    """A guard that is never checked reads exactly like one that always holds. Said where it can
    still be fixed, rather than found in a row afterwards."""
    from arbor import master
    from arbor.pack import load_campaign
    from arbor.tests.test_pack import _make_campaign

    raw = _make_campaign(tmp_path)
    cfg = json.loads(Path(raw).read_text())
    cfg["opt_objective"] = {
        "metric": "output_throughput",
        "direction": "max",
        "bar_pct": 3.0,
        "guards": [{"metric": "avg_power_w", "max_pct": 900, "unit": "W"}],
    }
    cfg.setdefault("server_env", {})

    def warnings_for(server_env):
        cfg["server_env"] = {**cfg["server_env"], **server_env}
        Path(raw).write_text(json.dumps(cfg))
        return master.start_refusals(load_campaign(raw, tmp_path), None, write=False)[1]

    off = warnings_for({})
    assert any("avg_power_w" in w and "go unchecked" in w for w in off), off
    on = warnings_for({"POWER_SAMPLE": "1"})
    assert not any("go unchecked" in w for w in on), on
