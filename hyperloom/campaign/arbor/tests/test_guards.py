# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A host's guards: what a KEEP must not give up, against the kept tree's reading (arbor/measure/guards.py)."""

from __future__ import annotations

from arbor.measure import guards
from arbor.measure.gate import Claim, Evidence, Kept, Reading, run_gate
from arbor.measure.intents import KEEP, REVERT

MEAS = {
    "threshold_rel": 1.03,
    "noise_band_pct": 1.0,
    "guards": [
        {"metric": "e2e_norm_intvty_p90", "direction": "max", "band_pct": 5.0},
        {"metric": "ttft_p90", "direction": "min", "band_pct": 5.0},
        {"metric": "request_error_rate", "max_pct": 10.0},
    ],
}
OBJ = {"kind": "maximize_perf", "metric": "e2e_norm_intvty_p50", "direction": "max", "measurement": MEAS}
REF = {"e2e_norm_intvty_p90": 20.0, "ttft_p90": 2.0}


def _bench(p50=31.0, p90=20.0, ttft=2.0, ok=100, total=100, **extra):
    return {
        "status": "ok",
        "e2e_norm_intvty_p50": p50,
        "e2e_norm_intvty_p90": p90,
        "ttft_p90": ttft,
        "num_requests_successful": ok,
        "num_requests_total": total,
        **extra,
    }


def test_bands_hold_or_break_against_the_kept_tree_both_ways():
    held = guards.check(MEAS, _bench(p90=19.2, ttft=2.08), REF)
    assert held["broken"] == [] and len(held["held"]) == 3
    broke = guards.check(MEAS, _bench(p90=18.9, ttft=2.2), REF)
    assert [line.split()[0] for line in broke["broken"]] == ["e2e_norm_intvty_p90", "ttft_p90"]


def test_the_error_rate_is_a_cap_and_comes_from_the_counts_when_unreported():
    assert guards.check(MEAS, _bench(ok=85, total=100), REF)["broken"] == [
        "request_error_rate 15.00 % against the 10 % cap"
    ]
    # A reported rate wins over the counts (5 % from them; 12 % reported).
    assert guards.check(MEAS, _bench(ok=95, total=100, request_error_rate=12.0), REF)["broken"] == [
        "request_error_rate 12.00 % against the 10 % cap"
    ]
    assert guards.value({"request_error_rate": 2.5}, "request_error_rate") == 2.5


def test_an_unreported_guard_or_one_without_a_kept_reading_is_unchecked():
    out = guards.check(MEAS, {"status": "ok", "e2e_norm_intvty_p50": 30.0}, {})
    assert out["broken"] == [] and len(out["unchecked"]) == 3
    assert guards.check({"threshold_rel": 1.01}, _bench(), REF) is None
    assert guards.reading(MEAS, _bench(p90=21.0)) == {"e2e_norm_intvty_p90": 21.0, "ttft_p90": 2.0}


def test_the_gate_reverts_a_gain_a_guard_refuses_whatever_the_intent():
    broke = guards.check(MEAS, _bench(p50=35.0, p90=18.0), REF)
    for intent in ("WIN", "FIX", "FIX-CORRECTNESS", "FIX-STABILITY"):
        g = run_gate(
            OBJ,
            Reading(_bench(p50=35.0, p90=18.0), {"passed": True}, True),
            Kept(30.0),
            Claim(intent=intent),
            Evidence(guards=broke, stability={"before": {"iteration": 1, "evidence": ["x"]}, "own": []}),
        )
        assert g.verdict == REVERT and "a host's guard broke: e2e_norm_intvty_p90" in g.reason, intent
    held = guards.check(MEAS, _bench(p50=31.0), REF)
    assert (
        run_gate(
            OBJ,
            Reading(_bench(p50=31.0), {"passed": True}, True),
            Kept(30.0),
            Claim(intent="WIN"),
            Evidence(guards=held),
        ).verdict
        == KEEP
    )
    assert (
        run_gate(
            OBJ,
            Reading(_bench(p50=30.6), {"passed": True}, True),
            Kept(30.0),
            Claim(intent="WIN"),
            Evidence(guards=held),
        ).verdict
        == REVERT
    )
