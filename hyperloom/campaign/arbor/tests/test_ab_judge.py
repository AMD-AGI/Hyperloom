# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The A/B's verdict (arbor/ab.py ``judge``), on its own: a round end keeps a change only when the current tree is
ahead in every measured pair, its mean gain is above the floor, and it passes the full GSM8K. Pure: rows in, a verdict
out, no server and no git. test_ab.py runs the whole A/B on fakes; this file holds the arithmetic."""

from __future__ import annotations

import pytest

from arbor import ab

GSM_OK = {"passed": True, "score": 0.95}
FLOORS = {"threshold_rel": 0.01, "noise_band_pct": 0.005}


def rows(base: list[float], current: list[float], metric: str = "tput", **extra) -> list[dict]:
    """The rows of an A/B: a warm-up round 0, then one base and one current reading per round."""
    out = [{"round": 0, "arm": "base", "status": "ok", metric: 1.0}, {"round": 0, "arm": "current", "status": "ok",
                                                                       metric: 1.0}]
    for n, (b, c) in enumerate(zip(base, current), start=1):
        out += [{"round": n, "arm": "base", "status": "ok", metric: b, **extra},
                {"round": n, "arm": "current", "status": "ok", metric: c, **extra}]
    return out


def judge(base, current, direction="max", floors=FLOORS, gsm=GSM_OK, min_rounds=3, **kw):
    return ab.judge(rows(base, current), ab.Axes("tput", direction, kw.get("secondary")),
                    ab.Rule(floors, gsm, min_rounds))


def test_ahead_in_every_pair_above_the_floor_and_gsm8k_passed_is_confirmed():
    got = judge([100, 101, 99], [105, 106, 104])
    assert got["verdict"] == "confirmed" and got["rounds"] == 3
    assert got["base_mean"] == 100 and got["current_mean"] == 105 and got["gain"] == pytest.approx(0.05)
    assert got["floor"] == pytest.approx(max(0.01, 0.005, 0.02, 2 / 105)), "the floor is the largest of its parts"
    assert set(got["floor_parts"]) == {"threshold_rel", "noise_band_pct", "base_spread", "current_spread"}


@pytest.mark.parametrize("base,current,why", [
    ([100, 100, 100], [105, 99, 105], "not ahead in every pair"),
    ([100, 100, 100], [100.5, 100.5, 100.5], "is not above the floor"),
])
def test_a_pair_lost_or_a_gain_not_above_the_floor_is_not_confirmed(base, current, why):
    got = judge(base, current)
    assert got["verdict"] == "not_confirmed" and why in got["reason"]


def test_a_tied_pair_is_not_a_pair_the_current_arm_is_ahead_in():
    """Ahead in every pair means strictly ahead: a pair at +0.00% fails the change even when the mean gain clears the
    floor (+66.67% against 60%, the current arm's own spread), and nothing else does."""
    got = judge([100] * 3, [100, 200, 200])
    assert got["per_round_gain"][0] == 0 and got["gain"] > got["floor"]
    assert got["verdict"] == "not_confirmed"
    assert got["reason"] == "the current arm was not ahead in every pair (+0.00%, +100.00%, +100.00%)"


def test_a_failed_gsm8k_is_not_confirmed_however_fast():
    got = judge([100] * 3, [150] * 3, gsm={"passed": False, "score": 0.41})
    assert got["verdict"] == "not_confirmed" and "fails the full GSM8K (0.41)" in got["reason"]


@pytest.mark.parametrize("gsm", [None, {"passed": None}, {}])
def test_no_full_gsm8k_result_is_incomplete(gsm):
    assert judge([100] * 3, [150] * 3, gsm=gsm)["verdict"] == "incomplete"


def test_fewer_measured_pairs_than_needed_is_incomplete():
    got = judge([100, 100], [110, 110], min_rounds=3)
    assert got["verdict"] == "incomplete" and got["reason"] == "2 measured pair(s), 3 needed"


def test_only_whole_measured_pairs_count():
    """A round whose other arm failed, a warm-up round and a row without the metric are not pairs."""
    r = rows([100, 100, 100], [110, 110, 110])
    r[-1]["status"] = "failed"                              # round 3's current arm failed
    r.append({"round": 4, "arm": "base", "status": "ok", "tput": 100})          # round 4: base only
    r.append({"round": 5, "arm": "base", "status": "ok", "tput": "n/a"})
    r.append({"round": 5, "arm": "current", "status": "ok", "tput": 110})
    got = ab.judge(r, ab.Axes("tput", "max", None), ab.Rule(FLOORS, GSM_OK, 2))
    assert got["rounds"] == 2 and got["base"] == [100, 100] and got["current"] == [110, 110]
    assert got["verdict"] == "confirmed"


def test_for_a_latency_lower_is_better():
    assert judge([10.0] * 3, [9.0] * 3, direction="min")["verdict"] == "confirmed"
    got = judge([10.0] * 3, [11.0] * 3, direction="min")
    assert got["verdict"] == "not_confirmed" and got["gain"] < 0


@pytest.mark.parametrize("k", [0.001, 1.0, 37.5, 1e6])
def test_the_verdict_and_the_gain_do_not_depend_on_the_metric_s_unit(k):
    base, current = [100, 102, 98], [106, 107, 105]
    one, scaled = judge(base, current), judge([k * x for x in base], [k * x for x in current])
    assert scaled["verdict"] == one["verdict"] == "confirmed"
    assert scaled["gain"] == pytest.approx(one["gain"], abs=1e-5)
    assert scaled["floor"] == pytest.approx(one["floor"], abs=1e-5)


@pytest.mark.parametrize("base,current", [([100, 101, 99], [105, 106, 104]), ([100] * 3, [100.5] * 3),
                                          ([100, 120, 90], [110, 100, 130])])
def test_both_arms_are_never_each_confirmed_over_the_other(base, current):
    forward, backward = judge(base, current), judge(current, base)
    assert not (forward["verdict"] == "confirmed" and backward["verdict"] == "confirmed")


def test_a_noisy_arm_raises_the_floor_to_its_own_spread():
    """The base swings 10%: a 5% mean gain is inside that noise, whatever the pack's own bar."""
    got = judge([95, 105, 100], [104, 110, 101])
    assert got["floor_parts"]["base_spread"] == pytest.approx(0.1)
    assert got["floor"] == pytest.approx(0.1) and got["verdict"] == "not_confirmed"


def test_a_secondary_metric_is_carried_when_every_pair_has_it():
    r = rows([100] * 3, [110] * 3, ttft=50.0)
    got = ab.judge(r, ab.Axes("tput", "max", "ttft"), ab.Rule(FLOORS, GSM_OK, 3))
    assert got["secondary_metric"] == "ttft" and got["base_secondary_mean"] == 50.0
    r[-1]["ttft"] = None
    assert "secondary_metric" not in ab.judge(r, ab.Axes("tput", "max", "ttft"), ab.Rule(FLOORS, GSM_OK, 3))


def test_better_and_spread():
    assert ab.better(110, 100, "max") == pytest.approx(0.1) and ab.better(90, 100, "min") == pytest.approx(1 / 9)
    assert ab.spread([100]) == 0.0 and ab.spread([90, 110]) == pytest.approx(0.2)


def test_a_gain_exactly_at_the_floor_is_not_above_it():
    """The floor is a bar to clear, not to touch (25% is exact in binary: 125 / 100 - 1 == 0.25)."""
    got = judge([100] * 3, [125] * 3, floors={"threshold_rel": 0.25})
    assert got["gain"] == 0.25 == got["floor"] and got["verdict"] == "not_confirmed"
    assert judge([100] * 3, [126] * 3, floors={"threshold_rel": 0.25})["verdict"] == "confirmed"
