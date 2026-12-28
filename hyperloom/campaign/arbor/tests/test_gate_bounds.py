# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The gate's two lines, exactly where they are (arbor/measure/gate.py ``_is_better``, ``_within_noise``), for a metric
where higher is better and one where lower is: a gain must clear the bar, not touch it; a reading may sit on the
edge of the noise band and still be within it. The values are exact in binary (a 25% bar and band: 125.0 and 75.0),
so each boundary is the boundary, not a rounding. test_gate_classes.py and test_measure.py hold the verdicts away
from the lines; a move of either line by one comparison passed them (a mutation probe)."""

from __future__ import annotations

import pytest

from arbor.measure import Claim, Kept, Reading, run_gate

OK = {"passed": True, "score": 1.0}


def objective(direction: str, bar: float = 1.25, band: float = 25.0) -> dict:
    return {
        "kind": "maximize_perf",
        "metric": "m",
        "direction": direction,
        "measurement": {"count": 1, "threshold_rel": bar, "noise_band_pct": band, "inconclusive_bands": 0},
    }


def gate(direction: str, best: float, value: float, intent: str):
    return run_gate(
        objective(direction), Reading({"m": value, "status": "ok"}, OK, True), Kept(best), Claim(intent=intent)
    )


@pytest.mark.parametrize(
    "direction,best,at_bar,past_bar",
    [
        ("max", 100.0, 125.0, 126.0),  # the bar: 100 x 1.25
        ("min", 125.0, 100.0, 99.0),  # the bar: 125 / 1.25
    ],
)
def test_a_win_must_clear_the_bar_not_touch_it(direction, best, at_bar, past_bar):
    assert gate(direction, best, at_bar, "WIN").decision == "REVERT", "on the bar is not past it"
    assert gate(direction, best, past_bar, "WIN").decision == "KEEP"


@pytest.mark.parametrize(
    "direction,best,on_edge,past_edge",
    [
        ("max", 100.0, 75.0, 74.0),  # the band's edge: 100 x (1 - 0.25)
        ("min", 100.0, 125.0, 126.0),  # the band's edge: 100 x (1 + 0.25)
    ],
)
def test_a_reading_on_the_noise_band_s_edge_is_within_it(direction, best, on_edge, past_edge):
    """A probe (LEARN) makes no metric claim: it is kept (booked PROBE) while it leaves the tree no worse than the
    noise band."""
    assert gate(direction, best, on_edge, "LEARN").decision == "PROBE", "on the edge is within the band"
    assert gate(direction, best, past_edge, "LEARN").decision == "REVERT"


@pytest.mark.parametrize("direction,better,worse", [("max", 101.0, 99.0), ("min", 99.0, 101.0)])
def test_a_probe_inside_the_band_is_kept_either_side_of_the_kept_tree(direction, better, worse):
    assert gate(direction, 100.0, better, "LEARN").decision == "PROBE"
    assert gate(direction, 100.0, worse, "LEARN").decision == "PROBE"
