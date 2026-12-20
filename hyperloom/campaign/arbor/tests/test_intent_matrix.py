# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every intent against every outcome shape, in one table.

This replaces reading four per-class test files to answer "what does a FIX do
when the second axis regresses?". The per-class files stay — they carry the
history of WHY each rule exists, which a matrix cannot — but the completeness
check is here: if a fifth intent is added to the registry and no row is added
below, `test_matrix_covers_every_intent` fails.

The matrix asserts the three things that are actually independent:
``verdict`` (what git does), ``booked`` (whether the escalation counter
resets), and ``frontier`` (whether this was a trade rather than an advance).
"""

from __future__ import annotations

import pytest

from arbor.measure.gate import Claim, Evidence, Kept, Reading, run_gate
from arbor.measure.intents import KEEP, NOT_MEASURED, REGISTRY, REVERT

OBJ = {
    "kind": "maximize_perf",
    "metric": "p50",
    "direction": "max",
    "measurement": {
        "threshold_rel": 1.01,
        "noise_band_pct": 1.0,
        "secondary_metric": "p90",
        "secondary_direction": "max",
        "secondary_noise_band_pct": 2.0,
        "secondary_regression_cap_pct": 6.0,
        "secondary_exchange_rate": 1.0,
        "correctness_regression_cap_pct": 5.0,
    },
}
OK = {"passed": True}
BEST, SEC_BEST = 100.0, 200.0


def bench(primary, secondary=200.0, status="ok"):
    return {"status": status, "p50": primary, "p90": secondary,
            "num_requests_successful": 640}


# (label, bench kwargs) — the five shapes an iteration can come back as.
SHAPES = {
    # +3% primary, second axis flat: an unambiguous advance.
    "gain":        dict(primary=103.0, secondary=200.0),
    # Both inside their noise bands: nothing measurable happened.
    "neutral":     dict(primary=100.2, secondary=200.5),
    # +3% primary bought with -3% secondary: a trade, inside the rate-1.0
    # earned budget (3% gained buys at most 3% spent) and under the 6% cap.
    "frontier":    dict(primary=103.0, secondary=194.0),
    # -4% primary: past the noise band on the axis that matters.
    "regression":  dict(primary=96.0, secondary=200.0),
}

# intent name -> shape -> (verdict, booked, frontier)
#
# NOTE the frontier column: a frontier point is KEPT but never `booked`, for
# ANY intent. It is a different point on the curve, not a strict advance, so it
# must not reset the escalation counter — otherwise a campaign could hold off
# escalation indefinitely by trading one axis against the other. `state.py`
# carries the matching rule as the frontier exemption on the high-water mark.
EXPECTED = {
    "WIN": {
        "gain":       (KEEP,   True,  False),
        "neutral":    (REVERT, False, False),   # requires_bar: neutral is not enough
        "frontier":   (KEEP,   False, True),
        "regression": (REVERT, False, False),
    },
    "FIX": {
        "gain":       (KEEP,   True,  False),
        "neutral":    (KEEP,   False, False),   # ships on evidence: NEUTRAL IS A KEEP
        "frontier":   (KEEP,   False, True),
        "regression": (REVERT, False, False),   # but a regression is still a REVERT
    },
    "FIX-CORRECTNESS": {
        "gain":       (KEEP,   True,  False),
        "neutral":    (KEEP,   False, False),
        # pareto_exempt: the second axis may not decide this intent's verdict,
        # so the -3% that makes WIN/FIX a frontier trade is simply ignored.
        "frontier":   (KEEP,   True,  False),
        # -4% is inside the 5% catastrophe cap, so it still ships.
        "regression": (KEEP,   False, False),
    },
    # With its failure on record and none in its own run (STABLE below);
    # without that it is gated as a FIX (test_stability.py).
    "FIX-STABILITY": {
        "gain":       (KEEP,   True,  False),
        "neutral":    (KEEP,   False, False),
        "frontier":   (KEEP,   True,  False),   # pareto_exempt, as a correctness fix
        "regression": (REVERT, False, False),   # -4% is past the 3% stability cap
    },
    "LEARN": {
        # books=False everywhere: a probe may never ratchet best_metric, or a
        # campaign could escape escalation pressure by surveying.
        "gain":       (KEEP,   False, False),
        "neutral":    (KEEP,   False, False),
        "frontier":   (KEEP,   False, True),
        "regression": (REVERT, False, False),
    },
}


def _cases():
    for intent, shapes in EXPECTED.items():
        for shape, expected in shapes.items():
            yield pytest.param(intent, shape, expected, id=f"{intent}-{shape}")


STABLE = {"before": {"iteration": 3, "evidence": ["Watchdog caught collective operation timeout"]}, "own": []}


@pytest.mark.parametrize("intent,shape,expected", list(_cases()))
def test_matrix(intent, shape, expected):
    g = run_gate(OBJ, Reading(bench(**SHAPES[shape]), OK, True), Kept(BEST, secondary_best=SEC_BEST),
                 Claim(intent=intent), Evidence(stability=STABLE))
    assert (g.verdict, g.booked, g.frontier) == expected, g.reason


@pytest.mark.parametrize("intent", [i.name for i in REGISTRY])
def test_not_measured_is_the_same_for_every_intent(intent):
    """The fifth shape. A bench that never ran says nothing about the change,
    so no intent may turn it into a judgement — and the tree must stand."""
    g = run_gate(OBJ, Reading({"status": "error", "error": "server never came up"}, OK, True),
                 Kept(BEST, secondary_best=SEC_BEST), Claim(intent=intent))
    assert g.verdict == NOT_MEASURED
    assert g.revert_tree is False
    assert g.booked is False


def test_matrix_covers_every_intent():
    """A fifth row in the registry must arrive with a fifth row here."""
    assert set(EXPECTED) == {i.name for i in REGISTRY}


@pytest.mark.parametrize("intent", [i.name for i in REGISTRY])
def test_legacy_vocabulary_reaches_the_same_verdict(intent):
    """`claim_class="A"` and `intent="FIX"` are the same argument."""
    from arbor.measure.intents import resolve

    alias = resolve(intent).aliases[0]
    a = run_gate(OBJ, Reading(bench(**SHAPES["neutral"]), OK, True), Kept(BEST, secondary_best=SEC_BEST),
                 Claim(intent=intent))
    b = run_gate(OBJ, Reading(bench(**SHAPES["neutral"]), OK, True), Kept(BEST, secondary_best=SEC_BEST),
                 Claim(claim_class=alias))
    assert (a.verdict, a.booked, a.decision) == (b.verdict, b.booked, b.decision)
