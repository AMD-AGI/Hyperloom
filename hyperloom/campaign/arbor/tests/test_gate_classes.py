# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claim-class gating: B needs the bar, A ships neutral, PROBE makes no claim.

These are the regression tests for F1 — the threshold being applied by nobody.
"""

from __future__ import annotations

import pytest

from arbor.measure.gate import Claim, Kept, Reading, run_gate

OBJ = {
    "kind": "maximize_perf",
    "metric": "output_throughput",
    "direction": "max",
    "measurement": {"threshold_rel": 1.03, "noise_band_pct": 1.0},
}
OK_CORRECTNESS = {"passed": True}


def bench(v, status="ok"):
    return {"status": status, "output_throughput": v, "num_requests_successful": 640}


# ── Class B: the throughput bar ─────────────────────────────────────────────

def test_class_b_above_the_noise_band_but_short_of_the_bar_reverts():
    """+1.5% against a 3% bar is a real upward reading, and still a REVERT.

    This test previously asserted a KEEP — a two-bar design where a lower keep
    bar sat under a higher booking bar — and it had never passed: `gate.py` has
    used ONE number since the commit that introduced this file. The one-bar
    rule is deliberate (see the gate's module docstring): "provably moved the
    metric" and "worth claiming" are the same statement.

    The real problem the two-bar idea was reaching for — a high bar rejecting
    genuine small gains — was solved on the other axis instead. A pack lowered
    threshold_rel to 1.01 rather than adding a second bar, because at low
    concurrency the win is a stack of small fusions, and a bar that rejects
    them leaves nothing to stack.

    What survives from the old test is the reason string: a move above the
    noise band but under the bar must not be reported as if nothing happened.
    """
    g = run_gate(OBJ, Reading(bench(101.5), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="B"))
    assert g.decision == "REVERT"
    assert g.booked is False
    assert "short of the" in g.reason
    assert "inside the noise band" not in g.reason


def test_class_b_below_the_noise_band_says_so():
    """The other shape: genuinely nothing happened."""
    g = run_gate(OBJ, Reading(bench(100.4), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="B"))
    assert g.decision == "REVERT"
    assert "inside the noise band" in g.reason


def test_class_b_inside_noise_band_reverts():
    """No measurable gain on either axis is still a REVERT."""
    g = run_gate(OBJ, Reading(bench(100.4), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="B"))
    assert g.decision == "REVERT"
    assert "noise band" in g.reason


def test_class_b_above_threshold_keeps():
    g = run_gate(OBJ, Reading(bench(104.0), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="B"))
    assert g.decision == "KEEP"


def test_default_class_is_b():
    """An undeclared class must get the strictest bar, not the easiest."""
    g = run_gate(OBJ, Reading(bench(100.4), OK_CORRECTNESS, True), Kept(100.0))
    assert g.decision == "REVERT"
    assert g.claim_class == "B"


def test_unknown_class_falls_back_to_b():
    g = run_gate(OBJ, Reading(bench(100.4), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="Z"))
    assert g.decision == "REVERT"
    assert g.claim_class == "B"


# ── Class A: neutral is a keep ──────────────────────────────────────────────

def test_class_a_neutral_keeps():
    g = run_gate(OBJ, Reading(bench(99.7), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="A"))
    assert g.decision == "KEEP"
    assert "ships on evidence" in g.reason


def test_class_a_exactly_at_noise_band_keeps():
    g = run_gate(OBJ, Reading(bench(99.0), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="A"))
    assert g.decision == "KEEP"


def test_class_a_regression_beyond_noise_reverts():
    """Neutral means neutral, not 'trust me'."""
    g = run_gate(OBJ, Reading(bench(97.0), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="A"))
    assert g.decision == "REVERT"
    assert "regressed beyond the noise band" in g.reason


def test_class_a_that_also_wins_is_still_a_keep():
    """A class-A change that clears the bar is kept AND booked.

    `booked` is the assertion that matters — it is what resets the escalation
    counter — and it is the one the original version of this test omitted while
    asserting a reason string the gate has never emitted.
    """
    g = run_gate(OBJ, Reading(bench(110.0), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="A"))
    assert g.decision == "KEEP"
    assert g.booked is True
    assert "cleared the bar" in g.reason
    assert "++" not in g.reason, "delta_s already carries its own sign"


# ── PROBE ───────────────────────────────────────────────────────────────────

def test_readonly_probe_skips_bench_and_correctness():
    g = run_gate(OBJ, Reading({"status": "skipped"}, {"passed": False}, True), Kept(100.0), Claim(claim_class="PROBE"))
    assert g.decision == "PROBE"
    assert "read-only" in g.reason


def test_probe_that_ran_the_server_must_not_regress():
    g = run_gate(OBJ, Reading(bench(97.0), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="PROBE"))
    assert g.decision == "REVERT"

    g2 = run_gate(OBJ, Reading(bench(99.8), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="PROBE"))
    assert g2.decision == "PROBE"


def test_probe_does_not_skip_integrity():
    """Skipping the server run must not become a way past the digest check.

    A moved instrument means the measurement cannot be trusted — which is a
    statement about the harness, so the verdict is INVALID (not measured) and
    the tree is preserved, not REVERT.
    """
    g = run_gate(OBJ, Reading({"status": "skipped"}, OK_CORRECTNESS, False), Kept(100.0), Claim(claim_class="PROBE"))
    assert g.decision == "INVALID"
    assert g.revert_tree is False
    assert "integrity" in g.reason


def test_non_probe_cannot_skip_the_bench():
    """Only a PROBE may present a skipped bench; class B claiming one is not
    measured (and so is retried), never silently reverted."""
    g = run_gate(OBJ, Reading({"status": "skipped"}, OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="B"))
    assert g.decision == "INVALID"
    assert "bench did not run" in g.reason


# ── Existing guarantees still hold for every class ──────────────────────────

@pytest.mark.parametrize("cls", ["A", "B", "PROBE"])
def test_correctness_failure_reverts_every_class(cls):
    g = run_gate(OBJ, Reading(bench(110.0), {"passed": False, "error": "mismatch"}, True), Kept(100.0),
                 Claim(claim_class=cls))
    assert g.decision == "REVERT"


@pytest.mark.parametrize("cls", ["A", "B", "PROBE"])
def test_no_traffic_is_not_measured_for_every_class(cls):
    """Zero traffic is a broken bench, not a slow change."""
    g = run_gate(OBJ, Reading(bench(0.0), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class=cls))
    assert g.decision == "INVALID"
    assert g.revert_tree is False


def test_noise_band_is_configurable():
    obj = dict(OBJ, measurement={"threshold_rel": 1.03, "noise_band_pct": 5.0})
    g = run_gate(obj, Reading(bench(97.0), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="A"))
    assert g.decision == "KEEP", "a pack with a noisier validator may widen the band"


# ── a reading close under the bar settles nothing ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value,inside,no_gain", [
    (102.9, True, False), (101.5, True, False), (101.1, True, False),       # within two bands under the 3 % bar
    (100.4, False, True), (99.2, False, True),                              # further under it; no harm shown either
    (97.9, False, False), (90.0, False, False)])                            # more than two bands below the kept tree's
def test_a_win_reverted_within_twice_the_noise_band_of_its_bar_is_inconclusive(value, inside, no_gain):
    """Against 100, a 3 % bar and a 1 % band: every one of these is a REVERT. From +1 % up, one more sample could
    reach the bar, so the idea does not close. Under that it closes; down to two bands below the kept tree's reading
    the reason says it showed no gain, not harm."""
    r = run_gate(OBJ, Reading(bench(value), OK_CORRECTNESS, True), Kept(100.0), Claim(claim_class="B"))
    assert r.verdict == "REVERT"
    assert bool(r.inconclusive) == inside and (r.symptom == "inconclusive") == inside
    assert ("no gain at this bar, which is not evidence that the change hurts]" in r.reason) == no_gain
    if inside:
        assert r.inconclusive == {"delta_pct": round(value - 100.0, 3), "band_pct": 1.0, "bands": 2.0, "bar_pct": 3.0}
        assert (r.outcome.verdict, r.outcome.cause, r.outcome.by) == ("REVERT", "inconclusive", "nobody")
        assert "[within 2x the 1% noise band of the 3% bar: " in r.reason
        assert r.reason.endswith("one sample settles nothing, and a second decides at the revisit]")
    else:
        assert r.outcome is None and "settles nothing" not in r.reason


def test_what_is_never_inconclusive():
    win = dict(claim_class="B")
    assert run_gate(OBJ, Reading(bench(101.5), OK_CORRECTNESS, True), Kept(100.0),
                    Claim(**win)).inconclusive, "the case the rest vary"
    assert run_gate(OBJ, Reading(bench(104.0), OK_CORRECTNESS, True), Kept(100.0),
                    Claim(**win)).inconclusive is None, "a KEEP"
    second = run_gate(OBJ, Reading(bench(101.5), OK_CORRECTNESS, True), Kept(100.0), Claim(final=True, **win))
    assert second.inconclusive is None and "no gain at this bar" not in second.reason, "a second sample decides"
    off = {**OBJ, "measurement": {**OBJ["measurement"], "inconclusive_bands": 0}}
    assert run_gate(off, Reading(bench(101.5), OK_CORRECTNESS, True), Kept(100.0),
                    Claim(**win)).inconclusive is None, "turned off"
    wide = {**OBJ, "measurement": {**OBJ["measurement"], "inconclusive_bands": 4}}
    assert run_gate(OBJ, Reading(bench(99.5), OK_CORRECTNESS, True), Kept(100.0), Claim(**win)).inconclusive is None
    assert run_gate(wide, Reading(bench(99.5), OK_CORRECTNESS, True), Kept(100.0),
                    Claim(**win)).inconclusive["bands"] == 4.0
    wrong = run_gate(OBJ, Reading(bench(101.5), {"passed": False, "error": "expected 4, got 5"}, True), Kept(100.0),
                     Claim(**win))
    assert wrong.verdict == "REVERT" and wrong.inconclusive is None, "wrong answers are evidence"
    two = {**OBJ, "measurement": {**OBJ["measurement"], "secondary_metric": "ttft", "secondary_direction": "min"}}
    slow = run_gate(two, Reading({**bench(101.5), "ttft": 1.05}, OK_CORRECTNESS, True), Kept(100.0, secondary_best=1.0),
                    Claim(**win))
    assert slow.verdict == "REVERT" and slow.inconclusive is None, "the second axis regressed five bands"


# ── faster, and under the bar ────────────────────────────────────────────────────────────────────────────────────────

def test_a_claim_reverted_on_a_reading_above_the_kept_tree_s_says_so():
    """What collects such changes (a kernel lane's booked stage) reads it from the row: the reason's words were the
    only place that told a faster kernel under the bar from one that lost."""
    win = dict(claim_class="B")
    r = run_gate(OBJ, Reading(bench(101.5), OK_CORRECTNESS, True), Kept(100.0), Claim(**win))
    assert r.verdict == "REVERT" and r.under_bar == {"delta_pct": 1.5, "bar_pct": 3.0, "band_pct": 1.0}
    assert run_gate(OBJ, Reading(bench(100.4), OK_CORRECTNESS, True), Kept(100.0),
                    Claim(**win)).under_bar["delta_pct"] == 0.4, (
        "inside the band too: it read above, and the band is on the row for whoever weighs it")
    assert run_gate(OBJ, Reading(bench(101.5), OK_CORRECTNESS, True), Kept(100.0),
                    Claim(final=True, **win)).under_bar, "a second sample too"
    # Not a faster change under the bar: one that read below, a KEEP, wrong answers, and an intent with no bar.
    assert run_gate(OBJ, Reading(bench(99.2), OK_CORRECTNESS, True), Kept(100.0), Claim(**win)).under_bar is None
    assert run_gate(OBJ, Reading(bench(104.0), OK_CORRECTNESS, True), Kept(100.0), Claim(**win)).under_bar is None
    wrong = run_gate(OBJ, Reading(bench(101.5), {"passed": False, "error": "expected 4, got 5"}, True), Kept(100.0),
                     Claim(**win))
    assert wrong.verdict == "REVERT" and wrong.under_bar is None
    assert run_gate(OBJ, Reading(bench(101.5), OK_CORRECTNESS, True), Kept(100.0),
                    Claim(claim_class="A")).under_bar is None


def test_a_reading_at_the_kept_tree_s_is_not_above_it():
    """The edge of ``under_bar``: above the kept tree's, by any amount. At it, or below, the row says nothing."""
    win = dict(claim_class="B")
    assert run_gate(OBJ, Reading(bench(100.0), OK_CORRECTNESS, True), Kept(100.0), Claim(**win)).under_bar is None
    assert run_gate(OBJ, Reading(bench(100.05), OK_CORRECTNESS, True), Kept(100.0),
                    Claim(**win)).under_bar["delta_pct"] == 0.05
    assert run_gate(OBJ, Reading(bench(99.95), OK_CORRECTNESS, True), Kept(100.0), Claim(**win)).under_bar is None
