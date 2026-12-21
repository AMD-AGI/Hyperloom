# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A run of secondary-only REVERTs is evidence about the INCUMBENT.

`best_secondary` is a high-water mark over single-replay measurements, so it is
upward-biased: each ratchet keeps whichever draw was high. A campaign
ratcheted several times and landed above its own matched-draw cohort, which
ate most of its secondary band before any real effect — and then reverted
several iterations on that axis alone, one of them a BYTE-IDENTICAL tree.

One such iteration is ordinary. Several, across unrelated changes, is a
statement about the instrument.
"""

from __future__ import annotations

from arbor.measure.gate import Claim, Kept, Reading, run_gate
from arbor.state import SECONDARY_SUSPECT_STREAK, CampaignState, Recorded

OBJ = {
    "kind": "maximize_perf",
    "metric": "p50",
    "direction": "max",
    "measurement": {
        "threshold_rel": 1.005,
        "noise_band_pct": 2.0,
        "secondary_metric": "p90",
        "secondary_direction": "max",
        "secondary_noise_band_pct": 2.5,
        "secondary_regression_cap_pct": 6.0,
        "secondary_exchange_rate": 1.0,
    },
}
OK = {"passed": True}


def bench(p50, p90):
    return {"status": "ok", "p50": p50, "p90": p90, "num_requests_successful": 320}


# ── The gate flags the shape ────────────────────────────────────────────────


def test_secondary_only_revert_is_flagged():
    """A secondary-only shape: p50 flat (null), p90 past the band."""
    g = run_gate(OBJ, Reading(bench(399.8, 290.0), OK, True), Kept(400.0, secondary_best=300.0), Claim(claim_class="A"))
    assert g.verdict == "REVERT"
    assert g.secondary_decided is True


def test_a_primary_regression_is_not_secondary_decided():
    """A primary regression: p50 past its OWN band. The primary
    objected too, so this says nothing about the secondary incumbent."""
    g = run_gate(OBJ, Reading(bench(391.0, 280.0), OK, True), Kept(400.0, secondary_best=300.0), Claim(claim_class="B"))
    assert g.verdict == "REVERT"
    assert g.secondary_decided is False


def test_a_keep_is_never_secondary_decided():
    g = run_gate(OBJ, Reading(bench(408.0, 303.0), OK, True), Kept(400.0, secondary_best=300.0), Claim(claim_class="B"))
    assert g.verdict == "KEEP"
    assert g.secondary_decided is False


def test_a_neutral_win_short_of_the_bar_is_not_secondary_decided():
    """Both axes fine, the change simply did not clear the threshold."""
    g = run_gate(
        OBJ, Reading(bench(400.02, 299.9), OK, True), Kept(400.0, secondary_best=300.0), Claim(claim_class="B")
    )
    assert g.verdict == "REVERT"
    assert g.secondary_decided is False


# ── The state machine counts the run ────────────────────────────────────────


def _revert(s, i, secondary_decided):
    s.record_revert(
        Recorded(
            iteration=i,
            metric=1.0,
            change=f"c{i}",
            tier="kernel",
            reason="r",
            claim_class="A",
            secondary_decided=secondary_decided,
        )
    )


def test_streak_accumulates_and_fires():
    s = CampaignState()
    for i in range(1, SECONDARY_SUSPECT_STREAK):
        _revert(s, i, True)
        assert not s.secondary_bar_suspect(), f"fired early at {i}"
    _revert(s, SECONDARY_SUSPECT_STREAK, True)
    assert s.secondary_bar_suspect()
    assert s.secondary_only_streak == SECONDARY_SUSPECT_STREAK


def test_a_primary_decided_revert_breaks_the_chain():
    """The evidence is a RUN of them. One revert the primary decided means the
    next secondary-only revert starts a fresh chain, not a longer one."""
    s = CampaignState()
    _revert(s, 1, True)
    _revert(s, 2, True)
    _revert(s, 3, False)
    assert s.secondary_only_streak == 0


def test_a_keep_answers_the_suspicion():
    s = CampaignState()
    s.best_metric = 100.0
    s.baseline = 100.0
    for i in range(1, 5):
        _revert(s, i, True)
    assert s.secondary_bar_suspect()
    s.record_keep(Recorded(iteration=5, metric=110.0, change="real win", tier="kernel"))
    assert s.secondary_only_streak == 0
    assert not s.secondary_bar_suspect()


def test_not_measured_leaves_the_streak_alone():
    """Nothing was learned either way — the same rule every other counter
    follows for NOT_MEASURED."""
    s = CampaignState()
    _revert(s, 1, True)
    _revert(s, 2, True)
    s.record_invalid(Recorded(iteration=3, change="c", tier="kernel", reason="no bench"))
    assert s.secondary_only_streak == 2


def test_an_old_session_loads_without_the_field(tmp_path):
    """Resuming a campaign written before this counter existed must work, and
    must start counting from zero rather than crashing."""
    import json

    p = tmp_path / "session.json"
    p.write_text(json.dumps({"iteration": 40, "best_metric": 400.0, "best_secondary": 300.0, "lessons": []}))
    s = CampaignState.load(p)
    assert s.secondary_only_streak == 0
    assert not s.secondary_bar_suspect()


# ── Replay of a campaign's sequence ─────────────────────────────────────────────


def test_it_fires_on_the_cuda_graph_sequence():
    """The iterations that motivated this, in order. 38 is included and is
    NOT secondary-decided: its p50 was outside its band, so the primary
    objected too."""
    s = CampaignState()
    shapes = [(38, False), (41, True), (44, True), (46, True), (48, True)]
    fired_at = None
    for i, sec_only in shapes:
        _revert(s, i, sec_only)
        if fired_at is None and s.secondary_bar_suspect():
            fired_at = i
    assert fired_at == 46, (
        "should fire at 46 — the iteration where the campaign's own agent "
        f"reached the null re-bench unaided; fired at {fired_at}"
    )
