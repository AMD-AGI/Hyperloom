# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The collapsed recorder: every asymmetry, pinned.

`CampaignState.record()` replaced four near-identical methods. They were not
actually identical, and the differences are load-bearing — a table-driven
rewrite that smooths over any one of them changes how a campaign escalates.
Each test here pins one cell of the table in state.py.
"""

from __future__ import annotations

from dataclasses import fields

import pytest

from arbor.measure.intents import KEEP, NOT_MEASURED, REVERT, resolve
from arbor.state import CampaignState, Recorded


def fresh(**kw) -> CampaignState:
    s = CampaignState(metric_direction="max", **kw)
    s.record_baseline(100.0)
    return s


# ── invalid_streak / invalid_iters ──────────────────────────────────────────

def test_not_measured_is_the_only_verdict_that_advances_invalid_streak():
    s = fresh()
    for verdict, intent in ((KEEP, "B"), (REVERT, "B"), (KEEP, "PROBE")):
        s.record(verdict, Recorded(iteration=1, change="c", tier="config",
                 claim_class=intent, metric=100.0))
        assert s.invalid_streak == 0, verdict
    s.record(NOT_MEASURED, Recorded(iteration=2, change="c", tier="config"))
    assert s.invalid_streak == 1
    assert s.invalid_iters == 1


def test_a_measured_iteration_clears_the_invalid_streak():
    """Otherwise one recovered harness failure still counts toward the stop."""
    s = fresh()
    s.record(NOT_MEASURED, Recorded(iteration=1, change="c", tier="config"))
    s.record(NOT_MEASURED, Recorded(iteration=2, change="c", tier="config"))
    assert s.invalid_streak == 2
    s.record(REVERT, Recorded(iteration=3, change="c", tier="config", metric=99.0))
    assert s.invalid_streak == 0


# ── null_streak ─────────────────────────────────────────────────────────────

def test_not_measured_leaves_null_streak_untouched():
    """The counter that drives tier escalation must not move on a measurement
    that never happened. In one campaign most REVERTs were
    harness failures inflating exactly this."""
    s = fresh()
    s.record(REVERT, Recorded(iteration=1, change="c", tier="config", metric=99.0))
    assert s.null_streak == 1
    for i in range(2, 5):
        s.record(NOT_MEASURED, Recorded(iteration=i, change="c", tier="config"))
    assert s.null_streak == 1, "not-measured must not manufacture nulls"


def test_keep_that_did_not_advance_the_metric_still_counts_as_a_null():
    """A FIX shipping neutral is not progress against the objective, so it must
    not reset escalation pressure."""
    s = fresh()
    s.record(REVERT, Recorded(iteration=1, change="c", tier="config", metric=99.0))
    s.record(KEEP, Recorded(iteration=2, change="c", tier="config", claim_class="A",
             metric=99.9, advanced_metric=False))
    assert s.null_streak == 2


def test_keep_that_advanced_resets_the_null_streak():
    s = fresh()
    s.record(REVERT, Recorded(iteration=1, change="c", tier="config", metric=99.0))
    s.record(KEEP, Recorded(iteration=2, change="c", tier="config", metric=120.0,
             advanced_metric=True))
    assert s.null_streak == 0


@pytest.mark.parametrize("findings,expected", [
    (["closed-one"], 0),
    ([], 2),
    (None, 2),
])
def test_a_probe_resets_the_null_streak_only_by_closing_something(findings,
                                                                 expected):
    s = fresh()
    s.record(REVERT, Recorded(iteration=1, change="c", tier="config", metric=99.0))
    s.record(KEEP, Recorded(iteration=2, change="c", tier="config", claim_class="PROBE",
             findings=findings))
    assert s.null_streak == expected


# ── probe_streak ────────────────────────────────────────────────────────────

def test_not_measured_does_not_reset_the_probe_streak():
    """A probe followed by a harness failure has still probed once."""
    s = fresh()
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", claim_class="PROBE",
             findings=["f"]))
    assert s.probe_streak == 1
    s.record(NOT_MEASURED, Recorded(iteration=2, change="c", tier="config"))
    assert s.probe_streak == 1


@pytest.mark.parametrize("verdict,intent", [(KEEP, "B"), (REVERT, "B")])
def test_a_real_change_resets_the_probe_streak(verdict, intent):
    s = fresh()
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", claim_class="PROBE",
             findings=["f"]))
    s.record(verdict, Recorded(iteration=2, change="c", tier="config", claim_class=intent,
             metric=100.0))
    assert s.probe_streak == 0


def test_only_a_probe_advances_probe_iters():
    s = fresh()
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", metric=110.0))
    s.record(REVERT, Recorded(iteration=2, change="c", tier="config", metric=99.0))
    s.record(NOT_MEASURED, Recorded(iteration=3, change="c", tier="config"))
    assert s.probe_iters == 0
    s.record(KEEP, Recorded(iteration=4, change="c", tier="config", claim_class="PROBE"))
    assert s.probe_iters == 1


# ── tier and tier_iters ─────────────────────────────────────────────────────

def test_not_measured_does_not_advance_tier_iters():
    """"The tier counters do NOT move" — an unmeasured iteration must not push
    the campaign out of a tier it has not actually spent time in."""
    s = fresh()
    before = s.tier_iters
    s.record(NOT_MEASURED, Recorded(iteration=1, change="c", tier="config"))
    assert s.tier_iters == before


@pytest.mark.parametrize("verdict,intent", [
    (KEEP, "B"), (REVERT, "B"), (KEEP, "PROBE"),
])
def test_every_measured_iteration_advances_tier_iters(verdict, intent):
    s = fresh()
    before = s.tier_iters
    s.record(verdict, Recorded(iteration=1, change="c", tier="config", claim_class=intent,
             metric=100.0))
    assert s.tier_iters == before + 1


def test_revert_does_not_assign_the_tier():
    """PRESERVED QUIRK, not an endorsement. Every caller passes the tier the
    campaign is already on, so this has never mattered — but it differs from
    the other three recorders, and a refactor must not quietly change it."""
    s = fresh()
    s.tier = "config"
    s.record(REVERT, Recorded(iteration=1, change="c", tier="kernel", metric=99.0))
    assert s.tier == "config"
    s.record(KEEP, Recorded(iteration=2, change="c", tier="kernel", metric=110.0))
    assert s.tier == "kernel"


# ── the bars ────────────────────────────────────────────────────────────────

def test_a_probe_can_never_move_best_metric():
    """The invariant record_probe's docstring states. The pre-split
    record_keep(claim_class="PROBE") violated it — 999.0 would have become the
    bar — and the two-axis dispatch closes that."""
    s = fresh()
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", claim_class="PROBE",
             metric=999.0, findings=["f"]))
    assert s.best_metric == 100.0


def test_a_frontier_point_ratchets_neither_bar():
    """Ratcheting only the axis that won leaves the next change competing
    against a composite point no configuration ever achieved."""
    s = fresh(secondary_direction="max")
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", metric=110.0,
             secondary=50.0))
    assert (s.best_metric, s.best_secondary) == (110.0, 50.0)
    s.record(KEEP, Recorded(iteration=2, change="c", tier="config", metric=130.0,
             secondary=30.0, frontier=True))
    assert (s.best_metric, s.best_secondary) == (110.0, 50.0)


def test_bars_are_high_water_marks_not_last_values():
    s = fresh()
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", metric=130.0))
    s.record(KEEP, Recorded(iteration=2, change="c", tier="config", metric=105.0,
             advanced_metric=False))
    assert s.best_metric == 130.0


def test_a_min_direction_campaign_ratchets_downward():
    s = CampaignState(metric_direction="min")
    s.record_baseline(100.0)
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", metric=80.0))
    assert s.best_metric == 80.0
    s.record(KEEP, Recorded(iteration=2, change="c", tier="config", metric=90.0,
             advanced_metric=False))
    assert s.best_metric == 80.0


def test_a_secondary_of_zero_is_recorded_not_skipped():
    """0.0 is falsy and a legitimate reading; a truthiness test would drop it."""
    s = fresh(secondary_direction="min")
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", metric=110.0,
             secondary=0.0))
    assert s.best_secondary == 0.0
    assert s.baseline_secondary == 0.0


def test_only_a_keep_seeds_a_missing_baseline():
    s = CampaignState(metric_direction="max")
    s.record(REVERT, Recorded(iteration=1, change="c", tier="config", metric=99.0))
    assert s.baseline is None
    s.record(KEEP, Recorded(iteration=2, change="c", tier="config", metric=110.0))
    assert s.baseline == 110.0


# ── the lesson row ──────────────────────────────────────────────────────────

def test_a_not_measured_lesson_carries_no_metric():
    """There is no number; writing 0.0 would read as a measured zero."""
    s = fresh()
    s.record(NOT_MEASURED, Recorded(iteration=1, change="c", tier="config", metric=99.0))
    assert s.lessons[-1]["metric"] is None


@pytest.mark.parametrize("verdict,intent,decision", [
    (KEEP, "B", "KEEP"),
    (KEEP, "A", "KEEP"),
    (REVERT, "B", "REVERT"),
    (KEEP, "PROBE", "PROBE"),
    (NOT_MEASURED, "B", "INVALID"),
])
def test_lessons_keep_writing_the_legacy_decision(verdict, intent, decision):
    """Readers of session.json count l["decision"] == "KEEP" straight out
    of it."""
    s = fresh()
    s.record(verdict, Recorded(iteration=1, change="c", tier="config", claim_class=intent,
             metric=100.0))
    assert s.lessons[-1]["decision"] == decision


def test_lessons_also_carry_the_split_pair():
    s = fresh()
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", claim_class="PROBE"))
    row = s.lessons[-1]
    assert (row["intent"], row["verdict"]) == ("LEARN", "KEEP")


def test_keep_lesson_keys_are_unchanged():
    s = fresh()
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", metric=110.0,
             secondary=50.0))
    assert {"iteration", "decision", "metric", "secondary", "frontier",
            "booked", "change", "tier", "claim_class", "findings",
            "ts"} <= set(s.lessons[-1])


def test_findings_default_to_an_empty_list_never_none():
    s = fresh()
    s.record(REVERT, Recorded(iteration=1, change="c", tier="config", metric=99.0,
             findings=None))
    assert s.lessons[-1]["findings"] == []


# ── verdict validation ──────────────────────────────────────────────────────

@pytest.mark.parametrize("legacy,expected", [
    ("INVALID", "INVALID"),
    ("PROBE", "PROBE"),
    ("keep", "KEEP"),
])
def test_legacy_verdict_spellings_are_accepted(legacy, expected):
    s = fresh()
    intent = "PROBE" if legacy == "PROBE" else "B"
    s.record(legacy, Recorded(iteration=1, change="c", tier="config", claim_class=intent,
             metric=100.0))
    assert s.lessons[-1]["decision"] == expected


@pytest.mark.parametrize("bad", ["", "OK", "SKIP", None])
def test_an_unknown_verdict_raises_rather_than_reverting(bad):
    """It used to fall through to the REVERT branch, which would discard a
    working tree on a typo — the failure class NOT_MEASURED exists to stop."""
    s = fresh()
    with pytest.raises(ValueError):
        s.record(bad, Recorded(iteration=1, change="c", tier="config", metric=100.0))
    assert s.lessons[-1]["decision"] == "BASELINE", "nothing was recorded"


# ── round trip ──────────────────────────────────────────────────────────────

def test_state_survives_save_and_load(tmp_path):
    s = fresh(secondary_direction="max")
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", metric=110.0,
             secondary=50.0))
    s.record(KEEP, Recorded(iteration=2, change="p", tier="config", claim_class="PROBE",
             findings=["f"]))
    s.record(NOT_MEASURED, Recorded(iteration=3, change="x", tier="config"))
    p = tmp_path / "session.json"
    s.save(p)
    loaded = CampaignState.load(p)
    assert loaded.best_metric == 110.0
    assert loaded.probe_streak == 1
    assert loaded.invalid_streak == 1
    assert [l["decision"] for l in loaded.lessons] == \
           ["BASELINE", "KEEP", "PROBE", "INVALID"]


def test_legacy_probe_verdict_restores_both_halves():
    """`decision: "PROBE"` carried BOTH axes: KEEP, and "the intent was a
    probe". Mapping only the verdict half would let a survey ratchet
    best_metric — the one thing record_probe exists to prevent."""
    s = CampaignState()
    s.best_metric = 100.0
    s.baseline = 100.0
    s.record("PROBE", Recorded(iteration=1, change="survey", tier="config",
             claim_class="B", metric=999.0))
    assert s.best_metric == 100.0, "a probe must never ratchet the bar"
    assert s.probe_streak == 1
    assert s.lessons[-1]["decision"] == "PROBE"
    assert s.lessons[-1]["claim_class"] == "PROBE"


# ── iteration notes: what an iteration adds to its row ──────────────────────

def test_notes_land_on_the_next_row_once():
    s = fresh()
    scope = {"image": "sha256:aaaa", "concurrency": 32}
    s.iteration_notes = {"scope": scope}
    s.record(REVERT, Recorded(iteration=1, change="c", tier="config", metric=99.0,
             reason="agent made no changes to workspace"))
    assert s.lessons[-1]["scope"] == scope
    s.record(REVERT, Recorded(iteration=2, change="c", tier="config", metric=99.0))
    assert "scope" not in s.lessons[-1], "an iteration's notes are its own"


def test_notes_never_overwrite_what_the_recorder_wrote():
    s = fresh()
    s.iteration_notes = {"metric": "not a number"}
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", metric=110.0))
    assert s.lessons[-1]["metric"] == 110.0


# ── a correctness fix rebases the bars ──────────────────────────────────────

def test_a_correctness_fix_rebases_both_bars_to_its_own_reading():
    """After a FIX-CORRECTNESS KEEP that cost throughput, the bar once stayed
    at the old reading, so every later WIN had to win back the fix's cost first. The fixed tree is the incumbent now."""
    s = fresh()
    s.record(KEEP, Recorded(iteration=1, change="win", tier="config", claim_class="WIN", metric=716.0, secondary=50.0))
    assert (s.best_metric, s.best_secondary) == (716.0, 50.0)
    s.record(
        KEEP,
        Recorded(
            iteration=2,
            change="fix",
            tier="config",
            claim_class="FIX-CORRECTNESS",
            metric=703.9,
            secondary=49.0,
            advanced_metric=False,
        ),
    )
    assert (s.best_metric, s.best_secondary) == (703.9, 49.0)
    s.record(KEEP, Recorded(iteration=3, change="win", tier="config", claim_class="WIN", metric=708.0, secondary=49.5))
    assert (s.best_metric, s.best_secondary) == (708.0, 49.5)


def test_an_ordinary_keep_below_the_bar_still_leaves_it():
    s = fresh()
    s.record(KEEP, Recorded(iteration=1, change="win", tier="config", claim_class="WIN", metric=716.0))
    s.record(
        KEEP, Recorded(iteration=2, change="fix", tier="config", claim_class="FIX", metric=703.9, advanced_metric=False)
    )
    assert s.best_metric == 716.0


# ── what each named function takes of ``Recorded``, and what it refuses ─────────────────────────────────────────────

_TAKEN = {
    "record_keep": ("metric", "claim_class", "findings", "advanced_metric", "secondary", "frontier"),
    "record_revert": ("metric", "reason", "claim_class", "findings", "secondary_decided", "no_candidate"),
    "record_probe": ("metric", "reason", "findings"),
    "record_invalid": ("reason", "claim_class", "findings", "no_candidate"),
}
_NOT_TAKEN = {
    "record_keep": ("reason", "secondary_decided", "no_candidate"),
    "record_revert": ("advanced_metric", "secondary", "frontier"),
    "record_probe": ("claim_class", "advanced_metric", "secondary", "frontier", "secondary_decided", "no_candidate"),
    "record_invalid": ("metric", "advanced_metric", "secondary", "frontier", "secondary_decided"),
}
# What each function needs said: a call that leaves one out is refused, as a call without that argument was.
_NEEDED = {
    "record_keep": ("metric",),
    "record_revert": ("metric", "reason"),
    "record_probe": (),
    "record_invalid": ("reason",),
}
# A value for each field that is said and is not its function's default where that can be told: False is said too.
_A_VALUE = {
    "metric": 1.0,
    "reason": "why",
    "claim_class": "B",
    "findings": ["f1"],
    "advanced_metric": False,
    "secondary": 1.0,
    "frontier": False,
    "secondary_decided": False,
    "no_candidate": False,
}


def _marks(s: CampaignState) -> tuple:
    return (len(s.lessons), s.null_streak, s.invalid_streak, s.probe_streak, s.barren_streak, s.best_metric)


@pytest.mark.parametrize("function", sorted(_NOT_TAKEN))
def test_a_record_function_refuses_by_name_each_field_it_does_not_take(function):
    """A field its caller set and the function has no use for meant something to the caller: the call is refused,
    naming the field, and nothing is recorded. Only ``None`` is "not said"."""
    for name in _NOT_TAKEN[function]:
        s = fresh()
        before = _marks(s)
        with pytest.raises(TypeError, match=rf"{function}\(\) does not take {name}$"):
            getattr(s, function)(Recorded(iteration=1, change="c", tier="config", **{name: _A_VALUE[name]}))
        assert _marks(s) == before, name


def test_two_fields_a_function_does_not_take_are_both_named():
    with pytest.raises(TypeError, match=r"record_probe\(\) does not take claim_class, frontier$"):
        fresh().record_probe(Recorded(iteration=1, change="c", tier="config", frontier=True, claim_class="B"))


@pytest.mark.parametrize("function", sorted(_TAKEN))
def test_every_field_is_one_a_record_function_takes_or_one_it_refuses(function):
    """So a field added to ``Recorded`` later cannot be dropped in silence by one of the four."""
    said = {f.name for f in fields(Recorded)} - {"iteration", "change", "tier"}
    assert set(_TAKEN[function]) | set(_NOT_TAKEN[function]) == said
    assert not set(_TAKEN[function]) & set(_NOT_TAKEN[function])
    assert set(_NEEDED[function]) <= set(_TAKEN[function])
    needed = {name: _A_VALUE[name] for name in _NEEDED[function]}
    for name in _TAKEN[function]:
        s = fresh()
        getattr(s, function)(Recorded(iteration=1, change="c", tier="config", **{**needed, name: _A_VALUE[name]}))
        assert len(s.lessons) == 2, name


@pytest.mark.parametrize("function", sorted(name for name, needs in _NEEDED.items() if needs))
def test_a_record_function_refuses_by_name_a_field_it_needs_and_was_not_given(function):
    """A KEEP or a REVERT with no reading and a REVERT or a not-measured row with no reason were calls without an
    argument, and refused. ``None`` being "not said", they are refused still, and nothing is recorded: a KEEP
    booked at a reading nobody gave would set the bars."""
    needed = {name: _A_VALUE[name] for name in _NEEDED[function]}
    for name in _NEEDED[function]:
        s = fresh()
        before = _marks(s)
        rest = {other: value for other, value in needed.items() if other != name}
        with pytest.raises(TypeError, match=rf"{function}\(\) needs {name}$"):
            getattr(s, function)(Recorded(iteration=1, change="c", tier="config", **rest))
        assert _marks(s) == before, name


def test_two_fields_a_function_needs_are_both_named_and_a_field_not_taken_is_said_first():
    with pytest.raises(TypeError, match=r"record_revert\(\) needs metric, reason$"):
        fresh().record_revert(Recorded(iteration=1, change="c", tier="config"))
    with pytest.raises(TypeError, match=r"record_revert\(\) does not take frontier$"):
        fresh().record_revert(Recorded(iteration=1, change="c", tier="config", frontier=True))


def test_the_general_recorder_needs_nothing_beyond_the_first_three():
    """``record`` had a default for every keyword, and has: a row with no reading reads 0.0, one with no reason ""."""
    s = fresh()
    s.record(REVERT, Recorded(iteration=1, change="c", tier="config"))
    assert (s.lessons[-1]["metric"], s.lessons[-1]["reason"]) == (0.0, "")


def test_a_functions_reading_has_a_place_for_every_field_a_caller_may_leave_unsaid():
    """The table each function is read by (``_Reading``) names the same fields as ``Recorded``, so a field added to
    the one and not the other fails here and not at a campaign's first booking."""
    from arbor import state as state_module

    said = {f.name for f in fields(Recorded)} - {"iteration", "change", "tier"}
    assert {f.name for f in fields(state_module._Reading)} - {"function"} == said


def test_what_is_not_said_reads_as_each_functions_own_default():
    s = fresh()
    s.record_keep(Recorded(iteration=1, metric=101.0, change="c", tier="config"))
    row = s.lessons[-1]
    assert (row["verdict"], row["booked"], row["frontier"], row["secondary"]) == (KEEP, True, False, None)
    assert (row["intent"], row["findings"]) == (resolve("B").name, [])

    s.record_revert(Recorded(iteration=2, metric=99.0, change="c", tier="config", reason="lost"))
    row = s.lessons[-1]
    assert (row["verdict"], row["intent"], row["findings"]) == (REVERT, resolve("B").name, [])
    assert s.secondary_only_streak == 0, "a REVERT that does not say the second axis decided it"

    s.record_probe(Recorded(iteration=3, change="c", tier="config"))
    row = s.lessons[-1]
    assert (row["verdict"], row["metric"], row["reason"], row["intent"]) == (KEEP, 0.0, "", resolve("PROBE").name)

    s.record_invalid(Recorded(iteration=4, change="c", tier="config", reason="no bench"))
    row = s.lessons[-1]
    assert (row["verdict"], row["metric"], row["intent"]) == (NOT_MEASURED, None, resolve("B").name)


def test_the_general_recorder_reads_the_intent_from_the_claim_class():
    s = fresh()
    s.record(KEEP, Recorded(iteration=1, change="c", tier="config", claim_class="LEARN", metric=150.0))
    assert s.best_metric == 100.0 and s.lessons[-1]["intent"] == resolve("LEARN").name
