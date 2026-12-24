# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The one classifier (arbor/outcome.py), held to its rules over every observation the machine can produce."""

from __future__ import annotations

import pytest

from arbor import outcome as oc
from arbor.outcome import Obs, Outcome

ALL = oc.observations()
DECIDED = [(o, oc.classify(o)) for o in ALL]
OUTCOMES = [(o, out) for o, out in DECIDED if out != oc.NEEDS_CONTROL]


def test_it_is_total_and_deterministic_on_what_the_machine_produces():
    assert len(ALL) > 400 and len(set(ALL)) == len(ALL)
    for o, out in DECIDED:
        assert out == oc.classify(o)
        assert out == oc.NEEDS_CONTROL or (
            out.verdict in oc.VERDICTS and out.by in oc.BY and out.streak in (oc.PLUS, oc.RESET, oc.HOLD)
        ), o
    assert {s for o in ALL for s in [o.symptom]} == set(oc.SYMPTOMS), "every symptom is reachable"
    with pytest.raises(ValueError, match="not an observation the iteration machine produces"):
        oc.classify(Obs("judge", oc.NO_CHANGE))


def test_a_candidate_is_reverted_for_good_exactly_when_the_fault_is_the_change_s():
    for o, out in OUTCOMES:
        final = out.verdict == oc.REVERT and not out.revisit
        assert final == (out.by == oc.CHANGE), o
        assert (out.verdict == oc.KEEP) <= (out.by == oc.NOBODY), o


def test_a_reading_inside_the_noise_takes_the_change_out_and_blames_nobody():
    out = oc.classify(Obs("judge", oc.INCONCLUSIVE))
    assert out == Outcome(oc.REVERT, "inconclusive", oc.NOBODY, oc.RESET, revisit=True, clean=True)
    assert oc.booked(out) == oc.REVERT, "counted as a REVERT: a null for the pace, the tree back to the kept one"
    assert {o.symptom for o, x in OUTCOMES if x.verdict == oc.REVERT and x.revisit} == {oc.INCONCLUSIVE}


def test_no_candidate_is_an_iteration_with_nothing_to_measure():
    for o, out in OUTCOMES:
        if out.verdict == oc.NO_CANDIDATE:
            assert not o.candidate or o.symptom == oc.NO_SERVED_CHANGE, o
            assert not out.revisit, "nothing to measure again"
        if not o.candidate:
            assert out.verdict in (oc.NO_CANDIDATE, oc.KEEP), o
        if out.verdict == oc.NOT_MEASURED:
            assert out.revisit, f"a candidate without evidence is measured again: {o}"


def test_a_deliberate_stop_never_judges_the_candidate_and_holds_the_streak():
    stops = [(o, out) for o, out in OUTCOMES if o.symptom in oc.OUTSIDE_STOPS]
    assert {o.symptom for o, _ in stops} == {oc.STOPPED, oc.DEADLINE, oc.HANDOFF}
    for o, out in stops:
        assert out.verdict in (oc.NOT_MEASURED, oc.NO_CANDIDATE) and out.streak == oc.HOLD and out.by == oc.OUTSIDE, o
    for o, out in OUTCOMES:
        assert (out.streak == oc.HOLD) == (o.symptom in oc.OUTSIDE_STOPS or out.stop), "and only a stop holds it"


def test_what_only_a_person_can_clear_ends_the_run_and_blames_nothing_on_the_candidate():
    """A pinned validator that moved, and a server of Arbor's that did not stop: no later iteration could be measured
    either, so the run ends at the first, its streak held, the candidate kept for a revisit. And a node whose
    temporary directory is gone: no agent can start on it, so the run ends there too, before any candidate, to go
    on on another node."""
    whose = {
        oc.INSTRUMENT_MOVED: oc.HARNESS,
        oc.SERVER_STUCK: oc.UNDETERMINED,
        oc.NODE_TMP: oc.ENVIRONMENT,
        oc.FORGE_STUCK: oc.UNDETERMINED,
        oc.CHANGE_UNCARRIED: oc.UNDETERMINED,
    }
    for o, out in OUTCOMES:
        assert out.stop == (o.symptom in whose), o
        if out.stop and o.symptom == oc.CHANGE_UNCARRIED:
            # Content in a submodule: before any commit, never applied again by the harness, and nobody's until a
            # look before the turn says whose.
            assert (out.verdict, out.by, out.streak, out.revisit) == (
                oc.NO_CANDIDATE,
                oc.UNDETERMINED,
                oc.HOLD,
                False,
            ), o
        elif out.stop and o.symptom in (oc.NODE_TMP, oc.FORGE_STUCK):  # they stop before there is a candidate
            verdict = oc.NOT_MEASURED if o.candidate else oc.NO_CANDIDATE
            assert (out.verdict, out.by, out.streak, out.revisit) == (
                verdict,
                whose[o.symptom],
                oc.HOLD,
                bool(o.candidate),
            ), o
        elif out.stop:
            assert (out.verdict, out.by, out.streak, out.revisit) == (oc.NOT_MEASURED, whose[o.symptom], oc.HOLD, True)


def test_an_agent_that_could_not_run_and_a_death_never_judge_the_candidate_and_count():
    for o, out in OUTCOMES:
        if o.symptom in (*oc.AGENT_FAULTS, oc.INTERRUPTED, oc.HARNESS_ERROR):
            assert out.verdict in (oc.NOT_MEASURED, oc.NO_CANDIDATE) and out.streak == oc.PLUS, o


def test_a_server_that_still_answers_is_not_what_failed():
    for o, out in OUTCOMES:
        if o.symptom in oc.SERVING and o.liveness == oc.ANSWERS:
            assert (out.verdict, out.by, out.clean) == (oc.NOT_MEASURED, oc.HARNESS, True), o


def test_a_control_decides_a_serving_fault_and_is_asked_for_only_without_a_clean_serve():
    for o, out in DECIDED:
        if o.symptom not in oc.SERVING or o.liveness in (oc.ANSWERS, oc.UNASKED) or o.base_unstable:
            assert out != oc.NEEDS_CONTROL, o
            continue
        if o.control == "pass":
            assert (out.verdict, out.cause, out.by) == (oc.REVERT, "broke", oc.CHANGE), o
        elif o.control == "fail":
            assert (out.verdict, out.by, out.alarm) == (oc.NOT_MEASURED, oc.ENVIRONMENT, True), o
        elif o.control == "unavailable":
            assert (out.verdict, out.by) == (oc.NOT_MEASURED, oc.UNDETERMINED), o
        else:
            assert (out == oc.NEEDS_CONTROL) == (not (o.clean_ever and o.clean_gap == 0)), o


def test_the_same_serving_evidence_gets_the_same_outcome_whichever_check_saw_it():
    seen: dict = {}
    for o, out in DECIDED:
        if o.symptom in oc.SERVING and o.symptom != oc.START_FAILED and o.liveness == oc.SILENT:
            key = (o.clean_ever, o.clean_gap, o.base_unstable, o.control)
            got = out if out == oc.NEEDS_CONTROL else (out.verdict, out.cause, out.by, out.streak)
            assert seen.setdefault(key, got) == got, o


def test_the_streak_follows_the_outcome():
    for o, out in OUTCOMES:
        if out.verdict in (oc.KEEP, oc.REVERT):
            assert out.streak == oc.RESET, o
        if out.by in (oc.HARNESS, oc.AGENT, oc.ENVIRONMENT, oc.UNDETERMINED) and not out.stop:
            assert out.streak == oc.PLUS, o


def test_the_causes_are_a_closed_list_a_reader_can_be_given():
    import re

    from arbor import component

    causes = oc.causes()
    assert causes == tuple(sorted({out.cause for _o, out in OUTCOMES})) and len(causes) > 30
    assert {
        "broke",
        "judged",
        "rule",
        "no_change",
        "node_busy",
        "deadline",
        "handoff",
        "instrument_moved",
        "bench_failed+answers",
        "server_lost+unasked",
    } <= set(causes)
    assert not set(causes) & {oc.START_FAILED, oc.SERVER_LOST, oc.BENCH_FAILED}, "a serving fault is always refined"
    for cause in causes:  # each can go on ABORTED.md's line, and comes back as it went
        line = component.cause_line(cause, oc.HARNESS)
        assert re.search(component._CAUSE_LINE, line)["cause"] == cause


@pytest.mark.parametrize(
    "obs,want,row",
    [
        (Obs("propose", oc.NO_CHANGE, False), Outcome(oc.NO_CANDIDATE, "no_change", oc.NOBODY, oc.RESET), oc.REVERT),
        (
            Obs("admit", oc.NO_SERVED_CHANGE),
            Outcome(oc.NO_CANDIDATE, "no_served_change", oc.NOBODY, oc.RESET),
            oc.REVERT,
        ),
        (
            Obs("propose", oc.AGENT_FAILED, False),
            Outcome(oc.NO_CANDIDATE, "agent_failed", oc.AGENT, oc.PLUS),
            oc.NOT_MEASURED,
        ),
        (Obs("propose", oc.LEARNED, False), Outcome(oc.KEEP, "learned", oc.NOBODY, oc.RESET), oc.KEEP),
        (Obs("serve", oc.START_FAILED), Outcome(oc.REVERT, "broke", oc.CHANGE, oc.RESET, fault=True), oc.REVERT),
        (
            Obs("measure", oc.BENCH_FAILED, liveness=oc.UNASKED),
            Outcome(oc.NOT_MEASURED, "bench_failed+unasked", oc.HARNESS, oc.PLUS, revisit=True),
            oc.NOT_MEASURED,
        ),
        (
            Obs("judge", oc.JUDGED, judgement=oc.KEEP),
            Outcome(oc.KEEP, "judged", oc.NOBODY, oc.RESET, clean=True),
            oc.KEEP,
        ),
    ],
)
def test_how_the_counters_take_each_outcome(obs, want, row):
    """A row says the outcome's verdict; the counters know three (``booked``), and take an iteration with no
    candidate as the REVERT or the NOT MEASURED it was before rows could say so."""
    out = oc.classify(obs)
    assert out == want and oc.booked(out) == row
    assert (row == out.verdict) == (out.verdict != oc.NO_CANDIDATE)


def test_a_bench_that_divided_by_another_gpu_count_is_not_this_candidate_s_number():
    """As the other identity causes: nothing is known of the change, the instrument is at fault, it counts, and the
    change is measured again."""
    assert oc.BENCH_DIVISOR in oc.IDENTITY and oc.WHERE[oc.BENCH_DIVISOR] == ("measure",)
    out = oc.classify(oc.Obs("measure", oc.BENCH_DIVISOR))
    assert (out.verdict, out.cause, out.by, out.streak, out.revisit, out.stop) == (
        oc.NOT_MEASURED,
        "bench_divisor",
        oc.HARNESS,
        oc.PLUS,
        True,
        False,
    )
    assert "bench_divisor" in oc.causes()


def test_how_far_an_iteration_got_is_what_the_streak_reads():
    """An outcome that raises the unmeasured streak says the step that failed; one that starts it again, the step
    the iteration got through; one that holds it, nothing."""
    judged = oc.classify(oc.Obs("judge", oc.JUDGED, judgement=oc.KEEP))
    assert judged.phase == "judge" and oc.step(judged) == 4
    learned = oc.classify(oc.Obs("propose", oc.LEARNED, candidate=False))
    assert learned.streak == oc.RESET and oc.step(learned) == 0, "it stopped in the agent's turn"
    unserved = oc.classify(oc.Obs("admit", oc.NO_SERVED_CHANGE))
    assert oc.step(unserved) == 1
    check = oc.classify(oc.Obs("measure", oc.EVAL_UNREACHABLE, liveness=oc.ANSWERS))
    assert check.streak == oc.PLUS and oc.step(check) == 3, "the step that failed"
    broke = oc.classify(oc.Obs("serve", oc.START_FAILED))
    assert (broke.verdict, broke.fault) == (oc.REVERT, True) and oc.step(broke) == 1, (
        "the change broke the serve: it got through the rules, not through the start"
    )
    assert oc.step(oc.classify(oc.Obs("measure", oc.STOPPED))) is None, "a stop holds the streak"
    assert oc.step(oc.Outcome(oc.KEEP, "judged", oc.NOBODY, oc.RESET)) is None, "not the classifier's: no phase"
    assert judged == oc.Outcome(oc.KEEP, oc.JUDGED, oc.NOBODY, oc.RESET, clean=True), "the phase is no part of it"
