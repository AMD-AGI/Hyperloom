# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The frontier score of each running specialist branch: trend, spend, headroom, Amdahl ceiling, observation."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from hyperloom.contracts.recipe import RecipeDelta
from hyperloom_multibranch.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom_multibranch.contracts.blackboard.peers import Purpose, TestKind, Validity, Verdict
from hyperloom_multibranch.contracts.blackboard.records import (
    JudgementWrite,
    BranchProgress,
    FrontierScore,
    LineageEvent,
    MergeState,
    BlackboardSnapshot,
    PendingCandidate,
    TestRecord,
    Withdrawal,
)
from hyperloom_multibranch.contracts.blackboard.vocab import (
    Conclusion,
    FrontierBasis,
    LineageKind,
    MergeOutcome,
)
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.rsi.archive import longest_root_test_seconds
from hyperloom_multibranch.blackboard.rsi.frontier import (
    CANDIDATE_COMPONENT,
    FRONTIER_V1_LABEL,
    MERGED_COMPONENT,
    MERGED_GAIN_COMPONENT,
    OBSERVATION_SECONDS,
    PROBATION_COMPONENT,
    PROBATION_HOLD,
    PROBATION_TESTS,
    SETTLED_TESTS,
    STALL_BAR_COMPONENT,
    STALLED_COMPONENT,
    STRANDED_COMPONENT,
    STRANDED_HOLD,
    WINDOW_SECONDS,
    Estimate,
    FrontierPolicy,
    FrontierScoring,
    Readings,
    StallBar,
    StopRule,
    envelope_hold,
    enveloped,
    paced,
    probation_event,
    score_at,
    score_progress,
    stall_evidence,
    trend_estimate,
    trend_start,
)
from hyperloom_multibranch.blackboard.rsi.history import DEFAULT_STALL_TESTS
from hyperloom_multibranch.blackboard.rsi.similarity import task_conditions
from hyperloom_multibranch.blackboard.rsi.tests.trees import branch, tree
from hyperloom_multibranch.blackboard.tests.factories import FakeClock, intent, judgement, profile, request, result
from hyperloom_multibranch.blackboard.tests.sessions import METRIC, scripted_session

POLICY = FrontierPolicy(METRIC)
TASK = task_conditions(profile())
PAYS_LATE = tree(
    "late", branch("s1", [(600.0, 2.0), (1800.0, 6.0)], test_times=(0.0, 600.0, 1200.0, 1800.0)), task=TASK
)
PAYS_SOON = tree("soon", branch("s1", [(1800.0, 3.0)], test_times=(0.0, 900.0, 1800.0)), task=TASK)


def _scores(
    snapshot: BlackboardSnapshot, *history: object, policy: FrontierPolicy = POLICY, rule: StopRule | None = None
) -> dict[str, object]:
    return {row.branch: row.frontier for row in score_progress(snapshot, tuple(history), policy, rule)}


def test_a_running_specialist_branch_is_scored_and_the_others_are_not(snapshot: BlackboardSnapshot) -> None:
    scores = _scores(snapshot)

    s1 = scores["s1"]
    assert scores["s2"] is None and scores[INTEGRATION_BRANCH] is None
    assert s1 is not None and s1.expected_gain_pct == pytest.approx(4.0)
    assert s1.basis is FrontierBasis.TREND
    assert s1.components["trend_pct"] == pytest.approx(4.0)
    assert (s1.components["tests"], s1.components["gpu_hours"], s1.components["observing"]) == (2.0, 1200 / 3600, 1.0)
    assert snapshot.baseline is not None
    assert s1.components["headroom_pct"] == pytest.approx((1500.0 - 1040.0) / snapshot.baseline.values[METRIC] * 100.0)
    assert "prior_remaining_pct" not in s1.components


async def test_the_floor_ends_with_the_judges_grace_at_the_explore_tests_that_succeeded_and_were_judged(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    root = tmp_path / "blackboard"
    observer = await scripted_session(root, clock)
    scheduler = LocalBlackboard(root, Writer(Role.SCHEDULER, "scheduler"), clock=clock)
    toolbox, gate = (LocalBlackboard(root, Writer(role, role.value), clock=clock) for role in (Role.TOOLBOX, Role.GATE))
    await scheduler.record_lineage(LineageEvent(LineageKind.OPEN, "s3", from_commit="c1", reason="fill"))
    clock.advance(WINDOW_SECONDS)

    async def ended(request_id: str, validity: Validity, **kinds: object) -> None:
        await toolbox.write_request(request(request_id, intent("s3", "c1", target=request_id), **kinds))
        await toolbox.write_result(result(request_id, validity=validity))

    for n in range(SETTLED_TESTS - 1):
        await ended(f"f{n}", Validity.CANDIDATE_FAILED)
    await ended("p1", Validity.SUCCEEDED, kind=TestKind.PROFILE, purpose=Purpose.PROFILE)
    await toolbox.write_request(request("w1", intent("s3", "c1", target="w1")))
    await toolbox.write_withdrawal(Withdrawal("w1", "branch stopped"))
    await ended("mf1", Validity.MEASUREMENT_FAILED)
    failed = _scores(await observer.snapshot())["s3"]
    for n in range(SETTLED_TESTS - 1):
        await ended(f"j{n}", Validity.SUCCEEDED)
        await gate.write_judgement(
            JudgementWrite(f"j{n}", judgement(0.1, (f"j{n}",), verdict=Verdict.FLAT), Conclusion.RECORDED_ONLY)
        )
    await ended("unjudged", Validity.SUCCEEDED)
    unjudged = _scores(await observer.snapshot())["s3"]
    await gate.write_judgement(
        JudgementWrite("unjudged", judgement(0.1, ("unjudged",), verdict=Verdict.FLAT), Conclusion.RECORDED_ONLY)
    )
    settled = _scores(await observer.snapshot())["s3"]

    assert failed is not None and failed.basis is FrontierBasis.NEW
    assert unjudged is not None and unjudged.basis is FrontierBasis.NEW
    assert settled is not None and settled.basis is FrontierBasis.TREND


def test_the_trend_reaches_back_to_the_branchs_last_four_ended_explore_tests() -> None:
    # c8927ba5's b09 at its stop: a long profile left one explore result in the 37-minute window.
    minute = 60.0
    b09 = branch(
        "b09",
        [(312 * minute, 41.49), (370 * minute, 43.83), (395 * minute, 49.59), (419 * minute, 53.89)],
        ended_times=tuple(when * minute for when in (300, 361, 385, 405, 430)),
    )
    # b03 kept testing and stalled: its last four results all fall inside the window.
    b03 = branch("b03", [(61 * minute, 1.11)], ended_times=tuple(when * minute for when in (137, 144, 153, 159)))
    window = FrontierPolicy(METRIC, window_seconds=37 * minute)

    assert trend_start(b09, 467 * minute, window.window_seconds) == 361 * minute
    assert trend_estimate(b09, 467 * minute, window, Readings()).components["trend_pct"] == pytest.approx(12.40)
    assert trend_estimate(b03, 163 * minute, window, Readings()).components["trend_pct"] == 0.0
    assert trend_start(branch("old", []), 467 * minute, window.window_seconds) == 430 * minute


def _row(snapshot: BlackboardSnapshot, name: str = "s1") -> BranchProgress:
    return next(row for row in snapshot.progress if row.branch == name)


def test_each_scored_branch_carries_its_stall_evidence_under_a_stop_rule_and_none_without(
    snapshot: BlackboardSnapshot,
) -> None:
    s1, plain = _scores(snapshot, rule=StopRule())["s1"], _scores(snapshot)["s1"]

    assert s1 is not None and plain is not None
    components = s1.components
    assert (components[STALLED_COMPONENT], components[STALL_BAR_COMPONENT]) == (1.0, float(DEFAULT_STALL_TESTS))
    assert (components[MERGED_COMPONENT], components[MERGED_GAIN_COMPONENT]) == (1.0, pytest.approx(4.0))
    assert components[CANDIDATE_COMPONENT] == 0.0
    assert PROBATION_COMPONENT not in components and STRANDED_COMPONENT not in components
    assert set(components) - set(plain.components) == {
        STALLED_COMPONENT,
        STALL_BAR_COMPONENT,
        MERGED_COMPONENT,
        MERGED_GAIN_COMPONENT,
        CANDIDATE_COMPONENT,
    }
    assert plain.expected_gain_pct == s1.expected_gain_pct


def test_the_envelope_holds_a_probation_then_a_stranded_lead() -> None:
    assert envelope_hold({PROBATION_COMPONENT: 1.0, STRANDED_COMPONENT: 4.0}) == PROBATION_HOLD
    assert envelope_hold({STRANDED_COMPONENT: 4.0}) == STRANDED_HOLD
    assert envelope_hold({STALLED_COMPONENT: 9.0}) == ""


def _stranded(snapshot: BlackboardSnapshot, tried_on: str) -> BlackboardSnapshot:
    """``snapshot`` with ``s1``'s commit ``c1`` not stackable on ``tried_on``, the integration head left at the root."""

    failed = MergeState(MergeOutcome.NOT_STACKABLE, tried_on)
    committed = tuple(
        dataclasses.replace(item, merged_into=None, last_merge=failed, first_failed_at=1.0)
        if item.commit_id == "c1"
        else item
        for item in snapshot.committed
    )
    progress = tuple(
        dataclasses.replace(row, head_commit="c0", head_value={METRIC: 1000.0})
        if row.branch == INTEGRATION_BRANCH
        else row
        for row in snapshot.progress
    )
    return dataclasses.replace(snapshot, committed=committed, progress=progress)


def test_a_stranded_lead_holds_its_branch_until_its_head_failed_on_this_head_or_it_stalled_two_bars(
    snapshot: BlackboardSnapshot,
) -> None:
    older, here = _stranded(snapshot, "i0"), _stranded(snapshot, "c0")
    bar = StallBar(StopRule(probation_share=0.0), 6)

    held = stall_evidence(older, _row(older), METRIC, bar, young=False)
    assert held[STRANDED_COMPONENT] == pytest.approx(4.0) and envelope_hold(held) == STRANDED_HOLD
    assert STRANDED_COMPONENT not in stall_evidence(here, _row(here), METRIC, bar, young=False)
    stalled = stall_evidence(older, _row(older), METRIC, StallBar(StopRule(probation_share=0.0), 1), young=False)
    assert (stalled[STALLED_COMPONENT], stalled[CANDIDATE_COMPONENT]) == (2.0, 1.0)
    assert STRANDED_COMPONENT not in stalled


def test_a_branch_on_probation_gives_the_scheduler_the_same_event_every_round_of_its_stall(
    snapshot: BlackboardSnapshot,
) -> None:
    row = _row(snapshot)
    drawn = stall_evidence(snapshot, row, METRIC, StallBar(StopRule(probation_share=1.0), 1), young=False)
    held = dataclasses.replace(row, frontier=FrontierScore(0.0, drawn, FrontierBasis.TREND, FRONTIER_V1_LABEL))
    longer = StopRule(probation_tests=6)

    assert probation_event(snapshot, held, longer) == LineageEvent(
        LineageKind.PROBATION,
        "s1",
        commit_id="c1",
        reason="stalled past the stop bar since c1, drawn for probation",
        tests=6,
    )
    assert probation_event(snapshot, held, StopRule()) == probation_event(snapshot, held, StopRule())
    assert probation_event(snapshot, held, StopRule()).tests == PROBATION_TESTS
    assert probation_event(snapshot, dataclasses.replace(held, frontier=None), StopRule()) is None


def test_a_candidate_waiting_for_its_confirm_lifts_the_score_to_its_gain_in_points_of_the_baseline(
    snapshot: BlackboardSnapshot,
) -> None:
    waiting = PendingCandidate("r6", "r6c", "c1", METRIC, 1092.0, 5.0)
    rows = tuple(
        dataclasses.replace(row, pending=(waiting,)) if row.branch == "s1" else row for row in snapshot.progress
    )
    pending = dataclasses.replace(snapshot, progress=rows)

    lifted = _scores(pending)["s1"]
    capped = _scores(dataclasses.replace(pending, profile=profile(roofline_ceiling={METRIC: 1050.0})))["s1"]

    assert lifted is not None and lifted.basis is FrontierBasis.PENDING
    assert lifted.expected_gain_pct == pytest.approx(5.2) and lifted.components["pending_pct"] == pytest.approx(5.2)
    assert capped is not None and capped.basis is FrontierBasis.HEADROOM


async def test_a_young_repair_branch_scores_at_least_the_gain_of_the_blocked_candidate_it_repairs(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    root = tmp_path / "blackboard"
    observer = await scripted_session(root, clock)
    scheduler = LocalBlackboard(root, Writer(Role.SCHEDULER, "scheduler"), clock=clock)
    toolbox, gate = (LocalBlackboard(root, Writer(role, role.value), clock=clock) for role in (Role.TOOLBOX, Role.GATE))

    async def judged(request_id: str, branch: str, verdict: Verdict, conclusion: Conclusion, value: float) -> None:
        await toolbox.write_request(request(request_id, intent(branch, "c1", target=request_id)))
        await toolbox.write_result(result(request_id))
        found = judgement(0.2, (request_id,), verdict=verdict, recorded={METRIC: value})
        await gate.write_judgement(JudgementWrite(request_id, found, conclusion))

    await judged("x1", "s1", Verdict.BLOCKED, Conclusion.REPAIR_REQUESTED, 1092.0)
    opened = LineageEvent(LineageKind.OPEN, "s3", from_commit="c1", reason="repair branch of s1", repairs="x1")
    await scheduler.record_lineage(opened)
    young = _scores(await observer.snapshot())["s3"]
    for n in range(SETTLED_TESTS):
        await judged(f"n{n}", "s3", Verdict.FLAT, Conclusion.RECORDED_ONLY, 1040.0)
    settled = _scores(await observer.snapshot())["s3"]

    assert young is not None and young.basis is FrontierBasis.REPAIR
    assert young.expected_gain_pct == pytest.approx(5.2) and young.components["repairing_pct"] == pytest.approx(5.2)
    assert settled is not None and settled.basis is FrontierBasis.TREND and "repairing_pct" not in settled.components


def test_the_window_holds_four_of_the_longest_root_tests_when_that_is_longer(snapshot: BlackboardSnapshot) -> None:
    root_test = request("b2", intent(INTEGRATION_BRANCH, "c0"), RecipeDelta(), purpose=Purpose.BASELINE)
    timed = TestRecord(root_test, dataclasses.replace(result("b2"), started_at=100.0, finished_at=700.0))
    with_root = dataclasses.replace(snapshot, records=(*snapshot.records, timed))

    assert (longest_root_test_seconds(snapshot), longest_root_test_seconds(with_root)) == (None, 600.0)
    assert paced(POLICY, 600.0).window_seconds == 4 * 600.0
    assert paced(POLICY, 300.0) == POLICY and paced(POLICY, None) == POLICY


def test_the_headroom_caps_the_score_and_observation_keeps_a_floor(snapshot: BlackboardSnapshot) -> None:
    tight = dataclasses.replace(snapshot, profile=profile(roofline_ceiling={METRIC: 1050.0}))
    capped = _scores(tight)["s1"]
    stalled = _scores(snapshot, policy=dataclasses.replace(POLICY, window_seconds=0.0))["s1"]
    unwatched_policy = dataclasses.replace(
        POLICY, window_seconds=0.0, observation_seconds=0.0, new_branch_floor_pct=0.0
    )
    unwatched = _scores(snapshot, policy=unwatched_policy)["s1"]

    assert tight.baseline is not None
    anchor = tight.baseline.values[METRIC]
    assert capped is not None and capped.expected_gain_pct == pytest.approx((1050.0 - 1040.0) / anchor * 100.0)
    assert capped.basis is FrontierBasis.HEADROOM
    assert stalled is not None and stalled.expected_gain_pct == POLICY.observation_floor_pct
    assert stalled.basis is FrontierBasis.OBSERVING
    assert unwatched is not None and unwatched.expected_gain_pct == 0.0
    assert unwatched.basis is FrontierBasis.TREND


def test_a_shorter_session_looks_back_and_observes_for_less_and_a_longer_one_keeps_the_defaults() -> None:
    two_hours = FrontierPolicy.for_budget(METRIC, 2 * 3600.0)
    eight_hours = FrontierPolicy.for_budget(METRIC, 8 * 3600.0)

    assert (two_hours.window_seconds, two_hours.observation_seconds) == (900.0, 1800.0)
    assert (eight_hours.window_seconds, eight_hours.observation_seconds) == (WINDOW_SECONDS, OBSERVATION_SECONDS)
    assert two_hours.metric == METRIC and two_hours.observation_floor_pct == POLICY.observation_floor_pct
    with pytest.raises(ValueError, match="positive"):
        FrontierPolicy.for_budget(METRIC, 0.0)


async def test_the_scoring_is_the_blackboards_progress_query(tmp_path: Path) -> None:
    blackboard = await scripted_session(tmp_path / "blackboard", FakeClock())
    scoring = FrontierScoring(blackboard, POLICY, (PAYS_LATE, PAYS_SOON))

    rows = {row.branch: row for row in await scoring.progress()}
    ruled = FrontierScoring(blackboard, POLICY, (PAYS_LATE, PAYS_SOON), stop_rule=StopRule)
    played = {row.branch: row for row in await ruled.progress()}

    assert rows["s1"].frontier is not None and rows["s1"].frontier.expected_gain_pct == pytest.approx(4.0)
    assert (await scoring.lineage()) == (await blackboard.lineage())
    assert STALLED_COMPONENT not in rows["s1"].frontier.components
    assert played["s1"].frontier is not None and STALLED_COMPONENT in played["s1"].frontier.components


def test_the_envelope_floors_a_young_branchs_own_trend_lifts_it_to_a_pending_gain_and_caps_it() -> None:
    young, settled = branch("s9", []), branch("s9", [], ended_times=(0.0,) * SETTLED_TESTS)

    floored = enveloped(Estimate(-1.0), young, 60.0, POLICY, Readings())
    observed = enveloped(Estimate(0.2, basis=FrontierBasis.OBSERVING), young, 60.0, POLICY, Readings())
    capped = enveloped(Estimate(9.0), settled, 60.0, POLICY, Readings(headroom_pct=2.0, pending_pct=1.0))
    lifted = enveloped(Estimate(0.2), settled, 60.0, POLICY, Readings(pending_pct=1.0))

    assert (floored.expected_gain_pct, floored.basis) == (POLICY.new_branch_floor_pct, FrontierBasis.NEW)
    assert (observed.expected_gain_pct, observed.basis) == (0.2, FrontierBasis.OBSERVING)
    assert (capped.expected_gain_pct, capped.basis) == (2.0, FrontierBasis.HEADROOM)
    assert capped.components == {"pending_pct": 1.0, "headroom_pct": 2.0}
    assert (lifted.expected_gain_pct, lifted.basis) == (1.0, FrontierBasis.PENDING)
    assert score_at(settled, 60.0, POLICY).scorer == FRONTIER_V1_LABEL


async def test_a_round_that_scored_nothing_writes_no_line(tmp_path: Path) -> None:
    blackboard = await scripted_session(tmp_path / "blackboard", FakeClock())
    path = tmp_path / "frontier.jsonl"
    unmeasured = FrontierPolicy("a metric the baseline never recorded")

    await FrontierScoring(blackboard, unmeasured, log=path).progress()

    assert not path.exists()
