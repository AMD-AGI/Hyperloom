# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ladder a playbook climbs: the static check, the replay, the judge's decision points, the challenger sessions."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path

import pytest

from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom_multibranch.blackboard.codec import encode
from hyperloom_multibranch.blackboard.rsi import ladder
from hyperloom_multibranch.blackboard.rsi.archive import SearchTree
from hyperloom_multibranch.blackboard.rsi.ladder import (
    BETTER,
    GAIN_PER_GPU_HOUR,
    JUDGE_SYSTEM_PROMPT,
    MAX_TRIALS,
    PAIR_SECONDS,
    STANDING_FORMAT,
    UNCLEAR,
    DecisionPoint,
    Difference,
    ReplayJudge,
    ReplayStanding,
    StandingRow,
    Trial,
    archived_points,
    decision_points,
    measured,
    moved,
    noise_band,
    pairs,
    r0,
    r1,
    r1_reading,
    r2,
    r2_sessions,
    r3,
    record_standing,
    record_trial,
    replay_standing,
    session_measures,
    session_task,
    settle,
    standing_report,
    standings,
    trial_of,
    trials,
)
from hyperloom_multibranch.blackboard.rsi.playbook import (
    H0,
    Governs,
    Playbook,
    PlaybookNumbers,
    PlaybookPool,
    PlaybookRule,
    replaced,
)
from hyperloom_multibranch.blackboard.rsi.replay import OLD_RULE, OPTIMISTIC, PESSIMISTIC
from hyperloom_multibranch.blackboard.rsi.similarity import TaskConditions, model_name, task_conditions
from hyperloom_multibranch.blackboard.rsi.stops import stop_audit
from hyperloom_multibranch.blackboard.rsi.tests.trees import HOUR, branch, tree
from hyperloom_multibranch.blackboard.tests.factories import profile

MINUTE = 60.0
PATIENT = Playbook("patient", replaced(H0, stall_tests=8).numbers, parent=H0.label, measure="early_stops")
ALIKE = PlaybookRule(Governs.STOP, "Of two branches whose changes are alike, stop the one further behind integration.")
WORSE_OPTIMISTIC, WORSE_PESSIMISTIC = Difference(-2.0, -3.0, -1.0), Difference(-1.0, -1.5, -0.5)


def _judged(*minutes: float) -> tuple[float, ...]:
    return tuple(value * MINUTE for value in minutes)


SESSION = dataclasses.replace(
    tree(
        "s",
        branch(
            "b1",
            [(20 * MINUTE, 3.0)],
            judged_times=_judged(10, 20, 30),
            closed_s=35 * MINUTE,
            stop_reason="judge: lowest expected gain",
        ),
        branch("b2", [], judged_times=_judged(10, 20, 30, 40, 50, 60, 70), closed_s=75 * MINUTE),
        branch("b3", [], opened_s=40 * MINUTE, judged_times=_judged(50, 60, 70, 80)),
    ),
    budget_seconds=4 * HOUR,
    started_at=1000.0,
)


def test_r0_is_the_static_check() -> None:
    assert r0(PATIENT, H0).passed
    found = r0(replaced(H0, stall_tests=20), H0)
    assert not found.passed and found.reason.startswith("stall_tests 20 is outside")


def test_r1_replays_a_number_change_both_ways_and_leaves_the_rest_to_the_rungs_that_can_tell() -> None:
    ruled = Playbook("ruled", rules=(ALIKE,), parent=H0.label)
    tolerant = Playbook("tolerant", replaced(H0, failed_op_limit=3).numbers, parent=H0.label)

    replayed = r1(PATIENT, H0, (SESSION,), runs=3)
    skipped = r1(ruled, H0, (SESSION,), runs=3)
    unplayed = r1(tolerant, H0, (SESSION,), runs=3)

    assert replayed.rung == "R1" and "optimistic" in replayed.reason and "pessimistic" in replayed.reason
    assert skipped.skipped and skipped.passed and skipped.reason.startswith("a rule change")
    assert unplayed.skipped and unplayed.passed and unplayed.reason == "failed_op_limit: the replay does not play it"


#: A stop bar of four judged tests once a grace of three has run, with no probation, and a challenger that waits one
#: test more.
STRICT = Playbook("strict", replaced(H0, stall_tests=4, grace_tests=3, probation_share=0.0).numbers)
WAITING = Playbook("waiting", replaced(STRICT, stall_tests=5).numbers, parent=STRICT.label)


def _close_call(session_id: str) -> SearchTree:
    """A session whose b2 makes its one commit, 0.01 points past b1's, at its fifth judged test: the replay under
    WAITING reaches it in every run, the one under STRICT, which stops b2 after its fourth, in none."""

    stopped = branch(
        "b1",
        [(20 * MINUTE, 3.0)],
        judged_times=_judged(10, 20, 30),
        closed_s=35 * MINUTE,
        stop_reason="judge: lowest expected gain",
    )
    return tree(session_id, stopped, branch("b2", [(50 * MINUTE, 3.01)], judged_times=_judged(10, 20, 30, 40, 50, 60)))


@pytest.mark.parametrize("sessions", [1, 2], ids=["one session", "two sessions"])
def test_too_few_archived_sessions_neither_pass_r1_nor_read_better_however_alike_their_replays(
    monkeypatch: pytest.MonkeyPatch, sessions: int
) -> None:
    monkeypatch.setattr(ladder, "CLOSE_REPLAY_RUNS", 3)
    trees = [_close_call(f"s{n}") for n in range(sessions)]

    replayed, reading = r1(WAITING, STRICT, trees, runs=3), r1_reading(WAITING, STRICT, trees)

    # Every run of every session gains 0.01 points, and an interval bootstrapped over so few sessions is no wider.
    assert reading is not None and (reading.optimistic.low, reading.pessimistic.low) == (pytest.approx(0.01),) * 2
    assert not replayed.passed and replayed.reason.endswith(
        f"; {sessions} of the 3 archived sessions its interval needs"
    )
    assert reading.reading == UNCLEAR


def test_enough_archived_sessions_whose_replays_agree_pass_r1_and_read_better(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ladder, "CLOSE_REPLAY_RUNS", 3)
    trees = [_close_call(f"s{n}") for n in range(3)]

    replayed, reading = r1(WAITING, STRICT, trees, runs=3), r1_reading(WAITING, STRICT, trees)

    assert replayed.passed and replayed.reason == (
        "best gain against strict: optimistic +0.01 points (low +0.01); pessimistic +0.01 points (low +0.01)"
    )
    assert reading is not None and reading.reading == BETTER


def _call(minutes: float, *stopped: str) -> dict[str, object]:
    reply = json.dumps({"stop": [{"branch": name, "reason": "lowest"} for name in stopped]})
    return {"at": 1000.0 + minutes * MINUTE, "prompt": f"view at {minutes:g} min", "reply": reply}


async def test_r2_replays_a_rule_change_with_the_judge_asked_every_round_and_leaves_numbers_to_r1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ladder, "JUDGED_RUNS", 2)
    ruled = Playbook("ruled", rules=(ALIKE,), parent=H0.label)
    systems: set[str] = set()

    async def judge(system: str, prompt: str) -> str:
        systems.add(system)
        return '{"stop": []}'

    replayed = await r2_sessions(ruled, H0, (SESSION,), ReplayJudge(judge))
    skipped = await r2_sessions(PATIENT, H0, (SESSION,), ReplayJudge(judge))

    assert replayed.rung == "R2" and not replayed.passed and systems == {JUDGE_SYSTEM_PROMPT}
    assert replayed.reason.startswith("judged replay of 1 sessions, 2 runs each: best gain +0.00 points against h0")
    assert skipped.skipped and skipped.reason == "a change of numbers: R1 replays it"


def test_the_decision_points_are_the_judges_stops_whose_outcome_is_known() -> None:
    calls = [_call(35, "b1"), _call(75, "b2"), _call(60, "b3"), {"at": "late", "prompt": 1, "reply": "{}"}]

    points = decision_points(SESSION, calls, bar=6)

    # b1: one test past its commit, a stop to undo; b2: seven tests stalled, a stop to keep; b3: two, too few to say.
    assert [(point.branch, point.stalled, point.keep) for point in points] == [("b1", 1, True), ("b2", 7, False)]
    assert points[0].prompt == "view at 35 min" and points[0].at == 35 * MINUTE


def test_the_archived_points_are_those_of_each_session_whose_decisions_the_archive_kept() -> None:
    calls = [_call(35, "b1"), _call(75, "b2"), _call(60, "b3")]
    other = dataclasses.replace(SESSION, session_id="o")

    points = archived_points((SESSION, other), {"s": calls})

    # Too few other sessions to read the stall odds: the bar is the default six, past which b2's seven count.
    assert [(point.session_id, point.branch, point.keep) for point in points] == [("s", "b1", True), ("s", "b2", False)]
    assert archived_points((SESSION, other), {}) == ()


async def test_r2_counts_the_points_each_playbook_gets_right_asked_through_the_judge() -> None:
    undo = DecisionPoint("s", "b1", 60.0, 1, True, "view 1")
    keep = DecisionPoint("s", "b2", 120.0, 7, False, "view 2")
    asked: list[str] = []

    async def judge(system: str, prompt: str) -> str:
        asked.append(prompt)
        stops = [] if "Scheduling playbook patient" in prompt else [{"branch": "b1"}, {"branch": "b2"}]
        return json.dumps({"stop": stops})

    asking = ReplayJudge(judge)

    tie = await r2(PATIENT, H0, (undo, keep), asking)
    ahead = await r2(PATIENT, H0, (undo, undo, keep), asking)
    nothing = await r2(PATIENT, H0, (), asking)

    assert (tie.passed, tie.reason) == (False, "right on 1 of 2 points, h0 on 1")
    assert ahead.passed and ahead.reason == "right on 2 of 3 points, h0 on 1"
    assert nothing.skipped and len(asked) == 10
    assert asked[0].startswith(
        "view 1\n\nThe scheduling playbook to follow in this round:\nScheduling playbook patient"
    )


TASK_KEY = "workload=inferencex model=m budget=240m"
REPEATS = ((3, 1.0), (4, 1.2), (5, 1.4))


def _trial(
    session: str,
    played: str,
    early: float,
    rate: float,
    *,
    at: float = 0.0,
    task: str = TASK_KEY,
    fell_back: bool = False,
    champion: str = H0.label,
) -> Trial:
    return Trial(session, played, champion, task, at, fell_back, {"early_stops": early, GAIN_PER_GPU_HOUR: rate})


def _repeats() -> list[Trial]:
    return [_trial(f"c{n}", H0.label, early, rate, at=n * HOUR) for n, (early, rate) in enumerate(REPEATS)]


def test_r3_crowns_a_playbook_whose_paired_sessions_beat_the_champions_by_more_than_their_noise(
    tmp_path: Path,
) -> None:
    pool = PlaybookPool(tmp_path)
    pool.register(PATIENT)
    for trial in (*_repeats(), *(_trial(f"p{n}", PATIENT.label, 1.0, 1.2, at=n * HOUR + 60) for n in range(2))):
        assert record_trial(pool, trial)
    assert not record_trial(pool, _repeats()[0])

    early = r3(PATIENT, H0, trials(pool))
    record_trial(pool, _trial("p2", PATIENT.label, 1.0, 1.2, at=2 * HOUR + 60))
    ready = r3(PATIENT, H0, trials(pool))
    done = settle(pool, 50.0)

    assert early.skipped and early.reason == "2 of its 3 paired sessions so far"
    assert ready.passed
    assert ready.reason == "early_stops better by 3 over 3 paired sessions, band 1; gain per GPU hour +0, band 0.2"
    assert done == (f"crowned patient: {ready.reason}",) and pool.champion() == PATIENT


def test_a_kept_agentx_trial_from_before_objectives_pairs_and_counts_as_a_p50_session(tmp_path: Path) -> None:
    older, p50 = (
        "workload=agentx model=m budget=240m",
        "workload=agentx objective=p50_interactivity model=m budget=240m",
    )
    pool = PlaybookPool(tmp_path)
    pool.register(PATIENT)
    for n, (early, rate) in enumerate(REPEATS):
        record_trial(pool, _trial(f"c{n}", H0.label, early, rate, at=n * HOUR, task=older))
    for n in range(3):
        record_trial(pool, _trial(f"p{n}", PATIENT.label, 1.0, 1.2, at=n * HOUR + 60, task=p50))

    kept = trials(pool)

    assert len(pairs(PATIENT.label, H0.label, kept)) == 3
    assert r3(PATIENT, H0, kept).passed
    assert ladder.measured(kept, H0.label, p50) == frozenset({"early_stops"})


def test_a_challenger_session_pairs_once_with_the_nearest_champion_session_of_its_task() -> None:
    kept = [
        _trial("c0", H0.label, 3, 1.0, at=0.0),
        _trial("c1", H0.label, 4, 1.0, at=10 * HOUR),
        _trial("x0", H0.label, 4, 1.0, at=HOUR, task="workload=agentx model=m budget=240m"),
        _trial("p0", PATIENT.label, 1, 1.0, at=HOUR),
        _trial("p1", PATIENT.label, 1, 1.0, at=2 * HOUR),
        _trial("p2", PATIENT.label, 1, 1.0, at=3 * HOUR, fell_back=True),
        _trial("p3", PATIENT.label, 1, 1.0, at=4 * HOUR, champion="older"),
        _trial("p4", PATIENT.label, 1, 1.0, at=10 * HOUR + PAIR_SECONDS + 1),
    ]

    found = pairs(PATIENT.label, H0.label, kept)

    assert [(pair.challenger.session_id, pair.champion.session_id) for pair in found] == [("p0", "c0"), ("p1", "c1")]
    assert [pair.difference("early_stops") for pair in found] == [2.0, 3.0]
    assert (
        r3(PATIENT, H0, kept).reason == "2 of its 3 paired sessions so far; 1 of its sessions fell back to the champion"
    )


def test_a_session_that_fell_back_is_no_session_of_the_playbook_it_fell_back_from() -> None:
    later = Playbook(
        "later-grace", replaced(PATIENT, grace_tests=7).numbers, parent=PATIENT.label, measure="early_stops"
    )
    steady = [_trial(f"c{n}", PATIENT.label, 3.0, 1.0, at=n * HOUR) for n in range(2)]
    fell = _trial("f0", PATIENT.label, 9.0, 1.0, at=3 * HOUR, fell_back=True)
    challenger = _trial("l0", later.label, 1.0, 1.0, at=3 * HOUR + 60, champion=PATIENT.label)
    repeats = [_trial(f"r{n}", PATIENT.label, early, rate, at=n * HOUR) for n, (early, rate) in enumerate(REPEATS)]
    paired = [_trial(f"l{n}", later.label, 1.0, 1.2, at=n * HOUR + 60, champion=PATIENT.label) for n in range(3)]
    wild = _trial("f1", PATIENT.label, 20.0, 1.2, at=20 * HOUR, fell_back=True)

    nearest = pairs(later.label, PATIENT.label, [*steady, fell, challenger])
    found = r3(later, PATIENT, [*repeats, *paired, wild])

    # Once patient is champion, f0 and f1, which played h0 after their breach, are none of its sessions: f0 is not the
    # one l0 pairs with though it started nearest, nor a spread of its early stops, and f1 widens no noise band.
    assert [pair.champion.session_id for pair in nearest] == ["c1"]
    assert measured([*steady, fell], PATIENT.label, TASK_KEY) == frozenset()
    assert found.passed and found.reason == (
        "early_stops better by 3 over 3 paired sessions, band 1; gain per GPU hour +0, band 0.2"
    )


def test_the_noise_band_is_the_spread_within_a_task_pooled_over_the_tasks() -> None:
    one = [_trial(f"a{n}", H0.label, value, 1.0, task="a") for n, value in enumerate((3, 4, 5))]
    two = [_trial(f"b{n}", H0.label, value, 1.0, task="b") for n, value in enumerate((10, 12))]

    assert noise_band(one[:2], "early_stops") is None
    assert noise_band(one, "early_stops") == pytest.approx(1.0)
    assert noise_band([*one, *two], "early_stops") == pytest.approx(math.sqrt((2 * 1.0 + 1 * 2.0) / 3))
    assert noise_band(one, "stop_value") is None


def test_a_playbook_retires_once_its_sessions_ran_out_without_beating_the_champion(tmp_path: Path) -> None:
    pool = PlaybookPool(tmp_path)
    pool.register(PATIENT)
    for trial in _repeats():
        record_trial(pool, trial)
    for n in range(MAX_TRIALS):
        record_trial(pool, _trial(f"p{n}", PATIENT.label, 4.0, 1.2, at=n * HOUR + 60))

    (done,) = settle(pool, 50.0)

    assert done.startswith("retired patient: early_stops better by 0 over 3 paired sessions") and pool.on_trial() == ()


def test_the_measures_r3_can_read_are_those_the_champions_sessions_of_the_task_varied_in() -> None:
    later = "workload=inferencex model=m budget=241.5m"
    kept = [
        Trial("c0", H0.label, H0.label, TASK_KEY, 0.0, False, {"early_stops": 0.0, "first_commit_minutes": 30.0}),
        Trial(
            "c1",
            H0.label,
            H0.label,
            later,
            HOUR,
            False,
            {"early_stops": 0.0, "first_commit_minutes": 20.0, "stop_value": 1.0},
        ),
        Trial("p0", PATIENT.label, H0.label, TASK_KEY, HOUR, False, {"early_stops": 2.0, "stop_value": 3.0}),
    ]

    assert measured(kept, H0.label, TASK_KEY) == frozenset({"first_commit_minutes"})
    assert measured(kept[:1], H0.label, TASK_KEY) is None
    assert measured(kept, H0.label, "workload=agentx model=m budget=240m") is None


def test_close_retires_a_playbook_the_latest_replay_reads_worse_both_ways(tmp_path: Path) -> None:
    pool = PlaybookPool(tmp_path)
    pool.register(PATIENT)
    worse = StandingRow(PATIENT.label, WORSE_OPTIMISTIC, WORSE_PESSIMISTIC, PATIENT.numbers, PATIENT.rules)
    record_standing(pool, ReplayStanding("s1", 10.0, H0.label, 3, 50, (worse,)))

    (done,) = settle(pool, 50.0)

    assert done == (
        "retired patient: the scheduling replay at the CLOSE of s1 reads it worse both ways: "
        "optimistic -2.00 (-3.00 to -1.00); pessimistic -1.00 (-1.50 to -0.50)"
    )
    assert pool.on_trial() == ()


@pytest.mark.parametrize(
    ("numbers", "rules"),
    [(H0.numbers, ()), (PATIENT.numbers, (ALIKE,)), (None, ())],
    ids=["the default variant's numbers", "other rules", "a row kept before rows held them"],
)
def test_close_keeps_a_playbook_on_trial_that_only_the_replay_of_another_playbook_of_its_label_reads_worse(
    tmp_path: Path, numbers: PlaybookNumbers | None, rules: tuple[PlaybookRule, ...]
) -> None:
    pool = PlaybookPool(tmp_path)
    pool.register(PATIENT)
    worse = StandingRow(PATIENT.label, WORSE_OPTIMISTIC, WORSE_PESSIMISTIC, numbers, rules)
    record_standing(pool, ReplayStanding("s1", 10.0, H0.label, 3, 50, (worse,)))

    assert settle(pool, 50.0) == ()
    assert [item.label for item in pool.on_trial()] == [PATIENT.label]


def test_a_standing_kept_before_its_rows_held_what_they_replayed_still_reads(tmp_path: Path) -> None:
    pool = PlaybookPool(tmp_path)
    row = {"label": PATIENT.label, "optimistic": encode(WORSE_OPTIMISTIC), "pessimistic": encode(WORSE_PESSIMISTIC)}
    kept = {"session_id": "s1", "at": 10.0, "champion": H0.label, "sessions": 3, "runs": 50, "rows": [row]}
    (pool.root / "replays").mkdir(parents=True)
    (pool.root / "replays" / "s1.json").write_text(
        json.dumps({"format": STANDING_FORMAT, "record": kept}), encoding="utf-8"
    )

    (standing,) = standings(pool)

    assert standing.rows[0].reading == "worse" and not standing.rows[0].replays(PATIENT)


def test_a_trial_or_standing_that_cannot_be_read_is_skipped_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pool = PlaybookPool(tmp_path)
    record_trial(pool, _trial("c0", H0.label, 0.0, 1.0))
    record_standing(pool, ReplayStanding("s1", 10.0, H0.label, 3, 50))
    for folder in ("trials", "replays"):
        (pool.root / folder / "broken.json").write_text("{", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        kept, stood = trials(pool), standings(pool)

    assert [item.session_id for item in kept] == ["c0"] and [item.session_id for item in stood] == ["s1"]
    assert "skipping unreadable trial record" in caplog.text
    assert "skipping unreadable replay standing record" in caplog.text


def test_close_retires_a_playbook_aiming_at_a_measure_the_champions_sessions_never_varied_in(tmp_path: Path) -> None:
    pool = PlaybookPool(tmp_path)
    pool.register(PATIENT)
    for n in range(2):
        record_trial(pool, _trial(f"c{n}", H0.label, 0.0, 1.0, at=n * HOUR))

    untold = settle(pool, 50.0)
    (done,) = settle(pool, 50.0, TASK_KEY)

    assert untold == ()
    assert done == "retired patient: early_stops does not vary in the h0 sessions of its task, so R3 cannot read it"


def test_a_sessions_task_is_its_workload_model_image_sizes_and_budget_and_its_trial_carries_it() -> None:
    model = "Qwen/Qwen3-Next-80B-A3B-Instruct-FP8"
    task = TaskConditions(
        labels={
            "model": model,
            "gpu": "MI355X",
            "framework": "sglang",
            "framework_version": "0.5.4",
            "model_type": "x",
        },
        sizes={"tp": 2.0, "conc": 64.0, "isl": 1024.0, "osl": 1024.0},
    )
    played = dataclasses.replace(SESSION, task=task)

    trial = trial_of(played, stop_audit(played), PATIENT.label, H0.label, fell_back=True)

    assert session_task(played) == (
        f"workload=inferencex model={model_name(model)} gpu=mi355x framework=sglang framework_version=0.5.4 "
        "tp=2 conc=64 isl=1024 osl=1024 budget=240m"
    )
    assert (trial.task, trial.started_at, trial.fell_back) == (session_task(played), 1000.0, True)


def test_agentx_sessions_on_different_objectives_are_different_tasks_and_an_older_one_was_on_p50() -> None:
    def task_of(**overrides: object) -> str:
        conditions = task_conditions(profile(isl=None, osl=None, **overrides))
        return session_task(dataclasses.replace(SESSION, task=conditions))

    p50, total = (task_of(agentx_objective=objective) for objective in AgentXObjective)
    unlabelled = task_conditions(profile(isl=None, osl=None))
    older = TaskConditions({k: v for k, v in unlabelled.labels.items() if k != "objective"}, unlabelled.sizes)

    assert p50 != total and "objective=total_token_throughput" in total
    assert session_task(dataclasses.replace(SESSION, task=older)) == p50


def test_sessions_on_different_prompts_are_different_tasks_and_an_older_one_sent_random_prompts() -> None:
    def task_of(**overrides: object) -> str:
        return session_task(dataclasses.replace(SESSION, task=task_conditions(profile(**overrides))))

    random_prompts, on_a_dataset = task_of(), task_of(dataset="/data/prompts.jsonl")

    assert on_a_dataset == f"{random_prompts} dataset=/data/prompts.jsonl"
    assert task_of(dataset="/data/other.jsonl") not in (random_prompts, on_a_dataset)
    assert "dataset" not in random_prompts


def test_the_replay_standing_reads_every_playbook_against_the_champion_and_keeps_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = PlaybookPool(tmp_path)
    pool.register(PATIENT)
    monkeypatch.setattr(ladder, "CLOSE_REPLAY_RUNS", 2)

    standing, comparisons = replay_standing((SESSION,), pool, session_id="s", at=10.0)

    labels = {row.label for row in standing.rows}
    assert (standing.champion, standing.sessions, standing.runs) == (H0.label, 1, 2)
    assert [comparison.beyond for comparison in comparisons] == [OPTIMISTIC, PESSIMISTIC]
    assert {OLD_RULE, "stall-4", PATIENT.label, "archive"} <= labels and H0.label not in labels
    assert record_standing(pool, standing) and not record_standing(pool, standing)
    assert standings(pool) == (standing,)


def test_what_moved_since_the_last_close_is_read_against_the_same_champion() -> None:
    sure = Difference(1.0, 0.5, 1.5)
    first = ReplayStanding("s", 10.0, H0.label, 1, 2, (StandingRow(OLD_RULE, sure, Difference(1.0, -0.5, 2.0)),))
    second = dataclasses.replace(
        first, session_id="t", at=20.0, rows=(StandingRow(OLD_RULE, sure, Difference(1.0, 0.2, 2.0)),)
    )

    report = standing_report(second, (), first)

    assert (first.readings(), second.readings()) == ({OLD_RULE: UNCLEAR}, {OLD_RULE: BETTER})
    assert moved(first, second) == (f"{OLD_RULE}: unclear -> better",)
    assert moved(dataclasses.replace(first, champion="other"), second) == () == moved(None, second)
    assert f"- better both ways: {OLD_RULE}" in report and "- worse both ways: none" in report
    assert f"Since the CLOSE of s: {OLD_RULE}: unclear -> better." in report
    assert "No earlier CLOSE read the replay against h0." in standing_report(second, (), None)


def test_a_label_whose_rows_replayed_two_playbooks_has_not_moved() -> None:
    sure, unsure = Difference(1.0, 0.5, 1.5), Difference(1.0, -0.5, 2.0)
    other = dataclasses.replace(H0.numbers, stall_tests=5)
    first = ReplayStanding("s", 10.0, H0.label, 1, 2, (StandingRow("stall-5", unsure, unsure, H0.numbers),))
    replayed_again = dataclasses.replace(first, at=20.0, rows=(StandingRow("stall-5", sure, sure, H0.numbers),))
    replayed_other = dataclasses.replace(first, at=20.0, rows=(StandingRow("stall-5", sure, sure, other),))

    assert moved(first, replayed_again) == ("stall-5: unclear -> better",)
    assert moved(first, replayed_other) == ()


def test_a_sessions_measures_are_its_decisions_counted() -> None:
    measures = session_measures(SESSION, stop_audit(SESSION))

    assert measures["early_stops"] == 1.0 and measures["opened_committed"] == pytest.approx(1 / 3)
    assert measures["first_commit_minutes"] == 20.0 and "probation_commits" not in measures
    assert measures[GAIN_PER_GPU_HOUR] == pytest.approx(3.0 / 12.0)
