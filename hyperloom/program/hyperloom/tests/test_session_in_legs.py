# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session that runs in legs. Told when its leg's time is over, it hands itself over one CLOSE grace before that
time: EXPLORE ends itself, any other phase is cut, the session closes inside the leg and its process exits 75. The
next leg takes the session up and goes on with the phase the hand-over left: EXPLORE in the same round, or FINAL
alone."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import signal
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.scheduling import lifecycle, resumption, session_flow
from hyperloom.blackboard.rsi.archive import ARCHIVE_ENV, ARCHIVED
from hyperloom.blackboard.rsi.archive import SKIPPED as STEP_SKIPPED
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.gate import RegressionOutcome
from hyperloom.contracts.measurement import Purpose
from hyperloom.scheduling.budget import SessionBudget
from hyperloom.scheduling.decisions import DecisionKind
from hyperloom.scheduling.exports import NOT_ENDED, STOPPED_IN_A_LEG
from hyperloom.scheduling.final_steps import CHECKS_DIR, CHOSEN_FILE, REGRESSION, REPRODUCTION, SWEEP
from hyperloom.scheduling.phases import FINAL_LEFT
from hyperloom.scheduling.resumption import ResumeRefused, persisted_run, resumable_run
from hyperloom.scheduling.session_types import SessionHost, SessionOutcome
from hyperloom.scheduling.stops import EXIT_HANDED_OVER, SessionStatus, SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import FakeRegressionCheck
from hyperloom.tests import test_skeleton
from hyperloom.tests.test_skeleton import (
    MAPPED,
    ONE_TEST_SECONDS,
    OPENING,
    SETTINGS,
    START,
    TINY_GPU_HOURS,
    KEPT_MAP,
    DossierOutcome,
    DossierStart,
    LeasingToolbox,
    ScriptedCompletion,
    Stage,
    _decisions,
    _merge_confirm_at_the_soft_stop,
    _one_component_agent,
    _pass_wrote,
    _recovery,
    _regression_set_taking,
    _resumed,
    _signalling,
    _slow_final,
    _stage,
)
from hyperloom.workflow import steps

PRELUDE, MAP, EXPLORE, FINAL = session_flow.PHASES
CLOSE, RESUME = "close", "resume"
BUDGET = SessionBudget.from_hours(SETTINGS.max_hours, START)
GRACE = BUDGET.close_grace_seconds
#: What a leg has left for FINAL's validation, CLOSE's grace aside, in the tests of a FINAL that cannot finish:
#: less than one test.
SHORT = GRACE + 0.9 * ONE_TEST_SECONDS
#: When the first leg of those tests is over: that long after the session's EXPLORE ends by its own budget.
SHORT_LEG = BUDGET.explore_end(START, ONE_TEST_SECONDS) + SHORT


class FailingRegressionSet(FakeRegressionCheck):
    """A regression set every commit fails, so FINAL finds no eligible candidate and chooses nothing."""

    async def check_every_case(self, commit: str) -> RegressionOutcome:
        self.every_case.append(commit)
        return RegressionOutcome(False, "every case failed", 1)


async def _leg(stage: Stage, hand_off: float | None, taken_up: bool = False) -> tuple[Stage, SessionOutcome]:
    """One leg of the session of ``stage``, whose time is over at ``hand_off`` (``None``: the leg is told no time):
    the session's first run, or with ``taken_up`` a run that takes it up as ``run --resume`` does, on a stage of its
    own. The stage the leg ran on, and how the leg ended."""

    with pytest.MonkeyPatch.context() as patch:
        if hand_off is not None:
            patch.setattr(test_skeleton, "SessionHost", functools.partial(SessionHost, hand_off=hand_off))
        if not taken_up:
            return stage, await stage.run()
        persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
        resumed = _resumed(stage, persisted.settings)
        return resumed, await resumed.resume(persisted.ended)


def _phase_rows(stage: Stage) -> list[str]:
    return [str(row["reason"]) for row in _decisions(stage) if row["kind"] == "phase"]


def _final_rows(stage: Stage) -> list[dict[str, object]]:
    """FINAL's decisions, one for each FINAL the session ran."""
    return [row for row in _decisions(stage) if row["kind"] == DecisionKind.FINAL.value]


def _flow(stage: Stage) -> steps.Flow:
    return session_flow.open_flow(stage.layout.flow)


def _handed_over(outcome: SessionOutcome) -> bool:
    """Whether ``outcome`` is a session handed over cleanly: not ended, and exit code 75."""
    said = (outcome.stop_reason, outcome.error, outcome.status, outcome.exit_code)
    clean = outcome.close is not None and outcome.close.stop.clean
    return clean and said == (SessionStopReason.LEG_TIME_EXHAUSTED, "", SessionStatus.HANDED_OVER, EXIT_HANDED_OVER)


async def test_a_leg_whose_time_is_over_in_explore_hands_the_session_over_and_the_next_leg_goes_on_with_explore(
    tmp_path: Path,
) -> None:
    stage, hand_off = _stage(tmp_path), START + 1000.0

    _, outcome = await _leg(stage, hand_off)

    assert _handed_over(outcome) and outcome.final is None and EXIT_HANDED_OVER == 75
    assert stage.time.now() <= hand_off, "the session closed inside its leg"
    [explore] = [row for row in _decisions(stage) if row["kind"] == "phase" and row["reason"] == EXPLORE]
    assert explore["detail"]["explore_end"] == explore["detail"]["hand_off"] == hand_off - GRACE  # type: ignore[index]
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, CLOSE], "no FINAL: the session has not ended"
    report = json.loads(stage.layout.report.read_text())
    assert (report["stop_reason"], report["final"]) == (SessionStopReason.LEG_TIME_EXHAUSTED.value, None)
    breakdown = json.loads((stage.layout.reports / "session_breakdown.json").read_text())
    assert breakdown["outcome"]["status"] == SessionStatus.HANDED_OVER.value
    flow = _flow(stage)
    assert session_flow.standing(flow) == (EXPLORE, None), "EXPLORE handed itself over: it is pending again"
    assert steps.latest_state(flow)[0] == 2

    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0 and finished.final is not None and finished.final.chosen is not None
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, CLOSE, RESUME, EXPLORE, FINAL, CLOSE]
    booked, state = steps.latest_state(flow)
    assert booked == len(flow.blocks) == len(session_flow.PHASES), "the same round went on"
    [explored] = [job for job in state["jobs"] if job["kind"] == EXPLORE]
    assert explored["handed_over"] == 1 and explored["state"] == "ended"


async def test_a_leg_whose_time_is_over_in_final_cuts_final_and_the_next_leg_enters_at_final(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    stage.toolbox_type = _slow_final(stage)  # FINAL's validation outlasts the session's budget, and the leg
    hand_off = BUDGET.deadline + 600.0

    _, outcome = await _leg(stage, hand_off)

    assert _handed_over(outcome) and outcome.final is None
    assert hand_off - GRACE <= stage.time.now() <= hand_off, "FINAL was cut one grace before the leg's end"
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE]
    flow = _flow(stage)
    assert session_flow.standing(flow) == (FINAL, SessionStopReason.TIME_EXHAUSTED.value)

    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.stop_reason is SessionStopReason.TIME_EXHAUSTED and finished.exit_code == 0
    assert finished.final is not None and finished.final.chosen is not None
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, RESUME, FINAL, CLOSE], "no EXPLORE again"


async def test_a_leg_whose_explore_ended_of_itself_waits_for_no_merge_past_the_hand_off_and_closes_inside_the_leg(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    # The judge stops the session while a merge's confirm runs. The confirm ends in its time, and the round's
    # regression set then never does: with no leg, EXPLORE waits for that round up to the session's own deadline.
    _merge_confirm_at_the_soft_stop(stage, ONE_TEST_SECONDS / 2)
    _regression_set_taking(stage, asyncio.Event().wait)
    hand_off = BUDGET.deadline - ONE_TEST_SECONDS / 2

    _, outcome = await _leg(stage, hand_off)

    stopped = [row for row in _decisions(stage) if row["kind"] == "judge"][-1]
    assert float(str(stopped["at"])) + ONE_TEST_SECONDS < hand_off - GRACE, (
        "the confirm had its time before the hand-off"
    )
    assert _handed_over(outcome) and outcome.final is None
    assert stage.time.now() <= hand_off, "the session closed inside its leg, not at its own deadline"
    assert await stage.repo.head(INTEGRATION_BRANCH) == await stage.root(), "the merge still being checked is given up"


async def test_a_final_that_cannot_end_a_step_inside_its_leg_does_not_start_it_and_the_next_leg_carries_final_on(
    tmp_path: Path,
) -> None:
    stage, hand_off = _stage(tmp_path), SHORT_LEG

    _, outcome = await _leg(stage, hand_off)

    assert _handed_over(outcome) and outcome.final is None
    assert stage.time.now() < hand_off - GRACE, "FINAL was not cut: it started no test it could not end"
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE]
    [left] = _final_rows(stage)
    assert left["reason"] == FINAL_LEFT and left["detail"]["chosen"] is None  # type: ignore[index]
    steps_left = left["detail"]["left"]  # type: ignore[index]
    assert steps_left and all(names == [SWEEP, REPRODUCTION] for names in steps_left.values()), "each takes a test"
    assert not [request for request in stage.toolbox.requests.values() if request.purpose is Purpose.FINAL]
    assert session_flow.standing(_flow(stage)) == (FINAL, SessionStopReason.TIME_EXHAUSTED.value)
    [attempt] = (stage.layout.final / CHECKS_DIR).iterdir()
    kept = {path.stem for path in attempt.rglob("*.json")}
    assert kept == {REGRESSION}, "the step that took no test ended, and is kept"

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.stop_reason is SessionStopReason.TIME_EXHAUSTED and finished.exit_code == 0
    assert finished.final is not None and finished.final.chosen is not None
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, RESUME, FINAL, CLOSE]
    assert list((stage.layout.final / CHECKS_DIR).iterdir()) == [attempt], "the same validation was carried on"
    assert json.loads((attempt / CHOSEN_FILE).read_text()) == {"chosen": finished.final.chosen.commit}
    assert {path.stem for path in attempt.rglob("*.json")} >= {SWEEP, REGRESSION, REPRODUCTION}
    assert [request for request in resumed.toolbox.requests.values() if request.purpose is Purpose.FINAL]


async def test_a_final_only_leg_starts_no_step_it_cannot_end_inside_its_leg_either(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    assert _handed_over((await _leg(stage, SHORT_LEG))[1])
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
    recovery = _recovery(stage, persisted.settings)
    hand_off = recovery.time.now() + SHORT

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(test_skeleton, "SessionHost", functools.partial(SessionHost, hand_off=hand_off))
        again = await recovery.finish(persisted.ended)

    assert _handed_over(again) and recovery.time.now() < hand_off - GRACE
    assert [row["reason"] for row in _final_rows(stage)] == [FINAL_LEFT, FINAL_LEFT]
    assert not [request for request in recovery.toolbox.requests.values() if request.purpose is Purpose.FINAL]
    assert len(list((stage.layout.final / CHECKS_DIR).iterdir())) == 1, "the same validation, still not ended"


async def test_the_leg_that_ends_the_session_archives_it_and_a_leg_that_hands_it_over_archives_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "rsi"
    monkeypatch.setenv(ARCHIVE_ENV, str(archive))
    stage = _stage(tmp_path)

    assert _handed_over((await _leg(stage, START + 1000.0))[1])

    knowledge = json.loads(stage.layout.report.read_text())["exports"]["knowledge"]
    assert {(step["status"], step["reason"]) for step in knowledge.values()} == {(STEP_SKIPPED, NOT_ENDED)}
    assert not list((archive / "trees").glob("*.json")), "the session has not ended: nothing is archived yet"

    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0
    report = json.loads(stage.layout.report.read_text())
    assert report["exports"]["knowledge"]["archive"]["status"] == ARCHIVED
    assert len(list((archive / "trees").glob("*.json"))) == 1, "the leg that ended the session archived it, once"


def _knowledge(stage: Stage) -> dict[str, dict[str, str]]:
    """The knowledge steps of the latest CLOSE of the session of ``stage``, as its report gives them."""
    steps_said: dict[str, dict[str, str]] = json.loads(stage.layout.report.read_text())["exports"]["knowledge"]
    return steps_said


async def test_a_leg_a_signal_stops_archives_nothing_and_the_leg_that_ends_the_session_archives_every_leg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "rsi"
    monkeypatch.setenv(ARCHIVE_ENV, str(archive))
    stage = _stage(tmp_path)
    stage.steps = _signalling(stage)

    _, stopped = await _leg(stage, BUDGET.deadline + 600.0)

    said = (stopped.stop_reason, stopped.status, stopped.exit_code)
    assert said == (SessionStopReason.SIGNAL, SessionStatus.ABORTED, 1), "as any session a signal stopped"
    assert {(step["status"], step["reason"]) for step in _knowledge(stage).values()} == {
        (STEP_SKIPPED, STOPPED_IN_A_LEG)
    }
    assert not list((archive / "trees").glob("*.json")), "a later leg can take the session up: nothing is archived"

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0 and finished.final is not None and finished.final.chosen is not None
    assert _knowledge(stage)["archive"]["status"] == ARCHIVED
    [tree] = (archive / "trees").glob("*.json")
    archived = {branch["name"] for branch in json.loads(tree.read_text())["tree"]["branches"]}
    assert resumed.sessions.started, "the leg that took the session up opened branches of its own"
    assert set(stage.sessions.started) | set(resumed.sessions.started) <= archived, "the tree holds both legs"


async def test_a_final_only_in_a_leg_ends_a_session_a_signal_stopped_and_archives_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "rsi"
    monkeypatch.setenv(ARCHIVE_ENV, str(archive))
    stage = _stage(tmp_path)
    stage.steps = _signalling(stage)
    assert (await _leg(stage, BUDGET.deadline + 600.0))[1].stop_reason is SessionStopReason.SIGNAL
    assert not list((archive / "trees").glob("*.json"))
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
    recovery = _recovery(stage, persisted.settings)

    with pytest.MonkeyPatch.context() as patch:
        hand_off = recovery.time.now() + SETTINGS.max_hours * 3600
        patch.setattr(test_skeleton, "SessionHost", functools.partial(SessionHost, hand_off=hand_off))
        finished = await recovery.finish(persisted.ended)

    # The run carries the signal the leg before it was stopped by, and was stopped by none: it ends the session.
    assert finished.stop_reason is SessionStopReason.SIGNAL and finished.final is not None
    assert finished.final.chosen is not None and recovery.time.now() < hand_off
    assert _knowledge(stage)["archive"]["status"] == ARCHIVED
    assert len(list((archive / "trees").glob("*.json"))) == 1


def _stopped_in_its_baseline(stage: Stage) -> type[LeasingToolbox]:
    """A toolbox whose first baseline test is still running when the operator stops the session."""

    class StoppedInItsBaseline(LeasingToolbox):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            measure = self.executor.run

            async def run(job: Any) -> Any:
                if job.request.purpose is Purpose.BASELINE and not stage.signalled_at:
                    stage.signalled_at = stage.time.now()
                    os.kill(os.getpid(), signal.SIGTERM)
                    await stage.time.sleep(ONE_TEST_SECONDS)
                return await measure(job)

            self.executor.run = run  # type: ignore[method-assign]

    return StoppedInItsBaseline


async def test_a_leg_a_signal_stops_before_the_baseline_closes_as_a_session_that_is_told_no_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ARCHIVE_ENV, str(tmp_path / "rsi"))
    steps_of = {}
    for name, hand_off in (("in-a-leg", BUDGET.deadline + 600.0), ("told-no-time", None)):
        stage = _stage(tmp_path / name)
        stage.toolbox_type = _stopped_in_its_baseline(stage)
        _, stopped = await _leg(stage, hand_off)
        assert stopped.stop_reason is SessionStopReason.SIGNAL and _phase_rows(stage) == [PRELUDE, CLOSE]
        steps_of[name] = {step: (said["status"], said["reason"]) for step, said in _knowledge(stage).items()}
        with pytest.raises(ResumeRefused, match="recorded no baseline to resume from"):
            await asyncio.to_thread(resumable_run, stage.layout.root)

    # No leg could take the session up, so the leg's close is the one that ends it: it leaves nothing to another.
    assert steps_of["in-a-leg"] == steps_of["told-no-time"]
    assert STOPPED_IN_A_LEG not in {reason for _, reason in steps_of["in-a-leg"].values()}


async def test_a_session_goes_through_as_many_legs_as_its_time_takes(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    _, first = await _leg(stage, START + 700.0)
    assert _handed_over(first)

    second, again = await _leg(stage, None, taken_up=True)
    assert again.exit_code == 0, "a leg that is told no time runs the session to its end"

    # The same session in three legs: the second is told a time too, and hands over again.
    other = _stage(tmp_path / "three")
    assert _handed_over((await _leg(other, START + 700.0))[1])
    resumed = _resumed(other, SETTINGS)
    middle, handed = await _leg(other, resumed.time.now() + 300.0, taken_up=True)
    assert _handed_over(handed) and _phase_rows(other)[-3:] == [RESUME, EXPLORE, CLOSE]
    _, last = await _leg(other, None, taken_up=True)
    assert last.exit_code == 0 and last.final is not None and last.final.chosen is not None
    [explored] = [job for job in steps.latest_state(_flow(other))[1]["jobs"] if job["kind"] == EXPLORE]
    assert explored["handed_over"] == 2, "EXPLORE handed itself over once a leg"
    assert second is not middle


async def test_a_session_handed_over_in_final_with_its_gpu_hours_spent_is_taken_up_by_the_next_leg_at_final(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    # EXPLORE ends for the GPU hours, as a session that ran its course, and FINAL's validation outlasts the leg.
    stage.settings = replace(SETTINGS, max_gpu_hours=TINY_GPU_HOURS)
    stage.judge = ScriptedCompletion([OPENING])
    stage.toolbox_type = _slow_final(stage)
    spent = SessionStopReason.GPU_HOURS_EXHAUSTED.value

    _, outcome = await _leg(stage, BUDGET.deadline + 600.0)

    assert _handed_over(outcome) and outcome.final is None, "exit 75: the next leg is a run --resume"
    assert session_flow.standing(_flow(stage)) == (FINAL, spent), "EXPLORE ended for the GPU hours, and FINAL was cut"

    _, finished = await _leg(stage, None, taken_up=True)

    assert (finished.stop_reason, finished.error, finished.exit_code) == (SessionStopReason.GPU_HOURS_EXHAUSTED, "", 0)
    assert finished.final is not None and finished.final.chosen is not None
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, RESUME, FINAL, CLOSE], "no EXPLORE again"


async def test_a_session_handed_over_in_explore_is_taken_up_by_the_next_leg_though_its_gpu_hours_are_spent(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)

    _, outcome = await _leg(stage, START + 1000.0)

    assert _handed_over(outcome) and session_flow.standing(_flow(stage)) == (EXPLORE, None)
    # By the time the next leg starts, the session has spent all EXPLORE has: the hours ran out after EXPLORE's last
    # look at them, which a manifest with fewer hours stands in for.
    manifest = json.loads(stage.layout.manifest.read_text())
    manifest["settings"]["max_gpu_hours"] = TINY_GPU_HOURS
    stage.layout.manifest.write_text(json.dumps(manifest))

    _, finished = await _leg(stage, None, taken_up=True)

    assert (finished.stop_reason, finished.error, finished.exit_code) == (SessionStopReason.GPU_HOURS_EXHAUSTED, "", 0)
    assert finished.final is not None and finished.final.chosen is not None
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, CLOSE, RESUME, EXPLORE, FINAL, CLOSE], "EXPLORE ended for the hours"


async def test_a_leg_whose_time_is_over_before_prelude_recorded_the_baseline_hands_nothing_over_and_fails(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)

    _, outcome = await _leg(stage, START + 2.0 + GRACE)

    said = (outcome.stop_reason, outcome.status, outcome.exit_code)
    assert said == (SessionStopReason.LEG_TIME_EXHAUSTED, SessionStatus.FAILED, 1), "not 75: no leg could take it up"
    assert outcome.error == lifecycle.NOTHING_TO_HAND_OVER and outcome.final is None
    assert _phase_rows(stage) == [PRELUDE, CLOSE] and session_flow.standing(_flow(stage)) == (PRELUDE, None)
    report = json.loads(stage.layout.report.read_text())
    assert (report["stop_reason"], report["error"]) == (
        SessionStopReason.LEG_TIME_EXHAUSTED.value,
        lifecycle.NOTHING_TO_HAND_OVER,
    )
    breakdown = json.loads((stage.layout.reports / "session_breakdown.json").read_text())
    assert breakdown["outcome"]["status"] == SessionStatus.FAILED.value
    # What the exit code said and what a resume says agree: there is no baseline to go on from.
    with pytest.raises(ResumeRefused, match="recorded no baseline to resume from; start a new session"):
        await asyncio.to_thread(resumable_run, stage.layout.root)


async def test_a_session_that_was_to_stop_after_its_map_is_taken_up_by_the_next_leg_which_makes_the_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    map_file, dossier = _pass_wrote(tmp_path)
    stage = _stage(tmp_path)

    async def outlasting_the_leg(start: DossierStart) -> DossierOutcome:
        await stage.time.sleep(2 * SETTINGS.max_hours * 3600)
        return DossierOutcome(map_file, dossier, MAPPED)

    async def mapping(start: DossierStart) -> DossierOutcome:
        return DossierOutcome(map_file, dossier, MAPPED)

    monkeypatch.setattr(lifecycle, "component_agents", _one_component_agent)
    stage.settings = replace(SETTINGS, agents=("/agents/component",), stop_after_map=True)
    stage.dossier_pass = outlasting_the_leg

    _, outcome = await _leg(stage, BUDGET.deadline - 100.0)

    assert _handed_over(outcome) and session_flow.standing(_flow(stage)) == (MAP, None), "cut in its dossier pass"
    assert not (stage.layout.agent_map / KEPT_MAP).exists()

    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.dossier_pass = mapping
    finished = await resumed.resume(persisted.ended)

    assert (finished.stop_reason, finished.error, finished.exit_code) == (SessionStopReason.MAPPED, "", 0)
    assert (stage.layout.agent_map / KEPT_MAP).read_text() == map_file.read_text()
    assert session_flow.standing(_flow(stage)) == (None, None)
    # It ended, with its map: a resume has nothing to go on with, as for any session that was to stop there.
    with pytest.raises(ResumeRefused, match="was to stop once its map was made"):
        await asyncio.to_thread(resumable_run, stage.layout.root)


async def test_a_final_only_that_chose_nothing_ends_the_round_in_the_flow_and_a_later_resume_explores_again(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.toolbox_type, stage.regression = _slow_final(stage), FailingRegressionSet()
    assert _handed_over((await _leg(stage, BUDGET.deadline + 600.0))[1])
    cut = (FINAL, SessionStopReason.TIME_EXHAUSTED.value)
    assert session_flow.standing(_flow(stage)) == cut, "EXPLORE was over, and the leg cut FINAL"
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
    recovery = _recovery(stage, persisted.settings)
    recovery.regression = FailingRegressionSet()

    finished = await recovery.finish(persisted.ended)

    assert finished.final is not None and finished.final.chosen is None, "FINAL ran to its end and chose nothing"
    assert _handed_over(finished), "the session stays handed over"
    assert session_flow.standing(_flow(stage)) == (None, None), "its round is over in the flow, as in the report"

    again = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, again.settings)
    outcome = await resumed.resume(again.ended, extend_hours=1.0)

    assert outcome.final is not None and outcome.final.chosen is not None
    assert resumed.sessions.started, "EXPLORE opened branches: the session explored again"
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, FINAL, CLOSE, RESUME, EXPLORE, FINAL, CLOSE]
    blocks = [block["id"] for block in _flow(stage).blocks]
    assert blocks == [PRELUDE, MAP, EXPLORE, FINAL, "map-2", "explore-2", "final-2"], "a round of its own"


async def test_a_final_only_whose_final_left_steps_leaves_its_block_pending_and_the_next_leg_enters_at_final(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    assert _handed_over((await _leg(stage, SHORT_LEG))[1])
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
    recovery = _recovery(stage, persisted.settings)

    with pytest.MonkeyPatch.context() as patch:
        hand_off = recovery.time.now() + SHORT
        patch.setattr(test_skeleton, "SessionHost", functools.partial(SessionHost, hand_off=hand_off))
        again = await recovery.finish(persisted.ended)

    assert _handed_over(again) and again.final is None, "FINAL has steps left: it has not ended"
    pending = (FINAL, SessionStopReason.TIME_EXHAUSTED.value)
    assert session_flow.standing(_flow(stage)) == pending, "so its block is booked nothing"

    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.final is not None and finished.final.chosen is not None and finished.exit_code == 0
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, FINAL, CLOSE, RESUME, FINAL, CLOSE], "no EXPLORE"


async def test_a_resume_of_a_session_that_stands_at_final_says_that_final_runs_and_warns_of_no_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Past its deadline a resumed session ends at once, and the resume's line on the time it has left warns of
    that. A session whose EXPLORE had ended and whose FINAL was cut does not end so: its run enters at FINAL, which
    the deadline does not cut. The resume says that, and warns of nothing."""

    stage = _stage(tmp_path)
    stage.toolbox_type = _slow_final(stage, interrupt=True)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    assert session_flow.final_is_next(stage.layout.flow)
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)

    with caplog.at_level(logging.INFO, logger=resumption.__name__):
        outcome = await resumed.resume(persisted.ended)

    said = [record for record in caplog.records if record.name == resumption.__name__]
    assert "which leaves it 0.00 h" in said[0].getMessage(), "the session's deadline had passed"
    assert [record.levelname for record in said[1:]] == ["INFO"] and resumption.FINAL_ALONE in said[1].getMessage()
    assert outcome.final is not None and outcome.final.chosen is not None and outcome.exit_code == 0
