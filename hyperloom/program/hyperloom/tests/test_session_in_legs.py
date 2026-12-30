# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session that runs in legs. Told when its leg's time is over, it hands itself over one CLOSE grace before that
time: EXPLORE ends itself, FINAL starts no step that would end later, any other phase is cut, the session closes inside
the leg and its process exits 75. The next leg takes the session up and goes on with the phase the hand-over left:
EXPLORE in the same round, or FINAL alone, with the steps that ended. A session that is told no time runs as it always did."""

from __future__ import annotations

import asyncio
import functools
import json
import math
import os
import re
import signal
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.scheduling import final, lifecycle, session_flow
from hyperloom.blackboard.rsi.archive import ARCHIVE_ENV, ARCHIVED
from hyperloom.blackboard.rsi.archive import SKIPPED as STEP_SKIPPED
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Role
from hyperloom.contracts.measurement import Purpose, TestKind
from hyperloom.contracts.toolbox import QueueState
from hyperloom.scheduling.budget import SessionBudget
from hyperloom.scheduling.decisions import DecisionKind
from hyperloom.scheduling.exports import NOT_ENDED, STOPPED_IN_A_LEG
from hyperloom.scheduling.final_root import COLD_START, ROOT_LABEL
from hyperloom.scheduling.final_steps import (
    ACCURACY,
    CHECKS_DIR,
    CHOSEN_FILE,
    REGRESSION,
    REPRODUCTION,
    SWEEP,
    FinalRecords,
)
from hyperloom.scheduling.leg_watch import NOTHING_TO_HAND_OVER, LegWatch
from hyperloom.scheduling.phases import FINAL_LEFT
from hyperloom.scheduling.resumption import ResumeRefused, persisted_run, resumable_run
from hyperloom.scheduling.session_types import SessionHost, SessionOutcome
from hyperloom.scheduling.stops import (
    EXIT_HANDED_OVER,
    SessionStatus,
    SessionStopper,
    SessionStopReason,
    StopReport,
)
from hyperloom.scheduling.tests.peer_fakes import VirtualClock
from hyperloom.session.layout import SessionLayout
from hyperloom.session.processes import ProcessRecord
from hyperloom.session.settings import Workload
from hyperloom.tests import test_skeleton
from hyperloom.tests.test_session_as_a_flow import FailingRegressionSet
from hyperloom.tests.test_skeleton import (
    AGENTX,
    MAPPED,
    ONE_TEST_SECONDS,
    OPENING,
    SCRIPTS,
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
#: What a leg has left when its FINAL begins, in the tests of a FINAL that cannot end a step: less than one test
#: before the hand-off.
SHORT = GRACE + 0.9 * ONE_TEST_SECONDS
#: When the first leg of those tests is over: that long after the session's EXPLORE ends by its own budget.
SHORT_LEG = BUDGET.explore_end(START, ONE_TEST_SECONDS) + SHORT


async def _leg(
    stage: Stage, hand_off: float | None, taken_up: bool = False, **how: float
) -> tuple[Stage, SessionOutcome]:
    """One leg of the session of ``stage``, whose time is over at ``hand_off`` (``None``: the leg is told no time):
    the session's first run, or with ``taken_up`` a run that takes it up as ``run --resume`` does with ``how``, on a
    stage of its own. The stage the leg ran on, and how the leg ended."""

    with pytest.MonkeyPatch.context() as patch:
        if hand_off is not None:
            patch.setattr(test_skeleton, "SessionHost", functools.partial(SessionHost, hand_off=hand_off))
        if not taken_up:
            return stage, await stage.run()
        persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
        resumed = _resumed(stage, persisted.settings)
        return resumed, await resumed.resume(persisted.ended, **how)


def _phase_rows(stage: Stage) -> list[str]:
    return [str(row["reason"]) for row in _decisions(stage) if row["kind"] == "phase"]


def _final_rows(stage: Stage) -> list[dict[str, Any]]:
    """FINAL's decisions, one for each FINAL that was not cut."""
    return [row for row in _decisions(stage) if row["kind"] == DecisionKind.FINAL.value]


def _final_tests(stage: Stage) -> list[Any]:
    return [request for request in stage.toolbox.requests.values() if request.purpose is Purpose.FINAL]


async def _final_only(stage: Stage, seconds: float, toolbox_type: Any = None) -> tuple[Stage, SessionOutcome]:
    """A ``final-only`` over the session of ``stage``, in a leg whose time is over ``seconds`` after it starts."""

    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
    recovery = _recovery(stage, persisted.settings)
    if toolbox_type is not None:
        recovery.toolbox_type = toolbox_type(recovery)
    with pytest.MonkeyPatch.context() as patch:
        hand_off = recovery.time.now() + seconds
        patch.setattr(test_skeleton, "SessionHost", functools.partial(SessionHost, hand_off=hand_off))
        return recovery, await recovery.finish(persisted.ended)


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


@pytest.mark.parametrize(
    ("workload", "with_tests"),
    [(SETTINGS.workload, {SWEEP, REPRODUCTION}), (AGENTX, {ACCURACY, REPRODUCTION})],
    ids=["inferencex", "agentx"],
)
async def test_a_final_that_cannot_end_a_step_inside_its_leg_does_not_start_it_and_the_next_leg_carries_final_on(
    tmp_path: Path, workload: Workload, with_tests: set[str]
) -> None:
    stage, hand_off = _stage(tmp_path), SHORT_LEG
    stage.settings, stage.scripts = replace(stage.settings, workload=workload), SCRIPTS

    _, outcome = await _leg(stage, hand_off)

    assert _handed_over(outcome) and outcome.final is None
    assert stage.time.now() < hand_off - GRACE, "FINAL was not cut: it started no test it could not end"
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE]
    [left] = _final_rows(stage)
    assert left["reason"] == FINAL_LEFT and left["detail"]["chosen"] is None
    steps_left = left["detail"]["left"]
    root_left = steps_left.pop(ROOT_LABEL)
    assert root_left == [COLD_START.name]
    assert steps_left and all(set(names) == with_tests for names in steps_left.values()), "each takes a test"
    assert not _final_tests(stage)
    assert session_flow.standing(_flow(stage)) == (FINAL, SessionStopReason.TIME_EXHAUSTED.value)
    [attempt] = (stage.layout.final / CHECKS_DIR).iterdir()
    kept = {path.stem for path in attempt.rglob("*.json")}
    assert REGRESSION in kept and not kept & with_tests, "a step that took no test is kept"

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.stop_reason is SessionStopReason.TIME_EXHAUSTED and finished.exit_code == 0
    assert finished.final is not None and finished.final.chosen is not None and _final_tests(resumed)
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, RESUME, FINAL, CLOSE]
    assert list((stage.layout.final / CHECKS_DIR).iterdir()) == [attempt], "the same validation was carried on"
    assert json.loads((attempt / CHOSEN_FILE).read_text()) == {"chosen": finished.final.chosen.commit}


async def test_final_counts_on_as_many_tests_at_once_as_the_toolbox_would_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reproduction, a test, and the sweep, two, end in this leg side by side, and not one after the other."""

    started = []
    for free in (1, 2):

        async def queue_state(_: object, free: int = free) -> QueueState:
            return QueueState(idle_test_slots=free)

        stage = _stage(tmp_path / str(free))
        assert _handed_over((await _leg(stage, SHORT_LEG))[1])
        with monkeypatch.context() as patch:
            patch.setattr(LeasingToolbox, "queue_state", queue_state)
            recovery, _ = await _final_only(stage, GRACE + 2.75 * ONE_TEST_SECONDS, _slow_final)
        started.append(len(_final_tests(recovery)))

    assert started == [1, 2]


async def test_a_final_only_that_leaves_steps_leaves_its_block_pending_and_the_next_leg_enters_at_final(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    assert _handed_over((await _leg(stage, SHORT_LEG))[1])

    recovery, again = await _final_only(stage, GRACE + 1.5 * ONE_TEST_SECONDS)

    assert _handed_over(again) and again.final is None, "FINAL has steps left: it has not ended"
    assert [row["reason"] for row in _final_rows(stage)] == [FINAL_LEFT, FINAL_LEFT]
    assert set(_final_rows(stage)[-1]["detail"]["left"]["integration"]) == {SWEEP}
    assert [request.kind for request in _final_tests(recovery)] == [TestKind.TEST] * len(_final_tests(recovery))
    pending = (FINAL, SessionStopReason.TIME_EXHAUSTED.value)
    assert session_flow.standing(_flow(stage)) == pending, "so its block is not booked"

    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.final is not None and finished.final.chosen is not None and finished.exit_code == 0
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, FINAL, CLOSE, RESUME, FINAL, CLOSE], "no EXPLORE"


def _without_headway(outcome: SessionOutcome) -> bool:
    """Whether ``outcome`` is a leg that ended for its time and failed: no leg like it is to follow."""
    said = (outcome.stop_reason, outcome.status, outcome.exit_code)
    return outcome.final is None and said == (SessionStopReason.LEG_TIME_EXHAUSTED, SessionStatus.FAILED, 1)


@pytest.mark.parametrize("command", ["final-only", "run --resume"])
async def test_a_leg_of_final_alone_too_short_for_any_step_fails_and_says_how_long_a_leg_must_be(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Every leg of that length would end as this one: handed over, the session would go from leg to leg for ever."""

    archive = tmp_path / "rsi"
    monkeypatch.setenv(ARCHIVE_ENV, str(archive))
    stage = _stage(tmp_path)
    assert _handed_over((await _leg(stage, SHORT_LEG))[1]), "FINAL had what EXPLORE left of this leg: it is handed over"

    async def leg(seconds: float) -> SessionOutcome:
        if command == "final-only":
            return (await _final_only(stage, seconds))[1]
        return (await _leg(stage, _resumed(stage, SETTINGS).time.now() + seconds, taken_up=True))[1]

    short = await leg(SHORT)

    assert _without_headway(short), "not 75"
    said = re.search(
        r"in this leg of (\d+) minutes: the sweep of .* takes (\d+), so a leg needs (\d+) minutes", short.error
    )
    assert said is not None, short.error
    had, takes, needs = map(int, said.groups())
    assert had == math.ceil(SHORT / 60) and needs > max(had, takes)
    assert json.loads(stage.layout.report.read_text())["error"] == short.error
    assert session_flow.standing(_flow(stage)) == (FINAL, SessionStopReason.TIME_EXHAUSTED.value)
    assert {step["reason"] for step in _knowledge(stage).values()} == {NOT_ENDED}, "a longer leg goes on with it"

    longer = await leg(needs * 60.0)

    assert _handed_over(longer) or longer.exit_code == 0
    kept = {path.stem for path in (stage.layout.final / CHECKS_DIR).rglob("*.json")}
    assert kept & {SWEEP, REPRODUCTION}, "a step that takes a test ended"


async def test_legs_of_final_alone_on_two_nodes_in_turn_do_not_go_on_for_ever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each leg can end a reproduction and no sweep, and one of another node is measured again: the second leg has
    nothing the first had not, and the next would have nothing either."""

    stage = _stage(tmp_path)
    assert _handed_over((await _leg(stage, SHORT_LEG))[1])

    async def leg(node: str, seconds: float) -> SessionOutcome:
        monkeypatch.setattr(final, "FinalRecords", lambda directory, _node: FinalRecords(directory, node))
        return (await _final_only(stage, seconds))[1]

    seconds = GRACE + 1.5 * ONE_TEST_SECONDS
    assert _handed_over(await leg("node-a", seconds)), "a step ended that no leg had ended"
    second = await leg("node-b", seconds)

    assert _without_headway(second), "not 75"
    said = re.search(r"measured again what a leg on another node had.* so a leg needs (\d+) minutes", second.error)
    assert said is not None and "NODE_NAME" in second.error, second.error

    ended = await leg("node-c", int(said[1]) * 60.0)

    assert ended.final is not None and ended.final.chosen is not None, "a leg of that length ends FINAL on any node"


async def test_a_final_only_that_its_leg_cuts_with_no_step_ended_fails_and_a_longer_leg_goes_on_with_it(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.toolbox_type = _slow_final(stage)
    assert _handed_over((await _leg(stage, BUDGET.deadline + 600.0))[1])
    seconds = GRACE + 4 * ONE_TEST_SECONDS

    recovery, again = await _final_only(stage, seconds, _slow_final)

    assert _without_headway(again) and _final_tests(recovery), "its tests took longer than any of the session's"
    assert "had not ended when that time was over: it needs a longer leg" in again.error
    assert session_flow.standing(_flow(stage)) == (FINAL, SessionStopReason.TIME_EXHAUSTED.value)

    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0 and finished.final is not None and finished.final.chosen is not None
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, FINAL, CLOSE, RESUME, FINAL, CLOSE], "no EXPLORE"


async def test_the_leg_s_time_cuts_no_phase_that_ends_itself_and_what_runs_after_it_at_once(tmp_path: Path) -> None:
    """EXPLORE ends itself by then, and is not cut while it stops its branches; a FINAL it is late for is."""
    time = VirtualClock(START)
    watch = LegWatch(SessionLayout(tmp_path), time.clock, START + 100.0)

    with watch.ends_itself():
        over = asyncio.ensure_future(watch.over(20.0))
        await time.sleep(90.0)
        assert not over.done()
    await time.sleep(0.0)

    assert over.done()


async def test_a_session_that_is_told_no_time_goes_as_one_whose_leg_outlasts_it(tmp_path: Path) -> None:
    """The watch changes nothing of a session it does not cut: the same decisions at the same times, and the same end."""

    def said(stage: Stage) -> list[tuple[object, ...]]:
        return [(row["kind"], row["reason"], row["at"], row.get("branch")) for row in _decisions(stage)]

    alone, alone_ended = await _leg(_stage(tmp_path / "told-none"), None)
    leg, leg_ended = await _leg(_stage(tmp_path / "in-a-long-leg"), BUDGET.deadline + 24 * 3600.0)

    assert said(alone) == said(leg) and alone_ended.exit_code == leg_ended.exit_code == 0
    assert alone_ended.stop_reason is leg_ended.stop_reason
    [explore] = [row for row in _decisions(alone) if row["kind"] == "phase" and row["reason"] == EXPLORE]
    assert "hand_off" not in explore["detail"]  # type: ignore[operator]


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


async def test_a_leg_whose_stop_left_something_behind_fails_and_archives_nothing_a_later_leg_could_add_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "rsi"
    monkeypatch.setenv(ARCHIVE_ENV, str(archive))
    stage = _stage(tmp_path)
    left = StopReport((ProcessRecord(4242, 4242, 0.0, "b01", ("sleep", "600"), "scope"),), None)

    async def unclean(*_: object) -> StopReport:
        return left

    with monkeypatch.context() as patch:
        patch.setattr(SessionStopper, "stop_everything", unclean)
        _, failed = await _leg(stage, START + 1000.0)

    said = (failed.stop_reason, failed.status, failed.exit_code)
    assert said == (SessionStopReason.LEG_TIME_EXHAUSTED, SessionStatus.FAILED, 1), "the chain of legs stops here"
    assert {step["reason"] for step in _knowledge(stage).values()} == {NOT_ENDED}
    assert not list((archive / "trees").glob("*.json"))

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0 and _knowledge(stage)["archive"]["status"] == ARCHIVED
    [tree] = (archive / "trees").glob("*.json")
    archived = {branch["name"] for branch in json.loads(tree.read_text())["tree"]["branches"]}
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
    assert outcome.error == NOTHING_TO_HAND_OVER and outcome.final is None
    assert _phase_rows(stage) == [PRELUDE, CLOSE] and session_flow.standing(_flow(stage)) == (PRELUDE, None)
    report = json.loads(stage.layout.report.read_text())
    assert (report["stop_reason"], report["error"]) == (
        SessionStopReason.LEG_TIME_EXHAUSTED.value,
        NOTHING_TO_HAND_OVER,
    )
    breakdown = json.loads((stage.layout.reports / "session_breakdown.json").read_text())
    assert breakdown["outcome"]["status"] == SessionStatus.FAILED.value
    # What the exit code said and what a resume says agree: there is no baseline to go on from.
    with pytest.raises(ResumeRefused, match="recorded no baseline to resume from; start a new session"):
        await asyncio.to_thread(resumable_run, stage.layout.root)


async def test_a_leg_over_in_the_root_s_accuracy_test_does_not_say_a_later_leg_archives_the_session(
    tmp_path: Path,
) -> None:
    """The gate's baseline is on the blackboard by then, but no leg can take the session up from it."""
    stage = _stage(tmp_path)
    stage.settings = replace(stage.settings, workload=AGENTX)

    class LongAccuracy(LeasingToolbox):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            measure = self.executor.run

            async def run(job: Any) -> Any:
                if job.request.kind is TestKind.ACCURACY:
                    await stage.time.sleep(100 * ONE_TEST_SECONDS)
                return await measure(job)

            self.executor.run = run  # type: ignore[method-assign]

    stage.toolbox_type = LongAccuracy

    _, outcome = await _leg(stage, BUDGET.deadline - 5.0)

    assert (await stage.handle(Role.OBSERVER).snapshot()).baseline is not None
    assert (outcome.exit_code, outcome.error) == (1, NOTHING_TO_HAND_OVER)
    assert NOT_ENDED not in {step["reason"] for step in _knowledge(stage).values()}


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


@pytest.mark.parametrize("before", ["cut in EXPLORE", "handed over in EXPLORE", "FINAL chose nothing"])
async def test_a_final_only_before_the_flow_s_final_leaves_its_steps_to_a_resume_that_goes_on_with_final(
    tmp_path: Path, before: str
) -> None:
    """A ``final-only`` finishes a session that was not at its FINAL, in a leg that has no time for every step. The
    next leg's ``run --resume`` ends that FINAL. It does not explore."""

    stage = _stage(tmp_path)
    if before == "handed over in EXPLORE":
        assert _handed_over((await _leg(stage, START + 1000.0))[1])
    else:
        stage.steps = _signalling(stage)
        assert (await _leg(stage, BUDGET.deadline + 600.0))[1].stop_reason is SessionStopReason.SIGNAL
    if before == "FINAL chose nothing":
        persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
        resumed = _resumed(stage, persisted.settings)
        resumed.regression = FailingRegressionSet()
        nothing = await resumed.resume(persisted.ended)
        assert nothing.final is not None and nothing.final.chosen is None
        assert session_flow.standing(_flow(stage)) == (None, None)
    ended = json.loads(stage.layout.report.read_text())["stop_reason"]

    recovery, left = await _final_only(stage, GRACE + 1.5 * ONE_TEST_SECONDS)

    assert _handed_over(left) and _final_tests(recovery), "one step ended, and one is left"
    assert session_flow.standing(_flow(stage)) == (FINAL, ended), "the flow stands at the FINAL that was begun"

    rows = len(_phase_rows(stage))
    resumed, finished = await _leg(stage, None, taken_up=True)

    assert _phase_rows(stage)[rows:] == [RESUME, FINAL, CLOSE] and not resumed.sessions.started, "no EXPLORE"
    assert finished.final is not None and finished.final.chosen is not None
    assert finished.stop_reason.value == ended, "it ends as the session had when it was finished"
    before_it = recovery.toolbox.requests
    asked = {test.kind for rid, test in resumed.toolbox.requests.items() if rid not in before_it}
    assert asked == {TestKind.SWEEP}, "the reproduction, which ended, is not run again"
    assert session_flow.standing(_flow(stage)) == (None, None), "that FINAL ended the round"


async def test_a_final_only_in_a_leg_that_chose_nothing_before_the_flow_s_final_is_explored_after(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.steps = _signalling(stage)
    assert (await _leg(stage, BUDGET.deadline + 600.0))[1].stop_reason is SessionStopReason.SIGNAL
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
    recovery = _recovery(stage, persisted.settings)
    recovery.regression = FailingRegressionSet()
    with pytest.MonkeyPatch.context() as patch:
        hand_off = recovery.time.now() + SETTINGS.max_hours * 3600
        patch.setattr(test_skeleton, "SessionHost", functools.partial(SessionHost, hand_off=hand_off))
        nothing = await recovery.finish(persisted.ended)
    assert nothing.final is not None and nothing.final.chosen is None

    resumed, outcome = await _leg(stage, None, taken_up=True)

    assert outcome.final is not None and outcome.final.chosen is not None
    assert EXPLORE in _phase_rows(stage)[_phase_rows(stage).index(RESUME) :] and resumed.sessions.started


async def test_a_final_only_that_is_told_no_time_books_nothing_before_the_flow_s_final(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    stage.steps = _signalling(stage)
    assert (await _leg(stage, None))[1].stop_reason is SessionStopReason.SIGNAL
    stood = steps.latest_state(_flow(stage))
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)

    finished = await _recovery(stage, persisted.settings).finish(persisted.ended)

    assert finished.final is not None and finished.final.chosen is not None
    assert steps.latest_state(_flow(stage)) == stood


async def test_a_close_that_cannot_be_booked_in_the_flow_still_ends_with_its_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The report is written before the close is booked. A flow that cannot take the booking costs the booking: the
    session reads as not closed, and everything after the report goes on."""

    def full(*_: object, **__: object) -> None:
        raise OSError("no space left on device")

    stage = _stage(tmp_path)
    monkeypatch.setattr(session_flow, "leave_closed", full)

    outcome = await stage.run()

    assert outcome.exit_code == 0 and outcome.close is not None and stage.layout.report.is_file()
    assert "is not booked in the session's flow" in caplog.text and session_flow.closed(_flow(stage)) is None


@pytest.mark.parametrize("seconds", [-600.0, 0.5 * GRACE, GRACE])
async def test_a_leg_of_explore_with_no_time_for_anything_fails_and_says_how_long_a_leg_must_be(
    tmp_path: Path, seconds: float
) -> None:
    """The next leg like it would do nothing either, with as much of the session's time left."""

    stage = _stage(tmp_path)
    assert _handed_over((await _leg(stage, START + 1000.0))[1])
    rows = len(_phase_rows(stage))

    resumed = _resumed(stage, SETTINGS)
    resumed, short = await _leg(stage, resumed.time.now() + seconds, taken_up=True)

    assert _without_headway(short) and not resumed.sessions.started, "not 75"
    said = re.search("had no time to run anything: a leg needs more than ([0-9]+) minutes", short.error)
    assert said is not None, short.error
    assert json.loads(stage.layout.report.read_text())["error"] == short.error
    assert FINAL not in _phase_rows(stage)[rows:] and session_flow.standing(_flow(stage)) == (EXPLORE, None)

    start = _resumed(stage, SETTINGS).time.now()
    _, longer = await _leg(stage, start + (int(said.group(1)) + 1) * 60.0, taken_up=True)
    assert _handed_over(longer), "it explored"


async def test_a_session_whose_stop_takes_all_the_time_it_has_is_over_when_its_leg_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The branches stop slowly at the end of EXPLORE, and CLOSE would use every second it is given."""

    stage, hand_off = _stage(tmp_path), START + 1000.0
    end_exploration, given = SessionStopper.end_exploration, []

    async def slowly(self: SessionStopper, *args: Any) -> None:
        await end_exploration(self, *args)
        await stage.time.sleep(42.0)

    async def all_of_it(_: object, __: object, hard_stop_at: float) -> StopReport:
        given.append(hard_stop_at)
        return StopReport((), None)

    monkeypatch.setattr(SessionStopper, "end_exploration", slowly)
    monkeypatch.setattr(SessionStopper, "stop_everything", all_of_it)

    await _leg(stage, hand_off)

    assert given == [hand_off]
