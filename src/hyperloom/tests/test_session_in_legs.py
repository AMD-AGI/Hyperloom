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
from pathlib import Path

import pytest

from hyperloom.scheduling import session_flow
from hyperloom.blackboard.rsi.archive import ARCHIVE_ENV, ARCHIVED
from hyperloom.blackboard.rsi.archive import SKIPPED as STEP_SKIPPED
from hyperloom.scheduling.budget import SessionBudget
from hyperloom.scheduling.exports import NOT_ENDED
from hyperloom.scheduling.resumption import resumable_run
from hyperloom.scheduling.session_types import SessionHost, SessionOutcome
from hyperloom.scheduling.stops import EXIT_HANDED_OVER, SessionStatus, SessionStopReason
from hyperloom.tests import test_skeleton
from hyperloom.tests.test_skeleton import SETTINGS, START, Stage, _decisions, _resumed, _slow_final, _stage
from hyperloom.workflow import steps

PRELUDE, MAP, EXPLORE, FINAL = session_flow.PHASES
CLOSE, RESUME = "close", "resume"
BUDGET = SessionBudget.from_hours(SETTINGS.max_hours, START)
GRACE = BUDGET.close_grace_seconds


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
