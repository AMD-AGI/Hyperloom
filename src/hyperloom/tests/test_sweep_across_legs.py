# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's conc sweep across legs. The sweep is the last block of the session's flow: the session's own drive
ends before it, the session closes, and the command runs the sweep over the closed session as that block's job. In
a leg the sweep starts no point that would end past the leg's time; with points left for that reason the block is
pending again and the command exits 75, and the session's next run goes on with the sweep alone."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.cli import session as cli
from hyperloom.scheduling import final, session_flow
from hyperloom.scheduling.budget import LEG_UNTIL_ENV, SessionBudget, leg_work_end
from hyperloom.scheduling.phases import NOT_SWEPT
from hyperloom.scheduling.resumption import (
    SWEEP_ALONE,
    PersistedRun,
    ResumeDeadline,
    only_sweep_left,
    persisted_run,
    resumable_run,
    resume_deadline,
    sweep_left,
)
from hyperloom.scheduling.session_types import SessionOutcome
from hyperloom.scheduling.stops import EXIT_HANDED_OVER, SessionStopReason
from hyperloom.session.layout import SessionLayout
from hyperloom.tests.test_session_as_a_flow import FailingRegressionSet, _flow, _taken_up
from hyperloom.tests.test_skeleton import SETTINGS, START, Stage, _as_another_pod, _recovery, _slow_final, _stage
from hyperloom.workflow import driver, steps
from hyperloom.workflow.awaited import Awaited

PRELUDE, MAP, EXPLORE, FINAL = session_flow.PHASES
SWEEP = session_flow.SWEEP
SWEPT = replace(SETTINGS, conc_sweep=True)
CONCS = (16, 64, 128)
LEG_END = START + 5000.0
PARTIAL, SUCCEEDED, CANCELLED = "partial", "succeeded", "cancelled"
#: The logger of the module that admits a resume.
RESUMPTION_LOG = "hyperloom.scheduling.resumption"


def _report(status: str, left: int) -> dict[str, Any]:
    """A sweep's report over :data:`CONCS` of the root alone, its last ``left`` points not started for want of
    time."""

    measured = len(CONCS) - left
    points = [
        {"conc": conc, "status": SUCCEEDED if index < measured else final.SKIPPED_BUDGET}
        for index, conc in enumerate(CONCS)
    ]
    return {
        "status": status,
        "concs": list(CONCS),
        final.BASELINE: {"points": points},
        final.OPTIMIZED: {"commit": None, "points": []},
    }


class Sweeps:
    """A stand-in for the closed session's conc sweep: it answers with ``reports`` in turn, and keeps the time each
    run was given to end by."""

    def __init__(self, *reports: dict[str, Any]) -> None:
        self.reports = list(reports)
        self.ends: list[float | None] = []

    async def __call__(self, end: float | None) -> dict[str, Any]:
        self.ends.append(end)
        return self.reports.pop(0)


async def _closed(tmp_path: Path) -> Stage:
    """A session that is to be swept, run to its end: it closed, and its sweep is still to run."""

    stage = _stage(tmp_path)
    stage.settings = SWEPT
    outcome = await stage.run()
    assert outcome.exit_code == 0 and outcome.final is not None
    return stage


def _swept(stage: Stage) -> dict[str, Any] | None:
    return steps.latest_state(_flow(stage))[1]["phases"].get(SWEEP)


async def test_a_session_that_is_to_be_swept_ends_its_drive_before_the_sweep_s_block(tmp_path: Path) -> None:
    stage = await _closed(tmp_path)

    flow = _flow(stage)
    assert [block["id"] for block in flow.blocks] == [PRELUDE, MAP, EXPLORE, FINAL, SWEEP]
    booked, state = steps.latest_state(flow)
    assert booked == len(session_flow.PHASES) and SWEEP not in state["phases"], "the four phases, and no sweep yet"
    assert session_flow.standing(flow) == (SWEEP, None) and only_sweep_left(stage.layout)

    plain = _stage(tmp_path / "plain")
    await plain.run()
    assert [block["id"] for block in _flow(plain).blocks] == [PRELUDE, MAP, EXPLORE, FINAL], "no sweep asked for"
    assert not only_sweep_left(plain.layout)


async def test_a_sweep_that_left_points_for_want_of_time_is_pending_again_and_the_next_run_books_it(
    tmp_path: Path,
) -> None:
    stage = await _closed(tmp_path)
    sweeps = Sweeps(_report(PARTIAL, left=2), _report(SUCCEEDED, left=0))
    end = leg_work_end(LEG_END, SWEPT.max_hours)

    left = await cli._sweep_block(stage.layout, sweeps, end)

    assert left == PARTIAL and sweeps.ends == [end]
    assert end == LEG_END - SessionBudget.from_hours(SWEPT.max_hours, 0.0).close_grace_seconds
    assert only_sweep_left(stage.layout) and _swept(stage) is None, "nothing is booked: the block is pending again"
    folder = session_flow.job_dir(_flow(stage).spec, {"id": f"s4-{SWEEP}"})
    assert (folder / "handover-1.json").is_file() and steps.read(folder / steps.TRIES)["handed_over"] == 1
    own = cli._reported_code(stage.layout)
    assert own == 0, "the session ran its course, as its report says"
    assert cli._exit_after_sweep(own, left, LEG_END) == EXIT_HANDED_OVER == 75
    assert cli._exit_after_sweep(own, left, math.inf) == 0, "no leg: the command's code is the session's"

    assert await cli._sweep_block(stage.layout, sweeps, None) == ""

    assert not only_sweep_left(stage.layout) and sweeps.ends == [end, None]
    assert _swept(stage) == {"rc": 0, "swept": SUCCEEDED, "left": 0}
    assert session_flow.standing(_flow(stage)) == (None, None)


async def test_a_sweep_a_stop_cut_is_pending_too_and_hands_nothing_over(tmp_path: Path) -> None:
    stage = await _closed(tmp_path)

    left = await cli._sweep_block(stage.layout, Sweeps(_report(CANCELLED, left=3)), None)

    assert left == CANCELLED and only_sweep_left(stage.layout)
    own = cli._reported_code(stage.layout)
    assert cli._exit_after_sweep(own, left, LEG_END) == own == 0, "the operator stopped it: no next leg is asked for"


async def test_a_session_with_no_sweep_s_block_is_swept_as_before_with_no_record_in_its_flow(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    await stage.run()
    sweeps = Sweeps(_report(PARTIAL, left=2))

    assert await cli._sweep_block(stage.layout, sweeps, 7.0) == "" and sweeps.ends == [7.0]
    assert [block["id"] for block in _flow(stage).blocks] == [PRELUDE, MAP, EXPLORE, FINAL]


async def test_run_resume_admits_a_closed_session_whose_sweep_is_left_and_one_given_more_time_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stage = await _closed(tmp_path)
    root = stage.layout.root

    persisted = await asyncio.to_thread(resumable_run, root)

    assert persisted == await asyncio.to_thread(sweep_left, root)
    assert (persisted.layout, persisted.settings, persisted.ended) == (
        stage.layout,
        SWEPT,
        SessionStopReason.TIME_EXHAUSTED,
    )
    # Its deadline has passed, and that is no warning: the log says what the run does.
    with caplog.at_level(logging.INFO, logger=RESUMPTION_LOG):
        until = await asyncio.to_thread(resume_deadline, stage.layout, stage.time.now() + 3600.0)
    said = [record for record in caplog.records if record.name == RESUMPTION_LOG]
    assert not until.extended_seconds and [SWEEP_ALONE in record.getMessage() for record in said] == [True]
    assert not [record for record in said if record.levelno >= logging.WARNING]
    with pytest.raises(ValueError, match="already chose"):
        await asyncio.to_thread(resumable_run, root, 1.0)  # FINAL chose: more time has nothing to go on with

    # A session whose FINAL chose nothing goes on when it is given more time: the sweep its round left is not run,
    # and the round it runs then has a sweep of its own.
    other = _stage(tmp_path / "other")
    other.settings = SWEPT
    other.regression = FailingRegressionSet()
    assert (await other.run()).final.chosen is None  # type: ignore[union-attr]
    assert only_sweep_left(other.layout)
    assert await asyncio.to_thread(sweep_left, other.layout.root) is not None

    await _taken_up(other, extend_hours=1.0)

    flow = _flow(other)
    ids = [block["id"] for block in flow.blocks]
    assert ids == [PRELUDE, MAP, EXPLORE, FINAL, SWEEP, "map-2", "explore-2", "final-2", "sweep-2"]
    state = steps.latest_state(flow)[1]
    assert state["phases"][SWEEP] == {"rc": 0, "swept": NOT_SWEPT, "left": 0}
    assert session_flow.standing(flow) == (SWEEP, None), "the second round's sweep is the one left now"


def test_run_resume_over_a_session_whose_sweep_is_left_runs_the_sweep_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = SessionLayout(tmp_path / "MB-session")
    layout.root.mkdir()
    _phases_over(layout)
    assert only_sweep_left(layout)
    given: list[tuple[SessionLayout, float | None]] = []
    reports = [_report(PARTIAL, left=1), _report(SUCCEEDED, left=0)]

    async def sweep_closed(swept: SessionLayout, *rest: object) -> dict[str, Any]:
        given.append((swept, rest[-1]))  # type: ignore[arg-type]
        return reports.pop(0)

    monkeypatch.setattr(cli, "sweep_closed", sweep_closed)
    monkeypatch.setenv(LEG_UNTIL_ENV, str(LEG_END))
    persisted = PersistedRun(layout, SWEPT, SessionStopReason.TIME_EXHAUSTED)
    ready = SimpleNamespace(peer_factory=None, services=None)
    announced: list[SessionLayout] = []

    def run() -> int:
        return cli.resume(
            persisted, ready, ResumeDeadline(LEG_END), None, lambda swept, _workload: announced.append(swept)
        )  # type: ignore[arg-type]

    assert run() == EXIT_HANDED_OVER, "a point is left for the leg's time: the next leg goes on with the sweep"
    assert run() == 0 and not only_sweep_left(layout)
    assert given == [(layout, leg_work_end(LEG_END, SWEPT.max_hours))] * 2 and announced == [layout, layout]
    assert not layout.final_only_lock.exists(), "the sweep ran under the session's lock, which it gave back"


def _phases_over(layout: SessionLayout) -> None:
    """The flow's record of a session that is to be swept and ran its four phases to its end, as the session's own
    drive leaves it: FINAL ended the session, and the drive stopped before the sweep. With it, what CLOSE's report
    says of how that session ended: it ran its course, FINAL chose, and the stop left nothing behind."""

    ran_its_course = {
        "stop_reason": SessionStopReason.TIME_EXHAUSTED.value,
        "error": "",
        "final": {"chosen": {"commit": "c" * 40}},
        "stop": {"clean": True},
    }
    layout.report.parent.mkdir(parents=True, exist_ok=True)
    layout.report.write_text(json.dumps(ran_its_course), encoding="utf-8")
    flow = session_flow.open_flow(layout.flow, swept=True)

    async def phase(name: str, out: Path) -> int:
        if name == FINAL:
            session_flow.leave_ending(out, SessionStopReason.TIME_EXHAUSTED.value)
        return 0

    jobs = Awaited({name: partial(phase, name) for name in session_flow.PHASES})
    drive = driver.passes(flow, jobs, None, partial(session_flow.sweep_is_next, flow))
    assert asyncio.run(jobs.drive(partial(driver.more, drive))) == driver.EXIT_STOPPED


async def test_a_session_that_failed_keeps_its_exit_code_though_its_sweep_left_points_and_once_a_later_run_ended_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _stage(tmp_path)
    stage.settings, stage.regression = SWEPT, FailingRegressionSet()
    failed = await stage.run()
    assert failed.exit_code == 1 and failed.final is not None and failed.final.chosen is None
    reports = [_report(PARTIAL, left=2), _report(SUCCEEDED, left=0)]

    async def sweep_closed(*_: object) -> dict[str, Any]:
        return reports.pop(0)

    async def ended(*_: object) -> SessionOutcome:
        return failed

    monkeypatch.setattr(cli, "sweep_closed", sweep_closed)
    monkeypatch.setattr(cli, "Session", lambda *_: None)
    monkeypatch.setenv(LEG_UNTIL_ENV, str(LEG_END))
    persisted = PersistedRun(stage.layout, SWEPT, failed.stop_reason)
    ready = SimpleNamespace(peer_factory=None, services=None)

    # The leg that ended the session: a session that failed is swept too, its root alone.
    code = await cli._run_leg(persisted, ready, ended)  # type: ignore[arg-type]

    assert code == 1, "not 75: the next leg would end the sweep, and the chain would end with the sweep's code"
    assert only_sweep_left(stage.layout), "the points are left all the same, for a run that is asked for them"

    # A run that is asked for them: the sweep alone, which has the session's directory and no outcome of it.
    resume = partial(cli.resume, persisted, ready, ResumeDeadline(LEG_END), None, lambda *_: None)  # type: ignore[arg-type]
    later = await asyncio.to_thread(resume)

    assert later == 1, "not 0: the sweep is over, and the session still failed"
    assert not only_sweep_left(stage.layout) and _swept(stage) == {"rc": 0, "swept": SUCCEEDED, "left": 0}


async def test_a_session_a_final_only_finished_at_final_stands_at_its_sweep_which_is_then_the_flow_s_block(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.settings, stage.toolbox_type = SWEPT, _slow_final(stage, interrupt=True)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    assert session_flow.final_is_next(stage.layout.flow) and not only_sweep_left(stage.layout)
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)

    finished = await _recovery(stage, persisted.settings).finish(persisted.ended)

    assert finished.final is not None and finished.final.chosen is not None
    assert only_sweep_left(stage.layout), "FINAL is booked: the sweep is what the flow goes on with"

    assert await cli._sweep_block(stage.layout, Sweeps(_report(SUCCEEDED, left=0)), None) == ""

    assert _swept(stage) == {"rc": 0, "swept": SUCCEEDED, "left": 0} and not only_sweep_left(stage.layout)


async def test_a_session_killed_inside_close_is_taken_up_as_killed_and_not_as_one_with_only_its_sweep_left(
    tmp_path: Path,
) -> None:
    """FINAL's block is booked before CLOSE writes the report, so a session killed between the two stands at its
    sweep and has no report. It did not close: ``run --resume`` takes it up as it takes any session a kill left
    without a report, and asks no report that is not there how the session ended."""

    stage = await _closed(tmp_path)
    stage.layout.report.unlink()  # the kill came before CLOSE wrote it, and the session's processes are gone
    _as_another_pod(stage.layout.pids)
    assert session_flow.standing(_flow(stage)) == (SWEEP, None), "FINAL is booked: the flow stands at the sweep"

    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    assert persisted.ended is SessionStopReason.KILLED
    assert not only_sweep_left(stage.layout)
    assert await asyncio.to_thread(sweep_left, stage.layout.root) is None

    _, outcome = await _taken_up(stage)

    assert outcome.error == "" and outcome.final is not None and outcome.final.chosen is not None
    flow = _flow(stage)
    assert [block["id"] for block in flow.blocks][-4:] == ["map-2", "explore-2", "final-2", "sweep-2"]
    assert steps.latest_state(flow)[1]["phases"][SWEEP] == {"rc": 0, "swept": NOT_SWEPT, "left": 0}
    assert only_sweep_left(stage.layout), "it closed now, and the sweep of the round it ran is the one left"
