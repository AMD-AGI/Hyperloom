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
from hyperloom.scheduling import final, lifecycle, session_flow
from hyperloom.scheduling.budget import LEG_UNTIL_ENV, SessionBudget, leg_work_end
from hyperloom.scheduling.conc_sweep.report import SUMMARY_FILE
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
from hyperloom.scheduling.stops import EXIT_HANDED_OVER, SessionStatus, SessionStopReason
from hyperloom.session.layout import SessionLayout
from hyperloom.tests.test_session_as_a_flow import FailingRegressionSet, _flow, _taken_up
from hyperloom.tests.test_session_in_legs import GRACE, SHORT_LEG, _final_only, _final_rows, _handed_over, _leg
from hyperloom.tests.test_skeleton import (
    ONE_TEST_SECONDS,
    SETTINGS,
    START,
    Stage,
    _as_another_pod,
    _recovery,
    _resumed,
    _slow_final,
    _stage,
)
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
        return cli.resume(persisted, ready, ResumeDeadline(LEG_END), lambda swept, _workload: announced.append(swept))  # type: ignore[arg-type]

    assert run() == EXIT_HANDED_OVER, "a point is left for the leg's time: the next leg goes on with the sweep"
    assert run() == 0 and not only_sweep_left(layout)
    assert given == [(layout, leg_work_end(LEG_END, SWEPT.max_hours))] * 2 and announced == [layout, layout]
    assert not layout.final_only_lock.exists(), "the sweep ran under the session's lock, which it gave back"


def _phases_over(layout: SessionLayout) -> None:
    """The flow's record of a session that is to be swept and ran its four phases to its end, as the session's own
    drive leaves it: FINAL ended the session, and the drive stopped before the sweep. With it, what CLOSE's report
    says of how that session ended: it ran its course, FINAL chose, and the stop left nothing behind; and the close
    CLOSE books in the flow once the report is written."""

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
    session_flow.leave_closed(layout.flow, SessionStopReason.TIME_EXHAUSTED.value, chose=True)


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
    resume = partial(cli.resume, persisted, ready, ResumeDeadline(LEG_END), lambda *_: None)  # type: ignore[arg-type]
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
    (stage.layout.flow / session_flow.CLOSED).unlink()  # nor did CLOSE book its close, which comes after the report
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


class Killed(BaseException):
    """The session's process is killed: nothing of it runs after this."""


async def _dies_as_close_begins(self: lifecycle.Session, *_: object) -> SessionOutcome:
    """CLOSE in a process that is killed as it begins. What the session started dies with it, and nothing of CLOSE
    is written: neither the report nor the close in the flow."""

    await self._stopper.release(lifecycle.TOOLBOX_CLOSE_SECONDS)
    raise Killed


async def _killed_in_close(stage: Stage, extend_hours: float | None = None) -> None:
    """A ``run --resume`` over the session of ``stage`` whose process is killed as CLOSE begins."""

    persisted = await asyncio.to_thread(resumable_run, stage.layout.root, extend_hours)
    resumed = _resumed(stage, persisted.settings)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lifecycle.Session, "_close", _dies_as_close_begins)
        with pytest.raises(Killed):
            await resumed.resume(persisted.ended, extend_hours=extend_hours)
    _as_another_pod(stage.layout.pids)


def _chose(stage: Stage) -> bool:
    """Whether the last FINAL the session ran chose a commit, by its decision."""

    detail: Any = _final_rows(stage)[-1]["detail"]
    return detail["chosen"] is not None


def _reported(stage: Stage) -> dict[str, Any]:
    return json.loads(stage.layout.report.read_text(encoding="utf-8"))


async def test_close_books_in_the_flow_which_standing_it_closed_and_only_that_close_says_the_sweep_is_what_is_left(
    tmp_path: Path,
) -> None:
    stage = await _closed(tmp_path)
    record = stage.layout.flow / session_flow.CLOSED
    booked = len(session_flow.PHASES)

    assert session_flow.closed(_flow(stage)) == (booked, SessionStopReason.TIME_EXHAUSTED.value, True)
    assert only_sweep_left(stage.layout)

    # A process that died between the report and the booking: the session reads as not closed, never the reverse.
    kept = record.read_text(encoding="utf-8")
    record.unlink()
    assert session_flow.closed(_flow(stage)) is None and not only_sweep_left(stage.layout)
    record.write_text(kept[: len(kept) // 2], encoding="utf-8")  # a record that cannot be read says nothing
    assert session_flow.closed(_flow(stage)) is None and not only_sweep_left(stage.layout)
    # The close of an earlier standing: the flow has booked a block since.
    record.write_text(json.dumps({**json.loads(kept), "booked": booked - 1}), encoding="utf-8")
    assert session_flow.closed(_flow(stage)) is None and not only_sweep_left(stage.layout)
    record.write_text(kept, encoding="utf-8")
    assert only_sweep_left(stage.layout)

    # A session with no flow recorded has nothing to book a close in, and none is made for it; nor is there one to
    # withdraw.
    session_flow.leave_closed(tmp_path / "no-flow", SessionStopReason.TIME_EXHAUSTED.value, chose=True)
    session_flow.withdraw_closed(tmp_path / "no-flow")
    assert not (tmp_path / "no-flow").exists()

    stage.layout.report.unlink()  # a report that is gone: nothing says how the session ended for the sweep's code
    assert not only_sweep_left(stage.layout)


async def test_a_leg_killed_inside_close_after_final_chose_is_taken_up_by_the_next_leg_and_not_swept_alone(
    tmp_path: Path,
) -> None:
    """Three legs with no person between them. The first hands the session over. The second explores, FINAL
    chooses, and its process is killed as CLOSE begins: FINAL's block is booked, so the flow stands at its sweep,
    and the report beside it is still the first leg's, of a session that was handed over. The session did not
    close as it stands. The third leg takes it up; it does not run the sweep alone over a choice no report has."""

    stage = _stage(tmp_path)
    stage.settings = SWEPT
    _, first = await _leg(stage, START + 1000.0)
    assert _handed_over(first)
    handed_over = stage.layout.report.read_bytes()

    await _killed_in_close(stage)

    assert session_flow.standing(_flow(stage)) == (SWEEP, None), "FINAL is booked: the flow stands at the sweep"
    assert _chose(stage) and stage.layout.report.read_bytes() == handed_over, "FINAL chose, and no report says so"
    assert session_flow.closed(_flow(stage)) is None, "the close booked is the first leg's: the flow has gone on"
    assert not only_sweep_left(stage.layout)
    assert await asyncio.to_thread(sweep_left, stage.layout.root) is None
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    assert persisted.ended is SessionStopReason.LEG_TIME_EXHAUSTED, "as the last report says: it was handed over"

    _, outcome = await _taken_up(stage)

    assert outcome.exit_code == 0 and outcome.final is not None and outcome.final.chosen is not None
    assert _reported(stage)["final"]["chosen"]["commit"] == outcome.final.chosen.commit
    assert only_sweep_left(stage.layout), "it closed now, with its choice in the report: the sweep is what is left"


async def test_a_final_only_that_chose_nothing_over_a_session_handed_over_leaves_it_for_the_next_run_to_take_up(
    tmp_path: Path,
) -> None:
    """A leg hands the session over inside FINAL, and a ``final-only`` then chooses nothing. It ends as the session
    it finished: handed over, exit 75. Its FINAL is booked, so the flow of a session that is to be swept stands at
    its sweep, and the close says the session was handed over with nothing chosen. That is no session with only
    its sweep left: the next plain ``run --resume`` takes it up and explores again, as it does with the sweep
    off."""

    for name, settings in (("swept", SWEPT), ("not-swept", SETTINGS)):
        stage = _stage(tmp_path / name)
        stage.settings, stage.regression = settings, FailingRegressionSet()
        _, first = await _leg(stage, SHORT_LEG)
        assert _handed_over(first) and session_flow.final_is_next(stage.layout.flow)
        persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
        recovery = _recovery(stage, persisted.settings)
        recovery.regression = FailingRegressionSet()

        finished = await recovery.finish(persisted.ended)

        assert finished.final is not None and finished.final.chosen is None
        assert (finished.status, finished.exit_code) == (SessionStatus.HANDED_OVER, EXIT_HANDED_OVER)
        flow = _flow(stage)
        assert session_flow.standing(flow).next == (SWEEP if settings.conc_sweep else None), name
        assert session_flow.closed(flow) == (
            len(session_flow.PHASES),
            SessionStopReason.LEG_TIME_EXHAUSTED.value,
            False,
        )
        assert not only_sweep_left(stage.layout), name
        assert await asyncio.to_thread(sweep_left, stage.layout.root) is None, name

        _, outcome = await _taken_up(stage)

        assert outcome.error == "", name
        assert "explore-2" in steps.latest_state(_flow(stage))[1]["phases"], f"{name}: it explored again"


async def test_a_later_round_killed_inside_close_is_not_closed_by_the_report_of_the_round_before(
    tmp_path: Path,
) -> None:
    """A report of a session that ended says nothing of a later round either. The first round ends with nothing
    chosen, and its sweep is what is left. ``run --resume --extend-hours`` runs a round more, FINAL chooses in it,
    and the process is killed as CLOSE begins: the report is the first round's, of a session that ran its course,
    and the flow stands at the second round's sweep. The next run takes the session up."""

    stage = _stage(tmp_path)
    stage.settings, stage.regression = SWEPT, FailingRegressionSet()
    first = await stage.run()
    assert first.final is not None and first.final.chosen is None and only_sweep_left(stage.layout)
    ended = stage.layout.report.read_bytes()

    await _killed_in_close(stage, extend_hours=1.0)

    flow = _flow(stage)
    assert [block["id"] for block in flow.blocks][-1] == "sweep-2" and session_flow.standing(flow) == (SWEEP, None)
    assert _chose(stage) and stage.layout.report.read_bytes() == ended, "FINAL chose, and no report says so"
    assert not only_sweep_left(stage.layout)
    assert await asyncio.to_thread(sweep_left, stage.layout.root) is None

    _, outcome = await _taken_up(stage, extend_hours=1.0)

    assert outcome.error == "" and outcome.final is not None and outcome.final.chosen is not None
    assert _reported(stage)["final"]["chosen"]["commit"] == outcome.final.chosen.commit
    assert only_sweep_left(stage.layout)


async def test_a_final_only_killed_inside_close_over_a_round_that_chose_nothing_withdrew_that_round_s_close(
    tmp_path: Path,
) -> None:
    """A run can go on from a close and book no block. A round ends with nothing chosen, and its sweep is what is
    left. A ``final-only`` runs FINAL again over it, which a FINAL that chose nothing does not keep it from; FINAL
    chooses, and the process is killed as CLOSE begins. The flow stands where it stood, at the same sweep with
    the same blocks booked, and the report is the first round's. The ``final-only`` withdrew that round's close
    when it began: the session is not one with only its sweep left, and a second ``final-only`` ends it."""

    stage = _stage(tmp_path)
    stage.settings, stage.regression = SWEPT, FailingRegressionSet()
    first = await stage.run()
    assert first.final is not None and first.final.chosen is None and only_sweep_left(stage.layout)
    ended = stage.layout.report.read_bytes()
    booked = steps.latest_state(_flow(stage))[0]
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lifecycle.Session, "_close", _dies_as_close_begins)
        with pytest.raises(Killed):
            await _recovery(stage, persisted.settings).finish(persisted.ended)
    _as_another_pod(stage.layout.pids)

    flow = _flow(stage)
    assert session_flow.standing(flow) == (SWEEP, None) and steps.latest_state(flow)[0] == booked
    assert _chose(stage) and stage.layout.report.read_bytes() == ended, "FINAL chose, and no report says so"
    assert session_flow.closed(flow) is None, "the run that went on from the first round's close withdrew it"
    assert not only_sweep_left(stage.layout)
    assert await asyncio.to_thread(sweep_left, stage.layout.root) is None

    again = await asyncio.to_thread(persisted_run, stage.layout.root)
    finished = await _recovery(stage, again.settings).finish(again.ended)

    assert finished.final is not None and finished.final.chosen is not None
    assert _reported(stage)["final"]["chosen"]["commit"] == finished.final.chosen.commit
    assert session_flow.closed(_flow(stage)) == (booked, SessionStopReason.TIME_EXHAUSTED.value, True)
    assert only_sweep_left(stage.layout), "it closed now, with its choice in the report: the sweep is what is left"


def test_a_leg_of_the_sweep_alone_that_measures_no_point_ends_with_the_session_s_code_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A point that takes longer than a leg is left by every leg: exit 75 would ask for legs without end."""

    layout = SessionLayout(tmp_path / "MB-session")
    layout.root.mkdir()
    _phases_over(layout)
    layout.reports.mkdir(exist_ok=True)
    reports = [_report(PARTIAL, left=left) for left in (2, 1, 1, 0)]

    async def sweep_closed(*_: object) -> dict[str, Any]:
        report = reports.pop(0)
        (layout.reports / SUMMARY_FILE).write_text(json.dumps(report), encoding="utf-8")
        return report

    monkeypatch.setattr(cli, "sweep_closed", sweep_closed)
    monkeypatch.setenv(LEG_UNTIL_ENV, str(LEG_END))
    persisted = PersistedRun(layout, SWEPT, SessionStopReason.TIME_EXHAUSTED)
    ready = SimpleNamespace(peer_factory=None, services=None)
    resume = partial(cli.resume, persisted, ready, ResumeDeadline(LEG_END), lambda *_: None)  # type: ignore[arg-type]

    assert [resume(), resume()] == [EXIT_HANDED_OVER] * 2, "each measured what it had time for"
    assert "measured no point more" not in caplog.text

    assert resume() == 0, "the session's own code: no leg like this one measures the point that is left"
    assert "measured no point more" in caplog.text and only_sweep_left(layout)

    assert resume() == 0 and not only_sweep_left(layout), "a leg that has the time still ends the sweep"


async def test_a_final_only_in_a_leg_over_a_round_whose_sweep_is_left_runs_final_in_a_round_with_a_sweep_of_its_own(
    tmp_path: Path,
) -> None:
    """FINAL chose nothing, and the round's sweep was not run yet. The ``final-only`` leaves a step for the next leg,
    whose ``run --resume`` ends that FINAL; the sweep is then the one of that round, over the commit it chose."""

    stage = _stage(tmp_path)
    stage.settings, stage.regression = SWEPT, FailingRegressionSet()
    await stage.run()
    assert only_sweep_left(stage.layout)

    _, left = await _final_only(stage, GRACE + 1.5 * ONE_TEST_SECONDS)

    assert left.exit_code == EXIT_HANDED_OVER and left.final is None and not only_sweep_left(stage.layout)
    assert session_flow.standing(_flow(stage)).next == FINAL
    resumed, finished = await _taken_up(stage)

    assert finished.final is not None and finished.final.chosen is not None and not resumed.sessions.started
    phases = steps.latest_state(_flow(stage))[1]["phases"]
    assert phases[SWEEP]["swept"] == NOT_SWEPT and "sweep-2" not in phases and only_sweep_left(stage.layout)


async def test_a_sweep_run_by_hand_ends_the_sweep_the_session_s_flow_had_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``conc-sweep`` runs the sweep a ``run --resume`` would run, so there is nothing left for one."""

    stage = await _closed(tmp_path)
    reports = [_report(CANCELLED, left=2), _report(SUCCEEDED, left=0), _report(PARTIAL, left=0)]

    async def sweep_closed(*_: object) -> dict[str, Any]:
        return reports.pop(0)

    monkeypatch.setattr(cli, "sweep_closed", sweep_closed)
    ready = SimpleNamespace(peer_factory=None, services=None)
    by_hand = partial(cli.conc_sweep, stage.layout, SWEPT, ready, lambda *_: None)  # type: ignore[arg-type]

    assert await asyncio.to_thread(by_hand) == cli.EXIT_FAILED and only_sweep_left(stage.layout), "a signal cut it"
    assert await asyncio.to_thread(by_hand) == 0

    assert _swept(stage) == {"rc": 0, "swept": SUCCEEDED, "left": 0} and not only_sweep_left(stage.layout)
    with pytest.raises(ValueError, match="already chose"):
        await asyncio.to_thread(resumable_run, stage.layout.root)
    assert await asyncio.to_thread(by_hand) == 0, "it runs again by hand as often as it is asked for"
