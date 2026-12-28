# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session as a flow (:mod:`hyperloom.scheduling.session_flow`): the record the workflow's runner keeps of a
session's phases, held to the session's own PHASE rows.

The two records have one writer each. The runner's says which phase the session is in and how each ended; the
decision log's PHASE rows are written by the phases themselves. These tests run whole sessions on the skeleton's
stage and read both: a first run, and a session taken up again, which goes on from where its flow stands."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.contracts.gate import RegressionOutcome
from hyperloom.contracts.measurement import Purpose
from hyperloom.sandbox.launch_line import LaunchLineSandbox
from hyperloom.scheduling import resumption, session_flow
from hyperloom.scheduling.resumption import persisted_run, resumable_run
from hyperloom.scheduling.session_types import SessionOutcome
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import FakeRegressionCheck
from hyperloom.specialist.agent_watch import marked_pids
from hyperloom.specialist.remote_sandbox import RemoteAgentSandbox, end_under
from hyperloom.tests.test_skeleton import (
    TINY_GPU_HOURS,
    NoObjectStore,
    Stage,
    UnmeasuredRootToolbox,
    _as_another_pod,
    _decisions,
    _recovery,
    _resumed,
    _signalling,
    _slow_final,
    _stage,
)
from hyperloom.workflow import awaited, steps

PRELUDE, MAP, EXPLORE, FINAL = session_flow.PHASES
CLOSE, RESUME = "close", "resume"


class FailingRegressionSet(FakeRegressionCheck):
    """A regression set every commit fails, so FINAL finds no eligible candidate and chooses nothing."""

    async def check_every_case(self, commit: str) -> RegressionOutcome:
        self.every_case.append(commit)
        return RegressionOutcome(False, "every case failed", 1)


def _phase_rows(stage: Stage) -> list[str]:
    """The phases the session's own log names, in the order it entered them."""
    return [str(row["reason"]) for row in _decisions(stage) if row["kind"] == "phase"]


def _flow(stage: Stage) -> steps.Flow:
    return session_flow.open_flow(stage.layout.flow)


def _folder(flow: steps.Flow, k: int) -> Path:
    """The folder of the job of phase number ``k``."""
    return session_flow.job_dir(flow.spec, steps.plan_of(flow, k)["jobs"][0])


def _ending(flow: steps.Flow) -> dict | None:
    """The phase that ended the flow's last round, and how; ``None`` while none has."""
    return session_flow.status(flow.spec, steps.latest_state(flow)[1])["ending"]


async def _taken_up(stage: Stage, **how: float) -> tuple[Stage, SessionOutcome]:
    """The session of ``stage`` taken up again as ``run --resume`` takes it, on a stage of its own."""
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    return resumed, await resumed.resume(persisted.ended, **how)


async def test_a_session_that_ran_its_course_has_every_phase_booked_and_its_own_log_names_the_same(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)

    outcome = await stage.run()

    flow = _flow(stage)
    booked, state = steps.latest_state(flow)
    assert booked == len(session_flow.PHASES)
    assert list(state["phases"]) == [PRELUDE, MAP, EXPLORE, FINAL]
    assert [job["state"] for job in state["jobs"]] == ["ended"] * 4
    assert state["phases"][MAP] == {"rc": 0}, "a phase that did not end the session leaves no ending"
    assert state["phases"][EXPLORE] == {"rc": 0, "explored": outcome.stop_reason.value}, "EXPLORE leaves why it ended"
    assert _ending(flow) == {"phase": FINAL, "rc": 0, "ending": outcome.stop_reason.value, "error": ""}
    assert session_flow.standing(flow) == (None, None), "the round is over"
    # The session's own log: a row from each phase that writes one, in the flow's order, and CLOSE after them. The map
    # writes no row, and CLOSE is no phase of the flow.
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE]


async def test_a_phase_that_ends_the_session_is_the_last_one_of_its_round_with_a_job(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    stage.toolbox_type = UnmeasuredRootToolbox

    outcome = await stage.run()

    assert outcome.stop_reason is SessionStopReason.PRELUDE_FAILED
    flow = _flow(stage)
    booked, state = steps.latest_state(flow)
    assert booked == len(session_flow.PHASES), "the phases after it are booked too, each with no job"
    assert [len(steps.plan_of(flow, k)["jobs"]) for k in range(booked)] == [1, 0, 0, 0]
    assert list(state["phases"]) == [PRELUDE]
    ending = _ending(flow)
    assert ending is not None and ending["ending"] == SessionStopReason.PRELUDE_FAILED.value
    assert ending["error"] and ending["error"] in outcome.error
    assert _phase_rows(stage) == [PRELUDE, CLOSE]


async def test_a_stop_cuts_the_phase_in_flight_which_is_left_started_and_not_ended(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    stage.steps = _signalling(stage)

    outcome = await stage.run()

    assert outcome.stop_reason is SessionStopReason.SIGNAL
    flow = _flow(stage)
    booked, state = steps.latest_state(flow)
    assert booked == 2 and list(state["phases"]) == [PRELUDE, MAP] and _ending(flow) is None
    cut = _folder(flow, booked)
    assert cut.name.endswith(EXPLORE) and (cut / steps.STARTED).is_file()
    assert not (cut / awaited.RC).exists() and not (cut / awaited.ERROR).exists()
    assert session_flow.standing(flow) == (EXPLORE, None)
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, CLOSE]


async def test_a_phase_s_error_is_the_session_s_and_the_record_keeps_it_with_a_phase_that_has_not_ended(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.repo_type = NoObjectStore

    with pytest.raises(LookupError, match="no object store"):
        await stage.run()

    flow = _flow(stage)
    raised = _folder(flow, 0)
    assert (raised / steps.STARTED).is_file() and not (raised / awaited.RC).exists()
    assert "no object store" in (raised / awaited.ERROR).read_text()
    assert steps.latest_state(flow)[0] == 0, "nothing is booked: the session ended with the error"
    assert _phase_rows(stage) == [PRELUDE, CLOSE]


async def test_a_session_cut_in_explore_and_taken_up_again_goes_on_with_explore_in_the_same_round(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.steps = _signalling(stage)
    await stage.run()

    _, outcome = await _taken_up(stage)

    assert outcome.final is not None and outcome.final.chosen is not None
    flow = _flow(stage)
    booked, state = steps.latest_state(flow)
    assert booked == len(session_flow.PHASES) == len(flow.blocks), "one round: nothing was added"
    assert list(state["phases"]) == [PRELUDE, MAP, EXPLORE, FINAL]
    explore = session_flow.job_dir(flow.spec, steps.plan_of(flow, 2)["jobs"][0])
    assert (explore / "cut-1.json").is_file(), "the first run's EXPLORE was cut, and this run launched it again"
    assert steps.read(steps.done_file(flow, explore.name))["cut"] == 1
    assert _ending(flow) == {"phase": FINAL, "rc": 0, "ending": outcome.stop_reason.value, "error": ""}
    # PRELUDE ran once. The run that took the session up wrote its own rows: the resume, EXPLORE, FINAL and CLOSE.
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, CLOSE, RESUME, EXPLORE, FINAL, CLOSE]


async def test_a_session_cut_in_final_and_taken_up_again_enters_at_final(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    stage.toolbox_type = _slow_final(stage, interrupt=True)
    stopped = await stage.run()
    assert stopped.stop_reason is SessionStopReason.SIGNAL and stopped.final is None
    flow = _flow(stage)
    explored = steps.latest_state(flow)[1]["phases"][EXPLORE]["explored"]
    assert session_flow.standing(flow) == (FINAL, explored), "EXPLORE had ended, and FINAL was cut"

    resumed, outcome = await _taken_up(stage)

    # No EXPLORE again: the run went to FINAL, which the passed deadline does not cut, and every test it asked for
    # was FINAL's.
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, RESUME, FINAL, CLOSE]
    asked = [test for rid, test in resumed.toolbox.requests.items() if rid not in stage.toolbox.requests]
    assert asked and {test.purpose for test in asked} == {Purpose.FINAL}
    assert outcome.stop_reason.value == explored, "the session ends for the reason its EXPLORE ended"
    assert outcome.final is not None and outcome.final.chosen is not None and outcome.exit_code == 0
    booked, state = steps.latest_state(_flow(stage))
    assert booked == len(session_flow.PHASES) and list(state["phases"]) == [PRELUDE, MAP, EXPLORE, FINAL]


async def test_a_resume_that_enters_at_final_is_asked_neither_for_gpu_hours_nor_for_time(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stage = _stage(tmp_path)
    stage.toolbox_type = _slow_final(stage, interrupt=True)
    await stage.run()
    manifest = json.loads(stage.layout.manifest.read_text())
    manifest["settings"]["max_gpu_hours"] = TINY_GPU_HOURS  # the hours EXPLORE has are spent
    stage.layout.manifest.write_text(json.dumps(manifest))
    caplog.set_level(logging.INFO, logger=resumption.__name__)

    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    deadline = resumption.resume_deadline(persisted.layout, manifest["deadline"] + 3600.0)

    assert deadline.until < manifest["deadline"] + 3600.0, "the deadline has passed"
    said = [(record.levelno, record.getMessage()) for record in caplog.records if record.name == resumption.__name__]
    assert [level for level, _ in said] == [logging.INFO, logging.INFO] and resumption.FINAL_ALONE in said[-1][1]


async def test_hours_added_to_a_resume_that_enters_at_final_are_said_to_be_unused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stage = _stage(tmp_path)
    stage.toolbox_type = _slow_final(stage, interrupt=True)
    await stage.run()
    explored = _phase_rows(stage).count(EXPLORE)

    _, outcome = await _taken_up(stage, extend_hours=2.0)

    warned = [record.getMessage() for record in caplog.records if record.name == resumption.__name__]
    assert warned == ["this run explores nothing, so it uses none of the 2.00 h that --extend-hours adds"]
    assert outcome.exit_code == 0 and _phase_rows(stage).count(EXPLORE) == explored


async def test_a_session_whose_directory_was_renamed_is_taken_up_where_it_stands(tmp_path: Path) -> None:
    """The operator stops a session in EXPLORE and renames its workspace. The phase's job still holds the flow's
    node, by a claim. The claim names the job by its id, so the run that takes the session up under the new path
    finds the node held by that job, sets its cut launch aside and launches it again."""

    stage = _stage(tmp_path)
    stage.steps = _signalling(stage)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    workspace = tmp_path / "workspace"
    old_flow = _flow(stage)
    claim = steps.nodes_dir(old_flow) / f"{session_flow.NODE}.claim"
    explore = _folder(old_flow, 2)
    assert steps.holder(claim) == explore.name, "EXPLORE's job, cut with its driver, holds the node"
    moved = workspace.rename(tmp_path / "moved")
    root = moved / stage.layout.root.relative_to(workspace)

    persisted = await asyncio.to_thread(resumable_run, root)
    resumed = _resumed(SimpleNamespace(layout=persisted.layout), persisted.settings)  # type: ignore[arg-type]
    outcome = await resumed.resume(persisted.ended)

    assert (outcome.error, outcome.exit_code) == ("", 0)
    assert outcome.final is not None and outcome.final.chosen is not None
    flow = session_flow.open_flow(persisted.layout.flow)
    assert session_flow.standing(flow) == (None, None), "the round ran to its end under the new path"
    assert not (steps.nodes_dir(flow) / f"{session_flow.NODE}.claim").exists(), "and the node is free"


async def test_a_resume_that_names_the_session_through_a_link_or_relatively_finds_what_its_runs_left_on_a_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process there is found by a mark that holds the session's path, so every run must spell it as one."""
    stage = _stage(tmp_path)
    stage.steps = _signalling(stage)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    root = stage.layout.root
    (tmp_path / "link").symlink_to(root)
    monkeypatch.chdir(root.parent)
    node = LaunchLineSandbox("node-b", ("env", "-i", f"PATH={os.environ['PATH']}"))

    for named in (tmp_path / "link", Path(root.name)):
        left = RemoteAgentSandbox(node, stage.layout.branch_dir("a1") / "sandbox", (), cards=1, node_cards=(0,))
        await left.start("setsid sleep 300 & wait", tmp_path, {})
        persisted = await asyncio.to_thread(persisted_run, named)

        assert persisted.layout.root == root
        assert await asyncio.to_thread(end_under, node, persisted.layout.root) > 0
        assert marked_pids(str(left.root)) == []


async def _killed_before_the_booking_of(phase: str, stage: Stage) -> None:
    """Run the session of ``stage`` to a kill that comes once ``phase`` left its exit code and before the runner
    booked it: no report is there, and no process of the session is left."""
    finish = steps.finish

    def killed(flow: steps.Flow, job: dict, ended: steps.Ended) -> None:
        if job["kind"] == phase:
            raise InterruptedError(phase)
        finish(flow, job, ended)

    with pytest.MonkeyPatch.context() as patch, pytest.raises(InterruptedError):
        patch.setattr(steps, "finish", killed)
        await stage.run()
    stage.layout.report.unlink()
    _as_another_pod(stage.layout.pids)


@pytest.mark.parametrize(("ended", "taken_up"), [(EXPLORE, [FINAL]), (FINAL, [EXPLORE, FINAL])])
async def test_a_session_killed_between_a_phase_s_end_and_its_booking_is_taken_up_after_that_phase(
    tmp_path: Path, ended: str, taken_up: list[str]
) -> None:
    stage = _stage(tmp_path)
    await _killed_before_the_booking_of(ended, stage)
    before = _phase_rows(stage)

    _, outcome = await _taken_up(stage, extend_hours=1.0)

    assert (outcome.error, outcome.exit_code) == ("", 0)
    assert outcome.final is not None and outcome.final.chosen is not None
    assert _phase_rows(stage)[len(before) :] == [RESUME, *taken_up, CLOSE]
    assert session_flow.standing(_flow(stage)) == (None, None)


@pytest.mark.parametrize("ended", [EXPLORE, FINAL])
async def test_a_session_killed_between_a_phase_s_end_and_its_booking_is_finished_by_final_only(
    tmp_path: Path, ended: str
) -> None:
    stage = _stage(tmp_path)
    await _killed_before_the_booking_of(ended, stage)
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)

    finished = await _recovery(stage, persisted.settings).finish(persisted.ended)

    assert finished.error == "" and finished.final is not None and finished.final.chosen is not None


async def _final_s_record_was_lost(stage: Stage, lost: str) -> None:
    """Run the session of ``stage`` to its end, with every write of ``lost`` in its flow's record refused: FINAL
    chose, and the session ends with the error before its report could say so."""
    write = steps.write_shared_bytes

    def refused(path: Path, data: bytes, **how: object) -> None:
        if path == stage.layout.flow / lost:
            raise OSError(errno.ENOSPC, "no space left", str(path))
        write(path, data, **how)

    with pytest.MonkeyPatch.context() as patch, pytest.raises(OSError, match="no space left"):
        patch.setattr(steps, "write_shared_bytes", refused)
        await stage.run()
    chosen = [row["detail"]["chosen"] for row in _decisions(stage) if row["kind"] == "final"]
    assert len(chosen) == 1 and chosen[0] is not None, "FINAL chose, and the decision log has it"
    report = json.loads(stage.layout.report.read_text())
    assert report["stop_reason"] == SessionStopReason.ABORTED.value and report["final"] is None


#: What the record is told once FINAL chose, in this order.
AFTER_FINAL = (
    f"phases/s3-{FINAL}/{session_flow.RESULT}",
    f"phases/s3-{FINAL}/{awaited.RC}",
    f"done/s3-{FINAL}.json",
    "blocks/3/state_after.json",
)


@pytest.mark.parametrize("lost", AFTER_FINAL)
async def test_a_session_whose_record_could_not_be_written_once_final_chose_can_be_finished(
    tmp_path: Path, lost: str
) -> None:
    stage = _stage(tmp_path)
    await _final_s_record_was_lost(stage, lost)
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)

    finished = await _recovery(stage, persisted.settings).finish(persisted.ended)

    assert finished.error == "" and finished.final is not None and finished.final.chosen is not None


async def test_a_session_whose_record_could_not_be_written_once_final_chose_can_be_resumed(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    await _final_s_record_was_lost(stage, AFTER_FINAL[0])

    _, outcome = await _taken_up(stage)

    assert (outcome.error, outcome.exit_code) == ("", 0)
    assert outcome.final is not None and outcome.final.chosen is not None
    assert _phase_rows(stage)[-3:] == [RESUME, FINAL, CLOSE], "FINAL had not ended for the flow: it alone runs again"


async def test_a_session_whose_final_chose_nothing_and_is_taken_up_again_runs_a_round_of_its_own(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.regression = FailingRegressionSet()
    first = await stage.run()
    assert first.final is not None and first.final.chosen is None
    assert session_flow.standing(_flow(stage)) == (None, None), "FINAL ran: the round is over"

    _, outcome = await _taken_up(stage, extend_hours=1.0)

    assert outcome.final is not None and outcome.final.chosen is not None
    flow = _flow(stage)
    assert [block["id"] for block in flow.blocks] == [PRELUDE, MAP, EXPLORE, FINAL, "map-2", "explore-2", "final-2"]
    booked, state = steps.latest_state(flow)
    assert booked == len(flow.blocks) and list(state["phases"]) == [block["id"] for block in flow.blocks]
    assert _ending(flow) == {"phase": "final-2", "rc": 0, "ending": outcome.stop_reason.value, "error": ""}
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, RESUME, EXPLORE, FINAL, CLOSE]


async def test_a_session_killed_in_final_is_finished_by_a_run_whose_final_is_the_flow_s_job_set_aside_and_run_again(
    tmp_path: Path,
) -> None:
    """A kill leaves FINAL's job started and with no exit code. The driver that runs FINAL for the run that finishes
    the session sets that launch aside first, as the driver of a resume does; FINAL runs, and the flow books it with
    the reason the report gives."""

    stage = _stage(tmp_path)
    stage.toolbox_type = _slow_final(stage, interrupt=True)
    await stage.run()
    stage.layout.report.unlink()  # a kill leaves no report, and the processes the session recorded are gone
    _as_another_pod(stage.layout.pids)
    job = _folder(_flow(stage), 3)
    assert session_flow.final_is_next(stage.layout.flow), "EXPLORE had ended"
    assert (job / steps.STARTED).is_file() and not (job / awaited.RC).exists(), "FINAL's job started and never ended"
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
    assert persisted.ended is SessionStopReason.KILLED

    finished = await _recovery(stage, persisted.settings).finish(persisted.ended)

    reason = SessionStopReason.KILLED
    assert (finished.stop_reason, finished.error) == (reason, "")
    assert finished.final is not None and finished.final.chosen is not None
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE, FINAL, CLOSE]
    flow = _flow(stage)
    assert _ending(flow) == {"phase": FINAL, "rc": 0, "ending": reason.value, "error": ""}, "as the report says it"
    assert session_flow.standing(flow) == (None, None) and (job / "cut-1.json").is_file()
