# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session as a flow (:mod:`hyperloom.scheduling.session_flow`): the record the workflow's runner keeps of a
session's phases, held to the session's own PHASE rows.

The two records have one writer each. The runner's says which phase the session is in and how each ended; the
decision log's PHASE rows are written by the phases themselves. These tests run whole sessions on the skeleton's
stage and read both."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.scheduling import session_flow
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.tests.test_skeleton import NoObjectStore, Stage, UnmeasuredRootToolbox, _decisions, _signalling, _stage
from hyperloom.workflow import awaited, steps

PRELUDE, MAP, EXPLORE, FINAL = session_flow.PHASES
CLOSE = "close"


def _phase_rows(stage: Stage) -> list[str]:
    """The phases the session's own log names, in the order it entered them."""
    return [str(row["reason"]) for row in _decisions(stage) if row["kind"] == "phase"]


def _flow(stage: Stage) -> steps.Flow:
    return session_flow.open_flow(stage.layout.flow)


def _folder(flow: steps.Flow, k: int) -> Path:
    """The folder of the job of phase number ``k``."""
    return session_flow.job_dir(flow.spec, steps.plan_of(flow, k)["jobs"][0])


async def test_a_session_that_ran_its_course_has_every_phase_booked_and_its_own_log_names_the_same(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)

    outcome = await stage.run()

    booked, state = steps.latest_state(_flow(stage))
    assert booked == len(session_flow.PHASES)
    assert list(state["phases"]) == [PRELUDE, MAP, EXPLORE, FINAL]
    assert [job["state"] for job in state["jobs"]] == ["ended"] * 4
    assert state["phases"][EXPLORE] == {"rc": 0}, "a phase that did not end the session leaves no ending"
    assert state["ending"] == {"phase": FINAL, "rc": 0, "ending": outcome.stop_reason.value, "error": ""}
    # The session's own log: a row from each phase that writes one, in the flow's order, and CLOSE after them. The map
    # writes no row, and CLOSE is no phase of the flow.
    assert _phase_rows(stage) == [PRELUDE, EXPLORE, FINAL, CLOSE]


async def test_a_phase_that_ends_the_session_is_the_last_one_with_a_job(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    stage.toolbox_type = UnmeasuredRootToolbox

    outcome = await stage.run()

    assert outcome.stop_reason is SessionStopReason.PRELUDE_FAILED
    flow = _flow(stage)
    booked, state = steps.latest_state(flow)
    assert booked == len(session_flow.PHASES), "the phases after it are booked too, each with no job"
    assert [len(steps.plan_of(flow, k)["jobs"]) for k in range(booked)] == [1, 0, 0, 0]
    assert list(state["phases"]) == [PRELUDE]
    assert state["ending"]["ending"] == SessionStopReason.PRELUDE_FAILED.value
    assert state["ending"]["error"] and state["ending"]["error"] in outcome.error
    assert _phase_rows(stage) == [PRELUDE, CLOSE]


async def test_a_stop_cuts_the_phase_in_flight_which_is_left_started_and_not_ended(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    stage.steps = _signalling(stage)

    outcome = await stage.run()

    assert outcome.stop_reason is SessionStopReason.SIGNAL
    flow = _flow(stage)
    booked, state = steps.latest_state(flow)
    assert booked == 2 and list(state["phases"]) == [PRELUDE, MAP] and state["ending"] is None
    cut = _folder(flow, booked)
    assert cut.name.endswith(EXPLORE) and (cut / steps.STARTED).is_file()
    assert not (cut / awaited.RC).exists() and not (cut / awaited.ERROR).exists()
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
