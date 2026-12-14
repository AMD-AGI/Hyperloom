# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The planner of a session's flow (:mod:`hyperloom.scheduling.session_flow`), driven with phases that do nothing:
one job a phase, in the phases' order, and no job after the phase that ended the session."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pytest

from hyperloom.scheduling import session_flow
from hyperloom.workflow import driver, steps
from hyperloom.workflow.awaited import Awaited

PRELUDE, MAP, EXPLORE, FINAL = session_flow.PHASES


class _Phases:
    """Phases that only note that they ran; the one named ``ends`` ends the session, the one named ``fails`` with
    an exit code that is not 0."""

    def __init__(self, ends: str = FINAL, fails: str = "") -> None:
        self.ran: list[str] = []
        self._ends, self._fails = ends, fails

    async def _enter(self, name: str, out: Path) -> int:
        self.ran.append(name)
        if name == self._ends:
            session_flow.leave_ending(out, "time_exhausted", "what went wrong")
        return 4 if name == self._fails else 0

    def jobs(self) -> Awaited:
        return Awaited({name: functools.partial(self._enter, name) for name in session_flow.PHASES})


async def _drive(flow: steps.Flow, phases: _Phases) -> int:
    with driver.driving(flow, jobs := phases.jobs()) as more:
        return await jobs.drive(more)


async def test_the_phases_run_in_their_order_one_job_each_and_the_last_one_ends_the_session(tmp_path: Path) -> None:
    flow, phases = session_flow.open_flow(tmp_path / "MB-flow"), _Phases()

    assert await _drive(flow, phases) == 0

    assert phases.ran == [PRELUDE, MAP, EXPLORE, FINAL]
    booked, state = steps.latest_state(flow)
    assert booked == 4 and state["phases"][MAP] == {"rc": 0}
    assert state["ending"] == {"phase": FINAL, "rc": 0, "ending": "time_exhausted", "error": "what went wrong"}
    assert sorted(path.name for path in (tmp_path / "MB-flow" / "phases").iterdir()) == [
        f"s{k}-{name}" for k, name in enumerate(session_flow.PHASES)
    ]
    assert await _drive(flow, phases) == 0 and len(phases.ran) == 4, "a flow that ended runs nothing again"


@pytest.mark.parametrize(("ends", "fails"), [(MAP, ""), ("", MAP)])
async def test_the_phases_after_the_one_that_ended_the_session_or_failed_get_no_job(
    tmp_path: Path, ends: str, fails: str
) -> None:
    flow, phases = session_flow.open_flow(tmp_path), _Phases(ends, fails)

    assert await _drive(flow, phases) == 0

    assert phases.ran == [PRELUDE, MAP]
    booked, state = steps.latest_state(flow)
    assert booked == 4 and list(state["phases"]) == [PRELUDE, MAP] and state["ending"]["phase"] == MAP
    assert state["ending"]["rc"] == (4 if fails else 0)
    assert [job["state"] for job in state["jobs"]] == ["ended", "failed" if fails else "ended"]


async def test_the_spec_is_written_once_and_the_record_can_be_read_by_the_runner_s_own_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flow = session_flow.open_flow(tmp_path)
    spec = tmp_path / session_flow.SPEC_FILE
    written = spec.read_text()
    assert json.loads(written) == {"phases": list(session_flow.PHASES), "nodes": [session_flow.NODE]}

    assert await _drive(flow, _Phases(ends=EXPLORE)) == 0
    assert session_flow.open_flow(tmp_path).spec["_flow"] == flow.spec["_flow"] and spec.read_text() == written

    capsys.readouterr()
    assert steps.status(steps.load(spec, session_flow.__name__)) == 0
    said = capsys.readouterr().out
    assert f"{MAP}: exit 0" in said and f"{EXPLORE}: time_exhausted" in said and f"{FINAL}: not ended" in said
    assert f"ended in {EXPLORE}" in said
