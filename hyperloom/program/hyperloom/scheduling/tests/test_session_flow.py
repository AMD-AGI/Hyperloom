# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The planner of a session's flow (:mod:`hyperloom.scheduling.session_flow`), driven with phases that do nothing:
one job a phase, in the phases' order; no job after the phase that ended the session; where a flow stands for a run
that takes the session up again; and a round of its own for one whose last round was over."""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import pytest

from hyperloom.scheduling import session_flow
from hyperloom.scheduling.session_flow import Standing
from hyperloom.workflow import driver, steps
from hyperloom.workflow.awaited import Awaited
from hyperloom.workflow.tests.shared_record import not_the_groups, on_shared_storage

PRELUDE, MAP, EXPLORE, FINAL = session_flow.PHASES
WHY = "time_exhausted"


class _Phases:
    """Phases that only note that they ran. The one named ``ends`` ends the session, ``fails`` ends with an exit
    code that is not 0, ``raises`` raises, and ``hands_over`` hands itself over each time it is entered; EXPLORE,
    when it does none of these, leaves why it ended."""

    def __init__(self, ends: str = FINAL, fails: str = "", raises: str = "", hands_over: str = "") -> None:
        self.ran: list[str] = []
        self._ends, self._fails, self._raises, self._hands_over = ends, fails, raises, hands_over

    async def _enter(self, name: str, out: Path) -> int:
        self.ran.append(name)
        if name == self._raises:
            raise RuntimeError(f"{name} was cut")
        if name == self._hands_over:
            return steps.HANDED_OVER
        if name == self._ends:
            session_flow.leave_ending(out, WHY, "what went wrong")
        elif name == EXPLORE:
            session_flow.leave_explored(out, WHY)
        return 4 if name == self._fails else 0

    def jobs(self) -> Awaited:
        return Awaited({name: functools.partial(self._enter, name) for name in session_flow.PHASES})


async def _drive(flow: steps.Flow, phases: _Phases) -> int:
    with driver.driving(flow, jobs := phases.jobs()) as more:
        return await jobs.drive(more)


def _ending(flow: steps.Flow) -> dict | None:
    return session_flow.status(flow.spec, steps.latest_state(flow)[1])["ending"]


async def test_the_phases_run_in_their_order_one_job_each_and_the_last_one_ends_the_session(tmp_path: Path) -> None:
    flow, phases = session_flow.open_flow(tmp_path / "MB-flow"), _Phases()
    assert session_flow.standing(flow) == Standing(PRELUDE, None)

    assert await _drive(flow, phases) == 0

    assert phases.ran == [PRELUDE, MAP, EXPLORE, FINAL]
    booked, state = steps.latest_state(flow)
    assert booked == 4 and state["phases"][MAP] == {"rc": 0} and state["phases"][EXPLORE] == {"rc": 0, "explored": WHY}
    assert _ending(flow) == {"phase": FINAL, "rc": 0, "ending": WHY, "error": "what went wrong"}
    assert sorted(path.name for path in (tmp_path / "MB-flow" / "phases").iterdir()) == [
        f"s{k}-{name}" for k, name in enumerate(session_flow.PHASES)
    ]
    assert session_flow.standing(flow) == Standing(None, None)
    assert await _drive(flow, phases) == 0 and len(phases.ran) == 4, "a round that is over runs nothing again"


@pytest.mark.parametrize(("ends", "fails"), [(MAP, ""), ("", MAP)])
async def test_the_phases_after_the_one_that_ended_the_session_or_failed_get_no_job(
    tmp_path: Path, ends: str, fails: str
) -> None:
    flow, phases = session_flow.open_flow(tmp_path), _Phases(ends, fails)

    assert await _drive(flow, phases) == 0

    assert phases.ran == [PRELUDE, MAP]
    booked, state = steps.latest_state(flow)
    assert booked == 4 and list(state["phases"]) == [PRELUDE, MAP]
    ending = _ending(flow)
    assert ending is not None and (ending["phase"], ending["rc"]) == (MAP, 4 if fails else 0)
    assert [job["state"] for job in state["jobs"]] == ["ended", "failed" if fails else "ended"]
    assert session_flow.standing(flow) == Standing(None, None)


@pytest.mark.parametrize(("cut", "stands"), [(MAP, Standing(MAP, None)), (FINAL, Standing(FINAL, WHY))])
async def test_a_flow_stands_at_the_phase_that_was_cut_and_the_next_run_goes_on_with_it(
    tmp_path: Path, cut: str, stands: Standing
) -> None:
    flow = session_flow.open_flow(tmp_path)
    with pytest.raises(RuntimeError, match="was cut"):
        await _drive(flow, _Phases(raises=cut))

    assert session_flow.standing(flow) == stands, "the phase that is next, and why EXPLORE ended when it had"

    phases = _Phases()
    assert await _drive(flow, phases) == 0
    assert phases.ran == list(session_flow.PHASES[session_flow.PHASES.index(cut) :]), "nothing before it runs again"
    assert len(flow.blocks) == 4 and session_flow.standing(flow) == Standing(None, None)


async def test_a_phase_hands_itself_over_as_often_as_the_session_has_legs_and_the_runner_bounds_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner reads both from the flow's planner, by name (``MAX_HANDOVERS``, ``JOB_HOURS``): with its own it
    would book a phase failed after its own count of legs, and stop one that ran past its own bound."""
    monkeypatch.setattr(steps, "MAX_HANDOVERS", 1)
    flow, phases = session_flow.open_flow(tmp_path), _Phases(hands_over=EXPLORE)

    for _ in range(3):
        assert await _drive(flow, phases) == steps.HANDED_OVER

    assert phases.ran == [PRELUDE, MAP, EXPLORE, EXPLORE, EXPLORE], "each leg goes on with the phase it was in"
    assert session_flow.standing(flow) == Standing(EXPLORE, None) and _ending(flow) is None
    booked = [job["state"] for job in steps.latest_state(flow)[1]["jobs"]]
    assert booked == ["ended", "ended"], "EXPLORE is booked neither ended nor failed: it is pending still"
    hours = flow.constant("JOB_HOURS")
    assert [hours[kind] for kind in (*session_flow.PHASES, session_flow.SWEEP)] == [math.inf] * 5


async def test_a_session_taken_up_after_its_last_round_was_over_gets_a_round_of_its_own(tmp_path: Path) -> None:
    flow = session_flow.open_flow(tmp_path)
    assert await _drive(flow, _Phases(ends=EXPLORE)) == 0  # EXPLORE ended the session: the round is over

    more = session_flow.add_round(flow)

    assert [block["id"] for block in more.blocks] == [PRELUDE, MAP, EXPLORE, FINAL, "map-2", "explore-2", "final-2"]
    assert session_flow.standing(more) == Standing(MAP, None), "the new round's first phase, and no EXPLORE of it yet"
    phases = _Phases()
    assert await _drive(more, phases) == 0
    assert phases.ran == [MAP, EXPLORE, FINAL], "PRELUDE is the session's, once"
    booked, state = steps.latest_state(more)
    assert booked == 7 and list(state["phases"]) == [PRELUDE, MAP, EXPLORE, "map-2", "explore-2", "final-2"]
    ending = _ending(more)
    assert ending is not None and ending["phase"] == "final-2", "the session's ending is its last round's"
    assert session_flow.open_flow(tmp_path).spec["rounds"] == 2, "the spec in the directory holds the round"


async def test_the_spec_is_written_once_and_the_record_can_be_read_by_the_runner_s_own_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flow = session_flow.open_flow(tmp_path)
    spec = tmp_path / session_flow.SPEC_FILE
    written = spec.read_text()
    assert json.loads(written) == {"rounds": 1, "nodes": [session_flow.NODE], "handover": "stop"}

    assert await _drive(flow, _Phases(ends=EXPLORE)) == 0
    assert session_flow.open_flow(tmp_path).spec["_flow"] == flow.spec["_flow"] and spec.read_text() == written

    capsys.readouterr()
    assert steps.status(steps.load(spec, session_flow.__name__)) == 0
    said = capsys.readouterr().out
    assert f"{MAP}: exit 0" in said and f"{EXPLORE}: {WHY}" in said and f"{FINAL}: not ended" in said
    assert f"ended in {EXPLORE}" in said


async def test_on_shared_storage_a_session_s_flow_is_the_group_s_whatever_the_umask(tmp_path: Path) -> None:
    """A later leg may be another account of the session's group. It takes the nodes' lock at the flow's first pass,
    books into the folders the first leg made and writes a round into its spec: none of them is the first leg's
    alone."""
    with on_shared_storage(tmp_path) as shared:
        flow = session_flow.open_flow(shared / "MB-flow")

        assert await _drive(flow, _Phases(ends=EXPLORE)) == 0
        session_flow.add_round(flow)

        assert (steps.nodes_dir(flow) / steps.POOL_LOCK).is_file() and steps.lock_file(flow).is_file()
        assert not_the_groups(shared / "MB-flow") == []
