# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The planner of a session's flow (:mod:`hyperloom.scheduling.session_flow`), driven with phases that do nothing:
one job a phase, in the phases' order; no job after the phase that ended the session; where a flow stands for a run
that takes the session up again; and a round of its own for one whose last round was over."""

from __future__ import annotations

import fcntl
import functools
import itertools
import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from hyperloom.scheduling import session_flow
from hyperloom.scheduling.session_flow import Standing
from hyperloom.workflow import __main__ as runner
from hyperloom.workflow import driver, steps
from hyperloom.workflow.awaited import RC, Awaited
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


async def _passes(flow: steps.Flow, phases: _Phases) -> int:
    """Drive ``flow`` as a session does: with no lock of the driver's."""
    jobs = phases.jobs()
    return await jobs.drive(functools.partial(driver.more, driver.passes(flow, jobs)))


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


@pytest.mark.parametrize(
    ("ended", "stands"),
    [
        (PRELUDE, Standing(MAP, None)),
        (MAP, Standing(EXPLORE, None)),
        (EXPLORE, Standing(FINAL, WHY)),
        (FINAL, Standing(None, None)),
    ],
)
async def test_a_phase_that_ended_and_was_not_booked_has_ended_for_the_run_that_takes_the_session_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ended: str, stands: Standing
) -> None:
    """A kill between a phase's exit code and the runner's booking of it. The next run stands after that phase: it
    knows why EXPLORE ended before it drives the flow, which books the phase and does not run it again."""

    def killed(_flow: steps.Flow, job: dict, _ended: steps.Ended) -> None:
        raise KeyboardInterrupt(job["id"])

    flow = session_flow.open_flow(tmp_path)
    if ended != PRELUDE:
        before = session_flow.PHASES[session_flow.PHASES.index(ended)]
        with pytest.raises(RuntimeError, match="was cut"):
            await _drive(flow, _Phases(raises=before))
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(steps, "finish", killed)
        await _passes(flow, _Phases())

    assert session_flow.standing(flow) == stands

    phases = _Phases()
    assert await _drive(flow, phases) == 0
    assert phases.ran == list(session_flow.PHASES[session_flow.PHASES.index(ended) + 1 :])


async def test_what_a_phase_left_before_it_was_cut_is_not_read_as_the_result_of_its_next_run(tmp_path: Path) -> None:
    """The map ended the session, as a rejected map does, and a kill came before its exit code. Run again it goes
    on, as an approved map does, and leaves no result."""

    async def rejected(out: Path) -> int:
        session_flow.leave_ending(out, "review_rejected")
        raise RuntimeError("killed")

    async def prelude(out: Path) -> int:
        return 0

    flow, jobs = session_flow.open_flow(tmp_path), Awaited({PRELUDE: prelude, MAP: rejected})
    with pytest.raises(RuntimeError, match="killed"):
        await jobs.drive(functools.partial(driver.more, driver.passes(flow, jobs)))

    phases = _Phases()
    assert await _drive(flow, phases) == 0

    assert phases.ran == [MAP, EXPLORE, FINAL]
    assert steps.latest_state(flow)[1]["phases"][MAP] == {"rc": 0}


def _killed_at(change: int, patch: pytest.MonkeyPatch) -> None:
    """Raise a kill in place of the record's change number ``change`` (from 1): a file written, removed or renamed."""
    left = itertools.count(change - 1, -1)

    def counted(real: Callable[..., object]) -> Callable[..., object]:
        def called(*args: object, **how: object) -> object:
            if next(left) == 0:
                raise KeyboardInterrupt(f"change {change}")
            return real(*args, **how)

        return called

    patch.setattr(steps, "write_shared_bytes", counted(steps.write_shared_bytes))
    patch.setattr(Path, "unlink", counted(Path.unlink))
    patch.setattr(os, "replace", counted(os.replace))


@pytest.mark.parametrize("ends", [MAP, EXPLORE, FINAL])
async def test_a_flow_killed_at_any_change_of_its_record_goes_on_and_runs_no_phase_again_but_the_one_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    """The record of a round is many small changes, and a kill can come between any two. Whichever it is, the next run
    ends the round as an uncut one does; a phase whose exit code was there is not run again."""
    whole, uncut = session_flow.open_flow(tmp_path / "whole"), _Phases(ends)
    assert await _passes(whole, uncut) == 0
    ended = steps.latest_state(whole)[1]["phases"]

    for change in itertools.count(1):
        flow, first, second = session_flow.open_flow(tmp_path / str(change)), _Phases(ends), _Phases(ends)
        try:
            with monkeypatch.context() as patch:
                _killed_at(change, patch)
                await _passes(flow, first)
            break  # the flow made fewer changes than that: every one was tried
        except KeyboardInterrupt:
            pass  # the kill: the next run goes on from what it left
        over = {rc.parent.name.partition("-")[2] for rc in flow.workdir.glob(f"phases/*/{RC}")}
        assert await _passes(flow, second) == 0, change
        assert second.ran == [name for name in uncut.ran if name not in over], change
        assert steps.latest_state(flow)[1]["phases"] == ended, change
    assert change > len(uncut.ran), "kills were tried"


async def test_a_phase_hands_itself_over_as_often_as_the_session_has_legs(tmp_path: Path) -> None:
    flow, phases = session_flow.open_flow(tmp_path), _Phases(hands_over=EXPLORE)
    legs = steps.MAX_HANDOVERS + 1

    for _ in range(legs):
        assert await _passes(flow, phases) == steps.HANDED_OVER

    assert phases.ran == [PRELUDE, MAP, *[EXPLORE] * legs], "each leg goes on with the phase it was in"
    assert session_flow.standing(flow) == Standing(EXPLORE, None) and _ending(flow) is None
    booked = [job["state"] for job in steps.latest_state(flow)[1]["jobs"]]
    assert booked == ["ended", "ended"], "EXPLORE is booked neither ended nor failed: it is pending still"


async def test_a_leg_killed_at_any_change_of_the_record_of_its_hand_over_leaves_the_next_leg_that_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for change in itertools.count(1):
        flow, second = session_flow.open_flow(tmp_path / str(change)), _Phases()
        try:
            with monkeypatch.context() as patch:
                _killed_at(change, patch)
                assert await _passes(flow, _Phases(hands_over=EXPLORE)) == steps.HANDED_OVER
            break  # the leg made fewer changes than that: every one was tried
        except KeyboardInterrupt:
            pass  # the kill: the next leg goes on from what it left
        assert await _passes(flow, second) == 0, change
        assert second.ran[-2:] == [EXPLORE, FINAL], change
    assert change > len(session_flow.PHASES), "kills were tried"


@pytest.mark.parametrize("ends", [MAP, EXPLORE])
async def test_a_round_added_by_a_run_that_was_cut_before_it_drove_is_the_round_of_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    """Two cuts in a row: a kill once the phase that ended the round was booked, before the blocks behind it were;
    then a run that added its round and was cut before it drove the flow. The run after them runs one round."""
    book, booked = steps.book, []

    def killed(flow: steps.Flow, k: int, out: Path) -> int:
        if flow.blocks[k - 1]["block"] == ends:
            raise KeyboardInterrupt(k)
        booked.append(k)
        return book(flow, k, out)

    flow = session_flow.open_flow(tmp_path)
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(steps, "book", killed)
        await _passes(flow, _Phases(ends))
    assert booked and session_flow.standing(flow) == Standing(None, None)

    flow = session_flow.add_round(flow)

    assert session_flow.standing(flow) == Standing(MAP, None), "in the round added, which nothing has run"
    phases = _Phases()
    assert await _passes(flow, phases) == 0
    assert phases.ran == [MAP, EXPLORE, FINAL] and session_flow.standing(flow) == Standing(None, None)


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


async def test_a_driver_that_cannot_run_a_phase_refuses_the_flow_and_leaves_its_record_as_it_was(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The runner's own ``run`` takes the arguments of its ``status``. Over a session's record it would take the
    phase in flight for one that was cut, and hand its command to a shell."""
    flow = session_flow.open_flow(tmp_path)
    with pytest.raises(RuntimeError, match="was cut"):
        await _passes(flow, _Phases(raises=FINAL))
    record = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    given = [str(tmp_path / session_flow.SPEC_FILE), "--planner", session_flow.__name__]

    assert runner.main(["run", *given]) == driver.EXIT_AWAITED

    assert "only the program that wrote this record carries it on" in capsys.readouterr().err
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == record
    assert session_flow.standing(flow) == Standing(FINAL, WHY)
    assert runner.main(["status", *given]) == 0 and f"{EXPLORE}: {WHY}" in capsys.readouterr().out


async def test_each_file_of_the_record_is_on_the_disk_before_it_has_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file renamed and not flushed is empty after a power loss, and a session whose record has an empty file can
    be neither resumed nor finished."""
    done, fsync, replace = [], os.fsync, os.replace

    def flushed(descriptor: int) -> None:
        fsync(descriptor)
        done.append("flushed")

    def named(*args: object, **how: object) -> None:
        replace(*args, **how)
        done.append("named")

    monkeypatch.setattr(os, "fsync", flushed)
    monkeypatch.setattr(os, "replace", named)
    assert await _passes(session_flow.open_flow(tmp_path), _Phases()) == 0

    assert done and done == ["flushed", "named"] * (len(done) // 2)


async def test_a_session_s_flow_is_driven_without_a_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session holds its directory by its own rules and makes the flow's passes itself. Its directory may lie on
    shared storage, where a lock waited for would hold the session's event loop, its stop signals with it."""

    def refused(*_held_and_how: object) -> None:
        raise AssertionError("a lock was asked for")

    monkeypatch.setattr(fcntl, "flock", refused)
    assert await _passes(session_flow.open_flow(tmp_path), _Phases()) == 0


async def test_on_shared_storage_a_session_s_flow_is_the_group_s_whatever_the_umask(tmp_path: Path) -> None:
    """A later leg may be another account of the session's group. It claims the flow's node, books into the
    folders the first leg made and writes a round into its spec: none of them is the first leg's alone."""
    with on_shared_storage(tmp_path) as shared:
        flow = session_flow.open_flow(shared / "MB-flow")

        assert await _drive(flow, _Phases(ends=EXPLORE)) == 0
        session_flow.add_round(flow)

        assert steps.lock_file(flow).is_file()
        assert not_the_groups(shared / "MB-flow") == []


@pytest.mark.parametrize("ended", [EXPLORE, FINAL])
async def test_a_round_that_is_over_stands_at_its_sweep_whether_or_not_the_phases_after_its_end_are_booked(
    tmp_path: Path, ended: str
) -> None:
    """The session's drive stops before the sweep. Where EXPLORE ended the session, FINAL has no job and is not booked
    yet: the round is over all the same, and its sweep is what is left of it."""

    flow, jobs = session_flow.open_flow(tmp_path, swept=True), _Phases(ended).jobs()
    drive = driver.passes(flow, jobs, stop=functools.partial(session_flow.sweep_is_next, flow))

    assert await jobs.drive(functools.partial(driver.more, drive)) == driver.EXIT_STOPPED

    assert session_flow.standing(flow) == Standing(session_flow.SWEEP, None)

    async def swept(out: Path) -> int:
        session_flow.leave_swept(out, "succeeded")
        return 0

    sweep = Awaited({session_flow.SWEEP: swept})
    assert await sweep.drive(functools.partial(driver.more, driver.passes(flow, sweep))) == 0
    assert session_flow.standing(flow) == Standing(None, None)
    assert steps.latest_state(flow)[1]["phases"]["sweep"] == {"rc": 0, "swept": "succeeded", "left": 0}
