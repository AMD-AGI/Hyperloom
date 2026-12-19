# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A branch as a job of the job EXPLORE runs as: the flow's record is told of a branch whose start is asked, of each
new K and of its stop, and of the integrator of each run of EXPLORE; it is told nothing of a branch that never
started, decides nothing, and never fails a branch; and a session taken up again ends what an earlier run left open."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import pytest

from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.vocab import StopCause
from hyperloom.contracts.fork import ForkRequest
from hyperloom.scheduling.branch_jobs import LEFT_OPEN, BranchJobs
from hyperloom.scheduling.branches import BatchStart
from hyperloom.scheduling.explore import EXPLORE_CUT, ExploreWindow
from hyperloom.scheduling.roster import BranchOrigin, BranchStatus, BranchStop
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.loop_doubles import doubled_loop
from hyperloom.scheduling.tests.peer_fakes import GivenPlaces
from hyperloom.scheduling.tests.test_branches import AGENT, NODE_B, NOW, OPEN_BY, Bench, BrokenRuntime, _runs_started
from hyperloom.workflow import subjobs

FLAT = BranchStop(StopCause.JUDGE, "flat", NOW)


def _first_batch(bench: Bench) -> BatchStart:
    return BatchStart(BranchOrigin.FIRST_BATCH, bench.root, OPEN_BY)


def _record(tmp_path: Path) -> Path:
    """The folder of the job EXPLORE runs as, in these tests."""

    return tmp_path / "MB-flow" / "phases" / "s2-explore"


def _job(record: Path, name: str) -> dict:
    """The record of the job ``name``, without the times it was written at."""

    read = subjobs.read_job(subjobs.folder_of(record, name))
    opened = {key: value for key, value in read["opened"].items() if key != "opened"}
    words = [{key: value for key, value in word.items() if key != "at"} for word in read["words"]]
    ended = read["ended"] and {key: value for key, value in read["ended"].items() if key != "ended"}
    return {"opened": opened, "words": words, "ended": ended}


async def test_a_branch_whose_start_is_asked_is_a_job_opened_a_new_k_a_word_to_it_and_its_stop_its_end(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()
    record = _record(tmp_path)
    bench.control.record_in(BranchJobs(record))

    await bench.control.open_branches(2, _first_batch(bench))
    await bench.control.apply_k({"b01": 1})
    await bench.control.stop_branch("b02", FLAT)

    assert subjobs.jobs_of(record) == ["b01", "b02"]
    started = {"origin": "first_batch", "driver": "specialist", "start_commit": bench.root, "k": 2}
    assert _job(record, "b01") == {"opened": {"name": "b01", **started}, "words": [{"k": 1}], "ended": None}
    assert _job(record, "b02") == {
        "opened": {"name": "b02", **started},
        "words": [],
        "ended": {"cause": "judge", "reason": "flat"},
    }
    assert bench.roster.entry("b01").k == 1 and bench.roster.entry("b02").stop == FLAT, "the roster decided"


async def test_an_agents_branch_on_another_node_says_its_agent_and_its_node(tmp_path: Path) -> None:
    bench = await Bench(tmp_path, places=GivenPlaces(NODE_B)).rooted()
    record = _record(tmp_path)
    bench.control.record_in(BranchJobs(record))

    await bench.control.open_agent_branches((AGENT,), bench.root, OPEN_BY)

    assert _job(record, "b01")["opened"] == {
        "name": "b01",
        "origin": "agent",
        "driver": "autonomous",
        "start_commit": bench.root,
        "k": 2,
        "agent": AGENT,
        "node": NODE_B,
    }


async def test_a_branch_whose_start_failed_is_a_job_that_opened_and_ended_as_not_started(tmp_path: Path) -> None:
    bench = await Bench(tmp_path, runtime=BrokenRuntime).rooted()
    record = _record(tmp_path)
    bench.control.record_in(BranchJobs(record))

    await bench.control.open_branches(1, _first_batch(bench))

    ended = _job(record, "b01")["ended"]
    assert ended is not None and ended["cause"] == "start_failed" and "no GPU left for b01" in ended["reason"]


async def test_a_branch_that_never_started_and_the_integration_branch_are_no_jobs(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()
    record = _record(tmp_path)
    bench.control.record_in(BranchJobs(record))
    await bench.control.open_branches(1, _first_batch(bench))
    fork = await bench.desk.admit(ForkRequest("b01", bench.root, "a fix"))
    assert bench.roster.entry(fork.branch).status is BranchStatus.ADMITTED

    await bench.control.apply_k({fork.branch: 1})
    await bench.control.stop_branch("b01", FLAT)
    await bench.control.stop_branch(INTEGRATION_BRANCH, BranchStop(StopCause.SESSION_END, "the session ended", NOW))

    assert bench.roster.entry(fork.branch).stop is not None, "the fork stopped with the branch that asked for it"
    assert subjobs.jobs_of(record) == ["b01"]


async def test_a_session_with_no_flow_under_it_records_nothing(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).rooted()

    await bench.control.open_branches(1, _first_batch(bench))
    await bench.control.apply_k({"b01": 1})
    await bench.control.stop_branch("b01", FLAT)

    assert not list(tmp_path.rglob("jobs")) and not list(tmp_path.rglob("opened.json"))


async def test_a_record_that_cannot_be_written_is_logged_and_fails_no_branch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bench = await Bench(tmp_path).rooted()
    record = tmp_path / "a-file-where-the-folder-would-be"
    record.write_text("no folder")
    bench.control.record_in(BranchJobs(record))

    with caplog.at_level(logging.ERROR, logger="hyperloom.scheduling.branch_jobs"):
        opened = await bench.control.open_branches(1, _first_batch(bench))
        await bench.control.apply_k({"b01": 1})
        await bench.control.stop_branch("b01", FLAT)
    await _runs_started()

    assert [(entry.branch, entry.stop) for entry in opened] == [("b01", None)]
    assert bench.sessions.started == {"b01": bench.root} and bench.roster.entry("b01").stop == FLAT
    assert "the flow's record of b01 was not written" in caplog.text


async def test_a_session_taken_up_again_ends_the_jobs_an_earlier_run_left_open_as_the_roster_stopped_them(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).rooted()
    record = _record(tmp_path)
    earlier = BranchJobs(record)
    bench.control.record_in(earlier)
    await bench.control.open_branches(2, _first_batch(bench))
    earlier.integrator_opened()
    bench.control.record_in(BranchJobs())  # the earlier run ends without the record being told
    await bench.control.stop_branch("b01", BranchStop(StopCause.SESSION_END, "resumed after time_exhausted", NOW))

    bench.control.record_in(BranchJobs(record))

    assert _job(record, "b01")["ended"] == {
        "cause": "session_end",
        "reason": "resumed after time_exhausted",
        "found": LEFT_OPEN,
    }
    assert _job(record, "b02")["ended"] is None, "a branch still live stays open"
    assert _job(record, "integrator-1")["ended"] == {"reason": LEFT_OPEN}

    await bench.control.stop_branch("b02", FLAT)

    assert _job(record, "b02")["ended"] == {"cause": "judge", "reason": "flat"}, "a job an earlier run opened is ended"


def _window(record: Path | None, end: float) -> ExploreWindow:
    return ExploreWindow("root", "root", end, end + 600.0, 5.0, math.inf, math.inf, (), (), record=record)


async def test_the_integrator_is_a_job_of_each_run_of_explore_from_its_first_round_to_the_end(tmp_path: Path) -> None:
    record = _record(tmp_path)
    first = doubled_loop(tmp_path / "first")

    assert await first.explorer.run(_window(record, NOW + 60.0)) is SessionStopReason.TIME_EXHAUSTED

    assert subjobs.jobs_of(record) == ["integrator-1"]
    assert _job(record, "integrator-1") == {
        "opened": {"name": "integrator-1", "kind": "integrator"},
        "words": [],
        "ended": {"reason": "time_exhausted"},
    }

    again = doubled_loop(tmp_path / "again")
    assert await again.explorer.run(_window(record, NOW + 60.0)) is SessionStopReason.TIME_EXHAUSTED

    assert sorted(subjobs.jobs_of(record)) == ["integrator-1", "integrator-2"]
    assert _job(record, "integrator-2")["ended"] == {"reason": "time_exhausted"}


async def test_an_explore_with_no_time_opens_no_integrator_and_one_with_no_record_writes_none(tmp_path: Path) -> None:
    record = _record(tmp_path)
    over = doubled_loop(tmp_path / "over")

    await over.explorer.run(_window(record, NOW))

    assert subjobs.jobs_of(record) == []

    plain = doubled_loop(tmp_path / "plain")
    await plain.explorer.run(_window(None, NOW + 60.0))

    assert not list(tmp_path.rglob("opened.json"))


async def test_an_explore_that_is_cut_says_so_of_its_integrator(tmp_path: Path) -> None:
    record = _record(tmp_path)
    loop = doubled_loop(tmp_path / "cut")

    async def raising() -> float:
        if loop.time.now() > NOW:
            raise RuntimeError("the cap could not be read")
        return math.inf

    window = ExploreWindow(
        "root", "root", NOW + 60.0, NOW + 660.0, 5.0, math.inf, math.inf, (), (), final_cap=raising, record=record
    )
    with pytest.raises(RuntimeError, match="the cap could not be read"):
        await loop.explorer.run(window)

    assert _job(record, "integrator-1")["ended"] == {"reason": EXPLORE_CUT}
