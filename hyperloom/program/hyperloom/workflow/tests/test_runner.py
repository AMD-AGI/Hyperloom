# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The workflow's runner (``hyperloom/workflow``): its steps and its built-in driver, on fake nodes.

The planner is a stand-in (``standin.py``), so these tests hold the runner alone to what it promises: a job is
launched once, one job a node, a block's plan is pinned, a job past its bound is stopped, and a killed driver is
carried on. A job on a fake node is a local process (``fake_job.py``), started by the spec's launch line as a real
job would be.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from hyperloom.workflow import __main__ as command
from hyperloom.workflow import driver, planner, steps

HERE = Path(__file__).resolve().parent
#: The folder ``hyperloom`` is imported from, where a driver started as a command runs.
SRC = HERE.parents[2]
STANDIN = "hyperloom.workflow.tests.standin"
FAKE = HERE / "fake_job.py"
POLL = 0.02


def _spec(tmp_path: Path, flow: list[dict], sleep: float = 0.0, extra: str = "", **over) -> Path:
    """A spec for the stand-in planner, with ``flow`` as its blocks."""
    shared = tmp_path / "runs" / "fake"
    job = f"{sys.executable} {FAKE} --out {{out}} --point={{point}} --shared {shared} --sleep {sleep}{extra}"
    spec = {
        "name": "demo",
        "nodes": ["n0", "n1", "n2"],
        "workdir": "runs",
        "launch": "export FAKE_NODE={node}; {command}",
        "commands": {"work": f"{job} --kind work"},
        "flow": flow,
        **over,
    }
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(spec))
    return path


def _flow(path: Path) -> steps.Flow:
    return steps.load(path, STANDIN)


def _run(path: Path) -> int:
    return driver.run(_flow(path), POLL)


def _state(path: Path) -> dict:
    return steps.latest_state(_flow(path))[1]


def _launches(tmp_path: Path) -> list[str]:
    f = tmp_path / "runs" / "fake" / "launches.log"
    return [x.split()[0] for x in f.read_text().splitlines()] if f.is_file() else []


def _claims(tmp_path: Path) -> list[Path]:
    return list((tmp_path / "runs" / "nodes").glob("*.claim"))


def _live(flow: steps.Flow) -> dict:
    """The block in work as its files stand: each planned job as it was booked, or with its launch record while it
    runs, or pending; with the block's events and each node's failed launches in a row."""
    k = steps.latest_state(flow)[0]
    jobs = []
    for planned in steps.plan_of(flow, k)["jobs"]:
        done, started = steps.done_file(flow, planned["id"]), flow.planner.job_dir(flow.spec, planned) / steps.STARTED
        if done.is_file():
            jobs.append(steps.read(done))
        elif started.is_file():
            jobs.append({**planned, **steps.read(started), "state": "running"})
        else:
            jobs.append({**planned, "state": "pending"})
    return {"jobs": jobs, "log": steps.events(flow, k), "launch_failures": steps.failures(flow)}


WORK = [{"id": "a", "block": "work", "points": ["p1", "p2", "p3", "p4"]}]


def test_a_workflow_runs_to_its_end_with_each_job_launched_once_and_one_job_a_node(tmp_path, capsys):
    spec = _spec(
        tmp_path,
        [
            {"id": "a", "block": "work", "points": ["p1", "p2", "p3", "p4"]},
            {"id": "m", "block": "merge", "points": ["p1", "p2"]},
            {"id": "b", "block": "work", "points": ["p1", "p2"]},
        ],
        sleep=0.05,
    )
    assert _run(spec) == 0
    state = _state(spec)
    assert len(state["jobs"]) == 8 and all(j["state"] == "ended" for j in state["jobs"])
    launched = _launches(tmp_path)
    assert len(launched) == len(set(launched)) == 8  # each job once
    assert not (tmp_path / "runs" / "fake" / "violations.log").exists()  # one job a node
    assert state["tree"] == "merged" and state["learned"] == ["a", "m", "b"] and state["step"] == 3
    assert len(state["readings"]) == 8  # every job left a value
    assert all(j["result"]["saw_note"] for j in state["jobs"])
    assert [p.name for p in sorted((tmp_path / "runs").glob("notes-*.md"))] == [
        "notes-0.md",
        "notes-1.md",
        "notes-2.md",
    ]
    assert not _claims(tmp_path)
    assert _run(spec) == 0 and len(_launches(tmp_path)) == 8  # run again: nothing is left to do
    assert steps.status(_flow(spec)) == 0
    assert "demo: 0/4 points done" in capsys.readouterr().out


def test_a_merge_block_whose_job_failed_is_not_taken_and_the_log_says_why(tmp_path):
    spec = _spec(tmp_path, [{"id": "m", "block": "merge", "points": ["p1", "p2"]}], extra=" --fail p1")
    assert _run(spec) == 0
    state = _state(spec)
    assert [j["state"] for j in state["jobs"]] == ["failed", "ended"] and state["tree"] is None
    assert any("merge m rejected: p1" in x for x in state["log"])


def test_the_run_command_says_when_the_workflow_is_done_and_where_it_stands(tmp_path, capsys):
    spec = _spec(tmp_path, WORK)
    assert command.main(["run", str(spec), "--planner", STANDIN, "--poll", str(POLL)]) == 0
    out = capsys.readouterr().out
    assert "The workflow is done: 1 block(s) booked." in out and "demo: " in out
    assert command.main(["run", str(spec), "--planner", STANDIN, "--poll", str(POLL)]) == 0  # asked again
    assert "The workflow is done" in capsys.readouterr().out and len(_launches(tmp_path)) == 4


def test_a_block_s_plan_is_pinned_and_a_started_block_the_spec_changed_is_refused(tmp_path, capsys):
    spec = _spec(tmp_path, WORK)
    flow = _flow(spec)
    w = flow.workdir
    steps.init(flow, steps.state_before(flow, 0))
    assert steps.plan(flow, 0, w / "a.json") == 0
    assert steps.plan(flow, 0, w / "b.json") == 0
    assert steps.read(w / "a.json") == steps.read(w / "b.json")  # the same plan, its time included
    spec.write_text(spec.read_text().replace('"p4"', '"p5"'))
    assert steps.plan(_flow(spec), 0, w / "c.json") == steps.EXIT_CHANGED
    assert "has started, and the spec changed it" in capsys.readouterr().err
    assert _run(spec) == steps.EXIT_CHANGED and _launches(tmp_path) == []  # the driver refuses it before any step
    assert "has started, and the spec changed it" in capsys.readouterr().err


def test_a_started_block_that_the_spec_no_longer_has_is_refused(tmp_path, capsys):
    spec = _spec(tmp_path, [*WORK, {"id": "b", "block": "work", "points": ["p1"]}])
    assert _run(spec) == 0
    doc = json.loads(spec.read_text())
    doc["flow"] = doc["flow"][:1]
    spec.write_text(json.dumps(doc))
    assert _run(spec) == steps.EXIT_CHANGED
    assert "the spec no longer has it" in capsys.readouterr().err


def test_a_job_that_hands_itself_over_is_launched_again_until_it_ends_and_is_booked_once(tmp_path):
    """A job that ends its part with 75 has not ended: nothing is booked for it, its node goes back to the pool,
    and its command is launched again. Its next run carries it on; when that ends, the job is booked as any
    other."""
    spec = _spec(tmp_path, [{"id": "a", "block": "work", "points": ["p1", "p2"]}], extra=" --hand-over 2", nodes=["n0"])
    assert _run(spec) == 0
    state = _state(spec)
    assert [j["state"] for j in state["jobs"]] == ["ended", "ended"] and len(state["readings"]) == 2
    assert len(_launches(tmp_path)) == 6  # each job ran three times: two hand-overs, then its end
    assert all(j["handed_over"] == 2 and j["handed_over_on"] == ["n0", "n0"] for j in state["jobs"])
    assert sum("handed over on n0 (exit 75), not ended" in x for x in state["log"]) == 4
    first = steps.plan_of(_flow(spec), 0)["jobs"][0]
    jdir = Path(_flow(spec).planner.job_dir(_flow(spec).spec, first))
    assert sorted(p.name for p in jdir.glob("handover-*")) == [
        "handover-1.json",
        "handover-1.log",
        "handover-1.rc",
        "handover-2.json",
        "handover-2.log",
        "handover-2.rc",
    ]
    assert (jdir / "rc").read_text().strip() == "0" and not _claims(tmp_path)
    assert not (tmp_path / "runs" / "fake" / "violations.log").exists()  # one job a node, hand-overs included


def test_a_job_whose_hand_over_was_cut_by_a_kill_is_launched_once_by_the_next_driver(tmp_path, monkeypatch):
    """A driver killed between setting a hand-over's launch record aside and setting its ``rc`` aside leaves the job
    pending with the 75 of the launch before. The next driver's launch is not read by that 75: read so, the job
    would be launched a second time while it runs."""
    spec = _spec(tmp_path, [{"id": "a", "block": "work", "points": ["p1"]}], 0.3, " --hand-over 1", nodes=["n0"])
    jdir, replace = tmp_path / "runs" / "run" / "s0-a-000-p1", os.replace

    def killed(source, target, **how):
        if source == jdir / "rc":
            raise KeyboardInterrupt
        replace(source, target, **how)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", killed)
        with pytest.raises(KeyboardInterrupt):
            _run(spec)
    assert steps.handed_over(jdir) and not (jdir / steps.STARTED).exists()

    assert _run(spec) == 0

    assert len(_launches(tmp_path)) == 2, "the launch that handed over, and the one that carried the job on"
    assert [(job["state"], job["handed_over"]) for job in _state(spec)["jobs"]] == [("ended", 1)]


def test_a_job_that_hands_itself_over_too_often_is_booked_failed_with_why(tmp_path, monkeypatch):
    monkeypatch.setattr(steps, "MAX_HANDOVERS", 1)
    spec = _spec(tmp_path, [{"id": "a", "block": "work", "points": ["p1"]}], extra=" --hand-over 5")
    assert _run(spec) == 0
    (job,) = _state(spec)["jobs"]
    assert job["state"] == "failed" and len(_launches(tmp_path)) == 2
    assert "handed itself over 2 times, and 1 is the most" in job["result"]["why"] and not _claims(tmp_path)
    # It is booked, so it has ended: with a code of its own, in the record and in its folder. 75 stays "not ended".
    assert job["result"]["rc"] == steps.HANDED_OVER_TOO_OFTEN != steps.HANDED_OVER
    jdir = Path(_flow(spec).planner.job_dir(_flow(spec).spec, job))
    assert (jdir / "rc").read_text().strip() == str(steps.HANDED_OVER_TOO_OFTEN)


def test_a_job_past_its_bound_is_stopped_and_booked_failed(tmp_path):
    # A job sleeps far longer than the test may take on a loaded machine, so none ends by itself: every one is
    # stopped, and none leaves a reading. How long the run took is not asked.
    spec = _spec(tmp_path, WORK, sleep=120.0, measure={"job_hours": {"work": 0.00005}})
    assert _run(spec) == 0
    state = _state(spec)
    assert len(state["jobs"]) == 4 and all(j["state"] == "failed" and j["result"]["rc"] == 124 for j in state["jobs"])
    assert all("over its bound" in j["result"]["why"] for j in state["jobs"])
    assert all("SIGTERM to process group" in j["result"]["why"] for j in state["jobs"])
    assert state["readings"] == [] and not _claims(tmp_path)
    deadline = time.time() + 30.0  # the stopped jobs are gone: each fake node is free again
    while list((tmp_path / "runs" / "fake").glob("*.busy")) and time.time() < deadline:
        time.sleep(0.05)
    assert not list((tmp_path / "runs" / "fake").glob("*.busy"))


def test_a_job_that_does_not_end_on_sigterm_keeps_its_node_until_its_processes_are_gone(tmp_path, monkeypatch):
    """One node and a job past its bound that ignores SIGTERM. The runner signals it once and never kills it: the
    job stays running and holds its node, so the next job is not started beside it. Once a person has ended it,
    it is booked failed and the node is free."""
    monkeypatch.setattr(steps, "STOP_GRACE_S", 0.3)
    # The launch line ignores SIGTERM before the job starts, and an ignored signal stays ignored in what it starts.
    spec = _spec(
        tmp_path,
        [{"id": "a", "block": "work", "points": ["p1", "p2"]}],
        sleep=30.0,
        extra=" --ignore-term",
        nodes=["n0"],
        measure={"job_hours": {"work": 1.0}},
        launch="trap '' TERM; export FAKE_NODE={node}; {command}",
    )
    flow, pids = _flow(spec), []
    try:
        assert driver.run(flow, 0.1, max_loops=2) == driver.EXIT_PASSES  # the first job is launched
        pids.append(_live(flow)["jobs"][0]["pid"])
        # The job says it was launched once its interpreter is up. Only then is it made to be past its bound: a
        # signal sent while its launch line is still starting, on a loaded machine, would end the line itself.
        deadline = time.time() + 30.0
        while not _launches(tmp_path) and time.time() < deadline:
            time.sleep(0.05)
        assert len(_launches(tmp_path)) == 1
        (started,) = (tmp_path / "runs" / "run").glob("*/started.json")
        record = json.loads(started.read_text())
        started.write_text(json.dumps({**record, "started_s": record["started_s"] - 7200.0}))  # two hours ago
        assert driver.run(flow, 0.1, max_loops=3) == driver.EXIT_PASSES  # a driver finds it past its bound of one
        live = _live(flow)
        first, second = live["jobs"]
        assert first["state"] == "running" and first["signalled"] and steps.alive(first)
        assert "SIGTERM to process group" in first["stopping"] and second["state"] == "pending"
        assert sum("stays held" in x for x in live["log"]) == 1 and len(_launches(tmp_path)) == 1
        assert len(_claims(tmp_path)) == 1
        os.killpg(first["pid"], signal.SIGKILL)  # a person ends it: the test, not the runner
        with contextlib.suppress(ChildProcessError):
            os.waitpid(first["pid"], 0)  # the launch line's parent takes its end, as a driver or init does
        deadline = time.time() + 5.0
        while steps.alive(first) and time.time() < deadline:
            time.sleep(0.05)
        assert driver.run(flow, 0.1, max_loops=3) == driver.EXIT_PASSES  # a new driver: the group is gone
        live = _live(flow)
        first, second = live["jobs"]
        pids.append(second.get("pid"))
        assert first["state"] == "failed" and first["result"]["rc"] == 124
        assert "SIGTERM to process group" in first["result"]["why"]
        deadline = time.time() + 10.0
        while len(_launches(tmp_path)) < 2 and time.time() < deadline:
            time.sleep(0.05)
        assert second["state"] == "running" and len(_launches(tmp_path)) == 2  # the node went to the next job
    finally:
        for pid in pids:
            if pid:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pid, signal.SIGKILL)


def test_a_launch_line_that_dies_before_its_job_ran_is_run_again(tmp_path):
    """A launch line that dies the first time it runs, before the job's command. Nothing ran, so the job is
    launched again, as a new launch, with the failed one's record set aside."""
    flag = tmp_path / "died-once"
    launch = f"export FAKE_NODE={{node}}; if [ ! -e {flag} ]; then touch {flag}; exit 7; fi; {{command}}"
    spec = _spec(tmp_path, WORK, launch=launch, nodes=["n0"])
    assert _run(spec) == 0
    state = _state(spec)
    assert all(j["state"] == "ended" for j in state["jobs"]) and len(state["readings"]) == 4
    assert len(_launches(tmp_path)) == 4  # the job's own command ran once for each job
    run = tmp_path / "runs" / "run"
    again = [x for x in state["log"] if "the launch on n0 failed (exit 7); the job is pending again" in x]
    assert len(again) == 1
    assert [j.get("launches_failed") for j in state["jobs"]] == [1, None, None, None]
    assert len(list(run.glob("s0-*/launch-1.json"))) == 1  # the failed launch's record


@pytest.mark.parametrize("key", steps.PLACED)
def test_a_job_that_names_a_node_or_another_job_is_refused_before_its_block_is_pinned(tmp_path, monkeypatch, key):
    """The runner places no job on a node and starts none after another. A planner that asks for either is told
    so, where it would otherwise see its jobs start in the plan's order on any free node."""
    spec = _spec(tmp_path, WORK)
    flow = _flow(spec)
    planned = flow.planner.plan_block
    monkeypatch.setattr(flow.planner, "plan_block", lambda *given: [{**job, key: "n1"} for job in planned(*given)])
    with pytest.raises(SystemExit, match=f"names {key}. This runner places no job on a node"):
        driver.run(flow, POLL)
    assert not steps.pinned(flow, 0).is_file() and _launches(tmp_path) == []
    monkeypatch.setattr(flow.planner, "plan_block", lambda *given: [{**job, key: None} for job in planned(*given)])
    assert driver.run(flow, POLL) == 0, "a key with nothing in it names nothing"


def test_a_workflow_ends_early_when_every_point_is_done(tmp_path):
    spec = _spec(tmp_path, [*WORK, {"id": "b", "block": "work", "points": ["p1", "p2"]}], target=1.0)
    assert _run(spec) == 0
    state = _state(spec)
    assert state["ended_early"] == "a" and len(state["jobs"]) == 4 and len(_launches(tmp_path)) == 4
    assert steps.read(steps.plan_file(_flow(spec), 1))["jobs"] == []


def test_a_killed_driver_is_carried_on_and_no_job_is_launched_twice(tmp_path):
    points = ["p1", "p2", "p3", "p4", "p5", "p6"]
    spec = _spec(tmp_path, [{"id": "a", "block": "work", "points": points}], sleep=1.0)
    argv = [sys.executable, "-m", "hyperloom.workflow", "run", str(spec), "--planner", STANDIN, "--poll", "0.05"]
    first = subprocess.Popen(argv, cwd=SRC, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 30.0
        while len(_launches(tmp_path)) < 2 and time.time() < deadline:
            time.sleep(0.05)
        assert len(_launches(tmp_path)) >= 2, "the driver started no job"
    finally:
        first.send_signal(signal.SIGKILL)
        first.wait()
    assert first.returncode == -signal.SIGKILL
    assert _run(spec) == 0  # a second driver, in the middle of the block
    state = _state(spec)
    launched = _launches(tmp_path)
    assert sorted(launched) == sorted(j["id"] for j in state["jobs"]) and len(launched) == 6
    assert all(j["state"] == "ended" for j in state["jobs"])
    assert not (tmp_path / "runs" / "fake" / "violations.log").exists() and not _claims(tmp_path)


def test_a_second_driver_on_one_workdir_is_refused(tmp_path, capsys):
    spec = _spec(tmp_path, WORK)
    (tmp_path / "runs").mkdir()
    with open(tmp_path / "runs" / "driver.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert _run(spec) == driver.EXIT_HELD
    assert "another driver holds" in capsys.readouterr().err and _launches(tmp_path) == []
    assert _run(spec) == 0


class _Handle:
    """A job that a test starts without a process: it runs for ``polls`` looks, then leaves its result and its rc."""

    def __init__(self, out: Path, polls: int):
        self.out, self.polls = out, polls

    def poll(self):
        self.polls -= 1
        if self.polls >= 0:
            return None
        (self.out / "result.json").write_text(json.dumps({"value": 1.0}))
        (self.out / "rc").write_text("0\n")
        return 0


def _starter(started: list, polls: int = 1):
    """A ``spawn_fn`` that records each start and gives a ``_Handle``."""

    def spawn_fn(spec, node, command):
        out = Path(shlex.split(command)[2])  # "mkdir -p <the job's folder> && ..."
        started.append((out.name, node))
        return _Handle(out, polls)

    return spawn_fn


def test_the_driver_stops_after_the_passes_it_was_given_and_is_carried_on(tmp_path):
    spec = _spec(tmp_path, WORK)
    flow, started = _flow(spec), []
    assert driver.run(flow, 0, _starter(started, polls=10_000), max_loops=3) == driver.EXIT_PASSES
    live = _live(flow)
    assert [j["state"] for j in live["jobs"]] == ["running"] * 3 + ["pending"] and steps.latest_state(flow)[0] == 0
    assert [j["node"] for j in live["jobs"][:3]] == ["n0", "n1", "n2"]  # one job a node, in the plan's order
    for j in live["jobs"][:3]:  # the first driver's jobs end by themselves; the second reads their files
        out = flow.planner.job_dir(flow.spec, j)
        (out / "result.json").write_text(json.dumps({"value": 1.0}))
        (out / "rc").write_text("0\n")
    assert driver.run(flow, 0, _starter(started), max_loops=500) == 0
    assert len(started) == len({jid for jid, _ in started}) == 4  # each job once, over the two drivers
    assert all(j["state"] == "ended" for j in _state(spec)["jobs"]) and steps.latest_state(flow)[0] == 1
    assert not _claims(tmp_path)


class _Dead:
    """A launch line that exits non-zero at once, before its job wrote anything."""

    pid = None

    def poll(self):
        return 255


@pytest.mark.parametrize("says", ["", "s7-gone-000-p1"])
def test_a_claim_of_no_job_that_is_waited_for_ends_the_run_with_the_file_to_remove(tmp_path, says):
    """Nothing would give such a node back: a driver that waited for it would wait for ever."""
    flow = _flow(_spec(tmp_path, WORK, nodes=["n0"]))
    claim = steps.nodes_dir(flow) / "n0.claim"
    steps.write_text(claim, says)

    with pytest.raises(RuntimeError, match=f"{claim} says that {says or 'no job'} holds the node n0"):
        driver.run(flow, 0, max_loops=20)

    claim.unlink()
    assert driver.run(flow, POLL) == 0


def test_a_node_whose_launches_fail_three_times_in_a_row_is_out_and_its_jobs_run_elsewhere(tmp_path):
    spec = _spec(tmp_path, [{"id": "a", "block": "work", "points": [f"p{i}" for i in range(1, 9)]}])
    flow, started = _flow(spec), []
    good = _starter(started)
    assert driver.run(flow, 0, lambda s, node, c: _Dead() if node == "n0" else good(s, node, c), max_loops=500) == 0
    state = _state(spec)
    assert all(j["state"] == "ended" and j["ran_on"] != "n0" for j in state["jobs"])  # each ran on another node
    assert state["launch_failures"] == {"n0": steps.LAUNCH_TRIES}
    assert sum("n0: 3 launches in a row failed on it" in x for x in state["log"]) == 1  # said once
    assert sum("the job is pending again" in x for x in state["log"]) == 3
    assert sorted(j["launches_failed"] for j in state["jobs"] if j.get("launches_failed")) == [1, 1, 1]
    assert not _claims(tmp_path)


def test_a_launch_that_worked_ends_its_node_s_row_of_failed_ones(tmp_path):
    spec = _spec(tmp_path, [{"id": "a", "block": "work", "points": [f"p{i}" for i in range(1, 7)]}], nodes=["n0"])
    flow, started, launches = _flow(spec), [], []
    good = _starter(started)

    def every_other(s, node, command):
        launches.append(node)
        return _Dead() if len(launches) % 2 else good(s, node, command)

    assert driver.run(flow, 0, every_other, max_loops=2000) == 0
    state = _state(spec)
    assert len(launches) == 12 and all(j["state"] == "ended" for j in state["jobs"])
    assert not any("in a row failed" in x for x in state["log"]) and state["launch_failures"] == {"n0": 0}


def test_with_no_node_left_the_driver_stops_and_says_why_and_a_driver_run_again_tries_again(tmp_path, capsys):
    spec = _spec(tmp_path, WORK, nodes=["n0"])
    flow, started = _flow(spec), []
    assert driver.run(flow, 0, lambda s, node, c: _Dead(), max_loops=500) == steps.EXIT_NO_NODE
    live = _live(flow)
    first = live["jobs"][0]
    assert first["state"] == "failed" and first["launches_failed"] == 3 and first["failed_on"] == ["n0"] * 3
    assert first["result"]["why"] == "the launch line failed 3 times before the job wrote its rc"
    assert not (flow.planner.job_dir(flow.spec, first) / "rc").exists()  # it left no rc of its own: it never ran
    assert [j["state"] for j in live["jobs"][1:]] == ["pending"] * 3 and live["launch_failures"] == {"n0": 3}
    assert "no node is left" in live["log"][-1] and "3 job(s) wait" in capsys.readouterr().err
    assert driver.run(flow, 0, _starter(started), max_loops=500) == 0  # the launches work again
    state = _state(spec)
    assert any("n0 get jobs again" in x for x in state["log"]) and len(started) == 3
    assert [j["state"] for j in state["jobs"]] == ["failed", "ended", "ended", "ended"]


def test_a_planner_is_named_and_checked(tmp_path, monkeypatch):
    monkeypatch.delenv(planner.ENV, raising=False)
    with pytest.raises(planner.NoPlanner, match="no planner: name one with --planner"):
        planner.load(None)
    with pytest.raises(planner.NoPlanner, match="json is no planner: it has no load_spec, new_state"):
        planner.load("json")
    for no_module in ("hyperloom.workflow.tests.no_such_planner", str(tmp_path / "planner.py"), "./planner", ""):
        with pytest.raises(planner.NoPlanner, match="does not load|no planner: name one"):
            planner.load(no_module)
    monkeypatch.setenv(planner.ENV, STANDIN)
    module = planner.load(None)
    assert all(callable(getattr(module, name)) for name in planner.REQUIRED)
    assert planner.constant(module, "ENDED") == "ended" and planner.constant(module, "UNTIL")[0] == "all_booked"


def test_a_spec_without_blocks_is_refused(tmp_path):
    spec = _spec(tmp_path, WORK)
    bare = types.ModuleType("bare")
    bare.load_spec = lambda path: {"name": "no blocks"}
    with pytest.raises(SystemExit, match="needs a spec whose planner gives it a workdir and blocks"):
        steps.load(spec, bare)


def test_a_run_takes_the_driver_s_lock_alone_and_never_waits_for_a_lock(tmp_path, monkeypatch):
    """The flow's folder may lie on shared storage, where a lock that is waited for stops the driver for as long as
    the storage's lock service does not answer. A driver takes one lock, of the whole folder, without waiting."""
    taken, flock = [], fcntl.flock

    def noted(held, how):
        taken.append(how)
        flock(held, how)

    monkeypatch.setattr(fcntl, "flock", noted)
    assert _run(_spec(tmp_path, WORK)) == 0
    assert taken == [fcntl.LOCK_EX | fcntl.LOCK_NB]


def test_the_driver_s_lock_is_in_the_run_s_workdir_and_a_second_driver_is_refused_while_it_is_held(tmp_path, capsys):
    spec = _spec(tmp_path, WORK)
    flow = _flow(spec)
    assert steps.lock_file(flow) == tmp_path / "runs" / "driver.lock"
    steps.lock_file(flow).parent.mkdir(parents=True, exist_ok=True)
    with open(steps.lock_file(flow), "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert _run(spec) == driver.EXIT_HELD
    assert "another driver holds" in capsys.readouterr().err
    assert _run(spec) == 0
