# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What follows a campaign, as a flow (``hyperloom/workflow/after.py``): the accuracy check and the sweep as steps
the runner runs once, the run's folder in the session, and what a stop and a job's hand-off time do to it."""

from __future__ import annotations

import json
import signal
import subprocess
import time

from hyperloom.workflow import after, driver, fixed
from hyperloom.workflow import steps as runner
from test_workflow_fixed import session_dir  # noqa: F401 - the fixture: a session whose campaign kept a change


def _readings(session):
    return sorted(p.name for p in (session / "readings").iterdir())


def test_the_steps_that_follow_a_campaign_are_its_accuracy_check_then_its_sweep(tmp_path):
    listed = after.steps_of(tmp_path / "s", accuracy=True, sweep=True, concs=[4, 16], limit=200)
    assert [(step["id"], step["kind"]) for step in listed] == [("accuracy", "accuracy"), ("sweep", "sweep")]
    assert listed[0]["config"] == {"session_dir": str(tmp_path / "s"), "limit": 200}
    assert listed[1]["config"] == {"session_dir": str(tmp_path / "s"), "concs": [4, 16]}
    assert after.steps_of(tmp_path / "s") == [] and after.after(tmp_path / "s", []).exit_code == 0


def test_what_follows_a_campaign_is_a_run_of_the_flow_in_the_session(session_dir):
    listed = after.steps_of(session_dir, accuracy=True, sweep=True, concs=[4], limit=100)
    got = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert got.exit_code == 0 and got.run_dir == session_dir / "flows" / "after-1"
    assert (got.code_of("accuracy"), got.steps["accuracy"]["status"], got.steps["accuracy"]["passed"]) == (
        0,
        "passed",
        True,
    )
    assert (got.code_of("sweep"), got.steps["sweep"]["status"]) == (0, "succeeded")
    assert got.steps["sweep"]["document"]["summary"]["successful_pairs"] == 2
    # the reports are where a sweep and a check leave them, and the run has its own record beside them
    assert (session_dir / "reports" / "conc_sweep_summary.json").is_file() and (
        session_dir / "reports" / "accuracy.json"
    ).is_file()
    spec = json.loads((got.run_dir / "spec.json").read_text())
    assert spec["steps"] == listed and spec["handover"] == "stop"
    assert sorted(p.name for p in (got.run_dir / "run").iterdir()) == ["s0-accuracy", "s1-sweep"]


def test_a_call_after_a_run_that_is_over_begins_a_new_run_which_reads_nothing_again(session_dir):
    listed = after.steps_of(session_dir, sweep=True, concs=[4])
    first = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    had = _readings(session_dir)
    again = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert first.run_dir.name == "after-1" and again.run_dir.name == "after-2" and again.code_of("sweep") == 0
    assert _readings(session_dir) == had  # the sweep carried every point its summary held
    # another request is another run, and reads what is new in it: 16, on both arms
    more = after.after(
        session_dir, after.steps_of(session_dir, sweep=True, concs=[4, 16]), spawn=fixed.inline, poll=0.01
    )
    assert more.run_dir.name == "after-3" and more.steps["sweep"]["document"]["concs"] == [8, 4, 16]
    new = set(_readings(session_dir)) - set(had)
    assert sorted(name.split("-")[2] for name in new if "-held-" not in name) == ["c16", "c16"]


def test_a_step_that_hands_itself_over_ends_the_call_with_75_and_the_next_call_carries_the_run_on(
    session_dir, monkeypatch
):
    listed = after.steps_of(session_dir, accuracy=True, sweep=True, concs=[4], limit=100)
    monkeypatch.setenv("HYPERLOOM_JOB_UNTIL", "1")  # this job's hand-off time has come
    got = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert got.exit_code == 75 and got.run_dir.name == "after-1" and got.steps == {}
    # the step was not launched again here: one hand-over, and nothing booked
    step = got.run_dir / "run" / "s0-accuracy"
    assert json.loads((step / "tries.json").read_text())["handed_over"] == 1
    assert sorted(p.name for p in step.glob("handover-*")) == ["handover-1.json", "handover-1.rc"]
    assert not (got.run_dir / "run" / "s1-sweep").exists()

    monkeypatch.delenv("HYPERLOOM_JOB_UNTIL")
    again = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert again.exit_code == 0 and again.run_dir == got.run_dir  # the same run, carried on
    assert again.steps["accuracy"]["status"] == "passed" and again.steps["sweep"]["status"] == "succeeded"


def test_a_stop_ends_the_run_before_its_next_step(session_dir):
    listed = after.steps_of(session_dir, accuracy=True, sweep=True, concs=[4], limit=100)
    run_dir = after.run_dir_for(session_dir, listed)
    flow = runner.load(run_dir / "spec.json", fixed)
    asked = []

    def stop():
        asked.append(len(asked))
        return len(asked) > 1  # yes before the second step

    assert driver.run(flow, 0.01, spawn_fn=fixed.inline, stop=stop) == driver.EXIT_STOPPED
    assert list(after.results(run_dir)) == ["accuracy"] and not (run_dir / "run" / "s1-sweep").exists()
    # a later call carries the same run on, and runs the step that was not started
    got = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert got.run_dir == run_dir and got.exit_code == 0 and got.steps["sweep"]["status"] == "succeeded"


def test_a_signal_is_passed_on_to_the_step_that_runs(tmp_path):
    run_dir = tmp_path / "flows" / "after-1"
    step = run_dir / "run" / "s0-sweep"
    step.mkdir(parents=True)
    job = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        (step / "started.json").write_text(json.dumps({"pid": job.pid}))
        (run_dir / "run" / "s1-other").mkdir()
        assert after.running(run_dir) == [job.pid]
        assert after.pass_on(run_dir, signal.SIGTERM) == 1
        assert job.wait(timeout=10) == -signal.SIGTERM
        (step / "rc").write_text("143\n")
        assert after.running(run_dir) == [] and after.pass_on(run_dir, signal.SIGTERM) == 0
    finally:
        job.kill()


def test_a_step_is_a_process_of_its_own_and_its_output_is_printed_as_it_comes(session_dir, capfd):
    """Through the launch line, as a command runs it: a sweep at a concurrency that is none is refused by the
    step's own job, in a process of its own, and its words reach the terminal."""
    began = time.time()
    assert after.main([str(session_dir), "--sweep", "--concs", "0"]) == 2
    out = capfd.readouterr().out
    assert "whole numbers of 1 or more" in out and "[hyperloom] after: sweep: exit 2" in out
    assert (session_dir / "flows" / "after-1" / "run" / "s0-sweep" / "job.log").is_file() and time.time() - began < 60
    assert after.main([str(session_dir)]) == 2 and after.main([str(session_dir), "--sweep", "--concs", "x"]) == 2


def test_what_is_no_session_is_refused_and_nothing_is_made_there(tmp_path, capsys):
    nothing = tmp_path / "nothing"
    got = after.after(nothing, after.steps_of(nothing, sweep=True))
    assert got.exit_code == 2 and got.run_dir is None and "holds no Hyperloom 2.0 session" in got.refused[0]
    assert after.main([str(nothing), "--sweep"]) == 2 and "holds no Hyperloom 2.0 session" in capsys.readouterr().err
    assert not nothing.exists()
