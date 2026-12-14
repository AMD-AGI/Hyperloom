# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What follows a campaign, as a flow (``hyperloom/workflow/after.py``): the accuracy check and the sweep as steps
the runner runs once, the run's folder in the session, and what a stop and a job's hand-off time do to it."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time

from frontdoor_run import argv as _argv
from hyperloom.frontdoor import api, bench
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


#: The steps of an accuracy check, as the run's folders name them.
ACCURACY_STEPS = ["accuracy-begin", "accuracy-baseline", "accuracy-optimized", "accuracy"]
#: The steps of a sweep of the fixture's session at 8 and 4, as the run's folders name them.
SWEEP_STEPS = [
    "sweep-begin",
    "sweep-baseline-c8",
    "sweep-baseline-c4",
    "sweep-baseline-stop",
    "sweep-optimized-c8",
    "sweep-optimized-c4",
    "sweep-optimized-stop",
    "sweep",
]


def test_a_sweep_is_listed_as_steps_of_its_own_each_a_job_that_needs_the_first(session_dir):
    listed = after.steps_of(session_dir, sweep=True, concs=[4])
    assert [step["id"] for step in listed] == SWEEP_STEPS and {step["kind"] for step in listed} == {"sweep"}
    session = str(session_dir)
    assert listed[0] == {
        "id": "sweep-begin",
        "kind": "sweep",
        "config": {"session_dir": session, "step": ["begin"], "concs": [4]},
    }
    assert listed[2] == {
        "id": "sweep-baseline-c4",
        "kind": "sweep",
        "config": {"session_dir": session, "step": ["point", "baseline", 4]},
        "needs": "sweep-begin",
    }
    assert listed[3]["config"]["step"] == ["stop", "baseline"] and listed[-1]["config"]["step"] == ["end"]
    assert all(step["needs"] == "sweep-begin" for step in listed[1:])
    # the same list at every call: a later call with the same request carries the same run on
    assert after.steps_of(session_dir, sweep=True, concs=[4]) == listed


def test_an_accuracy_check_is_listed_as_steps_of_its_own_a_job_a_round(session_dir):
    listed = after.steps_of(session_dir, accuracy=True, limit=100)
    assert [step["id"] for step in listed] == ACCURACY_STEPS and {step["kind"] for step in listed} == {"accuracy"}
    session = str(session_dir)
    assert listed[0] == {
        "id": "accuracy-begin",
        "kind": "accuracy",
        "config": {"session_dir": session, "step": ["begin"], "limit": 100},
    }
    assert listed[1] == {
        "id": "accuracy-baseline",
        "kind": "accuracy",
        "config": {"session_dir": session, "step": ["round", "baseline"]},
        "needs": "accuracy-begin",
    }
    assert listed[-1]["config"]["step"] == ["end"] and listed[-1]["needs"] == "accuracy-begin"
    # a limit that is none: the check is one step, whose job says why
    assert [step["id"] for step in after.steps_of(session_dir, accuracy=True, limit=0)] == ["accuracy"]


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
    names = [*ACCURACY_STEPS, *SWEEP_STEPS]
    assert got.steps["accuracy-baseline"]["status"] == "in_progress"
    assert got.steps["accuracy-baseline"]["document"]["baseline"]["accuracy"] == 0.88
    assert sorted(p.name for p in (got.run_dir / "run").iterdir()) == sorted(f"s{k}-{n}" for k, n in enumerate(names))
    # every step left its result; a point's is the sweep as that point left it, and the last one's is the sweep's
    assert list(got.steps) == names and all(got.code_of(name) == 0 for name in names)
    assert got.steps["sweep-baseline-c4"]["status"] == "in_progress"
    assert [p["conc"] for p in got.steps["sweep-baseline-c4"]["document"]["baseline"]["points"]] == [8, 4]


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
    # the check's first step reads nothing and ran; its first round was not started
    assert got.exit_code == 75 and got.run_dir.name == "after-1" and list(got.steps) == ["accuracy-begin"]
    # the step was not launched again here: one hand-over, and it is not booked
    step = got.run_dir / "run" / "s1-accuracy-baseline"
    assert json.loads((step / "tries.json").read_text())["handed_over"] == 1
    assert sorted(p.name for p in step.glob("handover-*")) == ["handover-1.json", "handover-1.rc"]
    assert not (got.run_dir / "run" / "s2-accuracy-optimized").exists()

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
    assert list(after.results(run_dir)) == ["accuracy-begin"]
    assert not (run_dir / "run" / "s1-accuracy-baseline").exists()
    # a later call carries the same run on, and runs the step that was not started
    got = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert got.run_dir == run_dir and got.exit_code == 0 and got.steps["sweep"]["status"] == "succeeded"


def _on_the_round_of(monkeypatch, conc, arm, then):
    """Call ``then`` once, while the round of ``arm`` at ``conc`` is measured."""
    real, done = bench.run_round, []

    def run_round(config, run_dir, log, environ_):
        code = real(config, run_dir, log, environ_)
        document = json.loads(config.read_text())
        kept = bool(document["server"]["candidate"]["args"]["add"])
        if not done and document.get("fixed", {}).get("concurrency") == conc and kept == (arm == "optimized"):
            done.append(then())
        return code

    monkeypatch.setattr(bench, "run_round", run_round)


def test_a_point_that_hands_over_ends_the_call_with_75_and_the_next_job_reads_what_is_left(
    session_dir, served, monkeypatch
):
    """The job's hand-off time comes while the baseline's first point is read: its second point is not started."""
    head = subprocess.run(
        ["git", "-C", str(served), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    _on_the_round_of(monkeypatch, 8, "baseline", lambda: monkeypatch.setenv("HYPERLOOM_JOB_UNTIL", "1"))
    listed = after.steps_of(session_dir, sweep=True, concs=[4])
    got = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert got.exit_code == 75 and list(got.steps) == ["sweep-begin", "sweep-baseline-c8"]
    assert got.code_of("sweep") is None  # the sweep has not ended
    summary = json.loads((session_dir / "reports" / "conc_sweep_summary.json").read_text())
    assert (summary["status"], summary["cancel_reason"]) == ("cancelled", "the job's hand-off time")
    # nothing is held past the job: the arm's server is released and the served tree is as the sweep found it
    assert not (session_dir / "readings" / "sweep-start-held-baseline" / "held.json").exists()
    assert (
        subprocess.run(
            ["git", "-C", str(served), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        == head
    )

    monkeypatch.delenv("HYPERLOOM_JOB_UNTIL")
    had = _readings(session_dir)
    again = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert again.exit_code == 0 and again.run_dir == got.run_dir and again.steps["sweep"]["status"] == "succeeded"
    # the point that was read before the hand-over is not read again: three points were left
    new = set(_readings(session_dir)) - set(had)
    assert sorted(name.split("-")[1:3] for name in new if "-held-" not in name) == [
        ["kept", "c4"],
        ["kept", "c8"],
        ["start", "c4"],
    ]


def test_a_signal_while_a_point_is_read_cuts_the_sweep_there_and_no_later_step_is_started(session_dir, monkeypatch):
    _on_the_round_of(monkeypatch, 4, "baseline", lambda: os.kill(os.getpid(), signal.SIGTERM))
    listed = after.steps_of(session_dir, sweep=True, concs=[4])
    before = signal.getsignal(signal.SIGTERM)
    got = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert got.exit_code == driver.EXIT_STOPPED and signal.getsignal(signal.SIGTERM) is before
    # the point was read to its end, and its step says the sweep was cut there
    assert list(got.steps) == ["sweep-begin", "sweep-baseline-c8", "sweep-baseline-c4"]
    left = got.steps["sweep-baseline-c4"]
    assert (left["exit_code"], left["status"], left["document"]["cancel_reason"]) == (1, "cancelled", "SIGTERM")
    assert [p["conc"] for p in left["document"]["baseline"]["points"]] == [8, 4]
    assert not (session_dir / "readings" / "sweep-start-held-baseline" / "held.json").exists()
    # a later call carries the run on from the step after it
    again = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert again.exit_code == 0 and again.run_dir == got.run_dir and again.steps["sweep"]["status"] == "succeeded"


def _still_runs(session_dir):
    """What the engine's launcher leaves of a campaign whose one launch has not ended."""
    engine_session, now = session_dir / "engine", time.time()
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 7200))
    (engine_session / "session.json").write_text('{"lessons": []}')
    (engine_session / "launcher").mkdir(parents=True, exist_ok=True)
    record = {"launches": [{"n": 1, "started": stamp, "ended": None}], "commands": []}
    (engine_session / "launcher" / "launcher.json").write_text(json.dumps(record))
    (engine_session / "heartbeat.json").write_text(json.dumps({"epoch": now - 30}))


def test_a_point_whose_round_the_stop_cut_is_read_by_the_same_call_again(session_dir, monkeypatch):
    """The signal reaches the round in flight too, which leaves no report. The point is no failed row, its step
    is not booked, the call ends with 7 and not with 75, and the same call again reads the point."""
    real, sent = bench.run_round, []

    def run_round(config, run_dir, log, environ_):
        document = json.loads(config.read_text())
        kept = bool(document["server"]["candidate"]["args"]["add"])
        if not sent and document.get("fixed", {}).get("concurrency") == 4 and not kept:
            sent.append(os.kill(os.getpid(), signal.SIGTERM))
            return 1  # stopped: no report
        return real(config, run_dir, log, environ_)

    monkeypatch.setattr(bench, "run_round", run_round)
    listed = after.steps_of(session_dir, sweep=True, concs=[4])
    got = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert got.exit_code == driver.EXIT_STOPPED
    assert list(got.steps) == ["sweep-begin", "sweep-baseline-c8"]  # the point that was cut is not booked
    summary = json.loads((session_dir / "reports" / "conc_sweep_summary.json").read_text())
    assert (summary["status"], summary["cancel_reason"]) == ("cancelled", "SIGTERM")
    assert [p["conc"] for p in summary["baseline"]["points"]] == [8]
    assert not (session_dir / "readings" / "sweep-start-held-baseline" / "held.json").exists()
    step = got.run_dir / "run" / "s2-sweep-baseline-c4"
    assert json.loads((step / "tries.json").read_text())["handed_over"] == 1

    again = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert again.exit_code == 0 and again.run_dir == got.run_dir
    assert again.steps["sweep"]["status"] == "succeeded"
    assert again.steps["sweep"]["document"]["summary"]["successful_pairs"] == 2


def test_a_sweep_that_is_refused_at_its_first_step_ends_every_step_with_that_refusal(session_dir):
    """A campaign that still runs is not swept. No later step runs, and the last one says why, as the sweep's."""
    _still_runs(session_dir)
    listed = after.steps_of(session_dir, sweep=True, concs=[4])
    got = after.after(session_dir, listed, spawn=fixed.inline, poll=0.01)
    assert got.exit_code == 0 and list(got.steps) == SWEEP_STEPS
    assert {got.code_of(name) for name in SWEEP_STEPS} == {2}
    assert "still runs" in got.steps["sweep"]["refused"][0]
    assert got.steps["sweep"]["not_run"] == "the step it needs (s0-sweep-begin) ended with 2"
    assert not (session_dir / "readings").exists() or _readings(session_dir) == []


def test_the_steps_of_a_sweep_are_processes_of_their_own(served, environ):
    """Through the launch line, as a command runs them: a campaign that kept nothing has nothing to compare, and
    every step of its sweep, a process of its own, finds that in the session and ends there."""
    run = api.campaign(_argv(served, "--conc", "8"))
    listed = after.steps_of(run.session_dir, sweep=True, concs=[4])
    got = after.after(run.session_dir, listed, environ=environ, poll=0.05)
    assert got.exit_code == 0 and list(got.steps) == SWEEP_STEPS
    assert {(got.code_of(name), got.steps[name]["status"]) for name in SWEEP_STEPS} == {(0, "skipped")}
    assert got.steps["sweep"]["document"]["skip_reason"] == "no_optimization"
    assert "skipped (no_optimization)" in (got.run_dir / "run" / "s0-sweep-begin" / "job.log").read_text()


def test_minutes_to_the_hand_off_time_count_from_the_call_for_every_step():
    given = after._one_hand_off_time({"HYPERLOOM_JOB_MINUTES": "30", "OTHER": "1"}, 1_000.0)
    assert given == {"HYPERLOOM_JOB_UNTIL": "2800", "OTHER": "1"}
    # a time that is given stands, and what is no number of minutes is left for the step to refuse
    assert after._one_hand_off_time({"HYPERLOOM_JOB_UNTIL": "5"}, 1_000.0) == {"HYPERLOOM_JOB_UNTIL": "5"}
    assert after._one_hand_off_time({"HYPERLOOM_JOB_MINUTES": "soon"}, 1_000.0) == {"HYPERLOOM_JOB_MINUTES": "soon"}
    assert after._one_hand_off_time({}, 1_000.0) == {}


def test_a_call_that_carries_a_run_on_prints_what_its_own_steps_write(tmp_path, capsys):
    """What an earlier call printed is not printed again: of a step that ended, and of one that was cut and is
    launched again, whose log is written anew. In the steps' order, the tenth after the second."""
    import threading

    run = tmp_path / "flows" / "after-1" / "run"
    for name, text in (
        ("s0-sweep-begin", "begun\n"),
        ("s2-sweep-baseline-c8", "baseline at C8: its round was stopped; the point is not read\n"),
    ):
        (run / name).mkdir(parents=True)
        (run / name / "job.log").write_text(text)
    before = after.said_before(run.parent)
    assert before[run / "s0-sweep-begin" / "job.log"] == (len("begun\n"), b"begun\n") and len(before) == 2
    over = threading.Event()
    over.set()
    after._echo(run.parent, over, before)
    assert capsys.readouterr().out == ""  # nothing new yet, and nothing again
    # the step that was cut is launched again and writes its log anew; a later step writes its own
    (run / "s2-sweep-baseline-c8" / "job.log").write_text("baseline at C8: measured\n")
    (run / "s10-sweep").mkdir()
    (run / "s10-sweep" / "job.log").write_text("the end\n")
    after._echo(run.parent, over, before)
    assert capsys.readouterr().out == "baseline at C8: measured\nthe end\n"
    # a log that only grew is printed from where it was
    (run / "s0-sweep-begin" / "job.log").write_text("begun\nand more\n")
    after._echo(run.parent, over, {run / "s0-sweep-begin" / "job.log": (len("begun\n"), b"begun\n")})
    assert capsys.readouterr().out.startswith("and more\n")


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
