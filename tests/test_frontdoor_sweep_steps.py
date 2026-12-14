# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A sweep's steps, each a call of its own: what one leaves in the session is all the next one has, as when
every step is a job."""

from __future__ import annotations

import json
import subprocess

from frontdoor_run import argv as _argv
from hyperloom.frontdoor import api, bench, sweep
from test_frontdoor_sweep import MODES, STOPS, chart, rounds, session_dir  # noqa: F401 - the last three: fixtures

BASELINE, OPTIMIZED = "baseline", "optimized"


def _git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=True).stdout.strip()


def _same(document):
    """A summary without what differs from one sweep to the next: when it was written, and each round's folder."""
    out = {key: value for key, value in document.items() if key not in ("pid", "updated_at", "elapsed_sec")}
    for arm in (BASELINE, OPTIMIZED):
        points = [{k: v for k, v in p.items() if k not in ("workspace", "report_path")} for p in out[arm]["points"]]
        out[arm] = {**out[arm], "points": points}
    return out


def _run(session_dir, step, **named):
    """One step, as a job of its own would run it."""
    if step[0] == "begin":
        return sweep.begin(session_dir, **named)
    if step[0] == "point":
        return sweep.point(session_dir, step[1], step[2])
    if step[0] == "stop":
        return sweep.arm_stop(session_dir, step[1])
    return sweep.end(session_dir)


def test_a_sweep_s_steps_are_listed_from_the_session_alone_in_the_order_they_run(session_dir, rounds):
    assert sweep.steps(session_dir, [32, 4]) == [
        ("begin",),
        ("point", BASELINE, 8),
        ("point", BASELINE, 4),
        ("point", BASELINE, 32),
        ("stop", BASELINE),
        ("point", OPTIMIZED, 8),
        ("point", OPTIMIZED, 4),
        ("point", OPTIMIZED, 32),
        ("stop", OPTIMIZED),
        ("end",),
    ]
    # with a server a point, a concurrency's two arms follow each other, and nothing is held to stop
    assert sweep.steps(session_dir, [4], held=False) == [
        ("begin",),
        ("point", BASELINE, 8),
        ("point", OPTIMIZED, 8),
        ("point", BASELINE, 4),
        ("point", OPTIMIZED, 4),
        ("end",),
    ]
    # no concurrency to sweep: the first step says so, and the last one ends on it
    assert sweep.steps(session_dir) == [("begin",), ("end",)]
    assert rounds[0] == []  # listing reads nothing


def test_the_steps_run_a_call_at_a_time_leave_what_one_call_of_the_sweep_leaves(session_dir, served, rounds):
    seen, _ = rounds
    head, first = _git(served, "rev-parse", "HEAD"), _git(served, "rev-list", "--max-parents=0", "HEAD")
    whole = api.sweep(session_dir, concs=[4])
    assert whole.status == "succeeded"
    (session_dir / "reports" / "conc_sweep_summary.json").unlink()
    del seen[:], MODES[:], STOPS[:]
    trees = []
    for step in sweep.steps(session_dir, [4]):
        got = _run(session_dir, step, **({"concs": [4]} if step[0] == "begin" else {}))
        assert got.exit_code == 0, (step, got.refused)
        trees.append(_git(served, "rev-parse", "HEAD"))
    assert got.status == "succeeded" and got.curve == whole.curve
    assert _same(got.document) == _same(whole.document)
    assert seen == [(8, BASELINE), (4, BASELINE), (8, OPTIMIZED), (4, OPTIMIZED)]
    # one server an arm, found by the arm's second point, and stopped by the arm's stop
    assert MODES == ["boot", "reuse", "boot", "reuse"] and STOPS == ["start", "kept"]
    # the served tree stays at the baseline's commit from its first point to its stop, and is put back there
    assert trees == [head, first, first, head, head, head, head, head]
    held = session_dir / "readings" / "sweep-start-held-baseline"
    assert held.is_dir() and not (held / "held.json").exists()


def test_a_step_before_the_first_one_and_a_point_the_ladder_has_not_are_refused(session_dir, rounds):
    got = sweep.point(session_dir, BASELINE, 8)
    assert got.exit_code == 2 and "is not begun" in got.refused[0]
    assert sweep.end(session_dir).exit_code == 2
    assert sweep.begin(session_dir, concs=[4]).status == "in_progress"
    got = sweep.point(session_dir, BASELINE, 16)
    assert got.exit_code == 2 and "no point of the sweep" in got.refused[0]
    assert sweep.point(session_dir, "best", 8).exit_code == 2 and sweep.arm_stop(session_dir, "best").exit_code == 2
    assert rounds[0] == []


def test_a_point_the_summary_holds_is_not_read_again(session_dir, rounds):
    seen, _ = rounds
    sweep.begin(session_dir, concs=[4])
    assert sweep.point(session_dir, BASELINE, 8).exit_code == 0 and len(seen) == 1
    again = sweep.point(session_dir, BASELINE, 8)
    assert again.exit_code == 0 and len(seen) == 1
    assert [p["conc"] for p in again.document[BASELINE]["points"]] == [8]
    sweep.arm_stop(session_dir, BASELINE)


def test_a_point_that_cannot_end_before_the_hand_off_time_stops_its_arm_and_the_next_job_carries_on(
    session_dir, served, rounds, monkeypatch
):
    seen, _ = rounds
    head = _git(served, "rev-parse", "HEAD")
    clock = [1_000_000.0]
    monkeypatch.setattr(sweep.time, "time", lambda: clock[0])
    real = bench.run_round

    def run_round(config, run_dir, log, environ):
        clock[0] += 100.0  # every point takes 100 s
        return real(config, run_dir, log, environ)

    monkeypatch.setattr(bench, "run_round", run_round)
    monkeypatch.setenv("HYPERLOOM_JOB_UNTIL", str(int(clock[0] + 150)))  # room for one point, not for a second
    sweep.begin(session_dir, concs=[4])
    assert sweep.point(session_dir, BASELINE, 8).exit_code == 0 and _git(served, "rev-parse", "HEAD") != head
    got = sweep.point(session_dir, BASELINE, 4)
    assert got.exit_code == 75 and got.status == "cancelled" and got.unread
    assert got.document["cancel_reason"] == "the job's hand-off time" and len(seen) == 1
    # nothing stays held past the job: the arm's server is stopped and the tree is as the sweep found it
    assert STOPS == ["start"] and _git(served, "rev-parse", "HEAD") == head
    # the next job: the same step again, which boots the arm's server anew; the point before it is not read again
    monkeypatch.delenv("HYPERLOOM_JOB_UNTIL")
    del MODES[:]
    assert sweep.point(session_dir, BASELINE, 8).exit_code == 0 and len(seen) == 1
    got = sweep.point(session_dir, BASELINE, 4)
    assert got.exit_code == 0 and got.status == "in_progress" and got.document["cancel_reason"] == ""
    assert seen[-1] == (4, BASELINE) and MODES == ["boot"]
    sweep.arm_stop(session_dir, BASELINE)
    assert _git(served, "rev-parse", "HEAD") == head


def test_a_point_that_is_told_to_stop_cuts_the_sweep_and_reads_nothing(session_dir, served, rounds):
    seen, _ = rounds
    head = _git(served, "rev-parse", "HEAD")
    sweep.begin(session_dir, concs=[4])
    assert sweep.point(session_dir, BASELINE, 8).exit_code == 0
    got = sweep.point(session_dir, BASELINE, 4, cancelled=lambda: "SIGTERM")
    assert (got.exit_code, got.status, got.document["cancel_reason"]) == (1, "cancelled", "SIGTERM")
    assert len(seen) == 1 and STOPS == ["start"] and _git(served, "rev-parse", "HEAD") == head
    assert json.loads(got.report.read_text())["status"] == "cancelled"
    assert got.unread  # the point is still to be read: a caller that runs steps runs this one again


def test_a_point_whose_round_a_stop_cut_leaves_no_row_and_is_still_to_be_read(session_dir, served, rounds):
    """A signal goes to the step's whole process group, so the round in flight is stopped with it. That is no
    failed point: the summary holds no row for it, and the same step again reads it."""
    seen, fails = rounds
    head = _git(served, "rev-parse", "HEAD")
    sweep.begin(session_dir, concs=[4])
    assert sweep.point(session_dir, BASELINE, 8).exit_code == 0
    fails.add((4, BASELINE))  # the round does not measure: it was stopped
    asked = []

    def cancelled():  # nothing before the round, the signal's name after it
        asked.append(len(asked))
        return "SIGTERM" if len(asked) > 1 else ""

    got = sweep.point(session_dir, BASELINE, 4, cancelled=cancelled)
    assert (got.exit_code, got.status, got.unread) == (1, "cancelled", True) and len(seen) == 2
    assert [p["conc"] for p in got.document[BASELINE]["points"]] == [8]  # no row for the point that was cut
    assert (
        _git(served, "rev-parse", "HEAD") == head
        and not (session_dir / "readings" / "sweep-start-held-baseline" / "held.json").exists()
    )
    # the same step again, as the run carried on launches it
    fails.clear()
    got = sweep.point(session_dir, BASELINE, 4)
    assert (got.exit_code, got.status, got.unread) == (0, "in_progress", False)
    assert [(p["conc"], p["status"]) for p in got.document[BASELINE]["points"]] == [(8, "succeeded"), (4, "succeeded")]
    sweep.arm_stop(session_dir, BASELINE)


def test_a_point_that_measured_before_the_stop_was_seen_keeps_its_row(session_dir, rounds):
    sweep.begin(session_dir, concs=[4])
    asked = []

    def cancelled():
        asked.append(len(asked))
        return "SIGINT" if len(asked) > 1 else ""

    got = sweep.point(session_dir, BASELINE, 8, cancelled=cancelled)
    assert (got.exit_code, got.status, got.unread) == (1, "cancelled", False)
    assert [(p["conc"], p["status"]) for p in got.document[BASELINE]["points"]] == [(8, "succeeded")]


def test_the_steps_of_a_sweep_that_has_nothing_to_compare_do_nothing(served, environ, rounds):
    run = api.campaign(_argv(served, "--conc", "8"))  # it kept nothing
    got = sweep.begin(run.session_dir, concs=[4])
    assert got.exit_code == 0 and got.status == "skipped" and got.document["skip_reason"] == "no_optimization"
    for step in sweep.steps(run.session_dir, [4])[1:]:
        got = _run(run.session_dir, step)
        assert got.exit_code == 0 and got.status == "skipped"
    assert got.document["skip_reason"] == "no_optimization" and rounds[0] == [] and STOPS == []


def test_the_first_step_releases_what_a_sweep_that_was_killed_left_held(session_dir, served, rounds):
    """A sweep killed between two points of its baseline leaves the served tree at the baseline's commit and a
    record of a server. Read off that tree, the campaign would seem to have kept no source change."""
    head = _git(served, "rev-parse", "HEAD")
    sweep.begin(session_dir, concs=[4])
    assert sweep.point(session_dir, BASELINE, 8).exit_code == 0 and _git(served, "rev-parse", "HEAD") != head
    again = sweep.begin(session_dir, concs=[4])
    assert STOPS == ["start"] and _git(served, "rev-parse", "HEAD") == head
    assert again.status == "in_progress" and again.document[OPTIMIZED]["overlay"] == head
    # the point that was measured is kept
    assert [p["conc"] for p in again.document[BASELINE]["points"]] == [8]
