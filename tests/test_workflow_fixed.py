# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The planner of the tree's own (``hyperloom/workflow/fixed.py``): a flow of the steps a spec lists, under the runner.

The engine is the front door's stand-in and a round of the suite is stood in for, so nothing here needs a GPU.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time

import pytest

from frontdoor_run import argv as _argv
from hyperloom.frontdoor import api, bench
from hyperloom.workflow import driver, fixed, planner, steps


@pytest.fixture
def session_dir(tmp_path, served, environ, monkeypatch):
    """The session of a campaign that kept a flag and a commit, the suite's tools as staged, and a stand-in for a
    round: a measured one answers 100 tokens a second for each request in flight, doubled for the kept launch, and
    an eval-only one scores 0.88 for the launch the campaign began with and 0.87 for the one it kept."""
    run = api.campaign(_argv(served, "--conc", "8", "--extra-env", "A=1"))
    assert run.finished
    kept = {
        "server_flags": "--base-flag 1 --max-num-seqs 256 --kv-cache-dtype fp8",
        "server_env": {"BASE": "1", "A": "1"},
    }
    (run.session_dir / "engine" / "workspace_config.json").write_text(json.dumps({"workspace_config": kept}))
    (served / "__init__.py").write_text("# the framework, changed\n")
    subprocess.run(
        ["git", "-C", str(served), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "iter-1"],
        check=True,
    )
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")

    def run_round(config, run_dir, log, environ_):
        document = json.loads(config.read_text())
        is_kept = bool(document["server"]["candidate"]["args"]["add"])
        run_dir.mkdir()
        if document["workload"]["kind"] == "none":
            scores = {"exact_match,strict-match": 0.87 if is_kept else 0.88}
            report = {"run_status": "completed", "eval": {"task": "gsm8k", "scores": scores, "definition_digest": "d",
                                                           "probe": {"tripped": False}}}  # fmt: skip
        else:
            conc = document["fixed"]["concurrency"]
            report = {"run_status": "completed", "fixed": {
                "output_throughput": 100.0 * conc * (2 if is_kept else 1), "tpot_p90_ms": 10.0,
                "completed_requests": 10, "requested_requests": 10}}  # fmt: skip
        (run_dir / "report.json").write_text(json.dumps(report))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    monkeypatch.setattr("hyperloom.frontdoor.reading.stop_held", lambda pid_dir, environ_: 0)
    return run.session_dir


def _spec(tmp_path, listed, **more):
    path = tmp_path / "flow" / "spec.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"nodes": ["here"], "steps": listed, **more}))
    return path


def _steps(session_dir):
    return [
        {"id": "accuracy", "kind": "accuracy", "config": {"session_dir": str(session_dir), "limit": 100}},
        {"id": "sweep", "kind": "sweep", "config": {"session_dir": str(session_dir), "concs": [4]}},
    ]


def test_it_is_a_planner_the_runner_takes():
    module = planner.load("hyperloom.workflow.fixed")
    assert module is fixed and all(callable(getattr(fixed, name)) for name in planner.REQUIRED)
    assert set(fixed.JOB_HOURS) == set(fixed.KINDS)


def test_a_flow_of_fixed_steps_runs_each_once_in_its_order_and_says_how_each_ended(tmp_path, session_dir, capsys):
    flow = steps.load(_spec(tmp_path, _steps(session_dir)), fixed)
    assert [(block["id"], block["block"]) for block in flow.blocks] == [("accuracy", "accuracy"), ("sweep", "sweep")]
    assert driver.run(flow, 0.01, spawn_fn=fixed.inline) == 0
    _, state = steps.latest_state(flow)
    assert [(job["id"], job["state"]) for job in state["jobs"]] == [("s0-accuracy", "ended"), ("s1-sweep", "ended")]
    assert state["steps"]["accuracy"]["status"] == "passed" and state["steps"]["accuracy"]["passed"] is True
    assert state["steps"]["sweep"]["status"] == "succeeded" and state["steps"]["sweep"]["rc"] == 0
    # what each step left is in its folder, and the session has both reports
    left = json.loads((flow.workdir / "run" / "s1-sweep" / "result.json").read_text())
    assert left["document"]["concs"] == [8, 4] and (session_dir / "reports" / "accuracy.json").is_file()
    assert json.loads((flow.workdir / "run" / "s0-accuracy" / "config.json").read_text())["limit"] == 100
    # a run that is done is not run again
    marks = sorted(p.stat().st_mtime_ns for p in (session_dir / "readings").iterdir())
    assert driver.run(steps.load(_spec(tmp_path, _steps(session_dir)), fixed), 0.01, spawn_fn=fixed.inline) == 0
    assert sorted(p.stat().st_mtime_ns for p in (session_dir / "readings").iterdir()) == marks
    assert steps.status(flow) == 0
    said = capsys.readouterr().out
    assert "2 of 2 steps booked" in said and "sweep: exit 0, succeeded" in said


def test_a_step_that_fails_does_not_stop_the_steps_after_it(tmp_path, session_dir):
    listed = [
        {"id": "lost", "kind": "sweep", "config": {"session_dir": str(tmp_path / "nothing")}},
        *_steps(session_dir),
    ]
    flow = steps.load(_spec(tmp_path, listed), fixed)
    assert driver.run(flow, 0.01, spawn_fn=fixed.inline) == 0
    _, state = steps.latest_state(flow)
    assert [job["state"] for job in state["jobs"]] == ["failed", "ended", "ended"]
    assert state["steps"]["lost"]["rc"] == 2 and state["steps"]["sweep"]["status"] == "succeeded"


def test_a_step_s_own_command_runs_its_job_from_this_tree(tmp_path, environ):
    """The launch line as the runner starts it, in a process of its own: a sweep of what is no session is refused
    by the job itself, and the step is booked with the job's exit code and its words."""
    listed = [{"id": "lost", "kind": "sweep", "config": {"session_dir": str(tmp_path / "nothing")}}]
    flow = steps.load(_spec(tmp_path, listed), fixed)
    assert driver.run(flow, 0.05) == 0
    _, state = steps.latest_state(flow)
    assert state["steps"]["lost"]["rc"] == 2 and state["jobs"][0]["state"] == "failed"
    out = flow.workdir / "run" / "s0-lost"
    assert "no Hyperloom 2.0 session" in (out / "job.log").read_text()
    assert json.loads((out / "result.json").read_text())["refused"]


def test_a_step_s_launch_line_outlives_a_signal_and_writes_the_code_its_job_ended_with(tmp_path, monkeypatch):
    """A stop is sent to the step's process group. The job ends in its own way, some time after the signal; the
    shell that runs it must still be there to write its exit code, or the runner would take the launch for one
    that failed and start the step again."""
    (tmp_path / "slowjob.py").write_text(
        "import signal, sys, time\n"
        "got = []\n"
        "signal.signal(signal.SIGTERM, lambda number, frame: got.append(number))\n"
        "print('started', flush=True)\n"
        "while not got:\n"
        "    time.sleep(0.05)\n"
        "time.sleep(0.5)  # what it still has to do: a point read to its end, a server stopped\n"
        "print('ended in its own way', flush=True)\n"
        "sys.exit(7)\n"
    )
    monkeypatch.setattr(fixed, "MODULE", "slowjob")
    listed = [{"id": "slow", "kind": "sweep", "config": {"session_dir": "s"}}]
    flow = steps.load(_spec(tmp_path, listed), fixed)
    job = fixed.plan_block(flow.spec, fixed.new_state(flow.spec), 0)[0]
    out = fixed.job_dir(flow.spec, job)
    fixed.note_file(flow.spec, job)
    line = steps.launch_line(flow.spec, "here", fixed.command_of(flow.spec, {}, job))
    shell = subprocess.Popen(
        ["bash", "-c", line], stdin=subprocess.DEVNULL, start_new_session=True,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )  # fmt: skip
    try:
        until = time.time() + 30
        while "started" not in ((out / "job.log").read_text() if (out / "job.log").is_file() else ""):
            assert time.time() < until, "the job did not start"
            time.sleep(0.05)
        os.killpg(shell.pid, signal.SIGTERM)
        assert shell.wait(timeout=30) == 0  # the shell ended after its job, not with the signal
    finally:
        if shell.poll() is None:
            os.killpg(shell.pid, signal.SIGKILL)
    assert (out / "rc").read_text().strip() == "7" and "ended in its own way" in (out / "job.log").read_text()
    # the step run in the caller's process reads the same line
    assert fixed.command_of(flow.spec, {}, job).split().count("slowjob") == 1


def test_a_step_that_has_started_is_not_changed(tmp_path, session_dir, capsys):
    flow = steps.load(_spec(tmp_path, _steps(session_dir)), fixed)
    assert driver.run(flow, 0.01, spawn_fn=fixed.inline) == 0
    listed = _steps(session_dir)
    listed[1]["config"]["concs"] = [4, 16]
    again = steps.load(_spec(tmp_path, listed), fixed)
    assert driver.run(again, 0.01, spawn_fn=fixed.inline) == steps.EXIT_CHANGED
    assert "block sweep (number 2) has started, and the spec changed it" in capsys.readouterr().err


def test_a_step_that_needs_another_does_not_run_when_that_one_did_not_end_well(tmp_path, session_dir):
    """The parts of one piece of work, listed as steps: a first part that is refused ends the ones that need it,
    each with the first one's result and code, and a step that needs nothing still runs."""
    refused = {"session_dir": str(session_dir), "concs": [0]}  # a concurrency that is none: the sweep is refused
    listed = [
        {"id": "first", "kind": "sweep", "config": refused},
        {"id": "second", "kind": "sweep", "config": {"session_dir": str(session_dir), "concs": [4]}, "needs": "first"},
        {"id": "apart", "kind": "accuracy", "config": {"session_dir": str(session_dir), "limit": 100}},
    ]
    flow = steps.load(_spec(tmp_path, listed), fixed)
    assert driver.run(flow, 0.01, spawn_fn=fixed.inline) == 0
    state = steps.latest_state(flow)[1]["steps"]
    assert (state["first"]["rc"], state["second"]["rc"], state["apart"]["rc"]) == (2, 2, 0)
    second = tmp_path / "flow" / "run" / "run" / "s1-second"
    # the step's config names the folder of the step it needs, and its job left that one's result as its own
    assert json.loads((second / "config.json").read_text())["_needs"] == str(second.parent / "s0-first")
    left = json.loads((second / "result.json").read_text())
    assert left["exit_code"] == 2 and "whole numbers of 1 or more" in left["refused"][0]
    assert left["not_run"] == "the step it needs (s0-first) ended with 2"
    assert not (session_dir / "reports" / "conc_sweep_summary.json").exists()  # the second sweep never ran


def test_a_step_whose_need_ended_well_runs_as_any_other(tmp_path, session_dir):
    listed = [
        {"id": "first", "kind": "accuracy", "config": {"session_dir": str(session_dir), "limit": 100}},
        {"id": "second", "kind": "sweep", "config": {"session_dir": str(session_dir), "concs": [4]}, "needs": "first"},
    ]
    flow = steps.load(_spec(tmp_path, listed), fixed)
    assert driver.run(flow, 0.01, spawn_fn=fixed.inline) == 0
    state = steps.latest_state(flow)[1]["steps"]
    assert (state["first"]["status"], state["second"]["status"]) == ("passed", "succeeded")
    assert "not_run" not in json.loads((tmp_path / "flow" / "run" / "run" / "s1-second" / "result.json").read_text())


def test_a_step_that_needs_several_runs_when_all_ended_well_and_not_when_one_of_them_did_not(tmp_path, session_dir):
    good = {"session_dir": str(session_dir), "limit": 100}
    refused = {"session_dir": str(session_dir), "concs": [0]}  # a concurrency that is none: the sweep is refused
    listed = [
        {"id": "a", "kind": "accuracy", "config": good},
        {"id": "b", "kind": "sweep", "config": refused},
        {"id": "both", "kind": "sweep", "config": {"session_dir": str(session_dir), "concs": [4]}, "needs": ["a", "b"]},
        {"id": "one", "kind": "sweep", "config": {"session_dir": str(session_dir), "concs": [4]}, "needs": ["a"]},
    ]
    flow = steps.load(_spec(tmp_path, listed), fixed)
    assert driver.run(flow, 0.01, spawn_fn=fixed.inline) == 0
    state = steps.latest_state(flow)[1]["steps"]
    assert [state[name]["rc"] for name in ("a", "b", "both", "one")] == [0, 2, 2, 0]
    run = tmp_path / "flow" / "run" / "run"
    # the config names every needed step's folder, and the job left the result of the one that did not end well
    assert json.loads((run / "s2-both" / "config.json").read_text())["_needs"] == [str(run / "s0-a"), str(run / "s1-b")]
    left = json.loads((run / "s2-both" / "result.json").read_text())
    assert left["not_run"] == "the step it needs (s1-b) ended with 2"
    assert state["one"]["status"] == "succeeded"


def _round(**changed):
    """Two campaigns that begin on the tree as installed and their merge, as a flow file lists them; ``changed``
    gives a step, by its id, other keys or a config with other keys."""
    listed = [
        {"id": "c8", "kind": "campaign", "config": {"argv": ["--conc", "8"], "start": "installed", "session_dir": "/s/c8"}},
        {"id": "c64", "kind": "campaign", "config": {"argv": ["--conc", "64"], "start": "installed", "session_dir": "/s/c64"}},
        {"id": "m1", "kind": "merge", "needs": ["c8", "c64"], "config": {"onto": "/s/c8", "add": "/s/c64", "session_dir": "/s/m1"}},
    ]  # fmt: skip
    for step in listed:
        more = dict(changed.get(step["id"], {}))
        step["config"] = {key: value for key, value in {**step["config"], **more.pop("config", {})}.items() if value}
        step.update(more)
    return listed


def test_a_merge_is_handed_what_its_base_started_from_and_the_next_round_starts_from_the_merge(tmp_path):
    listed = [
        *_round(),
        {"id": "c32", "kind": "campaign", "config": {"argv": ["--conc", "32"], "start": "installed", "session_dir": "/s/c32"}},
        {"id": "m1b", "kind": "merge", "needs": ["m1", "c32"], "config": {"onto": "/s/m1", "add": "/s/c32", "session_dir": "/s/m1b", "conc": 32}},
        {"id": "c8-2", "kind": "campaign", "needs": "m1b", "config": {"argv": ["--conc", "8"], "start": "/s/m1b", "session_dir": "/s/c8-2"}},
        {"id": "c64-2", "kind": "campaign", "needs": "m1b", "config": {"argv": ["--conc", "64"], "start": "/s/m1b", "session_dir": "/s/c64-2"}},
        {"id": "m2", "kind": "merge", "needs": ["c8-2", "c64-2"], "config": {"onto": "/s/c8-2", "add": "/s/c64-2", "session_dir": "/s/m2"}},
    ]  # fmt: skip
    flow = steps.load(_spec(tmp_path, listed), fixed)
    config = {block["id"]: block["config"] for block in flow.blocks}
    # a merge starts where its base started; a merge onto a merge, where the first one's base started
    assert (config["m1"]["start"], config["m1b"]["start"], config["m2"]["start"]) == (
        "installed",
        "installed",
        "/s/m1b",
    )
    assert config["m1b"]["conc"] == 32 and "start" not in listed[2]["config"], "the file's own config is not written to"
    job = fixed.plan_block(flow.spec, fixed.new_state(flow.spec), 2)[0]
    fixed.note_file(flow.spec, job)
    handed = json.loads((fixed.job_dir(flow.spec, job) / "config.json").read_text())
    assert handed["start"] == "installed" and len(handed["_needs"]) == 2 and job["kind"] == "merge"


@pytest.mark.parametrize("changed,words", [
    ({"m1": {"config": {"add": "/s/c16"}}}, "names /s/c16 as its `add`: no campaign or merge before it"),
    ({"c64": {"config": {"start": None}}}, "which does not say what it starts from: give step c64 a `start`"),
    ({"m1": {"config": {"add": "/s/c8"}}}, "adds /s/c8 onto itself"),
    ({"m1": {"config": {"session_dir": "/s/c64"}}}, "names /s/c64 as its own session, which step c64 has"),
    ({"m1": {"config": {"conc": "8"}}}, "names `conc` as '8': a merge's point is whole numbers of 1 or more"),
    ({"m1": {"config": {"isl": True}}}, "names `isl` as True"),
    ({"c64": {"config": {"start": "/s/yesterday"}}}, "a merge's two sessions start from the same tree"),
    ({"m1": {"needs": "c8"}}, "merges what step c64 leaves: name it in `needs`"),
    ({"m1": {"config": {"start": "installed"}}}, "and no `start`, which is its base's"),
    ({"m1": {"config": {"onto": None}}}, "is a merge: it names its base"),
])  # fmt: skip
def test_a_merge_the_flow_cannot_hold_to_its_campaigns_is_refused_with_why(tmp_path, changed, words):
    with pytest.raises(SystemExit, match=words):
        steps.load(_spec(tmp_path, _round(**changed)), fixed)


def test_a_campaign_that_is_carried_on_keeps_its_start_and_a_merge_needs_the_last_step_on_its_session(tmp_path):
    more = {
        "id": "c64-more",
        "kind": "campaign",
        "config": {"session_dir": "/s/c64", "resume_argv": ["--max-rounds", "2"]},
    }
    c8, c64, m1 = _round()
    with pytest.raises(SystemExit, match="merges what step c64-more leaves: name it in `needs`"):
        steps.load(_spec(tmp_path, [c8, c64, more, m1]), fixed)
    steps.load(_spec(tmp_path, [c8, c64, more, {**m1, "needs": ["c8", "c64-more"]}]), fixed)
    other = {**more, "config": {**more["config"], "start": "/s/yesterday"}}
    with pytest.raises(
        SystemExit, match="carries on the campaign in /s/c64, which step c64 began: it cannot name another"
    ):
        steps.load(_spec(tmp_path, [c8, c64, other, m1]), fixed)


def _campaign(name, start="installed", needs=None, session=None):
    config = {"argv": ["--conc", "8"], "session_dir": session or f"/s/{name}", **({"start": start} if start else {})}
    return {"id": name, "kind": "campaign", "config": config, **({"needs": needs} if needs else {})}


def _merged(name, onto, add, needs, session=None):
    config = {"onto": f"/s/{onto}", "add": f"/s/{add}", "session_dir": session or f"/s/{name}"}
    return {"id": name, "kind": "merge", "needs": needs, "config": config}


@pytest.mark.parametrize("listed,words", [
    # two campaigns that say one start and began on two trees: the session was carried on between them
    ([_campaign("c8"), _campaign("a", "/s/c8", "c8"), _campaign("c8b", None, session="/s/c8"),
      _campaign("b", "/s/c8", "c8b"), _merged("m", "a", "b", ["a", "b"])],
     "step c8b carries on the campaign in /s/c8, which step a builds on"),
    # a session that a merge named is not carried on either
    ([*_round(), _campaign("c8b", None, session="/s/c8")], "which step m1 builds on: a session that another step"),
    # a campaign that starts from what a step of the flow leaves needs that step, and the step is before it
    ([*_round(), _campaign("c8-2", "/s/m1")], "step c8-2 starts from what step m1 leaves: name it in `needs`"),
    ([_campaign("c8", "/s/c64"), _campaign("c64")], "step c8 starts from /s/c64, which a later step makes"),
    # a merge's own session is no campaign's
    ([*_round(), _campaign("more", None, session="/s/m1")], "names /s/m1, a merge's session"),
    # one directory spelled two ways is one session
    ([_campaign("c8"), _campaign("c64"), {**_merged("m", "c8", "c8/", ["c8", "c64"])}], "adds /s/c8 onto itself"),
    # what a campaign starts from is the word or a session, and not its own
    ([{**_campaign("c8"), "config": {"session_dir": "/s/c8", "start": ""}}], "names what it starts from as"),
    ([{**_campaign("c8"), "config": {"session_dir": "/s/c8", "start": 1}}], "names what it starts from as"),
    ([_campaign("c8", "/s/c8/")], "step c8 starts from its own session"),
    # the step to give a start is the one that began the session, not the one that carried it on
    ([_campaign("c8", None), _campaign("c8b", None, session="/s/c8"), _campaign("c64"),
      _merged("m", "c8", "c64", ["c8b", "c64"])],
     "which does not say what it starts from: give step c8 a `start`"),
    # a campaign that started from the merge holds it already
    ([*_round(), _campaign("c8-2", "/s/m1", "m1"), _merged("m2", "m1", "c8-2", ["m1", "c8-2"])],
     "merges /s/c8-2 with /s/m1, which it started from and so holds already: build on /s/c8-2"),
])  # fmt: skip
def test_a_flow_whose_steps_do_not_build_on_each_other_as_the_file_says_is_refused_with_why(tmp_path, listed, words):
    with pytest.raises(SystemExit, match=words):
        steps.load(_spec(tmp_path, listed), fixed)


def test_a_campaign_may_start_from_a_session_no_step_of_the_flow_makes(tmp_path):
    """A session from outside the flow: an earlier flow's merge, for one. Two campaigns that start from it merge."""
    listed = [_campaign("a", "/s/yesterday/"), _campaign("b", "/s/yesterday"), _merged("m", "a", "b", ["a", "b"])]
    flow = steps.load(_spec(tmp_path, listed), fixed)
    assert flow.blocks[2]["config"]["start"] == "/s/yesterday"


@pytest.mark.parametrize("listed,words", [
    ([], "lists them"),
    ([{"id": "a", "kind": "sweep", "config": {}}, {"id": "a", "kind": "sweep", "config": {}}], "an `id` of its own"),
    ([{"id": "a", "kind": "tune", "config": {}}], "a step is one of campaign, reading, sweep, accuracy, merge"),
    ([{"id": "a", "kind": "sweep"}], "has no `config`"),
    ([{"id": "a", "kind": "sweep", "config": {}, "needs": "b"}, {"id": "b", "kind": "sweep", "config": {}}],
     "needs 'b', which is no step before it"),
    ([{"id": "a", "kind": "sweep", "config": {}}, {"id": "b", "kind": "sweep", "config": {}, "needs": ["a", "c"]}],
     "needs 'c', which is no step before it"),
    ([{"id": "a", "kind": "sweep", "config": {}, "needs": []}], "a step's `id` or a list of them"),
    ([{"id": "a", "kind": "sweep", "config": {}, "needs": 1}], "a step's `id` or a list of them"),
])  # fmt: skip
def test_a_spec_that_is_no_flow_of_fixed_steps_is_refused_with_why(tmp_path, listed, words):
    with pytest.raises(SystemExit, match=words):
        steps.load(_spec(tmp_path, listed), fixed)
