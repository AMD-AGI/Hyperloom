# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The planner of fixed steps (``hyperloom/cli/workflow/fixed.py``), driven by the runner on one local node.

The job is a toy (``toy_job.py``), so these tests hold the planner alone to what it promises: the steps run in
their order, each once, whatever the ones before them did; a step that needs a failed one does not run and ends
as that one did; a step's command leaves the job's code when the step was stopped; a started step is not changed;
and a step may run in the caller's own process.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

import pytest

from hyperloom.cli.workflow import fixed
from hyperloom.workflow import driver, steps

JOB = "hyperloom.workflow.tests.toy_job"
POLL = 0.02


def _spec(tmp_path: Path, listed: list[dict], **over) -> Path:
    """A spec of fixed steps for the toy job; every step's config names the one file the job's runs are noted in."""
    log = str(tmp_path / "calls.log")
    spec = {
        "workdir": "run",
        "nodes": ["here"],
        "launch": "{command}",
        "job": JOB,
        "steps": [{**step, "config": {"log": log, **step.get("config", {})}} for step in listed],
        **over,
    }
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(spec))
    return path


def _flow(path: Path) -> steps.Flow:
    return steps.load(path, fixed)


def _run(path: Path, **how) -> int:
    return driver.run(_flow(path), POLL, **how)


def _calls(tmp_path: Path) -> list[str]:
    """The steps whose job ran, by their folder, in the order of the runs."""
    f = tmp_path / "calls.log"
    return [line.split()[0] for line in f.read_text().splitlines()] if f.is_file() else []


def _booked(path: Path) -> dict:
    return steps.latest_state(_flow(path))[1]["steps"]


def _say(name: str, **config) -> dict:
    return {"id": name, "kind": "say", "config": {"say": f"{name} said", **config}}


def _wait_for(path: Path, seconds: float = 20.0) -> None:
    end = time.time() + seconds
    while not path.exists():
        assert time.time() < end, f"{path} did not appear"
        time.sleep(0.01)


def test_the_steps_run_in_their_order_each_once_and_a_failed_one_does_not_stop_the_rest(tmp_path, capsys):
    spec = _spec(tmp_path, [_say("a"), _say("b", code=3), _say("c")])
    assert _run(spec) == 0
    assert _calls(tmp_path) == ["s0-a", "s1-b", "s2-c"]
    booked = _booked(spec)
    assert [booked[name]["rc"] for name in ("a", "b", "c")] == [0, 3, 0]
    assert booked["a"]["status"] == "a said" and booked["a"]["out"].endswith("run/run/s0-a")
    state = steps.latest_state(_flow(spec))[1]
    assert [job["state"] for job in state["jobs"]] == ["ended", "failed", "ended"]
    assert _run(spec) == 0 and len(_calls(tmp_path)) == 3  # run again: nothing is left to do
    capsys.readouterr()
    assert steps.status(_flow(spec)) == 0
    said = capsys.readouterr().out
    assert "3 of 3 steps booked" in said and "b: exit 3, b said" in said


def test_a_step_that_needs_a_failed_one_does_not_run_and_ends_as_that_one_did(tmp_path):
    spec = _spec(
        tmp_path,
        [
            _say("a"),
            _say("b", code=3),
            {**_say("c"), "needs": "b"},
            {**_say("d"), "needs": "c"},
            {**_say("e"), "needs": "a"},
        ],
    )
    assert _run(spec) == 0
    assert _calls(tmp_path) == ["s0-a", "s1-b", "s4-e"]  # the job of c and of d was never called
    booked = _booked(spec)
    assert [booked[name]["rc"] for name in "abcde"] == [0, 3, 3, 3, 0]
    flow = _flow(spec)
    assert fixed.code_of(flow.spec, steps.latest_state(flow)[1]) == 3  # the flow's own code: the first that is not 0
    run = tmp_path / "run" / "run"
    left = json.loads((run / "s2-c" / "result.json").read_text())
    assert left["status"] == "b said" and left["not_run"] == "the step it needs (s1-b) ended with 3"
    assert "the step it needs (s2-c) ended with 3" in json.loads((run / "s3-d" / "result.json").read_text())["not_run"]
    assert "not run: the step it needs (s1-b) ended with 3" in (run / "s2-c" / "job.log").read_text()
    # a step that runs is told the folder of the step it needs
    assert json.loads((run / "s4-e" / "result.json").read_text())["needed"] == str(run / "s0-a")


def test_a_job_config_does_not_declare_a_dependency(tmp_path):
    spec = _spec(tmp_path, [_say("a", _needs="a job setting")])

    assert _run(spec) == 0
    assert _calls(tmp_path) == ["s0-a"] and _booked(spec)["a"]["rc"] == 0


def test_a_dependent_inherits_the_timeout_even_when_the_job_handles_the_stop(tmp_path):
    slow = {"id": "slow", "kind": "wait", "config": {"until": str(tmp_path / "never")}}
    spec = _spec(tmp_path, [slow, {**_say("after"), "needs": "slow"}], measure={"job_hours": {"wait": 0.000001}})
    out = tmp_path / "run" / "run" / "s0-slow"
    with driver.driving(_flow(spec)) as advance:
        assert advance() is None
        _wait_for(out / "ready")  # the job must have installed its signal handler before the first timeout check
        while (code := advance()) is None:
            time.sleep(POLL)

    assert code == 0 and _calls(tmp_path) == ["s0-slow"]
    assert (out / "rc").read_text().strip() == "7"
    booked = _booked(spec)
    assert booked["slow"]["rc"] == booked["after"]["rc"] == 124


def test_a_step_stopped_at_its_bound_holds_its_node_until_its_command_ended_and_is_booked_with_124(
    tmp_path, monkeypatch
):
    """The step's job ends at the SIGTERM, and the command it started takes longer than the runner waits to stop:
    the step's shell writes the job's code (143) while the command still runs. The step is booked with 124 once the
    command has ended, and the step after it starts only then, not beside it on the same node."""
    monkeypatch.setattr(steps, "STOP_GRACE_S", 0.05)
    parent = {"id": "p", "kind": "parent", "config": {"stopping": 1.5}}
    spec = _spec(tmp_path, [parent, _say("b")], measure={"job_hours": {"parent": 0.000001}})
    run = tmp_path / "run" / "run"
    with driver.driving(_flow(spec)) as advance:
        assert advance() is None
        _wait_for(run / "s0-p" / "ready")  # the command handles the stop before the first look finds it past its bound
        while (code := advance()) is None:
            time.sleep(POLL)

    assert code == 0 and _calls(tmp_path) == ["s0-p", "s1-b"]
    assert (run / "s0-p" / "rc").read_text().strip() == "143"
    booked = _booked(spec)
    assert booked["p"]["rc"] == 124 and booked["b"]["rc"] == 0
    assert (run / "s0-p" / "stopped").stat().st_mtime_ns <= (run / "s1-b" / steps.STARTED).stat().st_mtime_ns


def test_the_state_keeps_the_keys_of_a_result_that_the_spec_lists(tmp_path):
    spec = _spec(tmp_path, [_say("a", more={"count": 4, "long": ["x"] * 9})], keep=["count"])
    flow = _flow(spec)
    assert fixed.code_of(flow.spec, steps.latest_state(flow)[1]) == 0  # nothing is booked yet
    assert _run(spec) == 0
    assert fixed.code_of(flow.spec, steps.latest_state(flow)[1]) == 0  # and every step ended with 0
    assert _booked(spec)["a"] == {"rc": 0, "count": 4, "out": str(tmp_path / "run" / "run" / "s0-a")}


def test_a_step_s_script_puts_every_folder_of_the_tree_s_packages_ahead_of_the_shell_s_path(tmp_path, monkeypatch):
    """The job imports every package of the app, and a tree may hold them in more than one folder: the step's script
    takes the folders from the one place that says them, asked about this package's own folder."""
    asked: list[Path] = []

    def roots(package: Path) -> tuple[Path, ...]:
        asked.append(Path(package))
        return (Path("/tree/program"), Path("/tree/libs"))

    monkeypatch.setattr(fixed, "import_roots", roots)
    flow = _flow(_spec(tmp_path, [_say("a")]))
    job = fixed.plan_block(flow.spec, {}, 0)[0]

    fixed.note_file(flow.spec, job)

    script = (fixed.job_dir(flow.spec, job) / fixed.SCRIPT).read_text()
    assert " PYTHONPATH=/tree/program:/tree/libs${PYTHONPATH:+:$PYTHONPATH} " in script
    assert asked == [Path(__file__).resolve().parents[2]], "the root of the hyperloom package"


def test_a_step_s_command_outlives_a_stop_and_leaves_the_code_its_job_ended_with(tmp_path):
    spec = _spec(tmp_path, [{"id": "w", "kind": "wait", "config": {"until": str(tmp_path / "never")}}])
    flow = _flow(spec)
    job = fixed.plan_block(flow.spec, {}, 0)[0]
    job["ran_on"] = "here"
    out = fixed.job_dir(flow.spec, job)
    fixed.note_file(flow.spec, job)
    step = subprocess.Popen(["bash", "-c", fixed.command_of(flow.spec, {}, job)], start_new_session=True)
    try:
        _wait_for(out / "ready")
        os.killpg(step.pid, signal.SIGTERM)  # a stop goes to the step's whole group: its shell, and its job
        assert step.wait(timeout=20) == 0
    finally:
        if step.poll() is None:
            os.killpg(step.pid, signal.SIGKILL)
    assert (out / "rc").read_text().strip() == "7"  # the job ended in its own way, and its shell was still there
    assert fixed.collect(flow.spec, job) == {"rc": 7, "status": "stopped"}


def _stand_in_ssh(tmp_path: Path, runs: bool) -> Path:
    """A stand-in for ``ssh``: it notes what it is handed (the node, then the command's words) in ``ssh.args``.
    With ``runs`` it then runs the command as the far end does: the words joined, and read again by a shell."""
    ssh = tmp_path / "ssh"
    then = 'shift; exec sh -c "$*"' if runs else "exit 0"
    ssh.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> {shlex.quote(str(tmp_path / "ssh.args"))}\n{then}\n')
    ssh.chmod(0o755)
    return ssh


def test_the_program_a_launch_line_names_is_handed_the_whole_step_and_none_of_it_runs_on_this_machine(tmp_path):
    """The step's command is one simple command. One of several parts would be cut at its first ``;``: the program
    would get the first part, and this machine's shell would run the rest, the job among it."""
    ssh = _stand_in_ssh(tmp_path, runs=False)
    spec = _spec(tmp_path, [_say("a")], nodes=["far"], launch=f"{ssh} {{node}} {{command}}")
    flow = _flow(spec)
    job = fixed.plan_block(flow.spec, {}, 0)[0]
    job["ran_on"] = "far"
    out = fixed.job_dir(flow.spec, job)
    fixed.note_file(flow.spec, job)

    assert steps.spawn(flow.spec, "far", fixed.command_of(flow.spec, {}, job)).wait(timeout=20) == 0

    assert _calls(tmp_path) == [] and not (out / "rc").exists() and not (out / steps.JOB_LOG).exists()
    assert (tmp_path / "ssh.args").read_text() == f"far bash {out / 'step.sh'}\n"


def test_a_flow_whose_launch_line_reads_the_command_a_second_time_runs_each_step_to_its_end(tmp_path):
    """``ssh`` joins the words it is handed, and a shell at the far end reads them again."""
    ssh = _stand_in_ssh(tmp_path, runs=True)
    spec = _spec(tmp_path, [_say("a"), _say("b", code=3)], nodes=["far"], launch=f"{ssh} {{node}} {{command}}")

    assert _run(spec) == 0

    run = tmp_path / "run" / "run"
    handed = (tmp_path / "ssh.args").read_text().splitlines()
    assert handed == [f"far bash {run / name / 'step.sh'}" for name in ("s0-a", "s1-b")]
    assert _calls(tmp_path) == ["s0-a", "s1-b"]
    booked = _booked(spec)
    assert [(booked[name]["rc"], booked[name]["status"]) for name in "ab"] == [(0, "a said"), (3, "b said")]


def test_a_launch_line_that_fails_after_its_step_began_launches_the_step_no_second_time(tmp_path):
    """A connection that drops ends ``ssh`` with an error while the step runs on at the far end. The step's script
    began, and its log is there: the step is looked at until it ends, and not launched again beside itself."""
    go, step = tmp_path / "go", tmp_path / "run" / "run" / "s0-w"
    ssh = tmp_path / "ssh"
    ssh.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> {shlex.quote(str(tmp_path / "ssh.args"))}\n'
        'shift; sh -c "$*" &\n'
        f"while [ ! -e {shlex.quote(str(step / steps.JOB_LOG))} ]; do sleep 0.01; done\n"
        "exit 255\n"
    )
    ssh.chmod(0o755)
    waits = {"id": "w", "kind": "wait", "config": {"until": str(go)}}
    spec = _spec(tmp_path, [waits, _say("b")], nodes=["far"], launch=f"{ssh} {{node}} {{command}}")
    with driver.driving(_flow(spec)) as advance:
        assert advance() is None
        _wait_for(step / "ready")
        for _ in range(5):  # looks at the step after its launch line ended with 255
            time.sleep(0.05)
            assert advance() is None
        go.write_text("")
        while (code := advance()) is None:
            time.sleep(POLL)

    assert code == 0 and _calls(tmp_path) == ["s0-w", "s1-b"]
    assert len((tmp_path / "ssh.args").read_text().splitlines()) == 2  # one launch of each step
    assert _booked(spec)["w"] == {"rc": 0, "status": "waited", "out": str(step)}
    assert not (step / steps.TRIES).exists() and not list(step.glob("launch-*.json"))
    said = [line for line in steps.events(_flow(spec), 0) if "launch line ended with 255 after the job began" in line]
    assert len(said) == 1 and "write its rc to go on sooner" in said[0]  # once, over the five looks that saw it


@pytest.mark.parametrize(
    "template", ["SSH {node} {command} # team's node", "exec SSH {node} {command}", "env {command}"]
)
def test_step_paths_survive_a_remote_shell_and_a_direct_argv_launch(tmp_path, template):
    ssh = _stand_in_ssh(tmp_path, runs=True)
    line = template.replace("SSH", shlex.quote(str(ssh)))
    spec = _spec(tmp_path, [_say("model check")], workdir="team's runs", launch_by_node={"here": line})

    assert _run(spec) == 0
    assert _booked(spec)["model check"]["status"] == "model check said"


def test_a_started_step_that_the_spec_changed_is_refused_and_one_not_started_may_change(tmp_path, capsys):
    until = tmp_path / "go-on"
    listed = [{"id": "w", "kind": "wait", "config": {"until": str(until)}}, _say("b")]
    spec = _spec(tmp_path, listed)
    try:
        assert _run(spec, max_loops=1) == driver.EXIT_PASSES  # w runs, b has not started
        _spec(tmp_path, [listed[0], _say("b", say="another word")])
        assert _run(spec, max_loops=1) == driver.EXIT_PASSES  # a step that has not started may change
        _spec(tmp_path, [{**listed[0], "config": {"until": str(until), "more": 1}}, _say("b")])
        assert _run(spec) == steps.EXIT_CHANGED
        assert "block w (number 1) has started, and the spec changed it" in capsys.readouterr().err
        _spec(tmp_path, listed, job="hyperloom.workflow.tests.another_job")
        assert _run(spec) == steps.EXIT_CHANGED  # another job is another step
    finally:
        until.write_text("")
    _spec(tmp_path, [listed[0], _say("b", say="another word")])
    assert _run(spec) == 0
    assert _booked(spec)["w"]["status"] == "waited" and _booked(spec)["b"]["status"] == "another word"
    assert _calls(tmp_path) == ["s0-w", "s1-b"]  # each once, through three drivers


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"steps": []}, "lists them"),
        ({"steps": [{"id": "a", "kind": "say", "config": {}}] * 2}, "an `id` of its own"),
        ({"steps": [{"kind": "say", "config": {}}]}, "an `id` of its own"),
        ({"steps": [{**_say("a"), "id": 2}]}, "`id`"),
        ({"steps": [_say("a"), {**_say("b"), "id": 2, "needs": "a"}]}, "`id`"),
        ({"steps": [_say("prep/a")]}, "`id`"),
        ({"steps": [_say("x" * (fixed.NAME_BYTES + 1))]}, f"{fixed.NAME_BYTES} bytes at most"),
        ({"steps": [_say("é" * (fixed.NAME_BYTES // 2 + 1))]}, f"{fixed.NAME_BYTES} bytes at most"),
        ({"steps": [_say("a"), {**_say("b"), "needs": ["a"]}]}, "no step before it"),
        ({"steps": [{"id": "a", "config": {}}]}, "has no `kind`"),
        ({"steps": [{"id": "a", "kind": "say"}]}, "has no `config`"),
        (
            {
                "steps": [
                    {"id": "a", "kind": "say", "config": {}, "needs": "b"},
                    {"id": "b", "kind": "say", "config": {}},
                ]
            },
            "needs 'b', which is no step before it",
        ),
        ({"job": None}, "names the module"),
        ({"job": "not a module"}, "names the module"),
        ({"keep": "status"}, "`keep` lists"),
        ({"workdir": 17}, "`workdir`"),
        ({"handover": "later"}, "`handover`"),
        ({"launch": "ssh {host} {command}"}, "`launch`"),
        ({"launch_by_node": {"here": 1}}, "launch_by_node"),
        ({"measure": {"job_hours": {"say": "forever"}}}, "measure.job_hours"),
        ({"nodes": []}, "names the nodes"),
        ({"nodes": "here"}, "names the nodes"),  # a word is no list: its letters would each be taken for a node
        ({"nodes": ["here", ""]}, "names the nodes"),
        ({"nodes": [1]}, "names the nodes"),
        ({"nodes": ["n" * (fixed.NAME_BYTES + 1)]}, f"{fixed.NAME_BYTES} bytes at most"),
    ],
)
def test_a_spec_that_is_no_flow_of_fixed_steps_is_refused_with_why(tmp_path, change, why):
    spec = {"workdir": "run", "nodes": ["here"], "launch": "{command}", "job": JOB, "steps": [_say("a")], **change}
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(SystemExit) as refused:
        fixed.load_spec(path)
    assert str(path) in str(refused.value) and why in str(refused.value)


def test_the_longest_id_a_step_may_have_names_its_folder_and_its_record(tmp_path):
    longest = "x" * fixed.NAME_BYTES
    spec = _spec(tmp_path, [_say(longest)])
    assert _run(spec) == 0 and _booked(spec)[longest]["rc"] == 0


@pytest.mark.parametrize(
    ("step", "why"),
    [
        ({"kind": "conc-sweep", "config": {}}, "`kind` is one of"),
        ({"kind": "sweep", "needs": "session", "config": {"concs": "16"}}, "`concs`"),
        ({"kind": "sweep", "config": {"concs": [16]}}, "names its session"),
        ({"kind": "session", "config": {"argv": ["--model", "/m", "--degraded"]}}, "in full"),
        ({"kind": "enablement", "config": {"argv": ["--model", "/m"], "out": "/x"}}, "not 'out'"),
        ({"kind": "quantize", "config": {"prompt": "fp8"}}, "`workspace`"),
    ],
)
def test_a_later_step_of_the_tree_s_own_kinds_that_could_not_run_is_refused_before_the_first_one_starts(
    tmp_path, step, why
):
    """A step is refused with the flow, not once the steps before it have run: a session of hours would run first,
    and the step could not then be corrected, as it would have started."""
    first = {"id": "session", "kind": "session", "config": {"argv": ["--model", "/m"]}}
    path = tmp_path / "flow.json"
    path.write_text(json.dumps({"nodes": ["here"], "steps": [first, {"id": "late", **step}]}))
    with pytest.raises(SystemExit) as refused:
        steps.load(path, fixed)
    assert f"{path}: step late: " in str(refused.value) and why in str(refused.value)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["flow.json"]


def test_a_malformed_flow_file_is_refused_with_the_path_and_json_location(tmp_path):
    path = tmp_path / "flow.json"
    path.write_text('{"steps": [')
    with pytest.raises(SystemExit) as refused:
        steps.load(path, fixed)
    assert str(path) in str(refused.value) and "line 1" in str(refused.value)


@pytest.mark.parametrize("text", ["[]", '[{"id": "a", "kind": "say", "config": {}}]', '"flow"', "5", "null"])
def test_a_flow_file_that_is_json_and_no_object_is_refused_with_why(tmp_path, text):
    path = tmp_path / "flow.json"
    path.write_text(text)
    with pytest.raises(SystemExit) as refused:
        fixed.load_spec(path)
    assert "is a JSON object" in str(refused.value) and str(path) in str(refused.value)


def test_a_flow_file_that_names_no_nodes_is_refused_at_the_load_and_nothing_is_written_beside_it(tmp_path):
    path = tmp_path / "flow.json"
    path.write_text(json.dumps({"job": JOB, "steps": [_say("a")]}))
    with pytest.raises(SystemExit) as refused:
        steps.load(path, fixed)
    assert "names the nodes" in str(refused.value) and str(path) in str(refused.value)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["flow.json"]


def test_a_result_that_is_json_and_no_object_adds_nothing_and_its_step_is_booked_by_its_exit_code(tmp_path):
    """A step's job may leave anything as its ``result.json``. What is no object adds nothing to what the step
    left, as a file that is no JSON adds nothing: a list of pairs is not taken for keys, and nothing ends the run."""
    left = ["[1, 2]", "5", "null", '"text"', '[["status", "a word"]]', "not json"]
    spec = _spec(
        tmp_path, [{"id": f"r{n}", "kind": "say", "config": {"raw": raw, "code": n}} for n, raw in enumerate(left)]
    )
    assert _run(spec) == 0
    run, booked = tmp_path / "run" / "run", _booked(spec)
    for n in range(len(left)):
        assert booked[f"r{n}"] == {"rc": n, "out": str(run / f"s{n}-r{n}")}
    flow = _flow(spec)
    assert fixed.code_of(flow.spec, steps.latest_state(flow)[1]) == 1  # the flow's own code: the first that is not 0


def test_a_spec_that_names_no_job_runs_the_tree_s_own_kinds(tmp_path):
    path = tmp_path / "flow.json"
    path.write_text(json.dumps({"nodes": ["here"], "steps": [{"id": "a", "kind": "enablement", "config": {}}]}))
    spec = fixed.load_spec(path)
    assert spec["job"] == fixed.DEFAULT_JOB == "hyperloom.cli.workflow.kinds"
    job = fixed.plan_block(spec, {}, 0)[0]
    assert fixed.argv_of(spec, job)[:2] == [fixed.DEFAULT_JOB, "enablement"]


def test_a_spec_that_says_again_has_a_step_that_hands_itself_over_launched_again_in_the_same_run(tmp_path):
    spec = _spec(tmp_path, [{"id": "h", "kind": "hand", "config": {"times": 2}}, _say("b")], handover="again")
    assert _run(spec) == 0
    assert _calls(tmp_path) == ["s0-h", "s0-h", "s0-h", "s1-b"]
    assert _booked(spec)["h"] == {"rc": 0, "status": "ended in run 3", "out": str(tmp_path / "run" / "run" / "s0-h")}
    assert len(steps.latest_state(_flow(spec))[1]["jobs"]) == 2


def test_a_step_that_hands_itself_over_too_often_fails_with_a_code_of_its_own_and_so_does_the_step_that_needs_it(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(steps, "MAX_HANDOVERS", 2)
    listed = [{"id": "h", "kind": "hand", "config": {"times": 99}}, {**_say("after"), "needs": "h"}]
    spec = _spec(tmp_path, listed, handover="again")

    assert _run(spec) == 0
    assert _calls(tmp_path) == ["s0-h"] * 3, "launched up to the limit and once more, and the step after it never ran"
    booked, state = _booked(spec), steps.latest_state(_flow(spec))[1]
    assert booked["h"]["rc"] == booked["after"]["rc"] == steps.HANDED_OVER_TOO_OFTEN
    assert fixed.code_of(_flow(spec).spec, state) == steps.HANDED_OVER_TOO_OFTEN != steps.HANDED_OVER
    assert not [line for line in state["log"] if "s1-after: handed over" in line], "a step not run hands nothing over"
    assert _run(spec) == 0 and _calls(tmp_path) == ["s0-h"] * 3, "the flow is over: a run more launches nothing"


def test_a_run_ends_where_a_step_hands_itself_over_and_the_next_run_carries_the_flow_on(tmp_path):
    spec = _spec(tmp_path, [{"id": "h", "kind": "hand", "config": {"times": 1}}, _say("b")])  # no `handover` said
    assert _run(spec) == steps.HANDED_OVER
    assert _calls(tmp_path) == ["s0-h"] and not _booked(spec)
    assert _run(spec) == 0
    assert _calls(tmp_path) == ["s0-h", "s0-h", "s1-b"] and _booked(spec)["h"]["rc"] == 0
    # What the first launch printed is kept beside its record: the second launch wrote the step's log anew.
    folder = tmp_path / "run" / "run" / "s0-h"
    assert "run 1 of the job" in (folder / "handover-1.log").read_text()
    assert "run 2 of the job" in (folder / steps.JOB_LOG).read_text()
    assert "run 1 of the job" not in (folder / steps.JOB_LOG).read_text()


def test_where_a_hand_over_ends_the_run_a_step_hands_itself_over_as_often_as_the_run_is_started_again(tmp_path):
    """The runner's limit is for a step it launches again itself, in the same run: one that handed over for ever
    would never let that run end. Where each hand-over ends the run, what starts the next run decides how often,
    as for a session of many legs that is one step of a flow."""
    more = steps.MAX_HANDOVERS + 1
    spec = _spec(tmp_path, [{"id": "h", "kind": "hand", "config": {"times": more}}, _say("b")])  # no `handover` said

    assert [_run(spec) for _ in range(more)] == [steps.HANDED_OVER] * more, "the 17th hand-over is one more"
    assert not _booked(spec)

    assert _run(spec) == 0
    assert _booked(spec)["h"]["rc"] == 0 and _calls(tmp_path) == ["s0-h"] * (more + 1) + ["s1-b"]


def test_a_step_that_died_with_its_run_is_taken_as_running_until_a_75_written_into_its_rc_has_it_launched_again(
    tmp_path,
):
    """What the how-to says of a step that left no ``rc``: nothing tells a later run that it is gone, and a 75
    written by hand is taken as a hand-over the killed run had not set aside, so the next run launches the step
    again at once and goes on."""
    go = tmp_path / "go"
    spec = _spec(tmp_path, [{"id": "w", "kind": "wait", "config": {"until": str(go)}}, _say("b")])
    folder = tmp_path / "run" / "run" / "s0-w"

    assert _run(spec, max_loops=2) == driver.EXIT_PASSES  # the run ends, and its step runs on
    _wait_for(folder / "ready")
    os.killpg(json.loads((folder / steps.STARTED).read_text())["pid"], signal.SIGKILL)  # as when the machine goes down
    assert _run(spec, max_loops=2) == driver.EXIT_PASSES and not (folder / "rc").exists() and not _booked(spec)

    (folder / "rc").write_text("75\n")
    go.write_text("")
    assert _run(spec) == 0
    assert _calls(tmp_path) == ["s0-w", "s0-w", "s1-b"] and _booked(spec)["w"] == {
        "rc": 0,
        "status": "waited",
        "out": str(folder),
    }


def test_a_step_whose_job_does_not_load_ends_with_2_and_says_which(tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text("{}")
    out = tmp_path / "out"
    assert fixed.main(["hyperloom.workflow.tests.no_such_job", "say", "--config", str(config), "--out", str(out)]) == 2
    assert "the job hyperloom.workflow.tests.no_such_job does not load" in capsys.readouterr().err
