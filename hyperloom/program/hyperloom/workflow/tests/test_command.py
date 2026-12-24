# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom workflow`` (``hyperloom/cli/workflow/command.py``): a flow of fixed steps run from one command, whose
exit code is the flow's own; the planner a user need not name; and the runner's own ``status``.

The steps' job is a toy (``toy_job.py``), so these tests hold the command alone; the jobs that are Hyperloom
commands have their own (``test_kinds.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.cli.workflow import command, fixed, kinds
from hyperloom.scheduling import session_flow
from hyperloom.workflow import __main__ as runner
from hyperloom.workflow import driver, steps
from hyperloom.workflow.tests.inline import inline

JOB = "hyperloom.workflow.tests.toy_job"
POLL = ["--poll", "0.02"]


def _flow(tmp_path: Path, listed: list[dict], **over) -> str:
    """A flow file of fixed steps for the toy job; every step's config names the file the job's runs are noted in."""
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
    path.write_text(json.dumps(spec), encoding="utf-8")
    return str(path)


def _say(name: str, **config) -> dict:
    return {"id": name, "kind": "say", "config": {"say": f"{name} said", **config}}


def _calls(tmp_path: Path) -> list[str]:
    noted = tmp_path / "calls.log"
    return [line.split()[0] for line in noted.read_text().splitlines()] if noted.is_file() else []


def _booked(flow: str, capsys) -> dict:
    capsys.readouterr()
    assert command.main(["status", flow, "--json"]) == 0
    return json.loads(capsys.readouterr().out)["state"]["steps"]


def test_a_flow_whose_steps_all_ended_well_exits_0_and_says_where_it_stands(tmp_path, capsys):
    flow = _flow(tmp_path, [_say("a"), {**_say("b"), "needs": "a"}])
    assert command.main(["run", flow, *POLL]) == 0
    assert _calls(tmp_path) == ["s0-a", "s1-b"]
    out = capsys.readouterr().out
    assert "2 of 2 steps booked" in out and "a: exit 0, a said" in out


def test_the_exit_code_is_that_of_the_first_step_that_failed(tmp_path, capsys):
    """A step's failure does not stop the steps that do not need it, and the flow still says it failed."""
    flow = _flow(tmp_path, [_say("a"), _say("b", code=3), {**_say("c"), "needs": "b"}, _say("d", code=5)])
    assert command.main(["run", flow, *POLL]) == 3
    assert _calls(tmp_path) == ["s0-a", "s1-b", "s3-d"]
    assert "b: exit 3" in capsys.readouterr().out
    # Started again, the flow runs nothing a second time and ends the same way.
    assert command.main(["run", flow, *POLL]) == 3
    assert _calls(tmp_path) == ["s0-a", "s1-b", "s3-d"]


def test_a_jobs_result_cannot_override_its_exit_code_or_the_one_its_dependent_inherits(tmp_path, capsys):
    failed = _say("prep", code=7, more={"rc": 0})
    flow = _flow(tmp_path, [failed, {**_say("next"), "needs": "prep"}], keep=["rc", "not_run"])

    assert command.main(["run", flow, *POLL]) == 7
    assert _calls(tmp_path) == ["s0-prep"]
    booked = _booked(flow, capsys)
    assert booked["prep"]["rc"] == booked["next"]["rc"] == 7
    assert "ended with 7" in booked["next"]["not_run"]


def test_a_failed_launcher_cannot_hand_over_a_step_that_never_started(tmp_path, capsys):
    first = _say("prep")
    flow = _flow(tmp_path, [first], launch="sh -c 'exit 75' {command}", keep=["rc"])
    assert command.main(["run", flow, *POLL]) == 1
    assert not (tmp_path / "run" / "run" / "s0-prep" / "rc").exists()

    flow = _flow(tmp_path, [first, {**_say("next"), "needs": "prep"}], keep=["not_run"])
    assert command.main(["run", flow, *POLL]) == 1
    assert not _calls(tmp_path)
    booked = _booked(flow, capsys)
    assert booked["prep"]["rc"] == booked["next"]["rc"] == 1
    assert "ended with 1" in booked["next"]["not_run"]


def test_a_flow_ends_with_75_where_a_step_hands_itself_over_and_is_carried_on(tmp_path, capsys):
    """A flow over several jobs: each job runs the same command on the same flow file, which need not say so."""
    hand = {"id": "long", "kind": "hand", "config": {"times": 1}}
    flow = _flow(tmp_path, [_say("a"), hand, {**_say("c"), "needs": "long"}])
    assert command.main(["run", flow, *POLL]) == steps.HANDED_OVER
    assert _calls(tmp_path) == ["s0-a", "s1-long"]
    assert command.main(["status", flow]) == 0
    out = capsys.readouterr().out
    assert "a: exit 0, a said" in out and "long: not run yet" in out
    # Started again, as the next job starts it: what ended is not run again, the step that handed itself over goes
    # on, and the step that needs it follows.
    assert command.main(["run", flow, *POLL]) == 0
    assert _calls(tmp_path) == ["s0-a", "s1-long", "s1-long", "s2-c"]
    assert "long: exit 0, ended in run 2" in capsys.readouterr().out


def test_a_flow_that_says_again_has_a_step_that_hands_itself_over_launched_again_in_the_same_run(tmp_path):
    hand = {"id": "long", "kind": "hand", "config": {"times": 2}}
    flow = _flow(tmp_path, [hand, {**_say("c"), "needs": "long"}], handover="again")
    assert command.main(["run", flow, *POLL]) == 0
    assert _calls(tmp_path) == ["s0-long", "s0-long", "s0-long", "s1-c"]


def test_status_is_the_runner_s_own_with_the_planner_of_fixed_steps(tmp_path, capsys):
    flow = _flow(tmp_path, [_say("a")])
    assert command.main(["status", flow]) == 0
    assert "a: not run yet" in capsys.readouterr().out
    assert command.main(["run", flow, *POLL]) == 0
    assert _booked(flow, capsys)["a"]["rc"] == 0


def test_a_session_record_can_be_read_but_only_the_session_can_drive_it(tmp_path, capsys):
    flow = session_flow.open_flow(tmp_path)
    spec = tmp_path / session_flow.SPEC_FILE
    given = ["--planner", session_flow.__name__, str(spec)]

    assert command.main(["status", *given, "--json"]) == 0
    assert list(json.loads(capsys.readouterr().out)["status"]["phases"]) == [block["id"] for block in flow.blocks]
    assert command.main(["run", *given]) == driver.EXIT_AWAITED
    assert list(tmp_path.iterdir()) == [spec]


def test_a_flow_that_names_no_job_runs_the_jobs_that_are_hyperloom_commands(tmp_path, monkeypatch):
    """A user's flow file lists steps and need not say what runs them."""
    assert fixed.DEFAULT_JOB == kinds.__name__
    ran: list[list[str]] = []

    def stand_in(config, out):
        ran.append(config["argv"])
        return 0

    monkeypatch.setattr(steps, "spawn", inline)
    monkeypatch.setitem(kinds.KINDS, "session", stand_in)
    spec = {"workdir": "run", "nodes": ["here"], "launch": "{command}"}
    spec["steps"] = [{"id": "one", "kind": "session", "config": {"argv": ["--model", "/m"]}}]
    path = tmp_path / "flow.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    assert command.main(["run", str(path), "--poll", "0"]) == 0
    assert ran == [["--model", "/m"]]


def test_another_planner_may_be_named_and_a_bad_command_line_is_refused(tmp_path, capsys):
    flow = _flow(tmp_path, [_say("a")])
    assert command.main(["run", flow, *POLL, "--planner", fixed.MODULE]) == 0
    with pytest.raises(SystemExit) as refused:
        command.main(["run"])
    assert refused.value.code == 2
    with pytest.raises(SystemExit) as shown:
        command.main(["--help"])
    assert shown.value.code == 0 and "usage: hyperloom workflow" in capsys.readouterr().out
    with pytest.raises(SystemExit) as unknown:
        command.main(["run", flow, "--json"])
    assert unknown.value.code == 2 and "unrecognized arguments: --json" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "1e100"])
def test_invalid_poll_is_refused_before_the_first_launch(tmp_path, capsys, value):
    flow = _flow(tmp_path, [_say("a")])
    with pytest.raises(SystemExit) as refused:
        command.main(["run", flow, "--poll", value])
    assert refused.value.code == 2 and "--poll" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


PLANNER = "some.planner"


@pytest.mark.parametrize(
    ("words", "passed"),
    [
        (["status", "FLOW"], ["status", "FLOW", "--planner", fixed.MODULE]),
        (["status", "FLOW", "--planner", PLANNER], ["status", "FLOW", "--planner", PLANNER]),
        (["status", "--planner", PLANNER, "FLOW", "--json"], ["status", "FLOW", "--json", "--planner", PLANNER]),
        (["status", "FLOW", "--json", f"--planner={PLANNER}"], ["status", "FLOW", "--json", "--planner", PLANNER]),
    ],
)
def test_the_planner_is_taken_wherever_it_stands_and_reaches_the_runner_once(monkeypatch, words, passed):
    """Before the flow or after it: the runner's own command is given the planner the user named, and no other."""
    seen: list[list[str]] = []

    def stand_in(argv):
        seen.append(list(argv))
        return 0

    monkeypatch.setattr(runner, "main", stand_in)
    assert command.main(words) == 0
    assert seen == [passed]
