# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The flow files of ``examples/workflow-defs``, held to what reads them, and each one run to its end.

Nothing checks a flow file whole before its first step runs: the planner looks at the shape of its steps, and a
step's config is read only when that step starts, which may be hours into a flow. So each file of the folder is
held here to the planner of the tree's own (``hyperloom/workflow/fixed.py``), to the keys its steps' jobs read
(``hyperloom/workflow/job.py``) and to the front door's own parser. And a copy of each example, with a test's
paths in place of the file's, is run by the runner on the front door's stand-in engine: nothing here needs a GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from frontdoor_run import ROOT
from frontdoor_run import argv as _argv
from hyperloom.frontdoor import api, flags
from hyperloom.workflow import driver, fixed, steps

#: The tree's flow files.
FOLDER = ROOT / "examples" / "workflow-defs"
FILES = sorted(path.name for path in FOLDER.glob("*.json"))
ONE, REPEATED = "one-campaign.json", "repeated-campaign.json"
#: The keys a step's config may hold, by its kind: the ones its job reads.
KEYS = {
    "campaign": {"argv", "session_dir", "session_root", "resume_argv"},
    "reading": {"argv", "session_dir", "launch", "tree", "server_args", "extra_env", "conc", "isl", "osl", "metrics"},
    "sweep": {"session_dir", "concs", "step"},
    "accuracy": {"session_dir", "limit", "step"},
}
#: What stands in a file for the reader's own workspace, where sessions are kept.
WORKSPACE = "/data/hyperloom-workspace"
#: The engine's stop, as it leaves it when a campaign has worked its rounds through.
STOPPED_AT_ITS_ROUNDS = (
    "map-stop: map round 1 closed every direction (2 KEEPs over 9 iterations), "
    "and the campaign runs 1 map round (`map_max_rounds`)\n"
)


def _document(name: str) -> dict:
    return json.loads((FOLDER / name).read_text(encoding="utf-8"))


def _given(argv: list[str], option: str) -> str | None:
    """What a command line gives ``option``; ``None`` when it does not name it."""
    return argv[argv.index(option) + 1] if option in argv else None


def _lines(config: dict) -> list[list[str]]:
    """The command lines a campaign step's job gives the front door: the one that begins its campaign, when the
    step has one (``argv``), and the one that carries the session on."""
    session_dir = config["session_dir"]
    begins = [[*(str(word) for word in config["argv"]), "--session-dir", session_dir]] if "argv" in config else []
    return [*begins, ["--resume-from", session_dir, *(str(word) for word in config.get("resume_argv") or [])]]


def _placed(name: str, tmp_path: Path, served: Path) -> Path:
    """A copy of an example beside a test's own folders: its sessions below the test's workspace, and a campaign
    that begins one served from the test's tree. Every other word of the file is as the file has it."""
    document, workspace = _document(name), str(tmp_path / "workspace")
    for step in document["steps"]:
        config = step["config"]
        if "argv" in config:
            at = config["argv"].index("--model")
            config["argv"] = [*_argv(served), *config["argv"][:at], *config["argv"][at + 2 :]]
        config["session_dir"] = config["session_dir"].replace(WORKSPACE, workspace)
    path = tmp_path / "flow" / name
    path.parent.mkdir()
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _starts(session_dir: Path) -> list[dict]:
    """What the engine was given at each of its starts on a session, in their order."""
    seen = sorted((session_dir / "engine").glob("seen-*.json"), key=lambda path: int(path.stem.split("-")[1]))
    return [json.loads(path.read_text(encoding="utf-8")) for path in seen]


def test_the_folder_holds_the_two_examples():
    assert {ONE, REPEATED} <= set(FILES)


@pytest.mark.parametrize("name", FILES)
def test_a_file_is_a_flow_that_the_planner_of_the_tree_s_own_loads(name):
    document, held = _document(name), sorted(path.name for path in FOLDER.iterdir())
    flow = steps.load(FOLDER / name, fixed)
    # A load leaves nothing: a run's record is made when its first step is planned, beside the file that is run.
    assert sorted(path.name for path in FOLDER.iterdir()) == held
    assert [(block["id"], block["block"]) for block in flow.blocks] == [
        (step["id"], step["kind"]) for step in document["steps"]
    ]
    # Each node's launch line holds a step's command.
    assert all("the step" in steps.launch_line(flow.spec, node, "the step") for node in document["nodes"])


@pytest.mark.parametrize("name", FILES)
def test_each_step_s_config_holds_only_what_its_job_reads(name):
    """A key a job does not read is a wish the file would seem to grant: the job would run without it."""
    for step in _document(name)["steps"]:
        assert step["kind"] in fixed.KINDS
        assert sorted(set(step["config"]) - KEYS[step["kind"]]) == [], f"{name}, step {step['id']}"


@pytest.mark.parametrize("name", FILES)
def test_a_campaign_step_s_command_line_is_one_the_front_door_takes(name):
    """The front door refuses a command line when the step starts. Here each campaign's line goes to its parser."""
    for step in _document(name)["steps"]:
        if step["kind"] != "campaign":
            continue
        config = step["config"]
        # A campaign's session is a folder below the workspace: named, so that the step launched again carries
        # the campaign on and does not begin a second one.
        assert config["session_dir"].startswith(WORKSPACE + "/"), f"{name}, step {step['id']}"
        for line in _lines(config):
            try:
                settings = flags.parse(line, {})
            except (SystemExit, flags.Refused) as refused:
                pytest.fail(f"{name}, step {step['id']}: {' '.join(line)} is refused ({refused})")
            assert settings.resume_from or settings.model  # a campaign that begins names its model


def test_each_later_round_carries_the_first_round_s_session_on_with_one_more_round_allowed():
    """A repeated campaign is one campaign: every round after the first carries the first round's session on, and
    says only that the campaign may plan once more. The hours are the whole flow's, given once, at the first
    round: a later round names none, since a round launched again would say its words a second time."""
    first, *later = _document(REPEATED)["steps"]
    session_dir, argv = first["config"]["session_dir"], first["config"]["argv"]
    assert _given(argv, "--max-rounds") == "1" and _given(argv, "--max-hours") and "resume_argv" not in first["config"]
    before = first
    for number, step in enumerate(later, start=2):
        assert step["needs"] == before["id"] and step["kind"] == "campaign"
        assert step["config"] == {"session_dir": session_dir, "resume_argv": ["--max-rounds", str(number)]}
        before = step
    assert len(later) >= 1


def test_one_campaign_runs_to_its_end_and_is_not_run_twice(tmp_path, served, environ):
    path = _placed(ONE, tmp_path, served)
    session_dir = tmp_path / "workspace" / "one-campaign"
    flow = steps.load(path, fixed)
    assert driver.run(flow, 0.01, spawn_fn=fixed.inline) == 0
    state = steps.latest_state(flow)[1]
    assert [(job["id"], job["state"]) for job in state["jobs"]] == [("s0-campaign", "ended")]
    booked = state["steps"]["campaign"]
    assert booked["rc"] == 0 and booked["finished"] is True and booked["session_dir"] == str(session_dir)
    # The campaign is the file's: its session where the file says, its hours the file's, and the engine began once.
    assert api.has_session(session_dir) and len(_starts(session_dir)) == 1
    assert json.loads((session_dir / "manifest.json").read_text())["campaign"]["max_hours"] == 4.0
    # The same run again starts nothing.
    assert driver.run(steps.load(path, fixed), 0.01, spawn_fn=fixed.inline) == 0
    assert len(_starts(session_dir)) == 1


def test_a_repeated_campaign_runs_its_rounds_on_one_session_each_with_one_more_round_allowed(tmp_path, served, environ):
    path = _placed(REPEATED, tmp_path, served)
    session_dir = tmp_path / "workspace" / "repeated-campaign"
    stop, stops = session_dir / "engine" / "STOP", []

    def spawn_fn(spec, node, command):
        """A round in this process; then the engine's stop, as a campaign leaves it that worked its round through."""
        had = stop.is_file()
        ran = fixed.inline(spec, node, command)
        stops.append((had, stop.is_file()))
        stop.write_text(STOPPED_AT_ITS_ROUNDS, encoding="utf-8")
        return ran

    flow = steps.load(path, fixed)
    assert driver.run(flow, 0.01, spawn_fn=spawn_fn) == 0
    state = steps.latest_state(flow)[1]
    assert [(job["id"], job["state"]) for job in state["jobs"]] == [
        ("s0-round-1", "ended"), ("s1-round-2", "ended"), ("s2-round-3", "ended"),
    ]  # fmt: skip
    # One session for the three rounds, and the engine began once a round, each time allowed one round more.
    assert {state["steps"][name]["session_dir"] for name in ("round-1", "round-2", "round-3")} == {str(session_dir)}
    starts = _starts(session_dir)
    assert [(start["config"].get("policy") or {}).get("map_max_rounds") for start in starts] == [1, 2, 3]
    assert json.loads((session_dir / "manifest.json").read_text())["rounds"] == {"max": 3}
    # The stop the round before left was taken away before the engine began again: the campaign planned again.
    assert stops == [(False, False), (True, False), (True, False)]
    # The hours are the first round's, and no later round was given more.
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["campaign"]["max_hours"] == 12.0 and not manifest.get("extended")


def test_a_round_that_did_not_end_well_ends_the_rounds_after_it(tmp_path, served, environ, monkeypatch):
    monkeypatch.setenv("STAND_IN_CODE", "1")  # the engine's campaign fails
    path = _placed(REPEATED, tmp_path, served)
    session_dir = tmp_path / "workspace" / "repeated-campaign"
    flow = steps.load(path, fixed)
    assert driver.run(flow, 0.01, spawn_fn=fixed.inline) == 0
    state = steps.latest_state(flow)[1]
    assert [job["state"] for job in state["jobs"]] == ["failed", "failed", "failed"]
    assert len(_starts(session_dir)) == 1  # neither later round reached the engine
    left = [
        json.loads((flow.workdir / "run" / name / "result.json").read_text()) for name in ("s1-round-2", "s2-round-3")
    ]
    assert [document["not_run"].split(" (")[1].split(")")[0] for document in left] == ["s0-round-1", "s1-round-2"]
