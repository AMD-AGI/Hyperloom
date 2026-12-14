# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The skills: each names only commands the front door has, and a demo's launch is a command line 2.0 takes.

A demo skill is what a new user's coding agent runs first. Its launch block is read out of the skill's own text and
given to the front door's parser, so a flag 2.0 starts to refuse fails here and not on a user's host. The commands
a skill names are held to the command table itself (``hyperloom/cli.py``).
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the same parser, under the name it had before 3.11
    import tomli as tomllib

import pytest

from hyperloom import cli
from hyperloom.frontdoor import Refused, flags

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "hyperloom" / "skills"
AGENT_FOLDERS = (".agents", ".claude", ".cursor")
#: Each demo skill, with the campaign its launch must ask for.
DEMOS = {
    "hyperloom-qwen3-8b-3h": {
        "tp": 1,
        "conc": 64,
        "isl": 1024,
        "osl": 1024,
        "max_hours": 3.0,
        "no_kernel": True,
        "target_gain": 30.0,
    },
    "hyperloom-qwen3-14b-fp8-12h": {
        "tp": 1,
        "conc": 64,
        "isl": 1024,
        "osl": 1024,
        "max_hours": 12.0,
        "no_kernel": False,
        "target_gain": 50.0,
    },
}
#: The recorded flags each demo gives (the manifest's keys).
RECORDED = {"hyperloom-qwen3-8b-3h": {"precision": "bf16"}, "hyperloom-qwen3-14b-fp8-12h": {"precision": "fp8"}}
#: The flags of 1.x's demo that 2.0's does not pass: each is said under "What differs", and nowhere else.
NOT_PASSED = {
    "hyperloom-qwen3-8b-3h": ("--phase-budget-framework-pct", "--no-enable-conc-sweep", "--no-enable-roofline"),
    "hyperloom-qwen3-14b-fp8-12h": ("--phase-budget-framework-pct", "--phase-budget-kernel-pct"),
}
#: Of those, the ones 2.0 refuses by name, with the value 1.x's demo gave.
REFUSED = [
    ("hyperloom-qwen3-8b-3h", ["--phase-budget-framework-pct", "0.50"]),
    ("hyperloom-qwen3-14b-fp8-12h", ["--phase-budget-framework-pct", "0.43"]),
    ("hyperloom-qwen3-14b-fp8-12h", ["--phase-budget-kernel-pct", "0.42"]),
]
#: What stands in for the shell's variables in a skill's launch block.
SHELL = {"MODEL_PATH": "/models/Qwen3-8B", "FRAMEWORK": "vllm"}
#: A campaign setting the launch must give as a flag, so that nothing rests on a default or on the environment.
GIVEN = ("--model", "--framework", "--tp", "--conc", "--isl", "--osl", "--max-hours", "--max-rounds", "--target-gain")
#: Words for parts of 1.x that 2.0 leaves out (tests/test_wheel.py holds the other skills to the same list).
NOT_IN_2_0 = ("conc-sweep", "quantize", "hosted", "hyperloom-multibranch")


def _text(skill: str) -> str:
    return (SKILLS / skill / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("skill", sorted(path.name for path in SKILLS.iterdir()))
def test_every_command_a_skill_names_is_one_the_front_door_has(skill):
    """A command 2.0 leaves out answers with one line and exit code 2: a skill that sends an agent to one is wrong."""
    text = _text(skill)
    named = set(re.findall(r"(?:-m |`)hyperloom ([a-z][a-z-]*)", text))
    assert named, f"{skill} runs no command of the front door"
    assert named <= {*cli._COMMANDS, "session"}, sorted(named - {*cli._COMMANDS, "session"})
    under_session = set(re.findall(r"hyperloom session ([a-z][a-z-]*)", text))
    assert under_session <= set(cli._SESSION_COMMANDS), sorted(under_session - set(cli._SESSION_COMMANDS))


def _launch(skill: str) -> list[str]:
    """The arguments of the skill's one ``hyperloom optimize`` launch, with the shell's variables filled in. A
    block that carries a session on (``--resume-from``) is no launch: it starts no campaign."""
    blocks = [
        block
        for block in re.findall(r"```bash\n(.*?)```", _text(skill), re.S)
        if "-m hyperloom optimize" in block and "--resume-from" not in block
    ]
    assert len(blocks) == 1, f"{skill}: one launch block is expected, found {len(blocks)}"
    command = blocks[0].replace("\\\n", " ").split("-m hyperloom optimize", 1)[1].split(">", 1)[0]
    for name, value in SHELL.items():
        command = command.replace(f'"${name}"', value)
    assert "$" not in command, f"{skill}: a shell variable this test does not know, in: {command.strip()}"
    return shlex.split(command)


@pytest.mark.parametrize("skill", DEMOS)
def test_a_demo_s_launch_is_a_command_line_2_0_takes_with_the_demo_s_settings(skill):
    settings = flags.parse(_launch(skill), {})  # a refused flag raises here
    campaign = flags.campaign(settings, {})
    assert (campaign.model, campaign.framework) == (SHELL["MODEL_PATH"], SHELL["FRAMEWORK"])
    for name, value in DEMOS[skill].items():
        assert getattr(campaign, name) == value, name
    # A demo is named for its length: it works round after round of its plan until its hours are spent, where a
    # campaign's own default is to end when its first plan is worked through.
    assert settings.max_rounds == 0 and flags.DEFAULT_MAX_ROUNDS != 0
    assert settings.recorded == RECORDED[skill]
    assert settings.noted == (), "a switch for a part 2.0 does not run has no place in a demo's launch"
    # One target a campaign: the demo's is its gain, and it names no other.
    assert campaign.target_tput is None and campaign.target_roofline is None and not campaign.kernel_forge


@pytest.mark.parametrize("skill", DEMOS)
def test_a_demo_gives_every_campaign_setting_as_a_flag(skill):
    argv = _launch(skill)
    assert [flag for flag in GIVEN if flag not in argv] == []


@pytest.mark.parametrize(("skill", "more"), REFUSED)
def test_a_flag_of_1_x_s_demo_that_2_0_refuses_would_fail_the_launch(skill, more):
    """What the first test rests on: the parser refuses, by name, the flag 1.x's demo passed and 2.0's does not.
    1.x's other one, ``--target-gain``, is a flag of 2.0's since the engine takes a target as a gain."""
    with pytest.raises(Refused) as refused:
        flags.parse([*_launch(skill), *more], {})
    assert more[0] in str(refused.value)


def test_the_line_that_carries_a_demo_over_a_scheduler_s_jobs_is_one_2_0_takes():
    """The 12-hour demo is longer than many a scheduler's job: its skill gives the line the next job runs."""
    text = _text("hyperloom-qwen3-14b-fp8-12h")
    lines = [line for line in text.splitlines() if "-m hyperloom optimize" in line and "--resume-from" in line]
    assert len(lines) == 1
    words = shlex.split(
        lines[0].split("-m hyperloom optimize", 1)[1].split("#", 1)[0].replace('"$SESSION_DIR"', "/a/session")
    )
    assert flags.parse(words, {}).resume_from == "/a/session"
    assert "HYPERLOOM_JOB_MINUTES" in text and "exits with code 75" in text


@pytest.mark.parametrize("skill", DEMOS)
def test_a_demo_skill_names_itself_and_only_what_2_0_has(skill):
    text = _text(skill)
    head = text.split("---")[1]
    described = re.search(r"^description: (.+)$", head, re.M)
    assert f"name: {skill}\n" in head and described and len(described.group(1)) <= 1024
    body = text.split("## What differs")[0]
    assert "## What differs from Hyperloom 1.x" in text, "a 1.x user is told what changed"
    assert "install.sh" not in text.replace("no `install.sh`", "")  # 1.x's step before a launch is gone
    # 2.0 reads no .env file, and a session's end is in its reports.
    assert not re.search(r"(?<!\w)\.env\b", body) and "state.json" not in body
    for command in NOT_IN_2_0:
        assert f"hyperloom {command}" not in text and command not in body
    for flag in NOT_PASSED[skill]:
        assert flag not in body and flag in text, f"{flag}: said under what differs, and nowhere else"
    # The target is the demo's own, as in 1.x: in the launch, and said to the user before it.
    target = f"--target-gain {DEMOS[skill]['target_gain']:g}"
    assert body.count(target) == 2, "the settings' table and the launch each give the target"


@pytest.mark.parametrize("skill", DEMOS)
def test_every_skill_a_demo_sends_its_reader_to_is_shipped(skill):
    named = set(re.findall(r"`(hyperloom-[a-z0-9-]+)` skill", _text(skill)))
    assert {"hyperloom-optimize", "hyperloom-setup"} <= named
    data_files = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["data-files"]
    shipped = {place.rsplit("/", 1)[1] for place in data_files}
    assert named <= shipped, sorted(named - shipped)


@pytest.mark.parametrize("skill", DEMOS)
def test_a_demo_skill_goes_to_each_agent_s_folder(skill):
    data_files = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["data-files"]
    for folder in AGENT_FOLDERS:
        assert data_files.get(f"{folder}/skills/{skill}") == [f"hyperloom/skills/{skill}/SKILL.md"]
