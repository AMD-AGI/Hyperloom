# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One agent turn through the SDK (arbor/policy/claude_loop/ ``_run_claude_once``), on the shared fake SDK
(fake_agent.py): what the turn is given, what of the stream is the agent's output, and how a failed turn reads.
test_agent_connect_retry.py holds the retries around it; test_usage.py the skill calls a turn makes."""

from __future__ import annotations

import asyncio

import pytest

from arbor.policy import prompts
from arbor.execute import turns
from arbor.policy import claude_loop
from arbor.tests.fake_agent import FakeSDK, Msg, Tool, error_result, init


@pytest.fixture(autouse=True)
def _no_turn_cleanup(monkeypatch):
    """The turn's end stops what it left running (turns.end_turn): recorded here, nothing is signalled."""
    ended: list = []
    monkeypatch.setattr(turns, "end_turn", lambda tag, label: ended.append((tag, label)) or ([], []))
    monkeypatch.setattr(turns, "CONTAINER", None)
    monkeypatch.delenv(prompts.MODEL_ENV, raising=False)
    claude_loop._new_turn_models()
    return ended


def _turn(label="agent", skills=None, dirs=None, owed=None, cwd="/ws", tools=("Bash",)):
    asks = claude_loop._Asks(skills=skills, dirs=dirs, owed=owed)
    return asyncio.run(claude_loop._run_claude_once("the prompt", cwd, list(tools), label, asks))


# ── what the turn is given ────────────────────────────────────────────────────────────────────────────────────────


def test_a_turn_runs_in_its_directory_with_its_tools_and_edits_accepted(monkeypatch, _no_turn_cleanup):
    sdk = FakeSDK(monkeypatch, [["DONE: x"]])
    assert _turn(cwd="/ws", tools=("Bash", "Read")) == "DONE: x"
    opts = sdk.options[0]
    assert (opts.cwd, opts.allowed_tools, opts.permission_mode) == ("/ws", ["Bash", "Read"], "acceptEdits")
    assert sdk.prompts == ["the prompt"]
    assert opts.add_dirs is None and opts.disallowed_tools is None and opts.model is None and opts.hooks is None
    # Every process the turn starts carries its tag, and the turn's end stops what is left under that tag.
    tag = opts.env[turns.TURN_ENV]
    assert tag.split("-")[1] == "agent" and _no_turn_cleanup == [(tag, "agent")]


def test_a_turn_s_extra_directories_are_its_own(monkeypatch):
    sdk = FakeSDK(monkeypatch, [["ok"]])
    _turn(dirs=["/srv/s1", "/srv/s2"])
    assert sdk.options[0].add_dirs == ["/srv/s1", "/srv/s2"]


def test_an_sdk_without_env_runs_the_turn_untagged_and_stops_nothing(monkeypatch, _no_turn_cleanup):
    sdk = FakeSDK(monkeypatch, [["ok"]], without=("env",))
    assert _turn() == "ok"
    assert not hasattr(sdk.options[0], "env") and _no_turn_cleanup == []


def test_the_pinned_model_is_asked_for_when_the_sdk_can_take_it(monkeypatch):
    monkeypatch.setenv(prompts.MODEL_ENV, "claude-opus-5-5")
    sdk = FakeSDK(monkeypatch, [["ok"]])
    _turn()
    assert sdk.options[0].model == "claude-opus-5-5"
    sdk = FakeSDK(monkeypatch, [["ok"]], without=("model",))
    assert _turn() == "ok" and not hasattr(sdk.options[0], "model"), "an older SDK runs the CLI's default"


# ── skills ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_turn_with_skills_loads_the_project_settings_and_only_those_skills(monkeypatch):
    sdk = FakeSDK(monkeypatch, [["ok"]])
    _turn(skills=["kernels", "hardware"])
    opts = sdk.options[0]
    assert opts.setting_sources == ["project"] and opts.skills == ["kernels", "hardware"]
    assert opts.allowed_tools == ["Bash"], "the SDK allows the Skill tool itself"


def test_an_sdk_without_the_skills_option_gets_the_skill_tool(monkeypatch, capsys):
    sdk = FakeSDK(monkeypatch, [["ok"]], without=("skills",))
    _turn(skills=["kernels"])
    assert sdk.options[0].setting_sources == ["project"] and sdk.options[0].allowed_tools == ["Bash", "Skill"]
    assert "has no `skills` option" in capsys.readouterr().err


def test_an_sdk_that_cannot_load_project_settings_runs_without_skills(monkeypatch, capsys):
    sdk = FakeSDK(monkeypatch, [["ok"]], without=("setting_sources",))
    _turn(skills=["kernels"])
    assert sdk.options[0].skills is None and sdk.options[0].allowed_tools == ["Bash"]
    assert "cannot load project skills" in capsys.readouterr().err


def test_no_skills_leaves_the_options_as_before_skills_existed(monkeypatch):
    sdk = FakeSDK(monkeypatch, [["ok"]])
    _turn(skills=None)
    assert sdk.options[0].setting_sources is None and sdk.options[0].skills is None


def test_the_init_message_names_the_skills_the_cli_did_not_find(monkeypatch, capsys):
    FakeSDK(monkeypatch, [[init(["kernels", {"name": "other"}]), "ok"]])
    owed = claude_loop._Owes(entries=[{"skill": "kernels"}, {"skill": "hardware"}, {"skill": "unlisted"}])
    _turn(skills=["kernels", "hardware"], owed=owed)
    err = capsys.readouterr().err
    assert "agent skills: ['kernels'] (of 2 discovered); MISSING ['hardware']" in err
    # A skill the turn could not load, or was not given, cannot be owed.
    assert owed.missing == {"hardware", "unlisted"}


def test_a_turn_with_no_skills_owes_none_it_could_not_load(monkeypatch):
    FakeSDK(monkeypatch, [[init([]), "ok"]])
    owed = claude_loop._Owes(entries=[{"skill": "kernels"}])
    _turn(skills=None, owed=owed)
    assert owed.missing == {"kernels"}


# ── the output ─────────────────────────────────────────────────────────────────────────────────────────────────────


def test_each_text_block_is_its_own_line_so_an_anchored_line_stays_anchored(monkeypatch):
    """Blocks are joined with a newline: a ``CLASS: PROBE`` that starts its own block must not land mid-line."""
    FakeSDK(
        monkeypatch,
        [[Msg("I looked at the kernel.", "CLASS: PROBE"), Msg(Tool("Bash", command="ls")), "DONE: nothing changed"]],
    )
    out = _turn()
    assert out == "I looked at the kernel.\nCLASS: PROBE\nDONE: nothing changed"
    assert claude_loop._extract_class(out) == "PROBE"


def test_the_cli_s_own_error_text_is_not_the_agent_s_output(monkeypatch):
    FakeSDK(monkeypatch, [[Msg("API Error: 500 overloaded", model=claude_loop.SYNTHETIC_MODEL), "DONE: x"]])
    assert _turn() == "DONE: x"


def test_the_models_a_turn_ran_on_are_noted_and_a_model_off_the_pin_is_warned(monkeypatch, capsys):
    monkeypatch.setenv(prompts.MODEL_ENV, "opus")
    notes = claude_loop._new_turn_models()
    FakeSDK(
        monkeypatch,
        [
            [
                Msg("a", model="claude-opus-5-5"),
                Msg("b", model=claude_loop.SYNTHETIC_MODEL),
                Msg("c", model="claude-sonnet-5-5"),
                Msg("d", model="claude-sonnet-5-5"),
            ]
        ],
    )
    _turn()
    assert notes == ["claude-opus-5-5", "claude-sonnet-5-5"]
    err = capsys.readouterr().err
    assert err.count("the agent turn ran on claude-sonnet-5-5, not the pinned agent_model opus") == 1


# ── a failed turn ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_turn_that_ends_on_the_cli_s_error_alone_is_a_start_that_failed(monkeypatch):
    FakeSDK(monkeypatch, [[Msg("API Error: 403", model=claude_loop.SYNTHETIC_MODEL), error_result("API Error: 403")]])
    with pytest.raises(
        claude_loop.AgentLaunchError, match="the agent's turn ended in an error :: sdk: API Error: 403"
    ) as raised:
        _turn()
    assert raised.value.arbor_started is False


def test_a_crash_carries_the_cli_s_stderr_and_its_error_results(monkeypatch):
    def say(options):
        for n in range(15):
            options.stderr(f"line {n}\n")
        options.stderr("   ")

    FakeSDK(monkeypatch, [[say, error_result("API Error: 529"), RuntimeError("Command failed with exit code 1")]])
    with pytest.raises(claude_loop.AgentLaunchError) as raised:
        _turn()
    text = str(raised.value)
    assert text.startswith("Command failed with exit code 1 :: stderr: line 3 | line 4")
    assert text.endswith("| line 14 :: sdk: API Error: 529"), "the last 12 lines, then the CLI's error results"
    assert raised.value.arbor_started is False and isinstance(raised.value.__cause__, RuntimeError)


def test_a_crash_after_the_agent_s_words_says_the_turn_started(monkeypatch):
    def say(options):
        options.stderr("socket closed")

    FakeSDK(monkeypatch, [["editing serve.py", say, RuntimeError("exit 1")]])
    with pytest.raises(claude_loop.AgentLaunchError) as raised:
        _turn()
    assert raised.value.arbor_started is True


def test_a_crash_that_said_nothing_is_raised_as_it_was(monkeypatch):
    boom = ValueError("no such file")
    FakeSDK(monkeypatch, [["half", boom]])
    with pytest.raises(ValueError) as raised:
        _turn()
    assert raised.value is boom and boom.arbor_started is True


def test_the_stderr_trail_is_bounded(monkeypatch):
    """A chatty CLI cannot grow the driver's memory: 200 lines are kept, and the error names the last 12 of those."""

    def chatty(options):
        for n in range(500):
            options.stderr(f"l{n}")

    FakeSDK(monkeypatch, [[chatty, RuntimeError("exit 1")]])
    with pytest.raises(claude_loop.AgentLaunchError) as raised:
        _turn()
    assert str(raised.value).endswith("stderr: " + " | ".join(f"l{n}" for n in range(188, 200)))
