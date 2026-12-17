# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The command surface: the six console scripts, the command table, and the answer of a command 2.0 does not have."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the same parser, under the name it had before 3.11
    import tomli as tomllib

import pytest

from hyperloom import cli
from hyperloom.frontdoor import not_carried

ROOT = Path(__file__).resolve().parent.parent
ONE_X_SCRIPTS = (
    "hyperloom",
    "hyperloom-multibranch",
    "kernelforge",
    "hyperloom-kb",
    "hyperloom-kb-serve",
    "hyperloom-kb-collect",
)


def _scripts() -> dict[str, str]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]


def test_the_six_console_scripts_of_1x_are_declared_and_each_names_a_function():
    scripts = _scripts()
    assert tuple(scripts) == ONE_X_SCRIPTS
    for script, target in scripts.items():
        module, _, name = target.partition(":")
        if script == "kernelforge":
            pytest.importorskip("click", reason="kernelforge's command needs the forge extra")
        assert callable(getattr(importlib.import_module(module), name)), target


def test_the_script_with_no_code_in_the_tree_answers_in_one_line_and_exits_2(capsys):
    module, _, name = _scripts()["hyperloom-multibranch"].partition(":")
    assert getattr(importlib.import_module(module), name)(["anything", "--at-all"]) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.count("\n") == 1
    assert "`hyperloom-multibranch`" in out.err and not_carried.ONE_X in out.err and "yet" not in out.err


def test_the_four_carried_scripts_are_1x_s_own_entry_points():
    scripts = _scripts()
    assert {name: scripts[name] for name in ONE_X_SCRIPTS[2:]} == {
        "kernelforge": "kernelforge.cli:main",
        "hyperloom-kb": "hyperloom_kb.cli:main",
        "hyperloom-kb-serve": "hyperloom_kb.http_service:main",
        "hyperloom-kb-collect": "hyperloom_kb.collect.cli:main",
    }
    one_x = tomllib.loads((ROOT / "hyperloom-1.0" / "pyproject.toml").read_text())["project"]["scripts"]
    assert all(one_x[name] == scripts[name] for name in ONE_X_SCRIPTS[2:])


def test_help_lists_the_commands_and_exits_0(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    for command in ("optimize", "check", "setup", "session"):
        assert f"\n  {command}" in out


def test_no_command_and_an_unknown_command_print_the_usage_and_exit_2(capsys):
    for argv in ([], ["no-such-command"], ["session", "no-such-command"]):
        assert cli.main(argv) == 2
        out = capsys.readouterr()
        assert out.out == "" and out.err.startswith("usage: hyperloom <command>")


@pytest.mark.parametrize("command", ["final-only", "review", "hosted", "multi-node"])
def test_a_command_2_0_leaves_out_says_so_and_exits_2(command, capsys):
    assert cli.main([command, "--session-dir", "/x"]) == 2
    err = capsys.readouterr().err
    assert err == not_carried.line(f"hyperloom {command}") + "\n"
    assert "yet" not in err


@pytest.mark.parametrize(
    "command,one_x",
    [
        ("run", "hyperloom-multibranch run"),
        ("final-only", "hyperloom-multibranch final-only"),
        ("review", "hyperloom-multibranch review"),
        ("hosted", None),
        ("multi-node", None),
    ],
)
def test_the_answer_gives_1_x_s_own_name_for_a_command_it_has_under_another(command, one_x, capsys):
    """The answer sends a user to the 1.x install. In Hyperloom 1.x a run of several branches, its last step and
    its review are commands of ``hyperloom-multibranch``: a line that did not say so would leave the user looking
    for the command under the name that was typed. ``hosted`` is ``hyperloom``'s in 1.x, and its line names no
    other command."""
    assert cli.main([command]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and not_carried.ONE_X in err
    if one_x is None:
        assert "hyperloom-multibranch" not in err and "Hyperloom 1.x does:" in err
    else:
        assert f"Hyperloom 1.x has it as `{one_x}`" in err and "Hyperloom 1.x does:" not in err


def test_every_other_name_is_for_a_command_the_table_answers_for_and_the_usage_gives_it():
    """A name for a command 2.0 has built, or never answered for, would be a line nobody is given."""
    answered = {f"hyperloom {command}" for command in (*cli._LATER, *cli._NOT_CARRIED)}
    assert set(not_carried.IN_ONE_X) <= answered
    assert all(one_x.startswith("hyperloom-multibranch ") for one_x in not_carried.IN_ONE_X.values())
    left_out = cli._usage().split("Commands of Hyperloom 1.x that 2.0 does not have: ")[1]
    assert left_out == (
        "final-only (1.x: hyperloom-multibranch final-only), review (1.x: hyperloom-multibranch review), hosted, "
        "multi-node, session backfill."
    )


def test_conc_sweep_is_a_command_of_2_0_and_takes_a_session(tmp_path, capsys):
    """In 1.x the command swept a session of several branches. In 2.0 it sweeps a finished campaign's session."""
    assert "conc-sweep" in cli._usage().split("Commands of Hyperloom 1.x")[0]
    assert cli.main(["conc-sweep", str(tmp_path / "nothing")]) == 2
    assert "no Hyperloom 2.0 session" in capsys.readouterr().err
    with pytest.raises(SystemExit) as shown:
        cli.main(["conc-sweep", "--help"])
    assert shown.value.code == 0 and "75 handed over" in capsys.readouterr().out


def test_quantize_is_a_command_of_2_0_with_1_x_s_flags(tmp_path, monkeypatch, capsys):
    """Hyperloom 1.x's quantizer, carried: the same flags, and a JSON summary whose status sets the exit code."""
    assert "quantize" in cli._usage().split("Commands of Hyperloom 1.x")[0]
    with pytest.raises(SystemExit) as shown:
        cli.main(["quantize", "--help"])
    out = capsys.readouterr().out
    assert shown.value.code == 0 and "usage: hyperloom quantize" in out
    for flag in (
        "--prompt",
        "--workspace",
        "--quark-root",
        "--interactive",
        "--acceptable-eval-gap",
        "--max-requantize-attempts",
        "--verbose",
    ):
        assert flag in out
    # With no Quark checkout named, no agent is started: the summary says failed, and the exit code is 1.
    monkeypatch.delenv("QUARK_ROOT", raising=False)
    assert cli.main(["quantize", "--prompt", "fp8", "--workspace", str(tmp_path / "w")]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "failed" and summary["quantized_model_dir"] is None
    assert summary["assessment"]["final"] == "quark_root_missing"
    with pytest.raises(SystemExit) as refused:
        cli.main(["quantize", "--workspace", str(tmp_path / "w")])
    assert refused.value.code == 2


def test_run_is_a_command_2_0_will_have_and_says_not_yet(capsys):
    """Several branches of work at once come to 2.0 as a flow of the workflow: until then the command says
    "yet", names 1.x, and stands among the commands in the usage."""
    assert cli.main(["run", "--session-dir", "/x"]) == 2
    err = capsys.readouterr().err
    assert err == not_carried.line("hyperloom run", yet=True) + "\n" and " yet;" in err
    assert "`hyperloom-multibranch run`" in err, "1.x's own name for it"
    usage = cli._usage()
    assert "  run         " in usage.split("Commands of Hyperloom 1.x")[0] and "(not in 2.0 yet)" in usage
    assert "run" not in cli._NOT_CARRIED


def test_a_command_2_0_will_carry_says_not_yet_and_exits_2(monkeypatch, capsys):
    """The answer of any command in that state."""
    monkeypatch.setitem(cli._LATER, "later", "A command that is not built")
    assert cli.main(["later", "--yes"]) == 2
    err = capsys.readouterr().err
    assert " yet;" in err and not_carried.ONE_X in err
    assert "(not in 2.0 yet)" in cli._usage()


def test_check_setup_and_recover_are_commands_of_2_0(capsys):
    """Each runs its module: its own --help, exit 0."""
    for command in ("check", "setup", "recover"):
        with pytest.raises(SystemExit) as exit_:
            cli.main([command, "--help"])
        assert exit_.value.code == 0
        assert f"usage: hyperloom {command}" in capsys.readouterr().out


def test_a_session_command_2_0_leaves_out_says_so_and_exits_2(capsys):
    """Hyperloom 1.x has four commands under ``session``. 2.0 has three of them, and the fourth answers by its
    name, as a command 2.0 leaves out does."""
    assert list(cli._SESSION_COMMANDS) == ["breakdown", "state", "events"]
    assert cli._SESSION_NOT_CARRIED == ("backfill",)
    assert cli.main(["session", "backfill", "--session-dir", "/x"]) == 2
    err = capsys.readouterr().err
    assert err == not_carried.line("hyperloom session backfill") + "\n"
    assert "yet" not in err and "Hyperloom 1.x does:" in err


def test_session_without_a_command_is_the_usage(capsys):
    assert cli.main(["session"]) == 2
    assert capsys.readouterr().err.startswith("usage:")


def test_the_version_is_2(capsys):
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("hyperloom 2.")


def test_python_m_hyperloom_is_the_command():
    done = subprocess.run(
        [sys.executable, "-m", "hyperloom", "hosted"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 2
    assert done.stderr.strip() == not_carried.line("hyperloom hosted")
