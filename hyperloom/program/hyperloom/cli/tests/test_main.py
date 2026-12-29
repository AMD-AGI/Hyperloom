# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the unified ``hyperloom <subcommand>`` entry point."""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from hyperloom import host_setup
from hyperloom.cli import main as cli
from hyperloom.cli.options import build_parser
from hyperloom_common.checkout import import_roots

Calls = list[tuple[str, list[str] | argparse.Namespace]]


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    recorded: Calls = []

    def fake_import(name: str) -> types.SimpleNamespace:
        def main(argv: list[str]) -> int:
            recorded.append((name, list(argv)))
            return 0

        def execute(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
            assert parser.prog == "hyperloom"
            recorded.append((name, args))
            return 0

        return types.SimpleNamespace(main=main, execute=execute)

    monkeypatch.setattr(cli, "importlib", types.SimpleNamespace(import_module=fake_import))
    monkeypatch.setattr(host_setup, "sys", types.SimpleNamespace(platform="linux"))
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))  # a session command puts the interpreter first on it
    return recorded


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["setup", "--check-only"], ("hyperloom.host_setup.setup", ["--check-only"])),
        (["check", "/models/x"], ("hyperloom.host_setup.check", ["/models/x"])),
        (["quantize", "--workspace", "w"], ("hyperloom.agents.quantization.cli", ["--workspace", "w"])),
        (["workflow", "status", "flow.json"], ("hyperloom.cli.workflow.command", ["status", "flow.json"])),
    ],
)
def test_forwards_remaining_argv(calls: Calls, argv: list[str], expected: tuple[str, list[str]]) -> None:
    assert cli.main(argv) == 0
    assert calls == [expected]


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--check-only"],
        ["nope"],
        ["optimize", "--model", "m"],
        ["recover", "--session-dir", "s"],
        ["session"],
        ["session", "events", "s"],
    ],
)
def test_unknown_or_missing_subcommand_prints_usage(
    calls: Calls, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv) == 2
    assert calls == []
    assert "usage: hyperloom" in capsys.readouterr().err


def test_help_lists_commands(calls: Calls, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    listed = {line.split()[0] for line in capsys.readouterr().out.splitlines() if line.startswith("  ")}
    assert listed == set("setup check run final-only review inspect enablement conc-sweep quantize workflow".split())


@pytest.mark.parametrize("command", sorted(cli.COMMANDS))
def test_every_command_names_a_module_of_the_tree_that_has_a_main(command: str) -> None:
    """The table names a command's module by a string and imports it when the command is run, so a module that was
    renamed or lost its ``main`` is found by the first user who runs the command, and by nothing before."""
    module, _, _ = cli.COMMANDS[command]

    spec = importlib.util.find_spec(module)

    assert spec is not None and spec.origin is not None, f"{command}: no module {module}"
    source = Path(spec.origin).read_text(encoding="utf-8")
    assert re.search(r"^def main\(", source, re.MULTILINE), f"{command}: {module} has no main"


SESSION = "hyperloom.cli.session"
WORKLOAD = ["--model", "m", "--max-hours", "6"]


def test_run_is_the_session_command_in_this_process_with_this_interpreter_first_on_path(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No console script of this install is on ``PATH``, as in a ``pip install --target`` workspace, whose console
    scripts land in a ``bin`` no ``PATH`` names: what the session starts by name has to resolve beside this
    interpreter."""
    monkeypatch.setenv("PATH", "/opt/elsewhere/bin")

    assert cli.main(["run", *WORKLOAD]) == 0

    assert calls == [(SESSION, build_parser().parse_args(["run", *WORKLOAD]))]
    assert os.environ["PATH"] == f"{Path(sys.executable).parent}{os.pathsep}/opt/elsewhere/bin"


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--resume", "s"],
        ["final-only", "s"],
        ["review", "--session", "s", "approve"],
        ["inspect", "--session-dir", "s", "--replay"],
        ["conc-sweep", "s", "--conc-sweep-concs", "1,2"],
        ["enablement", "--model", "m", "--out", "d"],
    ],
)
def test_the_session_commands_are_handed_over_as_given(calls: Calls, argv: list[str]) -> None:
    assert cli.main(argv) == 0

    assert calls == [(SESSION, build_parser().parse_args(argv))]


def test_python_dash_m_hyperloom_runs_the_dispatcher() -> None:
    roots = import_roots(Path(cli.__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-m", "hyperloom", "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, roots))},
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.startswith("usage: hyperloom <command>")


def test_run_help_names_the_hyperloom_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        cli.main(["run", "--help"])

    assert exited.value.code == 0
    assert capsys.readouterr().out.startswith("usage: hyperloom run ")


@pytest.mark.parametrize(
    ("command", "option"),
    [("setup", "--check-only"), ("check", "model_path"), ("run", "--max-hours"), ("workflow", "status")],
)
def test_command_help_without_linux_runtime(command: str, option: str) -> None:
    """A fresh Python process can read the CLI on a workstation without POSIX host APIs."""
    roots = import_roots(Path(cli.__file__).resolve().parents[1])
    program = """
import os, runpy, sys
for name in ("grp", "pwd", "resource", "fcntl"):
    sys.modules[name] = None
for flag in ("O_DIRECTORY", "O_PATH", "O_NOFOLLOW", "O_CLOEXEC"):
    vars(os).pop(flag, None)
runpy.run_module("hyperloom", run_name="__main__")
"""
    proc = subprocess.run(
        [sys.executable, "-c", program, command, "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, roots))},
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith(f"usage: hyperloom {command} ")
    assert option in proc.stdout


def test_session_syntax_error_precedes_execution(calls: Calls, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        cli.main(["run", "--tp", "not-a-number"])
    assert exited.value.code == 2
    assert "--tp" in capsys.readouterr().err
    assert not calls


@pytest.mark.parametrize("argv", [["setup", "--dry-run"], ["check", "model"], ["run", *WORKLOAD]])
def test_windows_refuses_host_operations(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from hyperloom.host_setup import check, setup

    monkeypatch.setattr(host_setup, "sys", types.SimpleNamespace(platform="win32"))
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **kw: pytest.fail("started the installer"))
    monkeypatch.setattr(check, "_print_torch_visibility", lambda: pytest.fail("probed a GPU"))
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    with pytest.raises(SystemExit) as exited:
        cli.main(argv)
    assert exited.value.code == 2
    assert "requires a Linux host" in capsys.readouterr().err
