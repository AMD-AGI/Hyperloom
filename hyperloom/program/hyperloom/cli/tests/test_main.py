# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the unified ``hyperloom <subcommand>`` entry point."""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from hyperloom.cli import main as cli
from hyperloom_common.checkout import import_roots


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str]]]:
    recorded: list[tuple[str, list[str]]] = []

    def fake_import(name: str) -> types.SimpleNamespace:
        def main(argv: list[str]) -> int:
            recorded.append((name, list(argv)))
            return 0

        return types.SimpleNamespace(main=main)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))  # a session command puts the interpreter first on it
    return recorded


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["setup", "--check-only"], ("hyperloom.host_setup.setup", ["--check-only"])),
        (["check", "/models/x"], ("hyperloom.host_setup.check", ["/models/x"])),
        (["quantize", "--workspace", "w"], ("hyperloom.agents.quantization.cli", ["--workspace", "w"])),
        (["hosted", "run"], ("hyperloom.hosted.entry", ["run"])),
        (["engine", "status", "--session", "s"], ("hyperloom.cli.engine", ["status", "--session", "s"])),
        (["workflow", "status", "flow.json"], ("hyperloom.workflow.command", ["status", "flow.json"])),
    ],
)
def test_forwards_remaining_argv(
    calls: list[tuple[str, list[str]]], argv: list[str], expected: tuple[str, list[str]]
) -> None:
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
    calls: list[tuple[str, list[str]]], argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv) == 2
    assert calls == []
    assert "usage: hyperloom" in capsys.readouterr().err


def test_help_lists_commands(calls: list[tuple[str, list[str]]], capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    listed = {line.split()[0] for line in capsys.readouterr().out.splitlines() if line.startswith("  ")}
    assert listed == set(
        "setup check run final-only review inspect enablement conc-sweep quantize hosted engine workflow".split()
    )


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


def test_run_is_a_one_branch_run_of_the_session_command_in_this_process_with_this_interpreter_first_on_path(
    calls: list[tuple[str, list[str]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No ``hyperloom-multibranch`` is on ``PATH``, as in a ``pip install --target`` workspace, whose console scripts
    land in a ``bin`` no ``PATH`` names: what the session starts by name has to resolve beside this interpreter."""
    monkeypatch.setenv("PATH", "/opt/elsewhere/bin")

    assert cli.main(["run", *WORKLOAD]) == 0

    assert calls == [(SESSION, ["run", *WORKLOAD, "--max-branches", "1"])]
    assert os.environ["PATH"] == f"{Path(sys.executable).parent}{os.pathsep}/opt/elsewhere/bin"


@pytest.mark.parametrize(
    "argv",
    [
        ["run", *WORKLOAD, "--max-branches", "3"],
        ["run", *WORKLOAD, "--max-branches=3"],
        ["run", *WORKLOAD, "--max-b", "3"],
        ["run", "--resume", "s"],
        ["run", "--res=s"],
        ["final-only", "s"],
        ["review", "--session", "s", "approve"],
        ["inspect", "--session-dir", "s", "--replay"],
        ["conc-sweep", "s", "--conc-sweep-concs", "1,2"],
        ["enablement", "--model", "m", "--out", "d"],
    ],
)
def test_a_run_that_gives_its_branch_count_or_a_session_and_the_other_commands_are_handed_over_as_given(
    calls: list[tuple[str, list[str]]], argv: list[str]
) -> None:
    assert cli.main(argv) == 0

    assert calls == [(SESSION, argv)]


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
