# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the unified ``hyperloom <subcommand>`` entry point."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from hyperloom import cli


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str]]]:
    recorded: list[tuple[str, list[str]]] = []

    def fake_import(name: str) -> types.SimpleNamespace:
        def main(argv: list[str]) -> int:
            recorded.append((name, list(argv)))
            return 0

        return types.SimpleNamespace(main=main)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    return recorded


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["setup", "--check-only"], ("hyperloom.host_setup.setup", ["--check-only"])),
        (["check", "/models/x"], ("hyperloom.host_setup.check", ["/models/x"])),
        (["quantize", "--workspace", "w"], ("hyperloom.agents.quantization.cli", ["--workspace", "w"])),
        (["hosted", "run"], ("hyperloom.hosted.entry", ["run"])),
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
    assert listed == set("setup check run final-only review inspect enablement conc-sweep quantize hosted".split())


@pytest.fixture
def handed(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str], str]]:
    """Stands in for ``os.execv``: each hand-over and the ``PATH`` it would run with.  No ``hyperloom-multibranch`` is
    on ``PATH``, as in a ``pip install --target`` workspace, whose console scripts land in a ``bin`` no ``PATH`` names."""
    handovers: list[tuple[str, list[str], str]] = []
    monkeypatch.setenv("PATH", "/opt/elsewhere/bin")
    monkeypatch.setattr(os, "execv", lambda file, argv: handovers.append((file, list(argv), os.environ["PATH"])))
    return handovers


MODULE = [sys.executable, "-m", "hyperloom_multibranch"]
WORKLOAD = ["--model", "m", "--max-hours", "6"]


def test_run_replaces_the_process_with_a_one_branch_run_of_the_multibranch_package_on_this_interpreter(
    handed: list[tuple[str, list[str], str]],
) -> None:
    assert cli.main(["run", *WORKLOAD]) == 0

    one_branch = [*MODULE, "run", *WORKLOAD, "--max-branches", "1"]
    assert handed == [(sys.executable, one_branch, f"{Path(sys.executable).parent}{os.pathsep}/opt/elsewhere/bin")]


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
    handed: list[tuple[str, list[str], str]], argv: list[str]
) -> None:
    assert cli.main(argv) == 0

    assert [handover[1] for handover in handed] == [[*MODULE, *argv]]


def test_python_dash_m_hyperloom_runs_the_dispatcher() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "hyperloom", "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).resolve().parents[1])},
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.startswith("usage: hyperloom <command>")
