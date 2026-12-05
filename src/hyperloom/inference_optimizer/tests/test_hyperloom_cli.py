# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the unified ``hyperloom <subcommand>`` entry point."""

from __future__ import annotations

import importlib
import os
import shutil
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
        (["setup", "--check-only"], ("hyperloom.inference_optimizer.setup", ["--check-only"])),
        (["check", "/models/x"], ("hyperloom.inference_optimizer.tools.preflight_optimizer", ["/models/x"])),
        (["optimize", "--model", "m"], ("hyperloom.inference_optimizer.cli", ["optimize", "--model", "m"])),
        (["recover", "--session-dir", "s"], ("hyperloom.inference_optimizer.cli", ["recover", "--session-dir", "s"])),
        (["run", "--resume", "s"], ("hyperloom.multibranch_entry", ["run", "--resume", "s"])),
        (["final-only", "s"], ("hyperloom.multibranch_entry", ["final-only", "s"])),
        (["quantize", "--workspace", "w"], ("hyperloom.agents.quantization.cli", ["--workspace", "w"])),
        (["multi-node", "verify"], ("hyperloom.inference_optimizer.multi_node.cli", ["verify"])),
        (["hosted", "run"], ("hyperloom.hosted.entry", ["run"])),
        (
            ["session", "breakdown", "--session-dir", "s"],
            ("hyperloom.inference_optimizer.tools.dump_session_breakdown", ["--session-dir", "s"]),
        ),
        (
            ["session", "backfill", "--session-dir", "s"],
            ("hyperloom.inference_optimizer.tools.backfill_langfuse", ["--session-dir", "s"]),
        ),
        (["session", "events", "s"], ("hyperloom.inference_optimizer.tools.event_counts", ["s"])),
        (["session", "state", "s"], ("hyperloom.inference_optimizer.tools.read_optimizer_state", ["s"])),
    ],
)
def test_forwards_remaining_argv(
    calls: list[tuple[str, list[str]]], argv: list[str], expected: tuple[str, list[str]]
) -> None:
    assert cli.main(argv) == 0
    assert calls == [expected]


@pytest.mark.parametrize("argv", [[], ["--check-only"], ["nope"], ["session"], ["session", "nope"]])
def test_unknown_or_missing_subcommand_prints_usage(
    calls: list[tuple[str, list[str]]], argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv) == 2
    assert calls == []
    assert "usage: hyperloom" in capsys.readouterr().err


def test_help_lists_commands(calls: list[tuple[str, list[str]]], capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    for name in (
        *("setup", "check", "optimize", "run", "final-only", "recover"),
        *("quantize", "session", "multi-node", "hosted"),
    ):
        assert f"  {name}" in out


@pytest.fixture
def handed(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str], str]]:
    """Stands in for ``os.execvp`` with every command installed: each hand-over and the ``PATH`` it would run with."""
    handovers: list[tuple[str, list[str], str]] = []
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(os, "execvp", lambda file, argv: handovers.append((file, list(argv), os.environ["PATH"])))
    return handovers


@pytest.mark.parametrize("argv", [["run", "--model", "m"], ["final-only", "s"]])
def test_run_and_final_only_replace_the_process_with_the_multibranch_command_of_this_interpreter(
    handed: list[tuple[str, list[str], str]], argv: list[str]
) -> None:
    command = "hyperloom-multibranch-solo"

    assert cli.main(argv) == 0

    assert handed == [(command, [command, *argv], f"{Path(sys.executable).parent}{os.pathsep}/usr/bin")]


def test_run_without_the_multibranch_command_exits_two_naming_it(
    handed: list[tuple[str, list[str], str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)

    assert cli.main(["run", "--model", "m"]) == 2

    assert capsys.readouterr().err == "hyperloom: the hyperloom-multibranch-solo command is not installed\n"
    assert handed == []


def test_run_whose_multibranch_command_cannot_start_exits_two_saying_why(
    handed: list[tuple[str, list[str], str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(file: str, argv: list[str]) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "execvp", refuse)

    assert cli.main(["run", "--model", "m"]) == 2

    assert capsys.readouterr().err == "hyperloom: could not start hyperloom-multibranch-solo: Permission denied\n"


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


def test_inference_optimizer_cli_package_is_not_runnable_with_dash_m() -> None:
    src = Path(cli.__file__).resolve().parents[1]
    cli_pkg = src / "hyperloom" / "inference_optimizer" / "cli"
    assert not (cli_pkg / "__main__.py").is_file()
    proc = subprocess.run(
        [sys.executable, "-m", "hyperloom.inference_optimizer.cli", "--help"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(src)},
        check=False,
    )
    assert proc.returncode != 0
    assert "__main__" in proc.stderr.lower()
