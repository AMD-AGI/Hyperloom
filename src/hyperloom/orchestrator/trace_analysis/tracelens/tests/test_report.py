# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The optional TraceLens report: off by default, and its outcome, a missing CLI and a timeout included, recorded in
``status.json``; a report past its budget is ended with every process it started."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hyperloom.orchestrator.trace_analysis.tracelens import report as tl


def _fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = bin_dir / tl.TRACELENS_CLI
    cli.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")


def test_the_report_is_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv(tl.TRACELENS_REPORT_ENV, raising=False)
    assert not tl.report_enabled()
    monkeypatch.setenv(tl.TRACELENS_REPORT_ENV, "on")
    assert tl.report_enabled()


def test_a_missing_cli_is_recorded_as_failed_with_the_fix(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))

    status = json.loads((tl.start_report(tmp_path / "trace.json.gz", None, tmp_path) / tl.STATUS_FILE).read_text())

    assert status["state"] == tl.FAILED and f"{tl.TRACELENS_REPORT_ENV}=1" in status["error"]


def test_a_report_past_its_budget_is_ended_with_its_processes_and_recorded_as_timed_out(tmp_path, monkeypatch) -> None:
    _fake_cli(tmp_path, monkeypatch, f'sleep 30 & echo $! > "{tmp_path}/child"; wait')
    report = tmp_path / tl.REPORT_DIR
    report.mkdir()

    command = tl._command(tmp_path / "trace.json.gz", None, report)
    subprocess.run([sys.executable, "-m", tl.__name__, str(report), "1", *command], timeout=30, check=True)

    assert json.loads((report / tl.STATUS_FILE).read_text())["state"] == tl.TIMED_OUT
    child, stop = int((tmp_path / "child").read_text()), time.monotonic() + 5
    while Path(f"/proc/{child}").exists() and time.monotonic() < stop:
        time.sleep(0.1)
    assert not Path(f"/proc/{child}").exists(), "the report's own child outlived the timeout"
