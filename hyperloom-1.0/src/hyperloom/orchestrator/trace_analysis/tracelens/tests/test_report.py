# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The optional TraceLens report: off by default, and its outcome, a missing checkout and a timeout included, recorded in
``status.json``; a report past its budget is ended with every process it started."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


from hyperloom.orchestrator.trace_analysis.tracelens import report as tl


def test_the_report_is_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv(tl.TRACELENS_REPORT_ENV, raising=False)
    assert not tl.report_enabled()
    monkeypatch.setenv(tl.TRACELENS_REPORT_ENV, "on")
    assert tl.report_enabled()


def test_a_missing_checkout_is_recorded_as_failed_with_the_fix(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TRACELENS_ROOT", str(tmp_path / "no-checkout"))

    status = json.loads(
        (
            tl.start_report(tl.ReportRequest(tmp_path / "trace.json.gz", None, None), tmp_path, "agent")
            / tl.STATUS_FILE
        ).read_text()
    )

    assert status["state"] == tl.FAILED and f"{tl.TRACELENS_REPORT_ENV}=1" in status["error"]


def test_a_report_past_its_budget_is_ended_with_its_processes_and_recorded_as_timed_out(tmp_path) -> None:
    report = tmp_path / tl.REPORT_DIR
    report.mkdir()

    command = ["/bin/sh", "-c", f'sleep 30 & echo $! > "{tmp_path}/child"; wait']
    subprocess.run([sys.executable, "-m", tl.__name__, str(report), "1", *command], timeout=30, check=True)

    assert json.loads((report / tl.STATUS_FILE).read_text())["state"] == tl.TIMED_OUT
    child, stop = int((tmp_path / "child").read_text()), time.monotonic() + 5
    while Path(f"/proc/{child}").exists() and time.monotonic() < stop:
        time.sleep(0.1)
    assert not Path(f"/proc/{child}").exists(), "the report's own child outlived the timeout"
