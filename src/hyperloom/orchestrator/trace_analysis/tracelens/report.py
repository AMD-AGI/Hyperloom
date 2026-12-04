# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An optional TraceLens report beside a trace digest.

With :data:`TRACELENS_REPORT_ENV` true, the rank trace a digest read is also given to the TraceLens analysis this package
keeps (:mod:`.tracelens_analysis`, its no-model ``non-llm`` route, with the digest's graph-capture folder), in the
background, into :data:`REPORT_DIR` beside the digest's files. The report is reference material for a person or a model
reading the digest: nothing decides on it, and the analysis that starts it does not wait for it. It runs the arch
microbenchmark on no card, since the session's benchmark rounds hold them, so its roofline reads the bundled arch spec or
the vendor peaks.

The report runs as ``python -m`` this module in its own session, at the lowest CPU priority since it shares the host with
benchmark rounds. That process alone writes :data:`STATUS_FILE`: ``running`` with its ``pid`` when it starts, then
``succeeded``, ``failed`` or ``timed_out``. A report still running after :data:`TIMEOUT_SEC` is ended with every process it
started. ``assets/install.sh`` clones TraceLens (``TRACELENS_ROOT``) only when :data:`TRACELENS_REPORT_ENV` is true.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from hyperloom.inference_optimizer.session import paths
from hyperloom.orchestrator.trace_analysis.hl_trace.phase_mix import Workload
from hyperloom_common.env import env_flag
from hyperloom_common.gpu_card import board_label, session_card
from hyperloom_common.io import atomic_write_json

TRACELENS_REPORT_ENV = "HYPERLOOM_TRACELENS_REPORT"
TIMEOUT_SEC = 3600
REPORT_DIR = "tracelens"
STATUS_FILE = "status.json"
#: Named, not imported: it imports TraceLens, which only a session with the report on installs.
_ANALYSIS_MODULE = f"{__package__}.tracelens_analysis"
RUNNING, SUCCEEDED, TIMED_OUT, FAILED = "running", "succeeded", "timed_out", "failed"
_LOWEST_PRIORITY = 19


def _write_status(report: Path, state: str, **fields: object) -> None:
    atomic_write_json(report / STATUS_FILE, {"state": state, **fields})


def _command(trace: Path, capture: Path | None, report: Path, platform: str, workload: Workload | None) -> list[str]:
    command = [sys.executable, "-m", _ANALYSIS_MODULE, "--trace-input", str(trace), "--session-id", "report"]
    command += ["--workspace-path", str(report), "--route", "non-llm", "--tracelens-root", str(paths.tracelens_root())]
    command += ["--target-platform", platform, "--arch-gpus", ""]
    command += ["--capture-folder", str(capture)] if capture else []
    if workload is None:
        return command + ["--steady-state-mode", "generic"]
    return command + ["--split-llm-inference", "--split-conc", f"{workload.conc:g}", "--split-osl", f"{workload.osl:g}"]


def _unmet(platform: str) -> str:
    if not paths.tracelens_root().is_dir():
        return f"no TraceLens checkout at {paths.tracelens_root()}: run assets/install.sh with {TRACELENS_REPORT_ENV}=1"
    return "" if platform else "the session published no GPU card, so the report has no target platform"


def report_enabled() -> bool:
    """Whether the operator asked for the TraceLens report (:data:`TRACELENS_REPORT_ENV`)."""
    return env_flag(TRACELENS_REPORT_ENV)


def start_report(trace: Path, capture: Path | None, digest_dir: Path, workload: Workload | None) -> Path:
    """Start the TraceLens report of ``trace`` (its graph captures ``capture``, split for ``workload`` when the digest
    had one) into :data:`REPORT_DIR` under ``digest_dir``, and return that directory."""
    report = digest_dir / REPORT_DIR
    report.mkdir(parents=True, exist_ok=True)
    card = session_card()
    platform = board_label(card.name) if card else ""
    command = _command(trace, capture, report, platform, workload)
    if error := _unmet(platform):
        _write_status(report, FAILED, error=error, command=command)
        return report
    with (report / "tracelens.log").open("ab") as log:
        subprocess.Popen(
            [sys.executable, "-m", __name__, str(report), str(TIMEOUT_SEC), *command],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    return report


def _run(report: Path, timeout: int, command: list[str]) -> None:
    os.nice(_LOWEST_PRIORITY)
    started = time.time()
    _write_status(
        report, RUNNING, pid=os.getpid(), started_unix=round(started, 3), timeout_sec=timeout, command=command
    )
    process = subprocess.Popen(command, start_new_session=True)
    try:
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        _write_status(report, TIMED_OUT, seconds=round(time.time() - started, 1), timeout_sec=timeout, command=command)
        return
    state = SUCCEEDED if returncode == 0 else FAILED
    _write_status(report, state, seconds=round(time.time() - started, 1), returncode=returncode, command=command)


if __name__ == "__main__":
    _run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:])


__all__ = [
    "FAILED",
    "REPORT_DIR",
    "RUNNING",
    "STATUS_FILE",
    "SUCCEEDED",
    "TIMED_OUT",
    "TIMEOUT_SEC",
    "TRACELENS_REPORT_ENV",
    "report_enabled",
    "start_report",
]
