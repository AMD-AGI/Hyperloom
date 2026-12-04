# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An optional TraceLens report beside a trace digest.

With :data:`TRACELENS_REPORT_ENV` true, the rank trace a digest read is also given to the TraceLens analysis this package
keeps (:mod:`.tracelens_analysis`, with the digest's graph-capture folder), in the background, into :data:`REPORT_DIR`
beside the digest's files. Its route is the caller's: the single-branch analysis takes :data:`ROUTE_ENV`, ``agent``
unless set (TraceLens's skill under the session's model, which writes ``analysis.md``, the prior GEAK's profiler reads),
and the multi-branch ``trace`` tool takes ``non-llm``. Nothing in Hyperloom decides on the report, and the analysis that
starts it does not wait for it. It runs the arch microbenchmark on no card, since the session's benchmark rounds hold
them, so its roofline reads the bundled arch spec or the vendor peaks.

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
from dataclasses import dataclass
from pathlib import Path

from hyperloom.inference_optimizer.session import paths
from hyperloom.inference_optimizer.trace.trajectory_trace import inherited_scope_fields
from hyperloom.orchestrator.trace_analysis.hl_trace.phase_mix import Workload
from hyperloom_common.env import env_flag
from hyperloom_common.gpu_card import board_label, session_card
from hyperloom_common.io import atomic_write_json

from .analysis_route import AnalysisRoute

TRACELENS_REPORT_ENV = "HYPERLOOM_TRACELENS_REPORT"
#: The single-branch report's route; unset is ``agent``.
ROUTE_ENV = "HYPERLOOM_TRACE_ANALYSIS_ROUTE"
TIMEOUT_SEC = 3600
REPORT_DIR = "tracelens"
STATUS_FILE = "status.json"
#: Named, not imported: it imports TraceLens, which only a session with the report on installs.
_ANALYSIS_MODULE = f"{__package__}.tracelens_analysis"
RUNNING, SUCCEEDED, TIMED_OUT, FAILED = "running", "succeeded", "timed_out", "failed"
_LOWEST_PRIORITY = 19


@dataclass(frozen=True)
class ReportRequest:
    """What one report reads: the rank trace and graph captures the digest read, the workload it split them for, and the
    session's framework and model, which the ``agent`` route tells TraceLens's skill."""

    trace: Path
    capture: Path | None
    workload: Workload | None
    framework: str = ""
    model_name: str = ""


def _write_status(report: Path, state: str, **fields: object) -> None:
    atomic_write_json(report / STATUS_FILE, {"state": state, **fields})


def _command(request: ReportRequest, report: Path, platform: str, route: str) -> list[str]:
    command = [sys.executable, "-m", _ANALYSIS_MODULE, "--trace-input", str(request.trace), "--session-id", "report"]
    command += ["--workspace-path", str(report), "--route", route, "--tracelens-root", str(paths.tracelens_root())]
    command += ["--target-platform", platform, "--arch-gpus", ""]
    # The agent route books its model requests onto this session's trajectory ledger.
    for key, value in inherited_scope_fields().items():
        command += [f"--trajectory-{key.replace('_', '-')}", str(value)]
    for flag, value in (("--framework", request.framework), ("--model-name", request.model_name)):
        command += [flag, value] if value else []
    command += ["--capture-folder", str(request.capture)] if request.capture else []
    workload = request.workload
    if workload is None:
        return command + ["--steady-state-mode", "generic"]
    return command + ["--split-llm-inference", "--split-conc", f"{workload.conc:g}", "--split-osl", f"{workload.osl:g}"]


def _unmet(platform: str, route: str) -> str:
    if route not in {r.value for r in AnalysisRoute}:
        # An unknown route is not taken as ``agent``: that could turn a no-model request into a paid model session.
        return f"{ROUTE_ENV}={route!r} names no route: {', '.join(r.value for r in AnalysisRoute)}"
    if not paths.tracelens_root().is_dir():
        return f"no TraceLens checkout at {paths.tracelens_root()}: run assets/install.sh with {TRACELENS_REPORT_ENV}=1"
    return "" if platform else "the session published no GPU card, so the report has no target platform"


def session_route() -> str:
    """The single-branch report's route: :data:`ROUTE_ENV`, ``agent`` when unset."""
    return os.environ.get(ROUTE_ENV, "").strip().lower() or AnalysisRoute.AGENT.value


def report_enabled() -> bool:
    """Whether the operator asked for the TraceLens report (:data:`TRACELENS_REPORT_ENV`)."""
    return env_flag(TRACELENS_REPORT_ENV)


def start_report(request: ReportRequest, digest_dir: Path, route: str) -> Path:
    """Start the TraceLens report of ``request`` on ``route`` into :data:`REPORT_DIR` under ``digest_dir``, and return
    that directory."""
    report = digest_dir / REPORT_DIR
    report.mkdir(parents=True, exist_ok=True)
    card = session_card()
    platform = board_label(card.name) if card else ""
    command = _command(request, report, platform, route)
    if error := _unmet(platform, route):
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
    "ROUTE_ENV",
    "REPORT_DIR",
    "RUNNING",
    "STATUS_FILE",
    "SUCCEEDED",
    "TIMED_OUT",
    "TIMEOUT_SEC",
    "TRACELENS_REPORT_ENV",
    "ReportRequest",
    "report_enabled",
    "session_route",
    "start_report",
]
