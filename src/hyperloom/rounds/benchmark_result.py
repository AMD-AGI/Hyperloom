# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A finished round's measurement and its validity, shared by the round executors."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from hyperloom.common.agentx_workload import find_aiperf_artifact
from hyperloom_common.coerce import to_int
from hyperloom.common.perf_metric import GRADED_INTVTY_P50_CHECKPOINT
from inference_suite.contracts import Report

from .gpu.gpu_metrics import gpu_metrics_from_report
from .round_folder import RoundFolder

log = logging.getLogger(__name__)

_SHAPE_PERCENTILES = ("avg", "p50", "p75", "p90", "p99")
_AIPERF_SUMMARY = "profile_export_aiperf.json"


def _round_gpu_power(report: Report) -> dict[str, Any]:
    """The round's measured-window power and energy: :data:`~hyperloom.rounds.gpu.gpu_power.POWER_FIELDS`, ``gpu_power_by_gpu_w`` and
    ``power_valid``; only the first two without a recording.

    The report's ``power`` section wins whenever the round has one, including one whose energy is invalid: that round
    was sampled and measured nothing trustworthy, and substituting the ``gpu_monitor`` figure would replace
    "unmeasured" with a number from a different window. The ``gpu_monitor`` block is the fallback for the mean on
    rounds no recorder ran on; such a round has no per-card figure and any per-card or total budget treats it as
    unmeasured.
    """
    from .gpu.gpu_power import round_power_fields

    if report.power is not None:
        return round_power_fields(report.power)
    monitored = gpu_metrics_from_report(report.to_document())
    return {"gpu_power_avg_w": monitored.get("avg_power_w"), "gpu_power_by_gpu_w": None}


def extract_benchmark_measurement(run_dir: Path) -> dict[str, Any]:
    """The normalized measurement of the inference_suite round in ``run_dir``, with the measured-window power its
    report's ``power`` section holds.

    Raises ``OSError``, ``ValueError`` for a report or launch off contract (:meth:`RoundFolder.read`).
    """
    folder = RoundFolder.read(run_dir)
    measurement = folder.measurement()
    measurement.update(_round_gpu_power(folder.report))
    if folder.report.agentx is not None:
        _add_agentx_timeline_fields(measurement, run_dir)
    return measurement


def _add_agentx_timeline_fields(measurement: dict[str, Any], workspace: Path) -> None:
    """The checkpoint median and the replayed corpus shape, both read from the aiperf exports under ``workspace``."""
    from .workload.agentx_checkpoint import workspace_checkpoint_p50

    measurement[GRADED_INTVTY_P50_CHECKPOINT] = workspace_checkpoint_p50(workspace)
    if corpus_shape := _measured_corpus_shape(workspace):
        measurement["agentx_corpus_shape"] = corpus_shape


def _measured_corpus_shape(workspace: Path) -> dict[str, Any]:
    """The ISL/OSL percentiles the round replayed, from aiperf's summary export; ``{}`` when there is none that parses
    or it does not carry both."""
    path = find_aiperf_artifact(workspace, _AIPERF_SUMMARY)
    if path is None:
        return {}
    try:
        export = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(export, dict):
        return {}
    shape: dict[str, Any] = {}
    for key, name in (("isl", "input_sequence_length"), ("osl", "output_sequence_length")):
        metric = export.get(name)
        if not isinstance(metric, dict):
            return {}
        shape[key] = {p: int(metric[p]) for p in _SHAPE_PERCENTILES if isinstance(metric.get(p), (int, float))}
    return {**shape, "source": "measured"} if all(shape.values()) else {}


def round_succeeded(measurement: dict[str, Any]) -> bool:
    """Whether a round ran to the verdict its kind accepts.

    A native AgentX round marked diagnostic (a profile) is never a valid measurement: the trace it leaves is what it is
    run for, so the round's own ``round_succeeded`` decides it. Any other round succeeds when it is valid.
    """
    return measurement.get("round_succeeded", measurement.get("valid_measurement")) is True


def served_complete_protocol(result: dict[str, Any]) -> bool:
    """Return whether the run served every request its protocol asked for.

    This is what separates a benchmark that finished from one that stopped
    early, and it is the question a non-zero exit code cannot answer on its
    own. A server that died mid-run leaves fewer completed requests than were
    requested; a wrapper that failed on its way out leaves the full count and a
    measurement taken over the same protocol as a clean round.

    Both counts come from the run's own result artifact, so this answers for
    every caller of :func:`extract_benchmark_measurement` rather than only the
    ones that happen to declare the request count in their own env layer.

    A run that recorded no request count did not get far enough to state its
    protocol, so it cannot be judged complete. Scriptable workloads drive their
    own iteration count and never record one.
    """
    requested = to_int(result.get("requested_requests"))
    if requested is None:
        return False
    completed = to_int(result.get("completed_requests"))
    return completed is not None and completed >= requested


__all__ = [
    "extract_benchmark_measurement",
    "round_succeeded",
    "served_complete_protocol",
]
