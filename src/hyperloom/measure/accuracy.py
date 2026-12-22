# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The accuracy values of the round that evaluated, from its inference_suite run_dir's ``report.json``.

Only the run_dir of the round that evaluated is read: the evaluation round a graded test runs after its measured bench
on a held server, which is its one evaluation, or else the measured round, which is where a client command that
scores the round itself evaluates.

A scriptable round runs no evaluation: its image-quality gate, judged as the round library judges it, is its score.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.contracts.measurement import AccuracyValue
from hyperloom.rounds.round_folder import RoundFolder, is_round_folder
from inference_suite.contracts import ClientAccuracy, EvalResult, Report, ScriptableResult

__all__ = [
    "QUALITY_GATE_METRIC",
    "QUALITY_GATE_TASK",
    "QUALITY_REFERENCE_FILE",
    "QUALITY_REFERENCE_ID",
    "SCRIPTABLE_QUALITY_LIMITS",
    "accuracy_notes",
    "quality_gate_passed",
    "read_accuracy",
    "scored_accuracy",
]

log = logging.getLogger(__name__)

#: The image-quality limits a scriptable gate is judged by when its script names none (D2: the script writes raw
#: scores). xDiT's own tolerance: optimizations that keep precision pass, gross divergence does not.
SCRIPTABLE_QUALITY_LIMITS: Mapping[str, float] = MappingProxyType(
    {"lpips_max": 0.15, "ssim_min": 0.85, "mse_max": 0.006}
)
_QUALITY_CHECKS = (
    ("lpips", "lpips_max", lambda value, limit: value <= limit),
    ("ssim", "ssim_min", lambda value, limit: value >= limit),
    ("mse", "mse_max", lambda value, limit: value <= limit),
)

_HARNESS = "lm_eval"
#: The task a scriptable round's quality gate is reported under, and the metric of
#: :data:`~hyperloom.common.gain_math.ACCURACY_METRICS` it fills.
QUALITY_GATE_TASK = "quality_gate"
QUALITY_GATE_METRIC = "acc,none"
#: What scored a round whose client command evaluated it: the command, under its own definition, which the session's
#: command line fixes for every test.
_CLIENT_VERSION = "client_command"
#: What judged the gate: the limits a script's raw scores are held to.
_QUALITY_VERSION = "quality_gate=" + ";".join(f"{name}={value:g}" for name, value in SCRIPTABLE_QUALITY_LIMITS.items())
#: Where a test that establishes a scriptable session's quality reference leaves it, below the test's output.
QUALITY_REFERENCE_FILE = PurePosixPath("quality_ref/reference.png")
#: The id the quality reference is attached to every test that compares with it under.
QUALITY_REFERENCE_ID = "quality_ref"


def quality_gate_passed(quality_gate: Mapping[str, Any] | None) -> bool:
    """Whether a scriptable round's image-quality gate passed, failing closed on a missing gate, one that judged no
    score, and one that skipped its comparison for any reason but establishing the reference."""
    if not isinstance(quality_gate, Mapping) or not quality_gate:
        return False
    if quality_gate.get("skipped"):
        # The baseline establishing the reference has nothing to compare against yet.
        return str(quality_gate.get("reason") or "") == "reference_established"
    if "passed" in quality_gate:
        return bool(quality_gate["passed"])
    evaluated = 0
    for metric_key, limit_key, ok in _QUALITY_CHECKS:
        value = quality_gate.get(metric_key)
        limit = quality_gate.get(limit_key, SCRIPTABLE_QUALITY_LIMITS[limit_key])
        if isinstance(value, (int, float)) and isinstance(limit, (int, float)):
            evaluated += 1
            if not ok(float(value), float(limit)):
                return False
    return evaluated > 0


def _report_values(result: EvalResult) -> tuple[AccuracyValue, ...]:
    version = f"{_HARNESS}={result.definition.lm_eval_version}"
    if result.task_version:
        version += f";{result.task}={result.task_version}"
    return tuple(
        AccuracyValue(result.task, key, result.scores[key], version) for key in ACCURACY_METRICS if key in result.scores
    )


def _quality_values(result: ScriptableResult) -> tuple[AccuracyValue, ...]:
    gate = result.result.get("quality_gate")
    passed = quality_gate_passed(gate if isinstance(gate, dict) else None)
    return (AccuracyValue(QUALITY_GATE_TASK, QUALITY_GATE_METRIC, 1.0 if passed else 0.0, _QUALITY_VERSION),)


def _client_values(result: ClientAccuracy) -> tuple[AccuracyValue, ...]:
    if result.score is None or result.metric not in ACCURACY_METRICS:
        return ()
    return (AccuracyValue(result.task, result.metric, result.score, _CLIENT_VERSION),)


def _unread_metric(result: ClientAccuracy) -> str:
    return (
        f"the client command scored {result.task} under the metric {result.metric!r}, which the accuracy gate does not"
        f" read: it reads {', '.join(ACCURACY_METRICS)}"
    )


def _report(directory: Path) -> Report | None:
    if not is_round_folder(Path(directory)):
        return None
    try:
        return RoundFolder.read(Path(directory)).report
    except (OSError, ValueError):
        return None


def read_accuracy(directory: Path) -> tuple[AccuracyValue, ...]:
    """The scores the run_dir's report holds: the evaluation's, a client command's own, or a scriptable round's quality
    gate; none for a directory that is no run_dir, a round whose report is unreadable, or one that did none of them."""
    return _values(_report(directory))


def accuracy_notes(directory: Path) -> tuple[str, ...]:
    """What the round says of a score in the run_dir's report that :func:`read_accuracy` leaves out: a client command's
    score under a metric the accuracy gate does not read, named with the ones it does."""
    return _notes(_report(directory))


def scored_accuracy(directory: Path) -> tuple[tuple[AccuracyValue, ...], tuple[str, ...]]:
    """:func:`read_accuracy` and :func:`accuracy_notes` from one read of the run_dir's report, each note logged once
    as a WARNING."""
    report = _report(directory)
    notes = _notes(report)
    for note in notes:
        log.warning("%s", note)
    return _values(report), notes


def _values(report: Report | None) -> tuple[AccuracyValue, ...]:
    if report is None:
        return ()
    if report.scriptable is not None:
        return _quality_values(report.scriptable)
    if report.client_accuracy is not None:
        return _client_values(report.client_accuracy)
    return () if report.eval is None else _report_values(report.eval)


def _notes(report: Report | None) -> tuple[str, ...]:
    scored = None if report is None else report.client_accuracy
    if scored is None or scored.score is None or scored.metric in ACCURACY_METRICS:
        return ()
    return (_unread_metric(scored),)
