# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The accuracy values of the round that evaluated, from its inference_suite run_dir's ``report.json``.

Only the run_dir of the round that evaluated is read: the evaluation round a graded test runs after its measured bench
on a held server, which is its one evaluation, or else the measured round.

A scriptable round runs no evaluation; its correctness is the image-quality gate its script wrote against the session's
quality reference, judged as the main flow judges it (``quality_gate_passed``) and reported as a pass (1) or a failure
(0) of :data:`QUALITY_GATE_METRIC`. The test that establishes the reference leaves the image at
:data:`QUALITY_REFERENCE_FILE` below its output, and every later test ships it as the attachment
:data:`QUALITY_REFERENCE_ID`.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.contracts.measurement import AccuracyValue
from hyperloom.orchestrator.actions.executors import (
    SCRIPTABLE_QUALITY_LIMITS,
    RoundFolder,
    is_round_folder,
    quality_gate_passed,
)
from inference_suite.contracts import EvalResult, ScriptableResult

__all__ = [
    "QUALITY_GATE_METRIC",
    "QUALITY_GATE_TASK",
    "QUALITY_REFERENCE_FILE",
    "QUALITY_REFERENCE_ID",
    "RESULT_METRICS",
    "read_accuracy",
]

#: The lm-eval metric keys that are accuracy scores, in the order they are reported; the same tuple the rule gate
#: picks a score from, so the toolbox never reports a metric it would not read.
RESULT_METRICS = ACCURACY_METRICS
_HARNESS = "lm_eval"
#: The task a scriptable round's quality gate is reported under, and the metric of :data:`RESULT_METRICS` it fills.
QUALITY_GATE_TASK = "quality_gate"
QUALITY_GATE_METRIC = "acc,none"
#: What judged the gate: the limits a script's raw scores are held to.
_QUALITY_VERSION = "quality_gate=" + ";".join(f"{name}={value:g}" for name, value in SCRIPTABLE_QUALITY_LIMITS.items())
#: Where a test that establishes a scriptable session's quality reference leaves it, below the test's output.
QUALITY_REFERENCE_FILE = PurePosixPath("quality_ref/reference.png")
#: The id the quality reference is attached to every test that compares with it under.
QUALITY_REFERENCE_ID = "quality_ref"


def _report_values(result: EvalResult) -> tuple[AccuracyValue, ...]:
    version = f"{_HARNESS}={result.definition.lm_eval_version}"
    if result.task_version:
        version += f";{result.task}={result.task_version}"
    return tuple(
        AccuracyValue(result.task, key, result.scores[key], version) for key in RESULT_METRICS if key in result.scores
    )


def _quality_values(result: ScriptableResult) -> tuple[AccuracyValue, ...]:
    gate = result.result.get("quality_gate")
    passed = quality_gate_passed(gate if isinstance(gate, dict) else None, require=True)
    return (AccuracyValue(QUALITY_GATE_TASK, QUALITY_GATE_METRIC, 1.0 if passed else 0.0, _QUALITY_VERSION),)


def read_accuracy(directory: Path) -> tuple[AccuracyValue, ...]:
    """The scores the run_dir's report holds: the evaluation's, or a scriptable round's quality gate; none for a
    directory that is no run_dir, a round whose report is unreadable, or one that did neither."""
    if not is_round_folder(Path(directory)):
        return ()
    try:
        report = RoundFolder.read(Path(directory)).report
    except (OSError, ValueError):
        return ()
    if report.scriptable is not None:
        return _quality_values(report.scriptable)
    return () if report.eval is None else _report_values(report.eval)
