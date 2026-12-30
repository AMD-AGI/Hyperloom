# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What one test says of the combo: whether it served, whether it met the accuracy floor, and where its boot stopped.

A test that served is read as the rule gate reads a baseline, and held to the eval score PRELUDE holds a baseline to, or
on AgentX to the request error rate: no GSM8K runs here, so a root that passes can still fail PRELUDE's accuracy test.
For one that did not, the driver classifies the boot itself: no measurement layer writes a boot observation, so the
server log the test landed, or the failure the toolbox reported when it landed none, is observed here and recorded among
the bring-up records.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hyperloom.enablement.bringup import observe_bringup, write_boot_observation
from hyperloom.enablement.bringup.log_reader import read_bringup_log
from hyperloom.enablement.bringup.boot_observation import BootObservation, LadderStage
from hyperloom.common.failure_signature import ACCURACY_BELOW_FLOOR, UNKNOWN, FailureSignature
from hyperloom.common.gain_math import DEFAULT_ENABLEMENT_ACCURACY_FLOOR, accuracy_meets_floor
from hyperloom.common.perf_metric import GRADED_ERROR_RATE
from hyperloom.contracts.measurement import TestResult, Validity
from hyperloom.enablement.verdict import Reading
from hyperloom.rulegate.accuracy import agentx_accuracy_ok
from hyperloom.rulegate.readings import UnreadableResult, agentx_reading, eval_score, unscored_reading
from hyperloom.session.settings import Workload
from hyperloom.toolbox.table_hits import server_logs

PRODUCER = "enablement.gate"
_BELOW_FLOOR = "the server served, and its answers fail the accuracy floor"


@dataclass(frozen=True)
class TestRun:
    """One test of the bench: its result and the directory its output landed in, or why acceptance refused it."""

    __test__ = False

    result: TestResult | None
    directory: Path | None = None
    refusal: str = ""


@dataclass(frozen=True)
class Graded:
    """A test as the gate reads it. ``observation`` is where the combo stopped, ``None`` when it passed or the test
    says nothing of it; ``signature`` classifies that for the next mandate; ``infra`` says the machine, not the combo,
    ended the test; ``refused`` that acceptance took no test of the change; ``directory`` is where a test that ran
    landed its output."""

    served: bool = False
    accuracy_ok: bool = False
    reading: Reading = Reading()
    observation: BootObservation | None = None
    signature: FailureSignature = FailureSignature(kind=UNKNOWN)
    failure: str = ""
    infra: bool = False
    refused: bool = False
    directory: Path | None = None

    @property
    def passed(self) -> bool:
        return self.served and self.accuracy_ok


@dataclass(frozen=True)
class Records:
    """Where the gate records what it observed: ``session`` is redacted out of every excerpt, ``directory`` holds the
    pinned trees and the boot observations."""

    session: Path
    directory: Path


def _reading(result: TestResult, workload: Workload) -> tuple[Reading, bool]:
    """What a served test measured, and whether its accuracy meets the floor; a test without a score does not."""
    if workload.agentx:
        values = agentx_reading(result, workload.metric)
        return Reading(workload.metric, values[workload.metric]), agentx_accuracy_ok(values.get(GRADED_ERROR_RATE))
    throughput = unscored_reading(result, workload.conc).throughput
    try:
        score = eval_score(result)
    except UnreadableResult:
        return Reading(workload.metric, throughput), False
    return Reading(workload.metric, throughput, score), accuracy_meets_floor(score, DEFAULT_ENABLEMENT_ACCURACY_FLOOR)


def _served(result: TestResult, workload: Workload, directory: Path | None) -> Graded:
    try:
        reading, accurate = _reading(result, workload)
    except UnreadableResult as exc:
        return Graded(failure=f"the test succeeded and cannot be read: {exc}", infra=True)
    if accurate:
        return Graded(served=True, accuracy_ok=True, reading=reading, directory=directory)
    observation = BootObservation(
        producer=PRODUCER,
        stage_reached=LadderStage.GENERATES,
        stage_failed=LadderStage.ACCURACY_OK,
        failure_text=_BELOW_FLOOR,
    )
    failure = f"{_BELOW_FLOOR} {DEFAULT_ENABLEMENT_ACCURACY_FLOOR} (accuracy {reading.accuracy})"
    signature = FailureSignature(kind=ACCURACY_BELOW_FLOOR, raw_excerpt=failure)
    return Graded(True, False, reading, observation, signature, failure, directory=directory)


def grade_test(run: TestRun, workload: Workload, records: Records) -> Graded:
    """Read ``run`` for the gate, recording the boot observation of one whose server did not serve. Blocks: it reads
    the server log whole."""
    result = run.result
    if result is None:
        return Graded(failure=f"the toolbox refused the test: {run.refusal}", refused=True)
    if result.validity is Validity.SUCCEEDED:
        return _served(result, workload, run.directory)
    reason = result.failure_reason or result.validity.value
    if result.validity is Validity.MEASUREMENT_FAILED:
        return Graded(failure=reason, infra=True)
    logs = server_logs(run.directory) if run.directory is not None else []
    verdict = observe_bringup(
        server_log=read_bringup_log(logs[-1]).text if logs else "",
        wrapper_stderr=reason,
        session_dir=records.session,
        records=records.directory,
    )
    slot = run.directory if run.directory is not None else records.directory / result.request_id
    write_boot_observation(verdict.observation, records=records.directory, output_dir=slot, attempt=0)
    return Graded(observation=verdict.observation, signature=verdict.signature, failure=reason, directory=run.directory)


__all__ = ["PRODUCER", "Graded", "Records", "TestRun", "grade_test"]
