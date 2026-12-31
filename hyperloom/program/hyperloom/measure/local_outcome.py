# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a local test has run so far, and the outcome read off it: its rounds, return code and failure verdict."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from hyperloom.common.benchmark_config import BenchmarkPoint
from hyperloom.common.outside_facts import ROCR_VISIBLE_DEVICES_ENV
from hyperloom.contracts.measurement import PhaseTiming, RoundPhase, SandboxFacts
from hyperloom.measure import log_causes
from hyperloom.measure.accuracy import read_accuracy
from hyperloom.measure.boot_watch import BOOT_CANCEL_REASON, BootGuard
from hyperloom.measure.failures import (
    FailureClassification,
    FailureEvidence,
    StepFailure,
    classify_test_failure,
    decides_test,
)
from hyperloom.measure.phases import PhaseRecorder
from hyperloom.measure.returncodes import HOSTED_INFRA_FAILURE_RC, SERVER_BOOT_TIMEOUT_RC
from hyperloom.measure.round_marks import ROLE_EVAL, ROLE_WARMUP, step_failure
from hyperloom.measure.socket import RoundOutcome, TestCall, TestOutcome
from hyperloom.rounds.grid.grid_base import VariantResult
from hyperloom.rounds.round_folder import RoundFolder, is_round_folder
from hyperloom.rounds.round_stops import RUN_CANCELLED_RETURNCODE, stop_returncode
from hyperloom.sandbox.node import node_name

_BOOT_ONLY_NOTE = "server_lifecycle_boot_only"
#: What the warmup round of a held test carries: that its bench was discarded, with the throughput of that round.
_WARMUP_DISCARDED = "run_grid_warmup_discarded_first"
_WARMUP_TPUT = "warmup_round_tput"


class Ran(NamedTuple):
    """One round a test ran: the index of its point in the call, its role (``round_marks.ROLE_*``), the row ``run_grid``
    gave for it, and whether it ran on a server the test holds across its rounds (``held``) or on one of its own."""

    point: int
    role: str
    result: VariantResult
    held: bool


@dataclass
class Run:
    """What one test has produced so far."""

    call: TestCall
    #: The call's points, read once, by their index in it.
    points: tuple[BenchmarkPoint, ...]
    unset_envs: list[str]
    #: Where the test's phases are stamped: the caller's recorder when the call carries one, else the backend's own.
    phases: PhaseRecorder
    results: list[Ran] = field(default_factory=list)
    stopped_rc: int | None = None
    traceless: bool = False
    error_class: str | None = None
    case_failed: bool = False
    started: float = field(default_factory=time.monotonic)
    notes: list[str] = field(default_factory=list)
    #: The notes of the result, however the test ended: which profiler its server ran under, and why.
    outcome_notes: tuple[str, ...] = ()
    traced_boot: bool = False  # whether the profiler recorded the server's start-up
    #: Ends a round whose server is not ready in time; ``None`` when the caller owns the cancellation.
    boot: BootGuard | None = None

    def add(self, ran: Ran) -> bool:
        """Record one round; say whether the test must go on."""
        self.results.append(ran)
        stop = stop_returncode(ran.result.error_class)
        if stop is not None:
            self.stopped_rc = stop
        return stop is None


def is_failure(result: VariantResult) -> bool:
    return result.status in {"failed", "skipped"}


def test_failed(run: Run) -> bool:
    """Whether a round of the test failed: by its status, or by the return code of a part of it (a benchmark that served
    its whole protocol keeps its status when its evaluation fails, so the evaluation's return code says it)."""
    return any(is_failure(ran.result) or any(r.returncode != 0 for r in _rounds(run, ran)) for ran in run.results)


def settled(run: Run) -> bool:
    """Whether the rounds the test has run name a cause that settles it, so the rounds that are left need not run."""
    return decides_test(_ended(run).verdict)


def stamped_phases(run: Run) -> tuple[PhaseTiming, ...]:
    """The phases stamped so far; a recorder the backend made itself is closed first, a runner's goes on."""
    return run.phases.finish() if run.call.phases is None else run.phases.phases


def _result_returncode(result: VariantResult) -> int:
    if result.returncode is not None:
        return int(result.returncode)
    stop = stop_returncode(result.error_class)
    if stop is not None:
        return stop
    return 1 if is_failure(result) else 0


def _eval_returncode(result: VariantResult) -> int:
    """The accuracy pass's own exit code when its run_dir's report has one, else the round's."""
    workspace = Path(result.workspace or "")
    code = RoundFolder.read(workspace).report.codes.eval if is_round_folder(workspace) else None
    return _result_returncode(result) if code is None else code


def _rounds(run: Run, ran: Ran) -> list[RoundOutcome]:
    """The rounds of the test that one ``run_grid`` round stands for; the first carries the warnings it wrote.

    A warmup says its bench was discarded and what throughput it read. An evaluation is the accuracy round, with no
    scores when it failed. Any other round is a measured one, unless it only booted a server, and also the accuracy
    round of a graded test whose server is not held: that test evaluates in the round that measures.
    """
    point, role, result, held = ran
    workspace = Path(result.workspace) if result.workspace else Path(run.call.output_dir)
    warnings = tuple(result.nonfatal_warnings)
    if role == ROLE_WARMUP:
        if not is_failure(result):
            throughput = result.output_throughput
            read = () if throughput is None else (f"{_WARMUP_TPUT}:{float(throughput):.1f}",)
            warnings = (_WARMUP_DISCARDED, *read, *warnings)
        return [RoundOutcome(point, RoundPhase.WARMUP, workspace, _result_returncode(result), (), warnings)]
    if role == ROLE_EVAL:
        scores = () if is_failure(result) else read_accuracy(workspace)
        return [RoundOutcome(point, RoundPhase.ACCURACY, workspace, _eval_returncode(result), scores, warnings)]
    rounds = []
    if result.note != _BOOT_ONLY_NOTE:
        rounds.append(RoundOutcome(point, RoundPhase.MEASURE, workspace, _result_returncode(result)))
    if run.call.accuracy and not held and not is_failure(result):
        rounds.append(
            RoundOutcome(point, RoundPhase.ACCURACY, workspace, _eval_returncode(result), read_accuracy(workspace))
        )
    if rounds:
        rounds[0] = dataclasses.replace(rounds[0], nonfatal_warnings=warnings)
    return rounds


def _boot_timeout_detail(run: Run, failing: list[VariantResult]) -> str:
    """What the boot guard saw when it ended the test, or ``""`` when it did not: the limit, the time aiter's module builds
    were left out of it, and where the log stopped."""
    if run.boot is None or run.boot.expired_after is None or run.stopped_rc != RUN_CANCELLED_RETURNCODE:
        return ""
    logs = [log_causes.log_tail(result.server_log_path) for result in failing]
    ends = log_causes.last_line(next((text for text in logs if text), ""))
    detail = f"the server was not ready within {run.boot.expired_after:.0f}s"
    if run.boot.building_sec > 0:
        detail += f" plus {run.boot.building_sec:.0f}s of aiter module builds ({run.boot.waited_sec:.0f}s in all)"
    detail += f" of the {run.call.timeout_sec:.0f}s a round may take"
    return f"{detail}; its log ends: {ends}" if ends else detail


@dataclass(frozen=True)
class _Ended:
    """How the rounds a test has run end it: the rounds, the return code and stderr they leave, and the verdict on them."""

    rounds: list[RoundOutcome]
    returncode: int
    stderr: str
    verdict: FailureClassification


def _ended(run: Run) -> _Ended:
    """The end the test has if it stops after the rounds it holds, which is what :func:`outcome` reports when it does."""
    by_result = [(ran.result, _rounds(run, ran)) for ran in run.results]
    rounds = [r for _, of_result in by_result for r in of_result]
    # A benchmark that served its whole protocol keeps its status when its evaluation fails, so a round's own return
    # code, not its status, says whose logs hold the cause.
    failing = [result for result, of_result in by_result if any(r.returncode != 0 for r in of_result)]
    detail = _boot_timeout_detail(run, failing)
    notes = list(run.notes)
    if detail:
        # The guard ended the round by cancelling it; the cancellation is the symptom, the slow boot the failure.
        rounds = [
            dataclasses.replace(r, returncode=SERVER_BOOT_TIMEOUT_RC) if r.returncode == run.stopped_rc else r
            for r in rounds
        ]
        notes.append(f"{BOOT_CANCEL_REASON}: {detail}")
    failed = [r for r in rounds if r.returncode != 0]
    # Rounds that all passed do not make a success of a case that could not run, or of a profile that left no trace.
    clean = HOSTED_INFRA_FAILURE_RC if run.case_failed else int(run.traceless)
    returncode = failed[0].returncode if failed else clean
    stderr = "\n".join([*(ran.result.error for ran in run.results if ran.result.error), *notes])
    evidence = FailureEvidence(
        logs=(stderr, *log_causes.failure_logs(failing)),
        client_logs=tuple(log_causes.client_logs(failing)),
        detail=detail,
        step_failure=_step_failure(failing),
        unrun=_unrun(failing),
        framework_changed=run.call.framework_changed,
        patched_sources=run.call.patched_sources,
        traced_boot=run.traced_boot,
    )
    verdict = classify_test_failure(returncode=returncode, error_class=run.error_class, evidence=evidence)
    return _Ended(rounds, returncode, stderr, verdict)


def _step_failure(failing: list[VariantResult]) -> StepFailure | None:
    """The failed step and detail of the first failed round whose report names one; a round with no run_dir names none."""
    folders = (Path(result.workspace) for result in failing if result.workspace)
    for round_ in (RoundFolder.read(folder) for folder in folders if is_round_folder(folder)):
        if (step := round_.report.failed_step) is not None:
            return step_failure(round_.layout.root, step, round_.report.failure_detail or "")
    return None


def _unrun(failing: list[VariantResult]) -> str:
    """``<error_class>: <error>`` of the first failed round that left neither a workspace nor a server log (it was refused
    before it ran), else ``""``."""
    for result in failing:
        if result.error_class and not result.workspace and not result.server_log_path:
            return f"{result.error_class}: {result.error}" if result.error else result.error_class
    return ""


def _sandbox_facts(call: TestCall) -> SandboxFacts:
    """What this machine can state about itself without asking a device; the rest stays unset, not guessed."""
    node = node_name()
    visible = os.environ.get(ROCR_VISIBLE_DEVICES_ENV, "")
    gpus = tuple(int(part) for part in visible.split(",") if part.strip().isdigit())
    return SandboxFacts(
        sandbox_id=f"local-{node}-{call.task_id}",
        node_name=node,
        gpu_count=len(gpus),
        gpu_ids=gpus,
        same_node=True,
        image_digest=None if call.environment is None else call.environment.base_image_digest,
        backend="local",
    )


def outcome(run: Run) -> TestOutcome:
    """What the test produced: a summary of its ``run_grid`` rounds as stdout, their errors and the test's notes as
    stderr, and the rounds, return code and verdict they end it with."""
    end = _ended(run)
    summary = [
        {"point": p, "name": r.name, "status": r.status, "returncode": r.returncode, "error_class": r.error_class}
        for p, _, r, _ in run.results
    ]
    return TestOutcome(
        returncode=end.returncode,
        stdout=json.dumps(summary),
        stderr=end.stderr,
        rounds=tuple(end.rounds),
        sandbox=_sandbox_facts(run.call),
        request_id=run.call.task_id,
        failure_class=end.verdict.failure_class and end.verdict.failure_class.value,
        failure_reason=end.verdict.failure_reason,
        phases=stamped_phases(run),
        notes=run.outcome_notes,
    )
