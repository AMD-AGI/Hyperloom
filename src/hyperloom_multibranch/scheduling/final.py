# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FINAL: which commit the session hands on, the integration head or the best single branch's head.

The candidates are the integration head and the specialist head with the highest recorded value, whatever stopped
its branch, unless that head carries the recipe the integration head already carries, which a merge of its work
leaves behind. Each is validated through the toolbox as a session measurement: a cold-start reproduction at the
workload's conc, which the rule gate measures against the commit's own recorded value and holds to the accuracy gate,
one ``SWEEP`` test over the workload's
:attr:`~hyperloom_multibranch.scheduling.settings.Workload.final_sweep_concs` around it, read per conc from its rounds,
and every case of the session's regression set run on the commit itself, whether it builds on the case's fix or not:
a case that reproduces there but not on the root disqualifies it, and the candidates that carry the fewest of the
root's defects are the ones ranked. The sweep leaves the conc itself to the reproduction, so one measurement of the
operating point that decides ranks the candidates, gives each its gain over the baseline and is what the choice's
reason states.
The session's root, the integration head of a session that merged nothing, is the reference every recorded value was
measured against, so a cold start of it is not held to the tolerance or the rule's speed gates: one that measures
slower than its baseline is noise in the reference, not a defect of the commit. Every other refusal still holds it
back, as dropped or failed requests do. Every check records its reproduction's gain over the root's PRELUDE baseline,
what that reproduction measured against the commit's record, what refused it and, for the root, the speed refusals it
was not held to; a FINAL that chooses nothing names each candidate's reason. FINAL waits for every validation test it
started, past its reserve and the session's deadline if need be.
Under an AgentX objective that guards decode speed, every candidate but the root is also held to the root itself: the
rule gate holds each commit's decode speed within the guard band of its parent only, so a chain of commits each inside
it can end further below the root. A candidate whose reproduction measured each user's P50 decode speed more than
:data:`MB_DECODE_SPEED_FLOOR_PCT` below the root's PRELUDE baseline, or did not report it, is not eligible.
A candidate whose sweep points fall more than :data:`MB_SWEEP_DEGRADATION_PCT` below the other candidate's at the same
conc is passed over while the other one does not degrade in turn. A sweep that fails does not void the candidate: it
is compared at the operating point that decides alone, and the choice's reason says so. An AgentX workload defines no
other operating point, so its candidates are not swept, and the choice's reason says so.

After CLOSE, :class:`ConcSweep` sweeps the root and the commit FINAL chose over the concurrencies the InferenceX arm
of the session's frozen base publishes, or the operator's ``--conc-sweep-concs`` for a base no InferenceX arm gave,
with the workload's CONC among them. It runs only when that commit is not the root and its reproduction gained over
the baseline. Both arms are submitted at once, so they run side by side where the session runs two tests at once. An
AgentX point is a test of its own, booted cold as every AgentX level is; an InferenceX arm is one sweep test over all
its points, on one server whose attempt timeout scales with them (:meth:`SweepPlan.test_points`), or, for a prompt
dataset, on a server per point, which the executor scales the attempt timeout by. The report
(``MB-reports/conc_sweep_summary.json``) is rewritten after every test, and carried each time as ``conc_sweep_summary``
in ``MB-reports/session_breakdown.json``; a later run measures only the points not yet measured. These tests are
session measurements with no accuracy and no checks.
"""

from __future__ import annotations

import asyncio
import logging
import statistics
import time
from collections import defaultdict
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from hyperloom.common.gain_math import conc_pair_comparison, gain_pct
from hyperloom.common.perf_metric import DECODE_SPEED_P50, decode_speed_of
from hyperloom.contracts.measurement import Purpose, TestKind, TestResult, Validity
from hyperloom.orchestrator.conc_sweep.plot import ConcCurveOptions
from hyperloom.measure.pins import ImagePinError, active_image
from hyperloom.orchestrator.conc_sweep.points import SCHEMA_VERSION, SweepPoints, ladder, launches_missing, sweep_points
from hyperloom.orchestrator.conc_sweep.report import (
    SETTLED,
    keep_measured_summary,
    read_summary,
    run_facts,
    take_earlier_summary,
    write_curve,
    write_report,
)
from hyperloom_common.jsonio import read_json_strict
from hyperloom_multibranch.contracts.gate import NotMeasured
from hyperloom_multibranch.contracts.blackboard import INTEGRATION_BRANCH, Blackboard
from hyperloom_multibranch.contracts.blackboard.records import BaselineRecord, BranchProgress
from hyperloom_multibranch.contracts.repo import ExperimentRepo
from hyperloom_multibranch.contracts.toolbox import RequestRejected, TestWithdrawn
from hyperloom_multibranch.blackboard.changes import same_recipe
from hyperloom_multibranch.blackboard.codec import decode
from hyperloom_multibranch.blackboard.knowledge.breakdown import FILENAME as BREAKDOWN_FILENAME
from hyperloom_multibranch.scheduling.budget import FinalWork
from hyperloom_multibranch.scheduling.explore import integration_row
from hyperloom_multibranch.scheduling.integrator import defects_beyond_gain
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.requests import SessionChecks, SessionTests, integration_test_request, together
from hyperloom_multibranch.scheduling.settings import RunSettings, Workload

if TYPE_CHECKING:
    from inference_suite.contracts import BaseLaunch

logger = logging.getLogger(__name__)

#: How far below the other candidate a non-primary sweep point may fall before the candidate is passed over.
MB_SWEEP_DEGRADATION_PCT = 5.0

#: How far below its commit's recorded value a cold start may measure and still reproduce it. The record is the best of
#: the measurements that won the commit, so a cold start of the same recipe lands a little under it, often past the
#: gain bar.
MB_REPRODUCTION_TOLERANCE_PCT = 5.0
#: The refusal of a cold start that measured more than :data:`MB_REPRODUCTION_TOLERANCE_PCT` below its record.
BELOW_REPRODUCTION_TOLERANCE = "below_reproduction_tolerance"

#: How far below the root's PRELUDE baseline a candidate's reproduction may measure each user's P50 decode speed
#: (:data:`~hyperloom.common.perf_metric.DECODE_SPEED_P50`) and still be eligible, under an AgentX objective that guards
#: decode speed. A bound on the whole chain of commits from the root, fixed here: the guard band
#: (``HYPERLOOM_PERF_NOISE_PCT``) holds each commit against its parent and does not move it. The same distance a cold
#: start may fall below its own record, as the root's baseline is a cold start too.
MB_DECODE_SPEED_FLOOR_PCT = MB_REPRODUCTION_TOLERANCE_PCT
#: The refusal of a reproduction whose decode speed measured more than :data:`MB_DECODE_SPEED_FLOOR_PCT` below the
#: root's baseline, or reported none.
DECODE_SPEED_BELOW_ROOT = "decode_speed_below_root"

MEASURE_PHASE = "measure"
PRIMARY_POINT_ONLY = "measured at the primary operating point alone: the workload defines no conc sweep"

NONE_PASSED = "no candidate passed the final validation"

INTEGRATION_LABEL = "integration"
BEST_BRANCH_LABEL = "best_branch"


def sweep_curve(result: TestResult, metric: str) -> dict[int, float]:
    """The mean of ``metric`` over a sweep's measure rounds at each conc; a conc it measured nothing at is left out."""

    values: defaultdict[int, list[float]] = defaultdict(list)
    for row in result.rounds:
        if row.phase == MEASURE_PHASE and row.concurrency is not None and metric in row.metrics:
            values[row.concurrency].append(row.metrics[metric])
    return {conc: statistics.fmean(measured) for conc, measured in values.items()}


@dataclass(frozen=True)
class FinalCandidate:
    """A commit FINAL validates; ``recorded_value`` is its recorded value of the primary metric, if it has one, and
    ``root`` says it is the session's root."""

    label: str
    branch: str
    commit: str
    recorded_value: float | None
    root: bool = False


@dataclass(frozen=True)
class FinalCandidates:
    """The candidates and ``baseline_value``, the root's PRELUDE baseline of the primary metric, which each gain is
    over; ``baseline_values`` is that baseline of every metric it records, which the decode speed check reads."""

    integration: FinalCandidate
    best_branch: FinalCandidate | None
    baseline_value: float
    baseline_values: Mapping[str, float] = field(default_factory=dict)

    @property
    def each(self) -> tuple[FinalCandidate, ...]:
        return (self.integration,) if self.best_branch is None else (self.integration, self.best_branch)


def _branch_candidate(row: BranchProgress, integration_head: str, metric: str) -> FinalCandidate | None:
    if row.branch == INTEGRATION_BRANCH or not row.commits:
        return None
    value = row.head_value.get(metric)
    if value is None or row.head_commit == integration_head:
        return None
    return FinalCandidate(BEST_BRANCH_LABEL, row.branch, row.head_commit, value)


async def choose_candidates(
    progress: Sequence[BranchProgress],
    integration: BranchProgress,
    metric: str,
    repo: ExperimentRepo,
    baseline: BaselineRecord,
) -> FinalCandidates:
    """The head of ``integration`` and the specialist head with the highest recorded ``metric`` over every branch the
    blackboard knows, against the session's PRELUDE ``baseline``; its root commit is the integration head still when
    nothing merged.

    A branch with no commit offers no single-branch candidate, and neither does one whose head carries the recipe the
    integration head already carries: a merge writes the branch's work as a new commit, so the two differ by commit
    and are one recipe, which FINAL would otherwise validate twice. The next branch down then stands for the session's
    single-branch work instead.
    """

    head, root = integration.head_commit, baseline.root_commit
    offered = [_branch_candidate(row, head, metric) for row in progress]
    ranked = sorted((row for row in offered if row is not None), key=lambda candidate: -candidate.recorded_value)
    candidate = FinalCandidate(
        INTEGRATION_LABEL, INTEGRATION_BRANCH, head, integration.head_value.get(metric), head == root
    )
    best = await _best_of_its_own(ranked, head, repo)
    return FinalCandidates(candidate, best, baseline.values[metric], baseline.values)


async def session_candidates(blackboard: Blackboard, repo: ExperimentRepo, metric: str) -> FinalCandidates:
    """:func:`choose_candidates` over every branch ``blackboard`` holds progress of, against the session's root."""

    progress = await blackboard.progress()
    integration = integration_row(progress)
    if integration is None:
        raise RuntimeError("the blackboard has no integration branch after PRELUDE recorded its root")
    return await choose_candidates(progress, integration, metric, repo, await blackboard.baseline())


async def _best_of_its_own(
    ranked: Sequence[FinalCandidate], integration_head: str, repo: ExperimentRepo
) -> FinalCandidate | None:
    """The first of ``ranked`` whose commit is not the integration head's recipe over again."""

    if not ranked:
        return None
    head = await repo.read_recipe(integration_head)
    for candidate in ranked:
        if not same_recipe(await repo.read_recipe(candidate.commit), head):
            return candidate
    return None


@dataclass(frozen=True)
class CandidateCheck:
    """What validating one candidate found.

    ``curve`` is the primary metric per conc: the reproduction's at the primary conc, which ranks the candidate, and the
    sweep's at the concs it measured; ``degraded_concs`` are the sweep points that fell below the other candidate's.
    ``regression_cases`` is how many regression cases ran on the commit, none when the session registered none, and
    ``carried`` names those that reproduced on it and on the root alike, the root's defects it still carries. ``note``
    says what the choice's reason should carry about a sweep that failed, which leaves the candidate compared at the
    primary conc alone.
    ``gain_pct`` is its reproduction's gain over the root's PRELUDE baseline and ``reproduction_pct`` how far that
    reproduction measured from the commit's record, each ``None`` when none was judged; ``refused_by`` is what kept the
    reproduction from holding, and ``waived`` the speed refusals a root's reproduction was not held to.
    ``decode_speed_pct`` is how far its reproduction's P50 decode speed measured from the root's PRELUDE baseline,
    ``None`` when the check did not apply or the reproduction reported none, and ``below_root`` holds
    :data:`DECODE_SPEED_BELOW_ROOT` when that kept it from being eligible.
    ``cache_states_differ`` is its reproduction judgement's (:attr:`~..contracts.judgement.Judgement.cache_states_differ`).
    """

    candidate: FinalCandidate
    curve: Mapping[int, float] = field(default_factory=dict)
    accuracy_passed: bool = False
    reproduced: bool = False
    regression_passed: bool = False
    regression_cases: int = 0
    carried: tuple[str, ...] = ()
    degraded_concs: tuple[int, ...] = ()
    error: str = ""
    note: str = ""
    gain_pct: float | None = None
    reproduction_pct: float | None = None
    refused_by: tuple[str, ...] = ()
    waived: tuple[str, ...] = ()
    cache_states_differ: tuple[str, ...] = ()
    decode_speed_pct: float | None = None
    below_root: tuple[str, ...] = ()

    @property
    def eligible(self) -> bool:
        passed = self.accuracy_passed and self.reproduced and self.regression_passed
        return passed and not self.below_root and not self.error

    @property
    def refusal(self) -> str:
        """Why the candidate is not eligible; empty when it is."""

        if self.error:
            return self.error
        reasons = []
        if not self.reproduced:
            gain = "not judged" if self.reproduction_pct is None else f"{self.reproduction_pct:.1f}% against its record"
            refused = f", refused by {', '.join(self.refused_by)}" if self.refused_by else ""
            reasons.append(f"not reproduced ({gain}{refused})")
        if not self.accuracy_passed:
            reasons.append("accuracy failed")
        if not self.regression_passed:
            reasons.append("the regression set failed")
        if self.below_root:
            speed = "none reported" if self.decode_speed_pct is None else f"{self.decode_speed_pct:.1f}%"
            reasons.append(f"{', '.join(self.below_root)} ({speed} against the root's decode speed)")
        return ", ".join(reasons)


@dataclass(frozen=True)
class FinalChoice:
    """The pick among ``checks``, made on ``metric`` at ``primary_conc`` with sweep points held to
    ``degradation_pct``; the session breakdown records it as how the final commit was chosen."""

    chosen: FinalCandidate | None
    checks: tuple[CandidateCheck, ...]
    reason: str
    metric: str
    primary_conc: int
    degradation_pct: float = MB_SWEEP_DEGRADATION_PCT


def _degraded(mine: Mapping[int, float], other: Mapping[int, float], primary_conc: int) -> set[int]:
    floor = 1.0 - MB_SWEEP_DEGRADATION_PCT / 100.0
    return {conc for conc, value in mine.items() if conc != primary_conc and value < other.get(conc, 0.0) * floor}


def _with_degradation(checks: tuple[CandidateCheck, ...], conc: int) -> tuple[CandidateCheck, ...]:
    curves = {check.candidate.label: check.curve for check in checks if check.eligible}

    def marked(check: CandidateCheck) -> CandidateCheck:
        if not check.eligible:
            return check
        mine = curves[check.candidate.label]
        found = set().union(
            *(_degraded(mine, curve, conc) for label, curve in curves.items() if label != check.candidate.label)
        )
        return replace(check, degraded_concs=tuple(sorted(found)))

    return tuple(marked(check) for check in checks)


def _carried(reason: str, eligible: list[CandidateCheck], chosen: CandidateCheck, fewest: int) -> str:
    """``reason`` after the candidates passed over for carrying more of the root's defects, and before those the
    chosen one still carries."""

    over = [check for check in eligible if len(check.carried) > fewest]
    if over:
        said = "; ".join(
            f"{check.candidate.label} carries more of the root's defects ({', '.join(check.carried)})" for check in over
        )
        reason = f"{said}; among the rest, {reason}"
    if chosen.carried:
        reason = f"{reason}; {chosen.candidate.label} still carries the root's defects {', '.join(chosen.carried)}"
    return reason


def pick_final(checks: tuple[CandidateCheck, ...], metric: str, conc: int) -> FinalChoice:
    """The eligible candidate with the higher ``metric`` at ``conc``, unless only it degrades elsewhere in the sweep,
    among those that carry the fewest of the root's defects."""

    eligible = [check for check in checks if check.eligible]
    fewest = min((len(check.carried) for check in eligible), default=0)
    staying = {
        check.candidate.label: check
        for check in _with_degradation(tuple(check for check in eligible if len(check.carried) == fewest), conc)
    }
    marked = tuple(staying.get(check.candidate.label, check) for check in checks)
    ranked = sorted(staying.values(), key=lambda check: -check.curve[conc])
    if not ranked:
        refusals = "; ".join(f"{check.candidate.label} {check.refusal}" for check in marked)
        reason = f"{NONE_PASSED}: {refusals}" if refusals else NONE_PASSED
        return FinalChoice(None, marked, reason, metric, conc)
    chosen = next((check for check in ranked if not check.degraded_concs), ranked[0])
    values = ", ".join(f"{check.candidate.label} {check.curve[conc]:.2f}" for check in ranked)
    if chosen is not ranked[0]:
        top = ranked[0]
        reason = (
            f"{top.candidate.label} is higher at conc {conc} ({values}) but falls more than "
            f"{MB_SWEEP_DEGRADATION_PCT}% below at conc {list(top.degraded_concs)}"
        )
    elif chosen.degraded_concs:
        reason = (
            f"every candidate degrades somewhere in the sweep; the higher {metric} at conc {conc} decides ({values})"
        )
    else:
        reason = f"the higher {metric} at conc {conc} ({values})"
    reason = _carried(reason, eligible, chosen, fewest)
    notes = "; ".join(check.note for check in marked if check.note)
    return FinalChoice(chosen.candidate, marked, f"{reason}; {notes}" if notes else reason, metric, conc)


@dataclass(frozen=True)
class _Reproduction:
    """A cold start of a candidate: ``reproduced`` when it measures within :data:`MB_REPRODUCTION_TOLERANCE_PCT` of the
    commit's own recorded value and nothing but the missing gain refused it (not dropped requests, a broken guard, a
    pair that did not measure the same work), and ``accuracy_passed`` when it clears the accuracy gate. The root's
    reproduction is not held to the tolerance or the rule's speed gates; ``waived`` names those that refused it.
    ``refused_by`` is what kept it from holding and ``reproduction_pct`` how far it measured from the record.

    ``value`` is what it measured of the primary metric at the operating point that decides, which the candidate is
    ranked on, and ``recorded_value`` every axis the judgement recorded of it. ``cache_states_differ`` is the
    judgement's flag, kept for the candidate's check.
    """

    reproduced: bool
    accuracy_passed: bool
    value: float
    reproduction_pct: float
    refused_by: tuple[str, ...]
    waived: tuple[str, ...]
    cache_states_differ: tuple[str, ...] = ()
    recorded_value: Mapping[str, float] = field(default_factory=dict)


def _decode_speed_against_root(
    recorded: Mapping[str, float], baseline: Mapping[str, float]
) -> tuple[float | None, tuple[str, ...]]:
    """How far ``recorded``'s P50 decode speed measured from the root's ``baseline``, and :data:`DECODE_SPEED_BELOW_ROOT`
    when it fell more than :data:`MB_DECODE_SPEED_FLOOR_PCT` below it or ``recorded`` reports none.

    A baseline written before the axis existed has it derived from its ``tpot_p50_ms``; one without either checks
    nothing. A P50 interactivity baseline the rule gate writes now always has it, as it writes none without it.
    """

    root = baseline.get(DECODE_SPEED_P50, decode_speed_of(baseline))
    if root is None or root <= 0:
        return None, ()
    pct = gain_pct(recorded.get(DECODE_SPEED_P50), root)
    below = pct is None or pct < -MB_DECODE_SPEED_FLOOR_PCT
    return pct, (DECODE_SPEED_BELOW_ROOT,) if below else ()


class FinalSelector:
    """Validates the candidates through the toolbox, the rule gate and the regression set, ``parallel`` tests at
    once."""

    def __init__(self, checks: SessionChecks, workload: Workload, parallel: int) -> None:
        self._tests = checks.tests
        self._gate = checks.gate
        self._regression = checks.regression
        self._workload = workload
        self._metric = workload.metric
        self._parallel = parallel
        self._decode_speed_checked = workload.inferencex is None and any(
            guard.metric == DECODE_SPEED_P50 for guard in workload.agentx_objective.guards
        )

    async def select(self, candidates: FinalCandidates) -> FinalChoice:
        """Validate every candidate concurrently and pick one, however long the validation runs: no clock bounds it,
        the toolbox's per-test timeout bounds a test that hangs, and only a cancel cuts it short."""

        checks = await asyncio.gather(*(self._validated(candidate, candidates) for candidate in candidates.each))
        choice = pick_final(tuple(checks), self._metric, self._workload.conc)
        if not self._workload.final_sweep_concs:
            return replace(choice, reason=f"{choice.reason}; {PRIMARY_POINT_ONLY}")
        return choice

    async def planned_work(self, candidates: FinalCandidates, test_seconds: float) -> FinalWork:
        """What :meth:`select` would run to validate ``candidates``, ``parallel`` tests at once, one attempt of
        each, given ``test_seconds``, one test at the primary conc: for each candidate its reproduction and its sweep,
        if any, a test per conc of :attr:`~hyperloom_multibranch.scheduling.settings.Workload.final_sweep_concs`, and
        the regression runs still to make
        (:meth:`~hyperloom_multibranch.contracts.gate.RegressionCheck.final_case_seconds`), a run of another session's
        case as long as one test."""

        sweep = len(self._workload.final_sweep_concs) * test_seconds
        tests = [test_seconds, sweep] * len(candidates.each)
        commits = tuple(each.commit for each in candidates.each)
        tests.extend(await self._regression.final_case_seconds(commits, test_seconds))
        return FinalWork(sum(tests), max(tests), test_seconds, self._parallel)

    async def _validated(self, candidate: FinalCandidate, candidates: FinalCandidates) -> CandidateCheck:
        try:
            return await self._check(candidate, candidates)
        except TestWithdrawn as exc:
            return CandidateCheck(candidate, error=f"a validation test was withdrawn: {exc}")
        except RequestRejected as exc:
            return CandidateCheck(candidate, error=f"the toolbox refused a validation test: {exc}")
        except NotMeasured as exc:
            return CandidateCheck(candidate, error=f"the gate had nothing to judge: {exc}")

    async def _check(self, candidate: FinalCandidate, candidates: FinalCandidates) -> CandidateCheck:
        sweep = asyncio.ensure_future(self._sweep(candidate.commit))
        repro = asyncio.ensure_future(self._reproduction(candidate))
        regression = asyncio.ensure_future(self._regression.check_every_case(candidate.commit))
        await together(sweep, repro, regression)
        swept, reproduction, regressed = sweep.result(), repro.result(), regression.result()
        measured: Mapping[int, float] = {}
        note = ""
        if swept is not None:
            if swept.validity is Validity.SUCCEEDED:
                measured = sweep_curve(swept, self._metric)
            else:
                ended = f"{swept.validity.value} ({swept.failure_reason or 'no reason given'})"
                note = f"the sweep of {candidate.label} ended {ended}, so it is compared at the primary conc alone"
        decode_speed_pct, below_root = None, ()
        if self._decode_speed_checked and not candidate.root:
            decode_speed_pct, below_root = _decode_speed_against_root(
                reproduction.recorded_value, candidates.baseline_values
            )
        return CandidateCheck(
            candidate,
            {**measured, self._workload.conc: reproduction.value},
            reproduction.accuracy_passed,
            reproduction.reproduced,
            regressed.passed,
            regression_cases=regressed.cases,
            carried=regressed.carried,
            gain_pct=gain_pct(reproduction.value, candidates.baseline_value),
            reproduction_pct=reproduction.reproduction_pct,
            refused_by=reproduction.refused_by,
            waived=reproduction.waived,
            cache_states_differ=reproduction.cache_states_differ,
            note=note,
            decode_speed_pct=decode_speed_pct,
            below_root=below_root,
        )

    async def _sweep(self, commit: str) -> TestResult | None:
        concs = self._workload.final_sweep_concs
        if not concs:
            return None
        return await self._tests.result(
            integration_test_request(TestKind.SWEEP, Purpose.FINAL, commit, concurrency=concs)
        )

    async def _reproduction(self, candidate: FinalCandidate) -> _Reproduction:
        request = integration_test_request(TestKind.TEST, Purpose.FINAL, candidate.commit)
        return await self._tests.judged(request, partial(self._judge_reproduction, candidate.root))

    async def _judge_reproduction(self, root: bool, request_id: str) -> _Reproduction:
        judgement = await self._gate.compare(request_id)
        accuracy = await self._gate.accuracy_passes(request_id)
        below = judgement.gain_pct < -MB_REPRODUCTION_TOLERANCE_PCT
        tolerance = (BELOW_REPRODUCTION_TOLERANCE,) if below else ()
        defects = defects_beyond_gain(judgement)
        refused_by: tuple[str, ...] = (*tolerance, *defects)
        waived: tuple[str, ...] = ()
        if root:
            speed = await self._gate.speed_gates()
            waived = (*tolerance, *(reason for reason in judgement.refused_by if reason in speed))
            refused_by = tuple(reason for reason in defects if reason not in speed)
        recorded = judgement.recorded_value
        differ = judgement.cache_states_differ
        return _Reproduction(
            not refused_by, accuracy, recorded[self._metric], judgement.gain_pct, refused_by, waived, differ, recorded
        )


BASELINE, OPTIMIZED = "baseline", "optimized"
NO_OPTIMIZATION = "no_optimization"
NO_SWEEP_POINTS = "no_sweep_points"
SKIPPED_BUDGET = "skipped_budget"
_SUCCEEDED = "succeeded"


@dataclass(frozen=True)
class SweepPlan:
    """The commit FINAL chose and the points both arms run. ``groups`` partitions the points by the source launch they
    are seeded with, ascending; empty when every point launches alike."""

    chosen: str
    points: SweepPoints
    groups: tuple[tuple[int, ...], ...] = ()

    def launch_groups(self) -> tuple[tuple[int, ...], ...]:
        return self.groups or (self.points.concs,)

    def test_points(self, workload: Workload) -> int:
        """How many points one test of the sweep measures on one server: one in an AgentX test, a launch group's in an
        InferenceX one. A prompt dataset's test counts one here: its points each boot a server of their own, and the
        executor lengthens it by its points (``BenchmarkPoint.sends_prompt_dataset``)."""
        held = workload.inferencex is not None and not workload.inferencex.dataset
        return max(map(len, self.launch_groups())) if held else 1


class FrozenBaseUnusable(ValueError):
    """The closed session's frozen base no longer loads; a sweep started again would meet the same file."""


def sweep_plan(layout: SessionLayout, settings: RunSettings) -> SweepPlan | str:
    """What the sweep of the closed session in ``layout`` measures, or why it measures nothing."""
    document = read_json_strict(layout.report, require_dict=True)
    choice = None if document["final"] is None else decode(FinalChoice, document["final"])
    chosen = None if choice is None else choice.chosen
    if chosen is None or chosen.root:
        return NO_OPTIMIZATION
    check = next(check for check in choice.checks if check.candidate == chosen)
    if not (check.gain_pct or 0.0) > 0:
        return NO_OPTIMIZATION
    from hyperloom.orchestrator.state.base_launch import BaseLaunchMismatch, frozen_base
    from inference_suite.contracts import BaseLaunchError

    try:
        frozen = frozen_base(layout.toolbox)
    except (BaseLaunchMismatch, BaseLaunchError) as exc:
        raise FrozenBaseUnusable(f"the session's frozen base cannot be read: {exc}") from exc
    workload = settings.workload
    base = None if frozen is None else frozen.launch
    if (missing := launches_missing(base)) is not None:
        return missing
    points = sweep_points(base, workload.conc, settings.conc_sweep_concs)
    if points is None:
        return NO_SWEEP_POINTS
    if frozen is None:
        return SweepPlan(chosen.commit, points)
    return _seeded_plan(chosen.commit, points, frozen.launch)


def _seeded_plan(chosen: str, points: SweepPoints, base: BaseLaunch) -> SweepPlan:
    """``points`` grouped by the source launch each is seeded with."""
    from hyperloom.orchestrator.state.base_launch import server_base_at

    by_launch: dict[tuple[str, tuple[tuple[str, str], ...]], list[int]] = {}
    for conc in points.concs:
        seed = server_base_at(base, conc)
        by_launch.setdefault((seed.args, tuple(sorted(seed.env.items()))), []).append(conc)
    groups = tuple(tuple(group) for group in by_launch.values()) if len(by_launch) > 1 else ()
    return SweepPlan(chosen, points, groups)


def sweep_tests_at_once(settings: RunSettings) -> int:
    """How many of the sweep's tests run at once: ``--conc-sweep-parallel``, within ``--max-parallel-tests``."""
    return min(settings.conc_sweep_parallel, settings.caps.max_parallel_tests)


def sweep_unfinished(layout: SessionLayout, settings: RunSettings) -> bool:
    """Whether the session in ``layout`` closed after a FINAL that chose, asked for a conc sweep, and that sweep has
    not run its course; a session that ended before FINAL chose is finished first."""
    if not (settings.conc_sweep and layout.report.is_file()):
        return False
    if not (read_json_strict(layout.report, require_dict=True).get("final") or {}).get("chosen"):
        return False
    summary = read_summary(layout.reports)
    return summary is None or summary["status"] not in SETTLED


def _header(layout: SessionLayout, workload: Workload) -> dict[str, Any]:
    shape = workload.inferencex
    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": layout.session_id,
        "benchmark_mode": "agentx" if shape is None else "synthetic",
        "framework": workload.framework,
        "precision": workload.precision,
        "gpu_type": workload.gpu_type,
        "gpu_count": workload.tp,
        "isl": None if shape is None else shape.isl,
        "osl": None if shape is None else shape.osl,
        "tp": workload.tp,
        "ep": workload.ep,
        **run_facts(layout.toolbox),
        "run_image": _run_image(),
    }


def _run_image() -> str | None:
    """The image the measurement pins name, which the sweep's tests run; ``None`` where they are not set."""
    try:
        image = active_image()
    except ImagePinError:
        return None
    return f"{image.ref}@{image.digest}"


def _write(layout: SessionLayout, payload: dict[str, Any]) -> None:
    """Write the report into ``MB-reports/`` and carry it in the session breakdown beside it."""
    write_report(payload, layout.reports, breakdown=layout.reports / BREAKDOWN_FILENAME)


def write_skipped(layout: SessionLayout, workload: Workload, reason: str) -> dict[str, Any]:
    """The report of a sweep that measured nothing, written where a sweep's report goes."""
    payload = {
        **_header(layout, workload),
        "status": "skipped",
        "skip_reason": reason,
        "baseline": {"points": []},
        "optimized": {"points": []},
        "summary": {},
    }
    keep_measured_summary(layout.reports)
    _write(layout, payload)
    logger.info("conc_sweep: skipped (%s)", reason)
    return payload


def points_of(arm: str, concs: Sequence[int], result: TestResult) -> list[dict[str, Any]]:
    """One report row per concurrency of ``concs``: the mean of every metric over the test's measure rounds there."""
    measured: defaultdict[int, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in result.rounds:
        if row.phase == MEASURE_PHASE and row.concurrency in concs:
            for key, value in row.metrics.items():
                measured[row.concurrency][key].append(value)
    rows = []
    for conc in concs:
        metrics = {key: statistics.fmean(values) for key, values in measured[conc].items()}
        ok = result.validity is Validity.SUCCEEDED and bool(metrics)
        error = None if ok else result.failure_reason or "the test measured nothing at this concurrency"
        status = _SUCCEEDED if ok else "failed"
        rows.append({"arm": arm, "conc": conc, "status": status, "request_id": result.request_id, "error": error})
        rows[-1].update(metrics)
    return rows


@dataclass
class ConcSweep:
    """One sweep's inputs and the points both arms have measured so far, by arm and concurrency."""

    plan: SweepPlan
    root: str
    layout: SessionLayout
    workload: Workload
    tests: SessionTests
    parallel: int
    per_point_sec: float
    deadline_unix: float | None = None
    estimated_sec: float = 0.0
    started_at: float = field(default_factory=time.time)
    measured: dict[str, dict[int, dict[str, Any]]] = field(default_factory=lambda: {BASELINE: {}, OPTIMIZED: {}})
    cancel_reason: str = ""

    def pending(self, arm: str) -> list[int]:
        done = self.measured[arm]
        order = ladder(self.plan.points.concs, self.workload.conc)
        return [conc for conc in order if done.get(conc, {}).get("status") != _SUCCEEDED]

    async def run(self, stop: Awaitable[int]) -> dict[str, Any]:
        """Run both arms' tests, ``parallel`` at a time, until they end or ``stop`` returns a signal, which takes their
        tests back."""
        self._resume()
        tests = self._tests()
        points = sum(len(concs) for _, _, concs in tests)
        self.estimated_sec = self.per_point_sec * points / max(1, min(self.parallel, len(tests)))
        self._log_plan()
        slots = asyncio.Semaphore(self.parallel)
        arms = asyncio.gather(*(self._test(arm, commit, concs, slots) for arm, commit, concs in tests))
        stopped = asyncio.ensure_future(stop)
        await asyncio.wait({arms, stopped}, return_when=asyncio.FIRST_COMPLETED)
        if stopped.done():
            self.cancel_reason = f"signal {stopped.result()}"
            await self.tests.withdraw_integration(self.cancel_reason)
            await arms
        else:
            stopped.cancel()
        payload = self.payload(final=True)
        _write(self.layout, payload)
        shape = self.workload.inferencex
        options = ConcCurveOptions(
            self.workload.model_basename,
            self.workload.gpu_type,
            self.workload.tp,
            0 if shape is None else shape.isl,
            0 if shape is None else shape.osl,
        )
        write_curve(payload, self.layout.reports, options)
        logger.info(
            "conc_sweep: done status=%s successful_pairs=%s", payload["status"], payload["summary"]["successful_pairs"]
        )
        return payload

    def _tests(self) -> list[tuple[str, str, tuple[int, ...]]]:
        """The tests left to run as ``(arm, commit, concs)``: one per AgentX point, the two arms' interleaved in ladder
        order so a concurrency's pair runs together; for an InferenceX workload one per arm and launch group, whose
        points share a server, the group holding the session's CONC first."""
        arms = ((BASELINE, self.root), (OPTIMIZED, self.plan.chosen))
        order = ladder(self.plan.points.concs, self.workload.conc)
        if self.workload.inferencex is not None:
            groups = sorted(self.plan.launch_groups(), key=lambda group: min(map(order.index, group)))
            return [
                (arm, commit, concs)
                for group in groups
                for arm, commit in arms
                if (concs := tuple(conc for conc in group if conc in self.pending(arm)))
            ]
        return [(arm, commit, (conc,)) for conc in order for arm, commit in arms if conc in self.pending(arm)]

    async def _test(self, arm: str, commit: str, concs: tuple[int, ...], slots: asyncio.Semaphore) -> None:
        async with slots:
            if self.cancel_reason:
                return
            concs = tuple(ladder(concs, self.workload.conc))
            fit = self._points_that_fit(len(concs))
            if fit < len(concs):
                self._record([{"arm": arm, "conc": conc, "status": SKIPPED_BUDGET} for conc in concs[fit:]])
                logger.warning(
                    "conc_sweep: arm=%s concs %s skipped: they would end past the deadline", arm, concs[fit:]
                )
                concs = concs[:fit]
            if not concs:
                return
            request = integration_test_request(TestKind.SWEEP, Purpose.HEALTH, commit, concurrency=concs)
            try:
                result = await self.tests.result(request)
            except TestWithdrawn:
                return
            except RequestRejected as exc:
                self._record([{"arm": arm, "conc": conc, "status": "failed", "error": str(exc)} for conc in concs])
                return
            self._record(points_of(arm, concs, result))

    def _points_that_fit(self, wanted: int) -> int:
        """How many of ``wanted`` points, each priced at the session's longest root test, end before the deadline."""
        if self.deadline_unix is None or self.per_point_sec <= 0:
            return wanted
        return max(0, min(wanted, int((self.deadline_unix - time.time()) // self.per_point_sec)))

    def _record(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            self.measured[row["arm"]][row["conc"]] = row
        _write(self.layout, self.payload())

    def _resume(self) -> None:
        """Keep the points an earlier run of the same sweep measured on the same commit of each arm, so only the rest
        are run."""
        earlier = take_earlier_summary(self.layout.reports)
        if not earlier:
            return
        for arm, commit in ((BASELINE, self.root), (OPTIMIZED, self.plan.chosen)):
            if earlier[arm].get("commit") != commit:
                continue
            for point in earlier[arm]["points"]:
                if point["status"] == _SUCCEEDED and point["conc"] in self.plan.points.concs:
                    self.measured[arm][point["conc"]] = point

    def _log_plan(self) -> None:
        logger.info(
            "conc_sweep: plan source=%s concs=%s arms=baseline,optimized tests_at_once=%d pending_points=%d "
            "estimated=%.1fh (each point priced as the session's longest root test of %.0fs)",
            self.plan.points.source,
            list(self.plan.points.concs),
            self.parallel,
            len(self.pending(BASELINE)) + len(self.pending(OPTIMIZED)),
            self.estimated_sec / 3600.0,
            self.per_point_sec,
        )
        if self.deadline_unix is None:
            return
        left = self.deadline_unix - time.time()
        logger.info("conc_sweep: the sweep must end within %.1fh", left / 3600.0)
        if self.estimated_sec > left:
            logger.warning(
                "conc_sweep: the estimate outlasts the deadline; the points that would end past it are skipped"
            )

    def payload(self, *, final: bool = False) -> dict[str, Any]:
        sections = {
            arm: {"commit": commit, "points": [self.measured[arm][conc] for conc in sorted(self.measured[arm])]}
            for arm, commit in ((BASELINE, self.root), (OPTIMIZED, self.plan.chosen))
        }
        comparison, summary = conc_pair_comparison(
            sections[BASELINE]["points"], sections[OPTIMIZED]["points"], metric_key=self.workload.metric
        )
        return {
            **_header(self.layout, self.workload),
            "status": self._status(summary) if final else "in_progress",
            "concs": list(self.plan.points.concs),
            "concs_source": self.plan.points.source,
            BASELINE: sections[BASELINE],
            OPTIMIZED: sections[OPTIMIZED],
            "comparison": comparison,
            "summary": summary,
            "estimated_sec": round(self.estimated_sec),
            "elapsed_sec": round(time.time() - self.started_at, 2),
            "cancel_reason": self.cancel_reason,
        }

    def _status(self, summary: dict[str, Any]) -> str:
        if self.cancel_reason:
            return "cancelled"
        if not (self.pending(BASELINE) or self.pending(OPTIMIZED)):
            return _SUCCEEDED
        return "partial" if summary["successful_pairs"] else "failed"


__all__ = [
    "FrozenBaseUnusable",
    "BASELINE",
    "BELOW_REPRODUCTION_TOLERANCE",
    "DECODE_SPEED_BELOW_ROOT",
    "MB_DECODE_SPEED_FLOOR_PCT",
    "MB_REPRODUCTION_TOLERANCE_PCT",
    "MB_SWEEP_DEGRADATION_PCT",
    "NONE_PASSED",
    "NO_OPTIMIZATION",
    "NO_SWEEP_POINTS",
    "OPTIMIZED",
    "SKIPPED_BUDGET",
    "PRIMARY_POINT_ONLY",
    "CandidateCheck",
    "ConcSweep",
    "FinalCandidate",
    "FinalCandidates",
    "FinalChoice",
    "FinalSelector",
    "SweepPlan",
    "choose_candidates",
    "pick_final",
    "points_of",
    "session_candidates",
    "sweep_curve",
    "sweep_plan",
    "sweep_tests_at_once",
    "sweep_unfinished",
    "write_skipped",
]
