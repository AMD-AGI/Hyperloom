# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FINAL: which commit the session hands on, the integration head or the best single branch's head.

The candidates are the integration head and the specialist head with the highest recorded value, whatever stopped
its branch, unless that head carries the recipe the integration head already carries, which a merge of its work
leaves behind. Each is validated through the toolbox as a session measurement: a cold-start reproduction at the
workload's conc, which the rule gate measures against the commit's own recorded value and holds to the accuracy gate,
one ``SWEEP`` test over the workload's
:attr:`~hyperloom.session.settings.Workload.final_sweep_concs` around it, read per conc from its rounds,
and every case of the session's regression set run on the commit itself, whether it builds on the case's fix or not:
a case that reproduces there but not on the root disqualifies it, and the candidates that carry the fewest of the
root's defects are the ones ranked. The sweep leaves the conc itself to the reproduction, so one measurement of the
operating point that decides ranks the candidates, gives each its gain over the baseline and is what the choice's
reason states.
The session's root, the integration head of a session that merged nothing, is the reference every recorded value was
measured against, so a cold start of it is not held to the tolerance or the rule's speed gates: one that measures
slower than its baseline is noise in the reference, not a defect of the commit. In a session that measured its
baseline again on another node, a candidate is held to its record carried to the node FINAL runs on: the value the
judgement that made the commit recorded, times this node's baseline over the baseline that value was read against,
within the same tolerance. That holds a head recorded on another node, and the integration head a leg measured
again on its node, to what the commit gained where it was judged. A candidate whose value was recorded on another
node is not held to the rule's speed gates that compare its cold start with that value: they would compare two
nodes. The rule's gates against the root's baseline are this node's, and hold it. Every other refusal still holds
each back, as dropped or failed requests do. Every check records its reproduction's gain over the root's PRELUDE
baseline, what that reproduction measured against the commit's record as it is carried here, what refused it and,
for a reproduction that was not held to them, the speed refusals it was not held to; a FINAL that chooses nothing
names each candidate's reason. FINAL waits for every validation test it started, past its reserve and the session's
deadline if need be. In a leg that is told when its time is over it starts no step that would end past the hand-off, and with steps left it chooses nothing: the next leg's FINAL carries it on.
A candidate whose sweep points fall more than :data:`SWEEP_DEGRADATION_PCT` below the other candidate's at the same
conc is passed over while the other one does not degrade in turn. A sweep that fails does not void the candidate: it
is compared at the operating point that decides alone, and the choice's reason says so. An AgentX workload defines no
other operating point, so its candidates are not swept, and the choice's reason says so.

After CLOSE, :class:`ConcSweep` sweeps the root and the commit FINAL chose over the concurrencies the InferenceX arm
of the session's frozen base publishes, or the operator's ``--conc-sweep-concs`` for a base no InferenceX arm gave,
with the workload's CONC among them. The commit FINAL chose is swept only when it is not the root and its
reproduction gained over the baseline; otherwise, when FINAL chose the root, chose nothing or chose a commit that did
not gain, the root alone is swept, and the report's optimized arm says ``no_optimization``. A session that closed
with no FINAL has no baseline to sweep and is not swept. Both arms are submitted at once, so they run side by side
where the session runs two tests at once. An
AgentX point is a test of its own, booted cold as every AgentX level is; an InferenceX arm is one sweep test over all
its points, on one server whose attempt timeout scales with them (:meth:`SweepPlan.test_points`), or, for a prompt
dataset, on a server per point, which the executor scales the attempt timeout by. The report
(``MB-reports/conc_sweep_summary.json``) is rewritten after every test, and carried each time as ``conc_sweep_summary``
in ``MB-reports/session_breakdown.json``; a later run measures only the points not yet measured. These tests are
session measurements with no accuracy and no checks.

A run's tests are started in the sweep's order, as many at once as the session allows. A test that fails in the sweep
itself is logged by its name and its points are recorded as failed, with the error, and the others run. A stop cuts
the tests that run and starts no other. The report is what a later run carries on from.

A point's row names the node its test ran on. A session whose tests run on this machine's cards may be swept on
another node than an earlier run of its sweep, and one launch does not read the same on two nodes: a later run there
keeps of a concurrency only what it can pair on one node (:func:`kept_arms`), and measures the rest again.
"""

from __future__ import annotations

import asyncio
import logging
import statistics
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from operator import attrgetter
from typing import TYPE_CHECKING, Any, TypeVar

from hyperloom.common.gain_math import conc_pair_comparison, gain_pct
from hyperloom.contracts.measurement import Purpose, TestKind, TestResult, Validity
from hyperloom.launch.server_pins import ServerPins, read_server_pins
from hyperloom.measure.pins import ImagePinError, active_image
from hyperloom_common.jsonio import read_json_strict
from hyperloom.contracts.gate import TIEBREAK_TESTS, NotMeasured, RegressionOutcome, StartTiebreak
from hyperloom.contracts.judgement import AccuracyVerdict
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Blackboard
from hyperloom.contracts.blackboard.records import BranchProgress
from hyperloom.contracts.repo import ExperimentRepo
from hyperloom.contracts.toolbox import RequestRejected, TestWithdrawn
from hyperloom.blackboard.changes import same_recipe
from hyperloom.blackboard.codec import decode
from hyperloom.scheduling.conc_sweep.plot import ConcCurveOptions
from hyperloom.scheduling.conc_sweep.points import (
    SCHEMA_VERSION,
    SweepPoints,
    ladder,
    launches_missing,
    sweep_points,
)
from hyperloom.scheduling.conc_sweep.report import (
    keep_measured_summary,
    run_facts,
    take_earlier_summary,
    write_curve,
    write_report,
)
from hyperloom.scheduling.explore import integration_row
from hyperloom.scheduling.final_nodes import Anchor, session_anchor
from hyperloom.scheduling.final_steps import (
    REGRESSION,
    REPRODUCTION,
    SWEEP,
    TIEBREAK,
    FinalRecords,
    FinalUnfinished,
    FinalWindow,
    HeldTo,
    Step,
    StepTime,
    session_state,
)
from hyperloom.scheduling.integrator import GAIN_ONLY_REFUSALS, defects_beyond_gain
from hyperloom.session.layout import SessionLayout
from hyperloom.sandbox.node import node_name
from hyperloom.session.requests import SessionChecks, SessionTests, integration_test_request, together
from hyperloom.session.settings import RunSettings, Workload
from hyperloom.toolbox.resume_guard import MeasuredOn

if TYPE_CHECKING:
    from inference_suite.contracts import BaseLaunch

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: How far below the other candidate a non-primary sweep point may fall before the candidate is passed over.
SWEEP_DEGRADATION_PCT = 5.0

#: How far below its commit's recorded value a cold start may measure and still reproduce it. The record is the best of
#: the measurements that won the commit, so a cold start of the same recipe lands a little under it, often past the
#: gain bar.
REPRODUCTION_TOLERANCE_PCT = 5.0
#: The refusal of a cold start that measured more than :data:`REPRODUCTION_TOLERANCE_PCT` below its record.
BELOW_REPRODUCTION_TOLERANCE = "below_reproduction_tolerance"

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
    """A commit FINAL validates; ``recorded_value`` is its recorded value of the primary metric, if it has one,
    ``root`` says it is the session's root, and ``node`` names the node that value was measured on, in a session
    that ran on more than one (:mod:`~hyperloom.scheduling.final_nodes`). ``carried`` is what its record is worth
    on the node FINAL runs on, which its cold start is held to there
    (:attr:`~hyperloom.scheduling.final_nodes.Anchor.carried`); ``None`` in a session of one baseline, where that
    is ``recorded_value`` itself."""

    label: str
    branch: str
    commit: str
    recorded_value: float | None
    root: bool = False
    node: str | None = None
    carried: float | None = None


@dataclass(frozen=True)
class FinalCandidates:
    """The candidates and ``baseline_value``, the root's PRELUDE baseline of the primary metric, which each gain is
    over. ``state`` names what the session held when they were chosen
    (:func:`~hyperloom.scheduling.final_steps.session_state`): a FINAL that carries on an earlier one's validation
    does so only over the same state."""

    integration: FinalCandidate
    best_branch: FinalCandidate | None
    baseline_value: float
    state: str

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
    anchor: Anchor,
) -> FinalCandidates:
    """The head of ``integration`` and the specialist head with the highest recorded ``metric`` over every branch the
    blackboard knows, against the session's baseline, ``anchor``'s; its root commit is the integration head still
    when nothing merged. Each candidate carries what its record is worth against that baseline
    (:attr:`~hyperloom.scheduling.final_nodes.Anchor.carried`), and the heads are ranked by it
    (:meth:`~hyperloom.scheduling.final_nodes.Anchor.worth`): heads recorded on more than one node by what each
    gained over the baseline of its own node, and the heads of a session of one baseline by their recorded values.

    A branch with no commit offers no single-branch candidate, and neither does one whose head carries the recipe the
    integration head already carries: a merge writes the branch's work as a new commit, so the two differ by commit
    and are one recipe, which FINAL would otherwise validate twice. The next branch down then stands for the session's
    single-branch work instead.
    """

    head, root = integration.head_commit, anchor.baseline.root_commit
    offered = [_branch_candidate(row, head, metric) for row in progress]
    named = [
        replace(row, node=anchor.nodes.get(row.commit), carried=anchor.carried.get(row.commit))
        for row in offered
        if row is not None
    ]
    ranked = sorted(named, key=lambda candidate: -anchor.worth(candidate.commit, candidate.recorded_value))
    value = integration.head_value.get(metric)
    node, carried = anchor.nodes.get(head), anchor.carried.get(head)
    candidate = FinalCandidate(INTEGRATION_LABEL, INTEGRATION_BRANCH, head, value, head == root, node, carried)
    best = await _best_of_its_own(ranked, head, repo)
    return FinalCandidates(candidate, best, anchor.baseline.values[metric], session_state(progress))


async def session_candidates(blackboard: Blackboard, repo: ExperimentRepo, metric: str) -> FinalCandidates:
    """:func:`choose_candidates` over every branch ``blackboard`` holds progress of, against the session's root."""

    progress = await blackboard.progress()
    integration = integration_row(progress)
    if integration is None:
        raise RuntimeError("the blackboard has no integration branch after PRELUDE recorded its root")
    anchor = await session_anchor(blackboard, progress, metric)
    return await choose_candidates(progress, integration, metric, repo, anchor)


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
    reproduction measured from the commit's record as it is carried to FINAL's node, each ``None`` when none was
    judged; ``refused_by`` is what kept the reproduction from holding, and ``waived`` the speed refusals it was not
    held to: every one for the root's reproduction, and for a candidate whose value was recorded on another node
    those that compare its cold start with that value.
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

    @property
    def eligible(self) -> bool:
        passed = self.accuracy_passed and self.reproduced and self.regression_passed
        return passed and not self.error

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
    degradation_pct: float = SWEEP_DEGRADATION_PCT

    @property
    def chosen_check(self) -> CandidateCheck | None:
        """The check of the candidate FINAL chose, ``None`` when it chose none."""

        if self.chosen is None:
            return None
        return next(check for check in self.checks if check.candidate == self.chosen)


def _degraded(mine: Mapping[int, float], other: Mapping[int, float], primary_conc: int) -> set[int]:
    floor = 1.0 - SWEEP_DEGRADATION_PCT / 100.0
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
            f"{SWEEP_DEGRADATION_PCT}% below at conc {list(top.degraded_concs)}"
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
    """A cold start of a candidate: ``reproduced`` when it measures within :data:`REPRODUCTION_TOLERANCE_PCT` of the
    commit's own record, carried to the node FINAL runs on, and nothing but the missing gain refused it (not dropped
    requests, a broken guard, a pair that did not measure the same work), and ``accuracy_passed`` when it clears the
    accuracy gate. The root's reproduction is not held to the tolerance or the rule's speed gates, and that of a
    candidate whose value was recorded on another node is not held to the speed gates that read that value;
    ``waived`` names those that refused it.
    ``refused_by`` is what kept it from holding and ``reproduction_pct`` how far it measured from the carried record.

    ``value`` is what it measured of the primary metric at the operating point that decides, which the candidate is
    ranked on. ``cache_states_differ`` is the judgement's flag, kept for the candidate's check.
    """

    reproduced: bool
    accuracy_passed: bool
    value: float
    reproduction_pct: float
    refused_by: tuple[str, ...]
    waived: tuple[str, ...]
    cache_states_differ: tuple[str, ...] = ()
    tiebroken: bool = False


@dataclass(frozen=True)
class _Swept:
    """What a candidate's sweep left: the primary metric at each conc it measured, and, for a sweep that ended
    without measuring, the ``note`` its candidate's check carries. ``undecided`` marks one that failed for a reason
    that is not the candidate's."""

    curve: Mapping[int, float] = field(default_factory=dict)
    note: str = ""
    undecided: bool = False


#: The steps of a candidate's validation, as FINAL keeps them (:mod:`~hyperloom.scheduling.final_steps`).
_REPRODUCTION = Step(REPRODUCTION, _Reproduction)
_SWEEP = Step(SWEEP, _Swept, undecided=attrgetter("undecided"))
_REGRESSION = Step(REGRESSION, RegressionOutcome, any_node=True, undecided=attrgetter("undecided"))


class FinalSelector:
    """Validates the candidates through the toolbox, the rule gate and the regression set. ``records`` keeps each
    step that ended with an answer, and the first two cold starts of a reproduction that needs a third; a FINAL that
    carries on one an earlier run began and did not end reads those in place of running them again."""

    def __init__(self, checks: SessionChecks, workload: Workload, records: FinalRecords) -> None:
        self._tests = checks.tests
        self._gate = checks.gate
        self._regression = checks.regression
        self._workload = workload
        self._metric = workload.metric
        self._records = records

    async def select(self, candidates: FinalCandidates, window: FinalWindow | None = None) -> FinalChoice:
        """Validate concurrently; raise :class:`FinalUnfinished` without choosing if any step cannot fit ``window``.
        Completed steps are kept until a choice is made. Without a window only the toolbox's test timeout or a
        cancellation cuts a test short.
        """

        await asyncio.to_thread(self._records.begin, candidates.state)
        baseline = candidates.baseline_value
        checks = await asyncio.gather(*(self._validated(candidate, baseline, window) for candidate in candidates.each))
        if window is not None and window.left:
            raise FinalUnfinished(window.left)
        choice = pick_final(tuple(filter(None, checks)), self._metric, self._workload.conc)
        await asyncio.to_thread(self._records.end, None if choice.chosen is None else choice.chosen.commit)
        if not self._workload.final_sweep_concs:
            return replace(choice, reason=f"{choice.reason}; {PRIMARY_POINT_ONLY}")
        return choice

    async def _validated(
        self, candidate: FinalCandidate, baseline: float, window: FinalWindow | None
    ) -> CandidateCheck | None:
        try:
            return await self._check(candidate, baseline, window)
        except TestWithdrawn as exc:
            return CandidateCheck(candidate, error=f"a validation test was withdrawn: {exc}")
        except RequestRejected as exc:
            return CandidateCheck(candidate, error=f"the toolbox refused a validation test: {exc}")
        except NotMeasured as exc:
            return CandidateCheck(candidate, error=f"the gate had nothing to judge: {exc}")

    async def _check(
        self, candidate: FinalCandidate, baseline: float, window: FinalWindow | None
    ) -> CandidateCheck | None:
        """``candidate``'s check, ``None`` when ``window`` left a step of it."""

        sweep = asyncio.ensure_future(self._step(_SWEEP, candidate, partial(self._sweep, candidate), window))
        record = candidate.recorded_value if candidate.carried is None else candidate.carried
        reproduce = partial(self._reproduction, candidate, window, record)
        repro = asyncio.ensure_future(self._step(_REPRODUCTION, candidate, reproduce, window, record))
        regression = asyncio.ensure_future(self._regressed(candidate, window))
        await together(sweep, repro, regression)
        swept, reproduction, regressed = sweep.result(), repro.result(), regression.result()
        if swept is None or reproduction is None or regressed is None:
            return None
        curve = {int(conc): value for conc, value in swept.curve.items()}  # a record read back names concs as text
        return CandidateCheck(
            candidate,
            {**curve, self._workload.conc: reproduction.value},
            reproduction.accuracy_passed,
            reproduction.reproduced,
            regressed.passed,
            regression_cases=regressed.cases,
            carried=regressed.carried,
            gain_pct=gain_pct(reproduction.value, baseline),
            reproduction_pct=reproduction.reproduction_pct,
            refused_by=reproduction.refused_by,
            waived=reproduction.waived,
            cache_states_differ=reproduction.cache_states_differ,
            note=swept.note,
        )

    async def _step(
        self,
        step: Step[T],
        candidate: FinalCandidate,
        run: Callable[[], Awaitable[T | None]],
        window: FinalWindow | None,
        held_to: HeldTo = None,
    ) -> T | None:
        """Read or run ``step`` held to ``held_to``; ``None`` means what is left of it would end past ``window``."""

        kept = await asyncio.to_thread(self._records.read, step, candidate.commit, held_to)
        if kept is not None:
            logger.info("FINAL: the %s of %s is kept from the run that began it", step.name, candidate.label)
            if window is not None and not step.any_node:
                window.read_back.append(await self._takes(step, candidate, window.test_seconds, kept))
            return kept
        if window is not None:
            takes = await self._takes(step, candidate, window.test_seconds)
            if not window.starts(candidate.label, step.name, takes):
                if step is _REPRODUCTION and await self._undecided_start(candidate, held_to):
                    window.read_back.append(StepTime.in_turn(TIEBREAK_TESTS - 1, window.test_seconds))
                return None
        again = await asyncio.to_thread(self._records.repeats, step, candidate.commit, window)
        try:
            result = await run()
        finally:
            if window is not None:
                window.ended(candidate.label, step.name)
        if result is None:
            return None
        kept = await asyncio.to_thread(self._records.write, step, candidate.commit, result, held_to)
        if window is not None and kept and takes.tests:
            if again:
                window.again.append(await self._takes(step, candidate, window.test_seconds, result))
            else:
                window.progressed = True
        return result

    async def _takes(
        self, step: Step[Any], candidate: FinalCandidate, test_seconds: float, completed: object = None
    ) -> StepTime:
        """How long ``step`` takes to start: one cold start of the reproduction, the serial sweep, or the regression
        runs still to make. A ``completed`` reproduction that needed a third cold start takes all of them again."""
        if step is _REPRODUCTION:
            tiebroken = isinstance(completed, _Reproduction) and completed.tiebroken
            return StepTime.in_turn(TIEBREAK_TESTS if tiebroken else 1, test_seconds)
        if step is _SWEEP:
            return StepTime.in_turn(len(self._workload.final_sweep_concs), test_seconds)
        cases = await self._regression.final_case_seconds((candidate.commit,), test_seconds)
        pooled = await self._regression.collect_seconds(test_seconds)
        chain = 2 * max(cases, default=0.0) + max(pooled, default=0.0)
        return StepTime(sum(cases), min(chain, sum(cases)))

    async def _regressed(self, candidate: FinalCandidate, window: FinalWindow | None) -> RegressionOutcome | None:
        """Every case the session holds on ``candidate``, those of other sessions collected first: a verdict an earlier
        run left counts only while it covers them all. Collecting them runs tests too: where it does, the step starts
        with it."""

        if window is not None and await self._regression.collect_seconds(window.test_seconds):
            takes = await self._takes(_REGRESSION, candidate, window.test_seconds)
            if not window.starts(candidate.label, REGRESSION, takes):
                return None
        try:
            cases = await self._regression.collect_cases()
        finally:
            if window is not None:
                window.ended(candidate.label, REGRESSION)
        every_case = partial(self._regression.check_every_case, candidate.commit)
        return await self._step(_REGRESSION, candidate, every_case, window, cases)

    async def _sweep(self, candidate: FinalCandidate) -> _Swept:
        concs = self._workload.final_sweep_concs
        if not concs:
            return _Swept()
        request = integration_test_request(TestKind.SWEEP, Purpose.FINAL, candidate.commit, concurrency=concs)
        swept = await self._tests.result(request)
        if swept.validity is Validity.SUCCEEDED:
            return _Swept(sweep_curve(swept, self._metric))
        ended = f"{swept.validity.value} ({swept.failure_reason or 'no reason given'})"
        note = f"the sweep of {candidate.label} ended {ended}, so it is compared at the primary conc alone"
        return _Swept(note=note, undecided=swept.validity is Validity.MEASUREMENT_FAILED)

    async def _reproduction(
        self, candidate: FinalCandidate, window: FinalWindow | None, held_to: HeldTo
    ) -> _Reproduction | None:
        """``candidate``'s cold start, judged; the third alone when an earlier run kept two that disagreed."""

        elsewhere = not candidate.root and self._recorded_elsewhere(candidate)
        judge = partial(self._judge_reproduction, candidate, elsewhere)
        first = await self._undecided_start(candidate, held_to)
        if first is not None:
            return await judge(None, first)
        request = integration_test_request(TestKind.TEST, Purpose.FINAL, candidate.commit)
        start_tiebreak = partial(self._starts_tiebreak, candidate, window, held_to)
        return await self._tests.judged(request, partial(judge, start_tiebreak))

    async def _undecided_start(self, candidate: FinalCandidate, held_to: HeldTo) -> str | None:
        """The first cold start of ``candidate`` an earlier run kept because its retest disagreed with it."""
        return await asyncio.to_thread(self._records.read, TIEBREAK, candidate.commit, held_to)

    async def _starts_tiebreak(
        self, candidate: FinalCandidate, window: FinalWindow | None, held_to: HeldTo, first: str
    ) -> bool:
        """Keep ``first``, whose retest disagreed with it, and say whether a third cold start ends in ``window``."""
        new = await asyncio.to_thread(self._records.keep_tiebreak, candidate.commit, first, held_to, window)
        return window is None or window.starts_tiebreak(candidate.label, new)

    def _recorded_elsewhere(self, candidate: FinalCandidate) -> bool:
        """Whether ``candidate``'s recorded value was measured on another node than this FINAL runs on, where both
        are known: the rule then compares its cold start here with a value of the other node."""

        here = self._records.node
        return here is not None and candidate.node is not None and candidate.node != here

    @classmethod
    def of_session(
        cls, checks: SessionChecks, settings: RunSettings, layout: SessionLayout, measured_on: MeasuredOn | None
    ) -> FinalSelector:
        """The selector of the session in ``layout``, keeping the steps of its validation in the session's FINAL
        directory. ``measured_on`` is what the session's toolbox knows of where its tests run, ``None`` for nothing:
        its node is the one a kept step must have been measured on."""

        node = None if measured_on is None else measured_on.node
        return cls(checks, settings.workload, FinalRecords(layout.final, node))

    async def _guards(self, candidate: FinalCandidate, elsewhere: bool) -> frozenset[str]:
        """The rule's speed gates ``candidate``'s cold start is held to, the missing gain aside; none for the root."""

        if candidate.root:
            return frozenset()
        held = await (self._gate.root_gates() if elsewhere else self._gate.speed_gates())
        return held - GAIN_ONLY_REFUSALS

    async def _judge_reproduction(
        self, candidate: FinalCandidate, elsewhere: bool, start_tiebreak: StartTiebreak | None, request_id: str
    ) -> _Reproduction | None:
        """Judge ``candidate``'s cold start; ``None`` when ``start_tiebreak`` leaves the third to a later run.

        It is held to its record as that is carried to this node (:attr:`FinalCandidate.carried`): a cold start more
        than the tolerance below it does not reproduce the commit. In a session of one baseline, and where nothing
        tells which baseline a record was read against, that is the recorded value itself. And it is held to every
        refusal of the rule's judgement but the missing gain.

        The root is the reference every value was measured against: it is not held to the tolerance or to the
        rule's speed gates, and is still held to every other refusal.

        A candidate whose value was recorded ``elsewhere``, on another node than this one, is not held to the
        speed gates that compare its cold start with that value: they compare two nodes. The rule's gates against
        the root's baseline (:meth:`~hyperloom.contracts.gate.SessionGate.root_gates`) read this node alone, and
        hold it as they hold any candidate.

        A guard it is held to that one of its two tests broke and the other kept is settled by a third
        (:meth:`~hyperloom.contracts.gate.SessionGate.compare_by_majority`)."""

        judgement = await self._gate.compare_by_majority(
            request_id, await self._guards(candidate, elsewhere), start_tiebreak=start_tiebreak
        )
        if judgement is None:
            return None
        tiebroken = len(judgement.request_ids) == TIEBREAK_TESTS
        accuracy = (
            judgement.accuracy is AccuracyVerdict.PASSED if tiebroken else await self._gate.accuracy_passes(request_id)
        )
        value = judgement.recorded_value[self._metric]
        carried = candidate.carried
        against = judgement.gain_pct if carried is None else (value / carried - 1.0) * 100.0
        tolerance = (BELOW_REPRODUCTION_TOLERANCE,) if against < -REPRODUCTION_TOLERANCE_PCT else ()
        defects = defects_beyond_gain(judgement)
        refused_by: tuple[str, ...] = (*tolerance, *defects)
        waived: tuple[str, ...] = ()
        if candidate.root:
            speed = await self._gate.speed_gates()
            waived = (*tolerance, *(reason for reason in judgement.refused_by if reason in speed))
            refused_by = tuple(reason for reason in defects if reason not in speed)
        elif elsewhere:
            unheld = await self._gate.speed_gates() - await self._gate.root_gates()
            waived = tuple(reason for reason in judgement.refused_by if reason in unheld)
            refused_by = (*tolerance, *(reason for reason in defects if reason not in unheld))
        differ = judgement.cache_states_differ
        return _Reproduction(not refused_by, accuracy, value, against, refused_by, waived, differ, tiebroken)


BASELINE, OPTIMIZED = "baseline", "optimized"
NO_OPTIMIZATION = "no_optimization"
NO_SWEEP_POINTS = "no_sweep_points"
CLIENT_MEASURED = "client_command"
SKIPPED_BUDGET = "skipped_budget"
_SUCCEEDED = "succeeded"


@dataclass(frozen=True)
class SweepPlan:
    """The commit FINAL chose and the points every arm runs; ``chosen`` is ``None`` when FINAL chose no commit beside
    the root that gained, so only the baseline arm runs. ``groups`` partitions the points by the source launch they
    are seeded with, ascending; empty when every point launches alike."""

    chosen: str | None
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
    """The closed session's frozen base, or the server pins beside it, no longer loads; a sweep started again would
    meet the same file."""


def _gaining_commit(choice: FinalChoice) -> str | None:
    """The commit ``choice`` chose when it is not the root and its reproduction gained over the baseline."""
    check = choice.chosen_check
    if check is None or check.candidate.root:
        return None
    return check.candidate.commit if (check.gain_pct or 0.0) > 0 else None


def sweep_plan(layout: SessionLayout, settings: RunSettings) -> SweepPlan | str:
    """What the sweep of the closed session in ``layout`` measures, or why it measures nothing: a session its client
    command measured is graded at its one concurrency, a session that closed with no FINAL has no baseline to sweep,
    and one whose FINAL chose no commit that gained sweeps its root alone."""
    if settings.workload.measured_by_client:
        return CLIENT_MEASURED
    document = read_json_strict(layout.report, require_dict=True)
    if document["final"] is None:
        return NO_OPTIMIZATION
    chosen = _gaining_commit(decode(FinalChoice, document["final"]))
    from hyperloom.launch.frozen_base import BaseLaunchMismatch, frozen_base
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
        return SweepPlan(chosen, points)
    try:
        pins = read_server_pins(layout.toolbox)
    except (OSError, ValueError) as exc:
        raise FrozenBaseUnusable(f"the session's server pins cannot be read: {exc}") from exc
    return _seeded_plan(chosen, points, frozen.launch, pins)


def _seeded_plan(chosen: str | None, points: SweepPoints, base: BaseLaunch, pins: ServerPins) -> SweepPlan:
    """``points`` grouped by the source launch each is seeded with, the session's ``pins`` held in it."""
    from hyperloom.launch.frozen_base import server_base_at

    by_launch: dict[tuple[str, tuple[tuple[str, str], ...]], list[int]] = {}
    for conc in points.concs:
        seed = server_base_at(base, conc, pins)
        by_launch.setdefault((seed.args, tuple(sorted(seed.env.items()))), []).append(conc)
    groups = tuple(tuple(group) for group in by_launch.values()) if len(by_launch) > 1 else ()
    return SweepPlan(chosen, points, groups)


def sweep_tests_at_once(settings: RunSettings) -> int:
    """How many of the sweep's tests run at once: ``--conc-sweep-parallel``, within ``--max-parallel-tests``."""
    return min(settings.conc_sweep_parallel, settings.caps.max_parallel_tests)


def points_left_for_time(report: Mapping[str, Any]) -> int:
    """How many points of a sweep's ``report`` ended without a test of theirs having ended: those not started because
    they would have ended past the sweep's deadline (:data:`SKIPPED_BUDGET`), and those whose test was taken back
    before it ended, which leave no row. A later run with more time measures them. A point that was measured and
    failed, or whose test the toolbox refused or failed in the sweep itself, is none of them: its test ended, and the
    report says how.

    It tells two sweeps apart that both end ``partial``: one that ran out of time, which a run that follows can go on
    with, and one that is as done as it gets. A sweep that measured nothing (``skipped``) has none."""

    arms = [BASELINE] if report[OPTIMIZED].get("commit") is None else [BASELINE, OPTIMIZED]
    left = 0
    for arm in arms:
        rows = {point["conc"]: point["status"] for point in report[arm]["points"]}
        left += sum(1 for conc in report.get("concs", ()) if rows.get(conc, SKIPPED_BUDGET) == SKIPPED_BUDGET)
    return left


def sweep_went_on(before: Mapping[str, Any] | None, after: Mapping[str, Any] | None) -> bool:
    """Whether the run of a sweep that left the report ``after`` got further than the one that left ``before``: a point
    more was measured, or a test ended for one that had been left for want of time. With no report before it, a run is
    taken to have."""

    if before is None or after is None:
        return True
    return points_left_for_time(after) < points_left_for_time(before) or _measured(after) > _measured(before)


def _measured(report: Mapping[str, Any]) -> int:
    return sum(point["status"] == _SUCCEEDED for arm in (BASELINE, OPTIMIZED) for point in report[arm]["points"])


def _header(layout: SessionLayout, workload: Workload) -> dict[str, Any]:
    shape = workload.inferencex
    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": layout.session_id,
        "benchmark_mode": workload.benchmark_mode,
        "framework": workload.framework,
        "precision": workload.precision,
        "gpu_type": workload.gpu_type,
        "gpu_count": workload.tp,
        "isl": None if shape is None else shape.isl,
        "osl": None if shape is None else shape.osl,
        "tp": workload.tp,
        "ep": workload.ep,
        **run_facts(_checked_base(layout)),
        "run_image": _run_image(),
    }


def _checked_base(layout: SessionLayout) -> BaseLaunch | None:
    """The base the session in ``layout`` froze; ``None`` where it froze none or the base fails its checks."""
    from hyperloom.launch.frozen_base import BaseLaunchMismatch, frozen_base

    try:
        frozen = frozen_base(layout.toolbox)
    except BaseLaunchMismatch:
        return None
    return None if frozen is None else frozen.launch


def _run_image() -> str | None:
    """The image the measurement pins name, which the sweep's tests run; ``None`` where they are not set."""
    try:
        image = active_image()
    except ImagePinError:
        return None
    return f"{image.ref}@{image.digest}"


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
    write_report(payload, layout.reports)
    logger.info("conc_sweep: skipped (%s)", reason)
    return payload


def points_of(arm: str, concs: Sequence[int], result: TestResult) -> list[dict[str, Any]]:
    """One report row per concurrency of ``concs``: the mean of every metric over the test's measure rounds there,
    and the node the test ran on, ``None`` when its result names none."""
    measured: defaultdict[int, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in result.rounds:
        if row.phase == MEASURE_PHASE and row.concurrency in concs:
            for key, value in row.metrics.items():
                measured[row.concurrency][key].append(value)
    node = None if result.sandbox is None else result.sandbox.node_name
    rows = []
    for conc in concs:
        metrics = {key: statistics.fmean(values) for key, values in measured[conc].items()}
        ok = result.validity is Validity.SUCCEEDED and bool(metrics)
        error = None if ok else result.failure_reason or "the test measured nothing at this concurrency"
        status = _SUCCEEDED if ok else "failed"
        row = {"arm": arm, "conc": conc, "status": status, "request_id": result.request_id, "error": error}
        rows.append({**row, "node": node, **metrics})
    return rows


def _failed_points(arm: str, concs: Sequence[int], error: str) -> list[dict[str, Any]]:
    """One report row per concurrency of a test that ended without a result: failed, with ``error``."""
    return [{"arm": arm, "conc": conc, "status": "failed", "error": error} for conc in concs]


def _test_name(arm: str, concs: Sequence[int]) -> str:
    return f"{arm}-c{'-'.join(map(str, concs))}"


def kept_arms(points: Mapping[str, Mapping[str, Any]], arms: int, here: str) -> set[str]:
    """The arms of one concurrency whose earlier points a run on the node ``here`` keeps; ``points`` is each arm's
    measured point there, ``arms`` how many arms the sweep runs.

    A point measured on this node is kept: what its concurrency still lacks is measured here, beside it. So is one
    whose row names no node, as a result without sandbox facts leaves it: nothing says it was measured elsewhere. A
    point measured on another node is kept only where the concurrency is whole, every arm measured on that one
    node: half a pair from elsewhere would be compared with a half measured here, and the two nodes' difference
    would read as the change's.
    """
    elsewhere = {arm for arm, point in points.items() if point.get("node") not in (None, here)}
    whole = len(points) == arms and len({point.get("node") for point in points.values()}) == 1
    return set(points) if whole else set(points) - elsewhere


def _wall_clock() -> float:
    """The wall clock, read when it is asked for: ``time.time`` is looked up at each call, not when a sweep is made."""

    return time.time()


@dataclass
class ConcSweep:
    """One sweep's inputs and the points its arms have measured so far, by arm and concurrency.

    ``deadline_unix`` is when the sweep's last test must have ended, read against ``now``: the wall clock, or the clock
    of the session the sweep runs in, when the deadline was taken from that clock."""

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
    now: Callable[[], float] = _wall_clock

    @property
    def arms(self) -> tuple[tuple[str, str], ...]:
        """``(arm, commit)`` of each arm swept: the baseline on the root, then the optimized arm on the commit FINAL
        chose, absent when the plan names none."""
        if self.plan.chosen is None:
            return ((BASELINE, self.root),)
        return ((BASELINE, self.root), (OPTIMIZED, self.plan.chosen))

    def pending(self, arm: str) -> list[int]:
        """The points ``arm`` has still to measure, in ladder order; none for an arm the sweep does not run."""
        if arm not in dict(self.arms):
            return []
        done = self.measured[arm]
        order = ladder(self.plan.points.concs, self.workload.conc)
        return [conc for conc in order if done.get(conc, {}).get("status") != _SUCCEEDED]

    async def run(self, stop: Awaitable[int]) -> dict[str, Any]:
        """Run the arms' tests, ``parallel`` at a time, until they end or ``stop`` returns a signal, which takes their
        tests back."""
        self._resume()
        tests = self._tests()
        points = sum(len(concs) for _, _, concs in tests)
        self.estimated_sec = self.per_point_sec * points / max(1, min(self.parallel, len(tests)))
        self._log_plan()
        arms = asyncio.ensure_future(self._run_tests(tests))
        stopped = asyncio.ensure_future(stop)
        await asyncio.wait({arms, stopped}, return_when=asyncio.FIRST_COMPLETED)
        if stopped.done():
            self.cancel_reason = f"signal {stopped.result()}"
            await self.tests.withdraw_integration(self.cancel_reason)
            await arms
        else:
            stopped.cancel()
            arms.result()
        payload = self.payload(final=True)
        write_report(payload, self.layout.reports)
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
            "conc_sweep: done status=%s arms=%s successful_pairs=%s",
            payload["status"],
            self._arm_names(),
            payload["summary"]["successful_pairs"],
        )
        return payload

    def _tests(self) -> list[tuple[str, str, tuple[int, ...]]]:
        """The tests left to run as ``(arm, commit, concs)``: one per AgentX point, the arms' interleaved in ladder
        order so a concurrency's pair runs together; for an InferenceX workload one per arm and launch group, whose
        points share a server, the group holding the session's CONC first."""
        arms = self.arms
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

    async def _run_tests(self, tests: Sequence[tuple[str, str, tuple[int, ...]]]) -> None:
        """Run ``tests`` in their order, ``parallel`` at a time. A test that could not be run or recorded, as when
        the report cannot be written, is logged by its name, and each of its points that has no row is recorded as
        failed with the error, so the report says why it was not measured. The others run."""
        slots = asyncio.Semaphore(max(1, self.parallel))

        async def one(arm: str, commit: str, concs: tuple[int, ...]) -> None:
            async with slots:
                try:
                    await self._test(arm, commit, concs)
                except Exception as exc:  # this one test: its points say how it ended, and the others run
                    logger.exception("conc_sweep: the test %s could not be run or recorded", _test_name(arm, concs))
                    left = [conc for conc in concs if conc not in self.measured[arm]]
                    rows = _failed_points(arm, left, f"{type(exc).__name__}: {exc}")
                    self.measured[arm].update({row["conc"]: row for row in rows})

        await asyncio.gather(*(one(*test) for test in tests))

    async def _test(self, arm: str, commit: str, concs: tuple[int, ...]) -> None:
        """Measure ``arm`` at ``concs`` and record each point. A test that a stop of the sweep cut, or came before,
        records nothing: its points are still to run."""
        if self.cancel_reason:
            return
        concs = tuple(ladder(concs, self.workload.conc))
        fit = self._points_that_fit(len(concs))
        if fit < len(concs):
            self._record([{"arm": arm, "conc": conc, "status": SKIPPED_BUDGET} for conc in concs[fit:]])
            logger.warning("conc_sweep: arm=%s concs %s skipped: they would end past the deadline", arm, concs[fit:])
            concs = concs[:fit]
        if not concs:
            return
        request = integration_test_request(TestKind.SWEEP, Purpose.HEALTH, commit, concurrency=concs)
        try:
            rows = points_of(arm, concs, await self.tests.result(request))
        except TestWithdrawn:
            return
        except RequestRejected as exc:
            rows = _failed_points(arm, concs, str(exc))
        self._record(rows)

    def _points_that_fit(self, wanted: int) -> int:
        """How many of ``wanted`` points, each priced at the session's longest root test, end before the deadline."""
        if self.deadline_unix is None or self.per_point_sec <= 0:
            return wanted
        return max(0, min(wanted, int((self.deadline_unix - self.now()) // self.per_point_sec)))

    def _record(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            self.measured[row["arm"]][row["conc"]] = row
        write_report(self.payload(), self.layout.reports)

    def _resume(self) -> None:
        """Keep the points an earlier run of the same sweep measured on the same commit of each arm it runs, so only
        the rest are run. Where the session's tests run on this machine's cards, an earlier run may have been on
        another node: a concurrency then keeps only what this run can pair on one node (:func:`kept_arms`). A session
        measured in a grant's sandboxes keeps every point: its tests run where the grant puts them."""
        earlier = take_earlier_summary(self.layout.reports)
        if not earlier:
            return
        measured: defaultdict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
        for arm, commit in self.arms:
            if earlier[arm].get("commit") != commit:
                continue
            for point in earlier[arm]["points"]:
                if point["status"] == _SUCCEEDED and point["conc"] in self.plan.points.concs:
                    measured[point["conc"]][arm] = point
        here = None if self.layout.runner_source.exists() else node_name()
        for conc, points in measured.items():
            kept = set(points) if here is None else kept_arms(points, len(self.arms), here)
            for arm in kept:
                self.measured[arm][conc] = points[arm]
            if kept != set(points):
                logger.info(
                    "conc_sweep: conc %d: %s measured on another node, measured again here (%s)",
                    conc,
                    sorted(set(points) - kept),
                    here,
                )

    def _arm_names(self) -> str:
        return ",".join(arm for arm, _ in self.arms)

    def _pending_points(self) -> int:
        return sum(len(self.pending(arm)) for arm, _ in self.arms)

    def _log_plan(self) -> None:
        logger.info(
            "conc_sweep: plan source=%s concs=%s arms=%s tests_at_once=%d pending_points=%d "
            "estimated=%.1fh (each point priced as the session's longest root test of %.0fs)",
            self.plan.points.source,
            list(self.plan.points.concs),
            self._arm_names(),
            self.parallel,
            self._pending_points(),
            self.estimated_sec / 3600.0,
            self.per_point_sec,
        )
        if self.deadline_unix is None:
            return
        left = self.deadline_unix - self.now()
        logger.info("conc_sweep: the sweep must end within %.1fh", left / 3600.0)
        if self.estimated_sec > left:
            logger.warning(
                "conc_sweep: the estimate outlasts the deadline; the points that would end past it are skipped"
            )

    def payload(self, *, final: bool = False) -> dict[str, Any]:
        """The report: each arm's points by concurrency and, when both arms run, their pairs compared; an optimized
        arm the plan names no commit for is reported empty with its ``skip_reason``, and pairs nothing."""
        sections = {arm: self._section(arm, commit) for arm, commit in self.arms}
        metric = self.workload.metric
        if OPTIMIZED in sections:
            pairs = conc_pair_comparison(sections[BASELINE]["points"], sections[OPTIMIZED]["points"], metric_key=metric)
        else:
            sections[OPTIMIZED] = {"commit": None, "points": [], "skip_reason": NO_OPTIMIZATION}
            pairs = conc_pair_comparison([], [], metric_key=metric)
        comparison, summary = pairs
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

    def _section(self, arm: str, commit: str) -> dict[str, Any]:
        return {"commit": commit, "points": [self.measured[arm][conc] for conc in sorted(self.measured[arm])]}

    def _status(self, summary: dict[str, Any]) -> str:
        """``succeeded`` once every arm measured every point, else ``partial`` when something was measured: a pair
        of both arms, or a baseline point where the baseline runs alone."""
        if self.cancel_reason:
            return "cancelled"
        if not self._pending_points():
            return _SUCCEEDED
        if self.plan.chosen is None:
            measured = any(point.get("status") == _SUCCEEDED for point in self.measured[BASELINE].values())
        else:
            measured = bool(summary["successful_pairs"])
        return "partial" if measured else "failed"


__all__ = [
    "FrozenBaseUnusable",
    "BASELINE",
    "BELOW_REPRODUCTION_TOLERANCE",
    "REPRODUCTION_TOLERANCE_PCT",
    "SWEEP_DEGRADATION_PCT",
    "NONE_PASSED",
    "CLIENT_MEASURED",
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
    "points_left_for_time",
    "points_of",
    "session_candidates",
    "sweep_curve",
    "sweep_plan",
    "sweep_tests_at_once",
    "sweep_went_on",
    "write_skipped",
]
