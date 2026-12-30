# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FINAL: which heads are candidates, how a candidate is validated, and which one is picked."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from hyperloom.common.gain_math import gain_pct
from hyperloom.common.perf_metric import (
    DECODE_SPEED_P50,
    GRADED_DURATION,
    GRADED_ERROR_RATE,
    GRADED_INTVTY,
    GRADED_INTVTY_P50,
    GRADED_REQUESTS_TOTAL,
    GRADED_UNSERVED_REQUESTS,
    LATENCY_BUDGET_EXCEEDED,
    TOTAL_TOKEN_THROUGHPUT,
)

from hyperloom.contracts.measurement import (
    FailureClass,
    JitCacheState,
    Purpose,
    RoundValue,
    TestKind,
    TestRequest,
    TestResult,
    Validity,
)
from hyperloom.contracts.toolbox import CancelOutcome
from hyperloom.contracts.recipe import Recipe
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom.contracts.blackboard.records import BaselineRecord, BranchProgress, LineageEvent, TestRecord
from hyperloom.contracts.blackboard.vocab import LineageKind
from hyperloom.blackboard import LocalBlackboard
from hyperloom.repo.git_repo import GitExperimentRepo
from hyperloom.rulegate.gate import RuleGate
from hyperloom.rulegate import inferencex
from hyperloom.rulegate.inferencex import BASELINE_TESTS, DROPPED_REQUESTS, GAIN_BELOW_THRESHOLD
from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom.rulegate.power import GPU_POWER_BUDGET_EXCEEDED, POWER_BUDGET_EXCEEDED, POWER_UNMEASURED
from hyperloom.rulegate.rules import AgentXRule, InferenceXRule, ScriptableRule
from hyperloom.rulegate.service import GateService
from hyperloom.scheduling.final import (
    BELOW_REPRODUCTION_TOLERANCE,
    CandidateCheck,
    PRIMARY_POINT_ONLY,
    FinalSelector,
    pick_final,
    sweep_curve,
)
from hyperloom.scheduling.final_candidates import FinalCandidate, FinalCandidates, choose_candidates
from hyperloom.scheduling.final_nodes import Anchor
from hyperloom.scheduling.final_root import COLD_START, RootBeside, RootStart
from hyperloom.scheduling.final_steps import REGRESSION, REPRODUCTION, FinalRecords, FinalUnfinished, FinalWindow
from hyperloom.scheduling.leg_watch import LegWatch
from hyperloom.session.clock import Clock
from hyperloom.session.layout import FINAL_DIR, SessionLayout
from hyperloom.session.settings import InferenceXShape, Workload, sweep_concs
from hyperloom.session.requests import SessionChecks, SessionTests, integration_test_request
from hyperloom.scheduling.tests.peer_fakes import (
    ACCURACY_FLOOR,
    BASE_IMAGE_DIGEST,
    BASELINE_VALUE,
    MAIN_POINT,
    Curves,
    FakeRegressionCheck,
    NoForks,
    RecordingToolbox,
    VirtualClock,
    judged,
    measure_score,
    recipe_effect,
    session_gate,
    tagged,
)
from hyperloom.tests.fakes import quick_polls  # noqa: F401
from hyperloom.toolbox.tests.fake_model import Fate

METRIC = "output_throughput"
CONC = 64
WORKLOAD = Workload("org/model", "vllm", 8, CONC, "fp8", "mi355x", InferenceXShape(1024, 1024))
AGENTX = replace(WORKLOAD, inferencex=None)
#: What FINAL asks for an AgentX candidate, its confirming retests aside.
ONE_OF_EACH = [TestKind.ACCURACY, TestKind.TEST]
START = 100.0
#: Far longer than FINAL's reserve of any budget the tests set.
VALIDATION_SECONDS = 24 * 3600.0
#: The name of what the session had committed when its candidates were chosen.
STATE = "0123456789ab"
INTEGRATION = FinalCandidate("integration", INTEGRATION_BRANCH, "i1", 1040.0)
BRANCH = FinalCandidate("best_branch", "b02", "c7", 1060.0)
#: What a test of either committed tag measures, where the tests are about which commits are candidates at all.
CURVES: Curves = {frozenset({"i1"}): {MAIN_POINT: 1040.0}, frozenset({"c7"}): {MAIN_POINT: 1060.0}}


def _row(branch: str, head: str, value: float | None, commits: int = 1, running: bool = True) -> BranchProgress:
    values = {} if value is None else {METRIC: value}
    return BranchProgress(branch, running, "c0", head, 3, commits, 0.0, values)


async def test_the_best_single_branch_is_chosen_over_every_branch_whatever_stopped_it(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    progress = (
        _row("b01", bench.commits["i1"], 1100.0, running=False),
        _row("b02", bench.commits["c7"], 1060.0, running=False),
        _row("b03", bench.root, 1200.0),
        _row("b04", "c0", 1300.0, commits=0),
        _row("b05", "c9", None),
    )

    candidates = await choose_candidates(
        progress, _row(INTEGRATION_BRANCH, bench.root, 1040.0), METRIC, bench.repo, await bench.anchor()
    )

    assert candidates.integration == FinalCandidate("integration", INTEGRATION_BRANCH, bench.root, 1040.0, root=True)
    assert candidates.best_branch == FinalCandidate("best_branch", "b01", bench.commits["i1"], 1100.0)
    assert candidates.baseline_value == BASELINE_VALUE


async def test_the_branch_whose_recipe_the_integration_head_already_carries_is_no_candidate(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    twin = await bench.commit_on("b03", "i1", 1040.0)
    progress = (_row("b02", bench.commits["c7"], 1060.0), _row("b03", twin, 1200.0))

    candidates = await choose_candidates(
        progress, _row(INTEGRATION_BRANCH, bench.commits["i1"], 1040.0), METRIC, bench.repo, await bench.anchor()
    )

    assert twin != bench.commits["i1"]
    assert candidates.best_branch == FinalCandidate("best_branch", "b02", bench.commits["c7"], 1060.0)


async def test_without_a_committed_branch_only_the_integration_head_is_a_candidate(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    rows = (_row(INTEGRATION_BRANCH, bench.root, 1040.0), _row("b01", "c0", None, commits=0))

    candidates = await choose_candidates(
        rows, _row(INTEGRATION_BRANCH, bench.root, None), METRIC, bench.repo, await bench.anchor()
    )

    assert candidates.best_branch is None
    assert candidates.each == (FinalCandidate("integration", INTEGRATION_BRANCH, bench.root, None, root=True),)


def _check(candidate: FinalCandidate, curve: dict[int, float], accuracy_passed: bool = True) -> CandidateCheck:
    return CandidateCheck(candidate, curve, accuracy_passed, True, True)


def test_the_higher_primary_point_wins() -> None:
    checks = (_check(INTEGRATION, {32: 900.0, CONC: 1040.0}), _check(BRANCH, {32: 880.0, CONC: 1060.0}))

    choice = pick_final(checks, METRIC, CONC)

    assert choice.chosen == BRANCH
    assert [check.degraded_concs for check in choice.checks] == [(), ()]
    assert choice.reason == f"the higher {METRIC} at conc {CONC} (best_branch 1060.00, integration 1040.00)"


def test_a_higher_primary_point_that_degrades_elsewhere_in_the_sweep_is_passed_over() -> None:
    checks = (_check(INTEGRATION, {32: 900.0, CONC: 1040.0}), _check(BRANCH, {32: 850.0, CONC: 1060.0}))

    choice = pick_final(checks, METRIC, CONC)

    assert choice.chosen == INTEGRATION
    assert choice.checks[1].degraded_concs == (32,)
    assert "best_branch is higher" in choice.reason


def test_when_both_degrade_somewhere_the_primary_point_decides() -> None:
    checks = (
        _check(INTEGRATION, {16: 500.0, 32: 900.0, CONC: 1040.0}),
        _check(BRANCH, {16: 600.0, 32: 850.0, CONC: 1060.0}),
    )

    choice = pick_final(checks, METRIC, CONC)

    assert choice.chosen == BRANCH
    assert [check.degraded_concs for check in choice.checks] == [(16,), (32,)]


def test_an_ineligible_candidate_is_never_chosen_and_vetoes_nothing() -> None:
    checks = (_check(INTEGRATION, {32: 900.0, CONC: 1040.0}), _check(BRANCH, {32: 2000.0, CONC: 1060.0}, False))

    choice = pick_final(checks, METRIC, CONC)

    assert choice.chosen == INTEGRATION
    assert choice.checks[0].degraded_concs == ()
    assert pick_final(checks[1:], METRIC, CONC).chosen is None


def test_the_sweep_brackets_the_primary_conc_which_it_leaves_to_the_reproduction() -> None:
    assert sweep_concs(CONC) == (32, 128)
    assert sweep_concs(1) == (2,)


def test_a_sweep_is_read_per_conc_from_its_measured_rounds() -> None:
    rounds = (
        RoundValue("warmup", 32, {METRIC: 1.0}),
        RoundValue("measure", 32, {METRIC: 900.0}),
        RoundValue("measure", 32, {METRIC: 910.0}),
        RoundValue("measure", CONC, {METRIC: 1040.0}),
        RoundValue("measure", 128, {"ttft": 3.0}),
        RoundValue("measure", None, {METRIC: 5.0}),
    )
    assert sweep_curve(TestResult("r1", Validity.SUCCEEDED, rounds=rounds), METRIC) == {32: 905.0, CONC: 1040.0}
    assert sweep_curve(TestResult("r2", Validity.SUCCEEDED), METRIC) == {}


class RefusingAccuracyGate(GateService):
    """The rule gate's session service, whose accuracy gate refuses every test; a failure double, not a placeholder."""

    async def accuracy_passes(self, request_id: str) -> bool:
        return False


class DroppingRequestsGate(GateService):
    """The rule gate's session service, which blocks every cold start for requests it dropped on both runs; a failure
    double, not a placeholder."""

    async def compare(self, request_id: str) -> Judgement:
        recorded = {METRIC: BASELINE_VALUE}
        return Judgement(
            Verdict.BLOCKED, 0.0, 1.0, (request_id,), recorded, AccuracyVerdict.PASSED, (DROPPED_REQUESTS,)
        )


class LatencyVetoGate(GateService):
    """The rule gate's session service, which judges every cold start level with its record and over the session's
    latency budget, by the rule's own comparison; a failure double, not a placeholder."""

    async def compare(self, request_id: str) -> Judgement:
        reading = inferencex.InferenceXReading(BASELINE_VALUE, 0.9, latency_veto=LATENCY_BUDGET_EXCEEDED)
        baseline = inferencex.InferenceXBaseline(1.0, 0.9)
        return inferencex.compare(reading, baseline, {METRIC: BASELINE_VALUE}, request_id)


class AgentXRefusingGate(GateService):
    """The rule gate's session service on the AgentX rule, which judges every cold start 2% below its record and
    refused by ``refused_by``; a failure double, not a placeholder. The fake toolbox measures no AgentX error rate, so
    the accuracy gate passes every test."""

    def __init__(self, blackboard: LocalBlackboard, toolbox: RecordingToolbox, refused_by: tuple[str, ...]) -> None:
        rule = AgentXRule(AgentXObjective.P50_INTERACTIVITY)
        super().__init__(blackboard, toolbox, rule, toolbox, accuracy_floor=ACCURACY_FLOOR)
        self.refused_by = refused_by

    async def compare(self, request_id: str) -> Judgement:
        recorded = {METRIC: BASELINE_VALUE * 0.98}
        return Judgement(Verdict.REGRESSED, -2.0, 1.0, (request_id,), recorded, AccuracyVerdict.PASSED, self.refused_by)

    async def reading(self, request_id: str) -> Mapping[str, float]:
        return {METRIC: BASELINE_VALUE}

    async def accuracy_passes(self, request_id: str) -> bool:
        return True


class InteractivityGate(GateService):
    """The rule gate's session service, whose judgement records the throughput the fake toolbox measured under the
    AgentX metric as well, as the AgentX rule records the metric it grades; the comparison is otherwise the real one.
    The fake toolbox measures no AgentX error rate, so every replay clears that gate."""

    async def compare(self, request_id: str) -> Judgement:
        judgement = await super().compare(request_id)
        return replace(judgement, recorded_value=self._graded(judgement.recorded_value))

    async def reading(self, request_id: str) -> Mapping[str, float]:
        return self._graded(await super().reading(request_id))

    def _graded(self, recorded: Mapping[str, float]) -> dict[str, float]:
        return {**recorded, GRADED_INTVTY_P50: recorded[METRIC]}

    async def accuracy_passes(self, request_id: str) -> bool:
        return True


class Bench:
    """FINAL's toolbox fake, git repository and rule gate, on a virtual clock and an anchored blackboard.

    ``i1`` (recorded at 1040) is committed on ``b01`` and ``c7`` (recorded at 1060) on ``b02``; what a test of either
    measures is its curve in ``curves``.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.time = VirtualClock(START)
        self.commits: dict[str, str] = {}
        self.regression = FakeRegressionCheck()

    def handle(self, role: Role) -> LocalBlackboard:
        return LocalBlackboard(self.tmp_path / "blackboard", Writer(role, role.value), clock=self.time.now)

    async def build(self, curves: Curves) -> Bench:
        self.repo = GitExperimentRepo(self.tmp_path / "repo", LocalBlobStore(self.tmp_path / "blobs"))
        self.root = root = await self.repo.init_root(Recipe(BASE_IMAGE_DIGEST))
        scheduler = self.handle(Role.SCHEDULER)
        await scheduler.record_lineage(LineageEvent(LineageKind.ROOT, INTEGRATION_BRANCH, commit_id=root))
        self.toolbox = RecordingToolbox(
            self.handle(Role.TOOLBOX), recipe_effect(self.tmp_path / "repo", curves), repo=self.repo
        )
        self.tests = SessionTests(self.toolbox, self.time.clock)
        self.gate = session_gate(self.handle(Role.GATE), self.toolbox)
        baseline = integration_test_request(TestKind.TEST, Purpose.BASELINE, root)
        await self.gate.establish_baseline(root, [await self.tests.submit(baseline) for _ in range(BASELINE_TESTS)])
        self.prelude_accuracy = await self.tests.result(
            integration_test_request(TestKind.ACCURACY, Purpose.BASELINE, root)
        )
        self.settler = RuleGate(self.handle(Role.GATE), self.repo, NoForks(), self.toolbox)
        self.scheduler = scheduler
        for branch, tag, value in (("b01", "i1", 1040.0), ("b02", "c7", 1060.0)):
            self.commits[tag] = await self.commit_on(branch, tag, value)
        return self

    async def build_agentx(self) -> Bench:
        """:meth:`build` at :data:`CURVES`, judged on the AgentX metric."""

        await self.build(CURVES)
        gate = self.handle(Role.GATE)
        self.gate = InteractivityGate(
            gate, self.toolbox, InferenceXRule(gate, CONC), self.toolbox, accuracy_floor=ACCURACY_FLOOR
        )
        return self

    async def commit_on(self, branch: str, tag: str, value: float) -> str:
        """``tag``'s change opened on ``branch`` off the root and settled at ``value``; committing one tag on two
        branches is how one recipe comes to sit on two commits, as a merge of a branch's work leaves it."""

        event = LineageEvent(LineageKind.OPEN, branch, from_commit=self.root, reason="first")
        await self.scheduler.record_lineage(event)
        await self.repo.create_branch(branch, self.root)
        return await self._commit(self.settler, branch, tag, value)

    async def _commit(self, settler: RuleGate, branch: str, tag: str, value: float) -> str:
        """``tag``'s change measured on ``branch`` and settled as a gain recorded at ``value``, as the specialist
        runtime settles a confirmed one; returns the commit it made."""

        parent = await self.repo.head(branch)
        test = TestRequest(TestKind.TEST, Purpose.EXPLORE, branch, parent, tagged(tag))
        measured = await self.tests.result(test)
        request = (await self.handle(Role.OBSERVER).record(measured.request_id)).request
        gain = (value / BASELINE_VALUE - 1.0) * 100.0
        await settler.settle(request, judged(Verdict.IMPROVED, gain, measured.request_id, value))
        return await self.repo.head(branch)

    def candidates(self, both: bool = True) -> FinalCandidates:
        integration = replace(INTEGRATION, commit=self.commits["i1"])
        return FinalCandidates(
            integration, replace(BRANCH, commit=self.commits["c7"]) if both else None, BASELINE_VALUE, STATE, self.root
        )

    async def baseline(self) -> BaselineRecord:
        return await self.handle(Role.OBSERVER).baseline()

    async def anchor(self) -> Anchor:
        """The anchor of a session of one node: its baseline alone."""
        return Anchor(await self.baseline())

    def selector(self, workload: Workload = WORKLOAD, node: str | None = None) -> FinalSelector:
        checks = SessionChecks(self.tests, self.gate, self.regression)
        return FinalSelector(checks, workload, FinalRecords(self.tmp_path / FINAL_DIR, node))

    def keep_root(self, node: str | None = None) -> None:
        """The root's cold start ended in an earlier leg on ``node``: what the window holds is the candidates'."""

        records = FinalRecords(self.tmp_path / FINAL_DIR, node)
        records.begin(STATE)
        records.write(COLD_START, self.root, RootStart(BASELINE_VALUE), None)

    def fail(self, tag: str, fate: Fate, kind: TestKind | None = None) -> None:
        """Every FINAL test of ``tag``'s commit (of ``kind`` when given) ends in ``fate``."""

        commit = self.commits[tag]

        def matches(request: TestRequest) -> bool:
            final = request.purpose is Purpose.FINAL and request.parent_commit == commit
            return final and kind in (None, request.kind)

        self.toolbox.script(matches, [fate] * 4)

    def final_kinds(self) -> list[TestKind]:
        return sorted(test.kind for test in self.final_tests().values())

    def final_tests(self) -> dict[str, TestRequest]:
        """FINAL's tests of the commits the session made; :meth:`root_starts` has those of the root."""

        return {rid: test for rid, test in self._asked() if test.parent_commit != self.root}

    def root_starts(self) -> dict[str, TestRequest]:
        return {rid: test for rid, test in self._asked() if test.parent_commit == self.root}

    def _asked(self) -> list[tuple[str, TestRequest]]:
        return [(rid, test) for rid, test in self.toolbox.requests.items() if test.purpose is Purpose.FINAL]


async def test_each_candidate_is_swept_and_reproduced_with_accuracy_as_a_session_measurement(
    tmp_path: Path,
) -> None:
    curves = {
        frozenset({"i1"}): {MAIN_POINT: 1040.0, 128: 1040.0},
        frozenset({"c7"}): {MAIN_POINT: 1000.0, 128: 1060.0},
    }
    bench = await Bench(tmp_path).build(curves)
    choice = await bench.selector().select(bench.candidates())

    assert choice.chosen == bench.candidates().integration
    assert [check.reproduced for check in choice.checks] == [True, False]
    assert dict(choice.checks[0].curve) == {32: 1040.0, CONC: 1040.0, 128: 1040.0}
    expected = sorted(
        (kind.value, concurrency) for kind, concurrency in ((TestKind.TEST, ()), (TestKind.SWEEP, sweep_concs(CONC)))
    )
    tests = bench.final_tests().values()
    for commit in bench.commits.values():
        mine = sorted((test.kind.value, test.concurrency) for test in tests if test.parent_commit == commit)
        assert mine == expected
    assert {(test.branch_id, test.intent_fingerprint, test.priority) for test in tests} == {
        (INTEGRATION_BRANCH, None, None)
    }
    assert all(test.accuracy for test in tests) and all(check.accuracy_passed for check in choice.checks)
    assert (choice.metric, choice.primary_conc) == (METRIC, CONC)


async def test_the_reproduction_ranks_the_candidates_and_is_the_value_the_reason_and_the_gain_state(
    tmp_path: Path,
) -> None:
    curves = {
        frozenset({"i1"}): {MAIN_POINT: 1040.0, 128: 1060.0},
        frozenset({"c7"}): {MAIN_POINT: 1060.0, 128: 1040.0},
    }
    bench = await Bench(tmp_path).build(curves)

    choice = await bench.selector().select(bench.candidates())

    assert choice.chosen == bench.candidates().best_branch
    assert [check.curve[CONC] for check in choice.checks] == [pytest.approx(1040.0), pytest.approx(1060.0)]
    assert [check.gain_pct for check in choice.checks] == [
        gain_pct(check.curve[CONC], BASELINE_VALUE) for check in choice.checks
    ]
    assert choice.reason.startswith(f"the higher {METRIC} at conc {CONC} (best_branch 1060.00, integration 1040.00)")
    sweeps = {test.concurrency for test in bench.final_tests().values() if test.kind is TestKind.SWEEP}
    assert sweeps == {(32, 128)}


async def test_an_agentx_candidate_is_reproduced_at_the_primary_operating_point_alone_and_not_swept(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    gate = bench.handle(Role.GATE)
    bench.gate = InteractivityGate(
        gate, bench.toolbox, InferenceXRule(gate, CONC), bench.toolbox, accuracy_floor=ACCURACY_FLOOR
    )

    choice = await bench.selector(AGENTX).select(bench.candidates())

    assert TestKind.SWEEP not in {test.kind for test in bench.final_tests().values()}
    assert (choice.chosen, choice.metric) == (bench.candidates().best_branch, GRADED_INTVTY_P50)
    assert choice.reason == (
        f"the higher {GRADED_INTVTY_P50} at conc {CONC} (best_branch 1060.00, integration 1040.00); {PRIMARY_POINT_ONLY}"
    )


@pytest.mark.parametrize(("score", "passes"), [(0.90, True), (0.899, False)])
async def test_an_agentx_candidate_is_held_to_the_floor_by_an_accuracy_test_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, score: float, passes: bool
) -> None:
    bench = await Bench(tmp_path).build_agentx()
    measure_score(monkeypatch, score)

    choice = await bench.selector(AGENTX).select(bench.candidates(both=False))

    assert bench.final_kinds() == ONE_OF_EACH
    [check] = choice.checks
    assert (check.accuracy_passed, check.accuracy_score, check.error_rate_passed) == (passes, score, True)
    assert check.reproduced and check.eligible is passes and (choice.chosen is not None) is passes
    assert passes or "GSM8K accuracy 0.899 is below the floor 0.90" in choice.reason


@pytest.mark.parametrize(("score", "passes"), [(0.93, True), (0.92, False)])
async def test_an_agentx_candidate_over_the_floor_may_not_fall_more_than_the_allowed_drop_under_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, score: float, passes: bool
) -> None:
    measure_score(monkeypatch, 0.975)
    bench = await Bench(tmp_path).build_agentx()
    measure_score(monkeypatch, score)

    choice = await bench.selector(AGENTX).select(bench.candidates(both=False))

    assert (choice.chosen is not None) is passes and choice.root_accuracy == 0.975
    assert passes or "GSM8K accuracy 0.920 is more than 0.05 below the root's 0.975" in choice.reason


async def test_an_agentx_candidate_whose_accuracy_test_gave_no_score_is_not_chosen_and_the_other_is(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).build_agentx()
    bench.fail("c7", Fate.CANDIDATE, TestKind.ACCURACY)

    choice = await bench.selector(AGENTX).select(bench.candidates())

    refused = choice.checks[1]
    assert (refused.accuracy_passed, refused.accuracy_score, refused.error) == (False, None, "")
    assert refused.reproduced and refused.error_rate_passed
    assert "the accuracy test gave no score" in refused.refusal and "ended candidate_failed" in refused.refusal
    assert choice.chosen == bench.candidates().integration


async def test_an_agentx_candidate_that_was_not_reproduced_does_not_say_its_accuracy_failed(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build_agentx()
    bench.fail("i1", Fate.MEASUREMENT, TestKind.TEST)

    choice = await bench.selector(AGENTX).select(bench.candidates(both=False))

    [check] = choice.checks
    assert choice.chosen is None and not check.eligible
    assert (check.accuracy_passed, check.accuracy_score) == (None, None) and "measurement_failed" in check.error


async def test_the_agentx_root_is_not_tested_again_and_shows_the_score_prelude_measured(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build_agentx()
    root = FinalCandidate("integration", INTEGRATION_BRANCH, bench.root, BASELINE_VALUE, root=True)

    choice = await bench.selector(AGENTX).select(FinalCandidates(root, None, BASELINE_VALUE, STATE, bench.root))

    assert [test.kind for test in bench.root_starts().values()] == [TestKind.TEST]
    [check], [measured] = choice.checks, bench.prelude_accuracy.accuracy
    assert choice.chosen == root and check.accuracy_passed
    assert check.accuracy_score == choice.root_accuracy == measured.score


async def test_an_agentx_root_that_fails_too_many_requests_is_no_value_to_take_a_gain_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = await Bench(tmp_path).build_agentx()
    root = FinalCandidate("integration", INTEGRATION_BRANCH, bench.root, BASELINE_VALUE, root=True)
    monkeypatch.setattr(InteractivityGate, "accuracy_passes", RefusingAccuracyGate.accuracy_passes)

    choice = await bench.selector(AGENTX).select(FinalCandidates(root, None, BASELINE_VALUE, STATE, bench.root))

    assert choice.root is not None and choice.root.reference is None
    assert choice.root.error == "too many requests failed"


async def test_an_unmeasured_test_or_a_failed_accuracy_disqualifies_a_failed_sweep_does_not(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({frozenset({"i1"}): {MAIN_POINT: 1040.0}})
    bench.fail("c7", Fate.MEASUREMENT)
    bench.fail("i1", Fate.CANDIDATE, TestKind.SWEEP)

    choice = await bench.selector().select(bench.candidates())

    assert choice.chosen == choice.checks[0].candidate
    assert (dict(choice.checks[0].curve), choice.checks[0].error) == ({CONC: pytest.approx(1040.0)}, "")
    alone = "the sweep of integration ended candidate_failed (serve_flag), so it is compared at the primary conc alone"
    assert alone in choice.reason
    assert "measurement_failed" in choice.checks[1].error

    bench = await Bench(tmp_path / "again").build({frozenset({"i1"}): {MAIN_POINT: 1040.0}})
    gate = bench.handle(Role.GATE)
    rule = InferenceXRule(gate, CONC)
    bench.gate = RefusingAccuracyGate(gate, bench.toolbox, rule, bench.toolbox)
    alone = await bench.selector().select(bench.candidates(both=False))
    assert alone.chosen is None and not alone.checks[0].accuracy_passed and alone.checks[0].reproduced


async def test_a_candidate_the_regression_set_fails_on_its_own_commit_is_not_eligible(tmp_path: Path) -> None:
    curves = {
        frozenset({"i1"}): {MAIN_POINT: 1080.0},
        frozenset({"c7"}): {MAIN_POINT: 1060.0},
    }
    bench = await Bench(tmp_path).build(curves)
    bench.regression.failures = {bench.commits["i1"]: "case kv-overflow reproduced"}

    choice = await bench.selector().select(bench.candidates())

    assert choice.chosen == bench.candidates().best_branch
    assert [check.regression_passed for check in choice.checks] == [False, True]
    assert sorted(bench.regression.every_case) == sorted(bench.commits[tag] for tag in ("i1", "c7"))
    assert bench.regression.calls == []


async def test_a_candidate_check_says_how_many_regression_cases_ran_on_its_commit(tmp_path: Path) -> None:
    curves = {
        frozenset({"i1"}): {MAIN_POINT: 1080.0},
        frozenset({"c7"}): {MAIN_POINT: 1060.0},
    }
    bench = await Bench(tmp_path).build(curves)
    bench.regression.cases = {bench.commits["i1"]: 2}

    choice = await bench.selector().select(bench.candidates())

    assert [(check.regression_passed, check.regression_cases) for check in choice.checks] == [(True, 2), (True, 0)]


async def test_a_candidate_that_carries_more_of_the_roots_defects_ranks_below_one_that_carries_fewer(
    tmp_path: Path,
) -> None:
    curves = {
        frozenset({"i1"}): {MAIN_POINT: 1040.0},
        frozenset({"c7"}): {MAIN_POINT: 1060.0},
    }
    bench = await Bench(tmp_path).build(curves)
    bench.regression.carried = {bench.commits["c7"]: ("rope-swap",)}

    choice = await bench.selector().select(bench.candidates())

    assert choice.chosen == bench.candidates().integration
    assert [check.carried for check in choice.checks] == [(), ("rope-swap",)]
    assert choice.reason == (
        f"best_branch carries more of the root's defects (rope-swap); among the rest, the higher {METRIC} at conc {CONC} "
        "(integration 1040.00)"
    )


async def test_when_every_candidate_carries_a_defect_of_the_root_the_metric_decides_and_the_reason_names_it(
    tmp_path: Path,
) -> None:
    curves = {
        frozenset({"i1"}): {MAIN_POINT: 1040.0},
        frozenset({"c7"}): {MAIN_POINT: 1060.0},
    }
    bench = await Bench(tmp_path).build(curves)
    bench.regression.carried = {bench.commits[tag]: ("rope-swap",) for tag in ("i1", "c7")}

    choice = await bench.selector().select(bench.candidates())

    assert choice.chosen == bench.candidates().best_branch
    assert choice.reason == (
        f"the higher {METRIC} at conc {CONC} (best_branch 1060.00, integration 1040.00); best_branch still carries the "
        "root's defects rope-swap"
    )


async def test_a_cold_start_within_the_reproduction_tolerance_of_its_record_is_reproduced(tmp_path: Path) -> None:
    curves = {
        frozenset({"i1"}): {MAIN_POINT: 1040.0},
        frozenset({"c7"}): {MAIN_POINT: 1040.0},
    }
    bench = await Bench(tmp_path).build(curves)

    choice = await bench.selector().select(bench.candidates())

    best_branch = choice.checks[1]
    assert best_branch.reproduced and best_branch.accuracy_passed and best_branch.regression_passed
    assert choice.chosen is not None


async def test_a_cold_start_below_the_reproduction_tolerance_is_refused_and_the_reason_says_why(
    tmp_path: Path,
) -> None:
    curves = {frozenset({"i1"}): {MAIN_POINT: 1040.0}}
    bench = await Bench(tmp_path).build(curves)
    curves[frozenset({"i1"})] = {MAIN_POINT: 936.0}

    choice = await bench.selector().select(bench.candidates(both=False))

    [check] = choice.checks
    assert not check.reproduced and check.reproduction_pct == pytest.approx(-10.0)
    assert check.gain_pct == pytest.approx((936.0 / BASELINE_VALUE - 1.0) * 100.0)
    assert check.refused_by == (BELOW_REPRODUCTION_TOLERANCE,)
    assert choice.chosen is None
    assert choice.reason.startswith(
        f"no candidate passed the final validation: integration not reproduced (-10.0% against its record, "
        f"refused by {BELOW_REPRODUCTION_TOLERANCE})"
    )


async def _root_candidates(bench: Bench) -> FinalCandidates:
    """The candidates of a session whose integration merged nothing: its head is the root."""

    integration = _row(INTEGRATION_BRANCH, bench.root, BASELINE_VALUE, commits=0)
    return await choose_candidates((integration,), integration, METRIC, bench.repo, await bench.anchor())


async def test_a_remeasured_root_is_reproduced_whatever_its_speed_against_its_record(tmp_path: Path) -> None:
    curves: Curves = {}
    bench = await Bench(tmp_path).build(curves)
    curves[frozenset()] = {MAIN_POINT: BASELINE_VALUE * 0.9, 128: BASELINE_VALUE * 0.9}
    candidates = await _root_candidates(bench)

    choice = await bench.selector().select(candidates)

    [check] = choice.checks
    assert choice.chosen == candidates.integration and candidates.integration.root
    assert check.reproduced and check.refused_by == ()
    assert check.waived == (BELOW_REPRODUCTION_TOLERANCE, GAIN_BELOW_THRESHOLD)
    assert check.gain_pct == pytest.approx(-10.0) and check.reproduction_pct == pytest.approx(-10.0)
    assert dict(check.curve) == {
        32: pytest.approx(BASELINE_VALUE * 0.9),
        CONC: pytest.approx(BASELINE_VALUE * 0.9),
        128: pytest.approx(BASELINE_VALUE * 0.9),
    }


@pytest.mark.parametrize(("value", "gain"), [(1196.9, 0.0), (980.0, -2.0)], ids=["baseline-low", "root-low"])
async def test_the_root_as_the_only_candidate_gains_nothing(tmp_path: Path, value: float, gain: float) -> None:
    curves: Curves = {}
    bench = await Bench(tmp_path).build(curves)
    curves[frozenset()] = {MAIN_POINT: value}

    choice = await bench.selector().select(await _root_candidates(bench))

    [check] = choice.checks
    reference = pytest.approx(max(value, BASELINE_VALUE))
    assert choice.root == RootBeside(BASELINE_VALUE, pytest.approx(value), reference)
    assert check.gain_pct == pytest.approx(gain)


async def test_a_remeasured_root_refused_only_by_a_speed_gate_of_the_rule_is_reproduced(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({})
    bench.gate = AgentXRefusingGate(bench.handle(Role.GATE), bench.toolbox, ("p90_regressed",))
    candidates = await _root_candidates(bench)

    choice = await bench.selector().select(candidates)

    [check] = choice.checks
    assert check.reproduced and check.refused_by == () and check.waived == ("p90_regressed",)
    assert choice.chosen == candidates.integration


async def test_a_remeasured_root_that_failed_more_requests_is_not_reproduced_and_the_reason_says_why(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).build({})
    refusals = ("p50_gain_below_threshold", "extra_failed_requests")
    bench.gate = AgentXRefusingGate(bench.handle(Role.GATE), bench.toolbox, refusals)

    choice = await bench.selector().select(await _root_candidates(bench))

    [check] = choice.checks
    assert not check.reproduced and check.refused_by == ("extra_failed_requests",)
    assert check.waived == ("p50_gain_below_threshold",)
    assert choice.chosen is None
    assert choice.reason.startswith(
        "no candidate passed the final validation: integration not reproduced (-2.0% against its record, "
        "refused by extra_failed_requests)"
    )


@pytest.mark.parametrize("defect", [GPU_POWER_BUDGET_EXCEEDED, POWER_BUDGET_EXCEEDED, POWER_UNMEASURED])
async def test_a_remeasured_root_that_breaks_the_power_budget_is_not_reproduced_as_no_speed_gate_waives_it(
    tmp_path: Path, defect: str
) -> None:
    bench = await Bench(tmp_path).build({})
    refusals = (defect, "p50_gain_below_threshold")
    bench.gate = AgentXRefusingGate(bench.handle(Role.GATE), bench.toolbox, refusals)

    choice = await bench.selector().select(await _root_candidates(bench))

    [check] = choice.checks
    assert not check.reproduced and check.refused_by == (defect,)
    assert check.waived == ("p50_gain_below_threshold",)
    assert choice.chosen is None


async def test_a_remeasured_root_that_fails_the_accuracy_gate_is_not_eligible(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({})
    gate = bench.handle(Role.GATE)
    bench.gate = RefusingAccuracyGate(gate, bench.toolbox, InferenceXRule(gate, CONC), bench.toolbox)

    choice = await bench.selector().select(await _root_candidates(bench))

    [check] = choice.checks
    assert check.reproduced and not check.accuracy_passed
    assert choice.chosen is None
    assert choice.reason.startswith("no candidate passed the final validation: integration accuracy failed")


async def test_a_cold_start_that_dropped_requests_is_not_reproduced(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({frozenset({"i1"}): {MAIN_POINT: 1040.0}})
    gate = bench.handle(Role.GATE)
    rule = InferenceXRule(gate, CONC)
    bench.gate = DroppingRequestsGate(gate, bench.toolbox, rule, bench.toolbox)

    choice = await bench.selector().select(bench.candidates(both=False))

    check = choice.checks[0]
    assert check.reproduced is False and check.accuracy_passed and check.regression_passed
    assert check.refused_by == (DROPPED_REQUESTS,)
    assert choice.chosen is None


@pytest.mark.parametrize("root", [False, True], ids=["commit", "root"])
async def test_a_cold_start_over_the_latency_budget_is_not_reproduced_even_on_the_root(
    tmp_path: Path, root: bool
) -> None:
    bench = await Bench(tmp_path).build({frozenset({"i1"}): {MAIN_POINT: 1040.0}})
    gate = bench.handle(Role.GATE)
    bench.gate = LatencyVetoGate(gate, bench.toolbox, ScriptableRule(gate, CONC, 1000.0), bench.toolbox)
    candidates = await _root_candidates(bench) if root else bench.candidates(both=False)

    choice = await bench.selector().select(candidates)

    [check] = choice.checks
    assert not check.reproduced and check.accuracy_passed and check.refused_by == (LATENCY_BUDGET_EXCEEDED,)
    assert check.waived == ((GAIN_BELOW_THRESHOLD,) if root else ())
    assert choice.chosen is None


#: What the AgentX cold starts of :class:`ColdStartRule` are judged against, as the commit's record.
AGENTX_RECORD = {
    GRADED_INTVTY_P50: 100.0,
    GRADED_INTVTY: 100.0,
    TOTAL_TOKEN_THROUGHPUT: 5000.0,
    DECODE_SPEED_P50: 100.0,
    GRADED_DURATION: 1800.0,
    GRADED_ERROR_RATE: 0.0,
    GRADED_UNSERVED_REQUESTS: 0.0,
    GRADED_REQUESTS_TOTAL: 500.0,
}


@dataclass(frozen=True)
class ColdStartRule(AgentXRule):
    """The AgentX rule on cold starts that gain 3% on P50 interactivity and differ from the record by what ``starts``
    gives, one entry per test in the order the gate reads them; a test of ``root`` reads what the bench's
    baseline does and is none of them; the comparison is the real one. The bench's toolbox
    accepts every test of an InferenceX campaign with its eval round, which ``accuracy_round`` says here too."""

    accuracy_round = True
    root: str = ""
    starts: tuple[dict[str, float], ...] = ()
    seen: list[str] = field(default_factory=list)

    async def first(self, record: TestRecord, parent: Mapping[str, float], root: Mapping[str, float]) -> Judgement:
        return await super().first(record, AGENTX_RECORD, {})

    async def retest(
        self, first: Judgement, record: TestRecord, parent: Mapping[str, float], root: Mapping[str, float]
    ) -> Judgement:
        return await super().retest(first, record, AGENTX_RECORD, {})

    def _reading(self, record: TestRecord) -> dict[str, float]:
        if record.request.parent_commit == self.root:
            return {**AGENTX_RECORD, GRADED_INTVTY_P50: BASELINE_VALUE}
        if record.request_id not in self.seen:
            self.seen.append(record.request_id)
        return {**AGENTX_RECORD, GRADED_INTVTY_P50: 103.0, **self.starts[self.seen.index(record.request_id)]}


def _cold_starts(bench: Bench, *starts: dict[str, float]) -> ColdStartRule:
    """The bench's gate on the AgentX rule, whose cold starts read ``starts``."""

    rule = ColdStartRule(AgentXObjective.P50_INTERACTIVITY, root=bench.root, starts=starts)
    bench.gate = session_gate(bench.handle(Role.GATE), bench.toolbox, rule)
    return rule


P90_LOW, P90_HELD = {GRADED_INTVTY: 90.0}, {GRADED_INTVTY: 97.0}
TOTAL_LOW = {TOTAL_TOKEN_THROUGHPUT: 4500.0}
UNSERVED = {GRADED_ERROR_RATE: 2.0, GRADED_UNSERVED_REQUESTS: 10.0}
INACCURATE = {GRADED_ERROR_RATE: 12.0}


@pytest.mark.parametrize(
    ("starts", "reproduced", "refused_by"),
    [
        ((P90_LOW, P90_HELD, P90_HELD), True, ()),
        ((P90_LOW, P90_HELD, P90_LOW), False, ("p90_regressed",)),
        ((P90_LOW, P90_HELD, TOTAL_LOW), False, ("p90_regressed", "total_regressed")),
        ((P90_LOW, P90_LOW), False, ("p90_regressed",)),
        ((P90_HELD,), True, ()),
        ((P90_LOW, UNSERVED), False, ("p90_regressed", "extra_failed_requests")),
        ((P90_LOW, P90_HELD, UNSERVED), False, ("extra_failed_requests",)),
        ((P90_LOW, INACCURATE), False, ("p90_regressed",)),
        ((P90_LOW, P90_HELD, INACCURATE), False, ()),
    ],
    ids=[
        "two-of-three-hold",
        "two-of-three-break",
        "two-of-three-break-another",
        "both-break",
        "first-holds",
        "retest-fails-requests",
        "third-fails-requests",
        "retest-inaccurate",
        "third-inaccurate",
    ],
)
async def test_a_guard_one_of_two_cold_starts_broke_is_settled_by_a_third(
    tmp_path: Path, starts: tuple[dict[str, float], ...], reproduced: bool, refused_by: tuple[str, ...]
) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    rule = _cold_starts(bench, *starts)

    choice = await bench.selector(replace(WORKLOAD, inferencex=None)).select(bench.candidates(both=False))

    [check] = choice.checks
    if len(starts) == 3 and starts[-1] == INACCURATE:
        assert check.reproduced and check.accuracy_passed and not check.error_rate_passed
        assert "too many requests failed" in choice.reason
    else:
        assert check.reproduced is reproduced
    assert check.refused_by == refused_by
    assert (choice.chosen is not None) is reproduced
    assert len(rule.seen) == len(starts)


async def test_a_final_begun_again_reads_the_third_cold_start_it_asked_for(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    rule = _cold_starts(bench, P90_LOW, P90_HELD, P90_HELD)
    guards = frozenset({"p90_regressed"})
    request = integration_test_request(TestKind.TEST, Purpose.FINAL, bench.commits["i1"])
    first = await bench.tests.submit(request)

    judgement = await bench.gate.compare_by_majority(first, guards)

    assert await bench.gate.compare_by_majority(first, guards) == judgement
    assert judgement.request_ids == tuple(rule.seen) and len(rule.seen) == 3
    assert judgement.recorded_value[GRADED_INTVTY] == pytest.approx((90.0 + 97.0 + 97.0) / 3)
    assert judgement.gain_pct == pytest.approx(3.0)


def _leg_of(rule: ColdStartRule, tests: float) -> FinalWindow:
    """The window of a leg that holds ``tests`` cold starts, each as long as it is priced; a leg begins with those
    earlier legs read behind it."""

    before, seconds = len(rule.seen), 100.0
    return FinalWindow(
        START + tests * seconds, lambda: START + max(min(len(rule.seen), 2) - before, 0) * seconds, seconds
    )


async def test_a_leg_too_short_for_the_third_cold_start_leaves_that_test_alone_to_the_next(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    rule = _cold_starts(bench, P90_LOW, P90_HELD, P90_HELD)
    candidates, agentx = bench.candidates(both=False), replace(WORKLOAD, inferencex=None)
    left = {"integration": (REPRODUCTION,)}

    bench.keep_root()
    first = _leg_of(rule, 2.5)
    with pytest.raises(FinalUnfinished) as unfinished:
        await bench.selector(agentx).select(candidates, first)
    assert unfinished.value.left == left and len(rule.seen) == 2
    assert first.progressed, "the next leg has one test less to run than this one had"
    assert first.left["integration"][REPRODUCTION] == (100.0, 100.0), "the third test alone"

    shorter = _leg_of(rule, 0.5)
    with pytest.raises(FinalUnfinished) as unfinished:
        await bench.selector(agentx).select(candidates, shorter)
    assert unfinished.value.left == left and len(rule.seen) == 2 and not shorter.progressed
    assert shorter.on_another_node()[0] == 400.0, "a leg on another node runs all three, and the root"

    last = _leg_of(rule, 1.0)
    choice = await bench.selector(agentx).select(candidates, last)

    assert choice.chosen == candidates.integration and last.progressed
    assert len(rule.seen) == 3 and bench.final_kinds() == ONE_OF_EACH, "no test that had ended ran again"


async def test_two_candidates_that_both_need_a_third_cold_start_end_in_legs_of_one_length(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    lows = {bench.commits["i1"]: 0, bench.commits["c7"]: 0}

    class LowFirst(ColdStartRule):
        """The first cold start of each commit breaks the P90 guard, and every later one keeps it."""

        def _reading(self, record: TestRecord) -> dict[str, float]:
            if record.request.parent_commit == self.root:
                return {**AGENTX_RECORD, GRADED_INTVTY_P50: BASELINE_VALUE}
            first = record.request.retest_of is None
            if record.request_id not in self.seen:
                self.seen.append(record.request_id)
                lows[record.request.parent_commit] += first
            return {**AGENTX_RECORD, GRADED_INTVTY_P50: 103.0, **(P90_LOW if first else P90_HELD)}

    rule = LowFirst(AgentXObjective.P50_INTERACTIVITY, root=bench.root)
    bench.gate = session_gate(bench.handle(Role.GATE), bench.toolbox, rule)
    selector = bench.selector(replace(WORKLOAD, inferencex=None))
    seconds = 100.0

    def leg() -> FinalWindow:
        before = len(rule.seen)
        return FinalWindow(START + 4.5 * seconds, lambda: START + (len(rule.seen) - before) * seconds, seconds)

    bench.keep_root()
    window = leg()
    with pytest.raises(FinalUnfinished):
        await selector.select(bench.candidates(), window)
    assert window.progressed

    choice = await selector.select(bench.candidates(), leg())

    assert choice.chosen is not None and all(check.reproduced for check in choice.checks)
    assert set(lows.values()) == {1} and len(rule.seen) == 6, "three cold starts of each, over both legs"


async def test_legs_on_two_nodes_in_turn_that_each_defer_the_third_cold_start_do_not_go_on_for_ever(
    tmp_path: Path,
) -> None:
    """A cold start is a node's: the second leg measures the first two again, and has nothing the first had not."""

    bench = await Bench(tmp_path).build(CURVES)
    rule = _cold_starts(bench, P90_LOW, P90_HELD, P90_LOW, P90_HELD, P90_LOW, P90_HELD, P90_HELD)
    candidates, agentx = bench.candidates(both=False), replace(WORKLOAD, inferencex=None)
    priced, grace, begun = 6000.0, 600.0, [0]
    clock = Clock(now=lambda: START + (len(rule.seen) - begun[0]) * priced)

    async def leg(node: str, tests: float) -> str:
        bench.keep_root(node)
        begun[0] = len(rule.seen)
        until = START + tests * priced
        watch, window = LegWatch(SessionLayout(tmp_path), clock, until + grace), FinalWindow(until, clock.now, priced)
        with pytest.raises(FinalUnfinished):
            await bench.selector(agentx, node).select(candidates, window)
        return watch.without_headway(window)

    assert await leg("node-a", 2.5) == "", "the two tests no leg had run are kept"
    said = await leg("node-b", 2.5)

    assert "measured again what a leg on another node had" in said
    assert f"so a leg needs {round((4 * priced + grace) / 60)} minutes" in said
    begun[0] = len(rule.seen)
    window = FinalWindow(START + 4 * priced, clock.now, priced)
    choice = await bench.selector(agentx, "node-c").select(candidates, window)
    assert choice.chosen == candidates.integration, "a leg of that length ends FINAL on any node"


async def test_a_final_carried_on_asks_again_for_a_third_cold_start_that_did_not_measure(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    rule = _cold_starts(bench, P90_LOW, P90_HELD, P90_HELD)
    lost: list[str] = []

    def third(request: TestRequest) -> bool:
        if request.purpose is Purpose.CONFIRM and len(rule.seen) == 2 and not lost:
            lost.append(request.request_id or "")
        return request.request_id in lost

    bench.toolbox.script(third, [Fate.MEASUREMENT])
    selector, candidates = bench.selector(replace(WORKLOAD, inferencex=None)), bench.candidates(both=False)
    bench.regression.pooled = 9
    bench.keep_root()
    window = FinalWindow(START + 200.0, lambda: START, 100.0)
    with pytest.raises(FinalUnfinished) as unfinished:
        await selector.select(candidates, window)
    assert unfinished.value.left == {"integration": (REGRESSION,)} and lost and len(rule.seen) == 2

    bench.regression.pooled = 0
    choice = await selector.select(candidates)

    assert choice.chosen == candidates.integration
    assert len(rule.seen) == 3 and lost[0] not in rule.seen and bench.final_kinds() == ONE_OF_EACH


async def test_a_third_cold_start_can_resolve_a_cache_difference(tmp_path: Path, monkeypatch) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    rule = _cold_starts(bench, P90_LOW, P90_HELD, P90_HELD)

    def result(request_id: str, state: str) -> TestResult:
        return TestResult(request_id, Validity.SUCCEEDED, jit_cache=(JitCacheState("aiter_jit", state),))

    async def results(request_ids: Sequence[str]) -> list[TestResult]:
        if request_ids and all(request_id in rule.seen for request_id in request_ids):
            return [
                result(request_id, "miss" if rule.seen.index(request_id) == 2 else "hit") for request_id in request_ids
            ]
        return [result("parent-hit", "hit"), result("parent-miss", "miss")]

    monkeypatch.setattr(bench.gate, "_results", results)
    selector = bench.selector(replace(WORKLOAD, inferencex=None))
    choice = await selector.select(bench.candidates(both=False))

    [check] = choice.checks
    assert choice.chosen is not None and len(rule.seen) == 3
    assert check.cache_states_differ == ()


async def test_a_final_cut_in_its_third_cold_start_withdraws_it_and_the_next_runs_that_test_alone(
    tmp_path: Path, monkeypatch
) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    rule = _cold_starts(bench, P90_LOW, P90_HELD, P90_HELD)
    original = bench.toolbox.submit_test
    pending = asyncio.Event()
    third_id = ""

    async def hold_third(request: TestRequest) -> str:
        nonlocal third_id
        if request.purpose is Purpose.CONFIRM and len(rule.seen) == 2:
            bench.toolbox.executor.gate.clear()
            third_id = await original(request)
            pending.set()
            return third_id
        return await original(request)

    monkeypatch.setattr(bench.toolbox, "submit_test", hold_third)
    selector = bench.selector(replace(WORKLOAD, inferencex=None))
    task = asyncio.create_task(selector.select(bench.candidates(both=False)))
    try:
        await asyncio.wait_for(pending.wait(), timeout=10)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert third_id in bench.toolbox.withdrawn
    monkeypatch.setattr(bench.toolbox, "submit_test", original)
    bench.toolbox.executor.gate.set()
    choice = await bench.selector(replace(WORKLOAD, inferencex=None)).select(bench.candidates(both=False))

    assert choice.chosen is not None and bench.final_kinds() == ONE_OF_EACH, "the first two are read back"
    assert len(rule.seen) == 3 and third_id not in rule.seen


class ColdCacheGate(GateService):
    """The rule gate's session service, whose every comparison found the candidate met the compiled-code cache cold
    where its record's tests met it warm; the comparison is otherwise the real one."""

    async def compare(self, request_id: str) -> Judgement:
        return replace(await super().compare(request_id), cache_states_differ=("aiter_jit: miss vs hit",))


async def test_a_reproduction_whose_judgement_is_flagged_keeps_the_flag_on_its_candidates_check(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({frozenset({"i1"}): {MAIN_POINT: 1040.0}})
    gate = bench.handle(Role.GATE)
    bench.gate = ColdCacheGate(gate, bench.toolbox, InferenceXRule(gate, CONC), bench.toolbox)

    choice = await bench.selector().select(bench.candidates(both=False))

    (check,) = choice.checks
    assert check.reproduced and check.cache_states_differ == ("aiter_jit: miss vs hit",)


class CrashedSweepTests(SessionTests):
    """Session tests whose sweeps all end ``candidate_failed`` after measuring every conc; a failure double, not a
    placeholder."""

    async def result(self, request: TestRequest) -> TestResult:
        measured = await super().result(request)
        if request.kind is not TestKind.SWEEP:
            return measured
        return replace(
            measured,
            validity=Validity.CANDIDATE_FAILED,
            failure_class=FailureClass.CANDIDATE,
            failure_reason="server crashed",
        )


async def test_a_sweep_that_crashed_leaves_the_candidate_compared_at_the_primary_conc_alone(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({frozenset({"i1"}): {MAIN_POINT: 1040.0}})
    bench.tests = CrashedSweepTests(bench.toolbox, bench.time.clock)

    choice = await bench.selector().select(bench.candidates(both=False))

    [check] = choice.checks
    assert choice.chosen == check.candidate and check.reproduced and check.accuracy_passed
    assert (dict(check.curve), check.error) == ({CONC: pytest.approx(1040.0)}, "")
    assert check.degraded_concs == ()
    assert "the sweep of integration ended candidate_failed (server crashed)" in choice.reason


async def test_final_waits_for_its_validation_however_long_it_runs(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({frozenset({"i1"}): {MAIN_POINT: 1040.0}})
    bench.toolbox.executor.gate.clear()
    selecting = asyncio.ensure_future(bench.selector().select(bench.candidates(both=False)))

    await bench.time.sleep(VALIDATION_SECONDS)
    bench.toolbox.executor.gate.set()
    choice = await selecting

    assert choice.chosen == bench.candidates().integration and not choice.checks[0].error


async def test_a_cancelled_final_takes_its_tests_back(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({})
    bench.toolbox.executor.gate.clear()
    selecting = asyncio.ensure_future(bench.selector().select(bench.candidates(both=False)))
    while len(bench.final_tests()) < 2:
        await asyncio.sleep(0.01)

    selecting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await selecting

    assert bench.toolbox.withdrawn.keys() == bench.final_tests().keys() | bench.root_starts().keys()


async def test_a_cancelled_final_ends_once_every_test_is_taken_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The root's test is taken back at once, and the candidate's some time later."""

    bench = await Bench(tmp_path).build({})
    bench.toolbox.executor.gate.clear()
    cancel = bench.toolbox.cancel

    async def slowly(request_id: str) -> CancelOutcome:
        if request_id in bench.final_tests():
            await asyncio.sleep(0.2)
        return await cancel(request_id)

    monkeypatch.setattr(bench.toolbox, "cancel", slowly)
    selecting = asyncio.ensure_future(bench.selector().select(bench.candidates(both=False)))
    while len(bench.final_tests()) < 2 or not bench.root_starts():
        await asyncio.sleep(0.01)

    selecting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await selecting

    assert bench.toolbox.withdrawn.keys() == bench.final_tests().keys() | bench.root_starts().keys()


async def test_a_withdrawn_test_cancels_the_candidates_other_measurements(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({})
    bench.toolbox.executor.gate.clear()
    selecting = asyncio.ensure_future(bench.selector().select(bench.candidates(both=False)))
    while len(bench.final_tests()) < 2:
        await asyncio.sleep(0.01)
    [sweep] = [rid for rid, request in bench.final_tests().items() if request.kind is TestKind.SWEEP]

    await bench.toolbox.cancel(sweep)
    while len(bench.toolbox.withdrawn) < 2:
        await asyncio.sleep(0.01)
    bench.toolbox.executor.gate.set()  # the root's cold start is none of the candidate's
    choice = await selecting

    assert "withdrawn" in choice.checks[0].error
    assert bench.toolbox.withdrawn.keys() == bench.final_tests().keys()


#: What the root of :func:`_opened_low` reads by the time of FINAL.
ROOT_BESIDE = 1080.0


async def _opened_low(tmp_path: Path) -> Bench:
    """A bench whose integration head cold-starts at 1100, and whose root, recorded at 1000 as the session opened,
    reads 1080 by the time of FINAL."""

    curves: Curves = {frozenset({"i1"}): {MAIN_POINT: 1100.0}}
    bench = await Bench(tmp_path).build(curves)
    curves[frozenset()] = {MAIN_POINT: ROOT_BESIDE}
    return bench


def _recorded_at(candidates: FinalCandidates, value: float) -> FinalCandidates:
    return replace(candidates, integration=replace(candidates.integration, recorded_value=value))


async def test_a_baseline_measured_low_as_the_session_opened_does_not_raise_the_gain(tmp_path: Path) -> None:
    bench = await _opened_low(tmp_path)

    choice = await bench.selector().select(_recorded_at(bench.candidates(both=False), 1100.0))

    [check] = choice.checks
    assert choice.chosen == check.candidate
    assert choice.root == RootBeside(BASELINE_VALUE, pytest.approx(ROOT_BESIDE), pytest.approx(ROOT_BESIDE))
    assert check.gain_pct == pytest.approx((1100.0 / ROOT_BESIDE - 1.0) * 100.0), "over the root beside it, not 10 %"
    [start] = bench.root_starts().values()
    assert (start.kind, start.accuracy) == (TestKind.TEST, True)


async def test_a_root_measured_low_beside_the_candidates_does_not_raise_the_gain(tmp_path: Path) -> None:
    curves = dict(CURVES)
    bench = await Bench(tmp_path).build(curves)
    curves[frozenset()] = {MAIN_POINT: BASELINE_VALUE * 0.9}

    choice = await bench.selector().select(bench.candidates())

    assert choice.root == RootBeside(BASELINE_VALUE, pytest.approx(BASELINE_VALUE * 0.9), BASELINE_VALUE)
    assert [check.gain_pct for check in choice.checks] == [pytest.approx(4.0), pytest.approx(6.0)]
    assert len(bench.root_starts()) == 1


async def test_a_root_that_cannot_be_measured_leaves_the_gain_unsaid_and_the_choice_as_it_is(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    bench.commits["root"] = bench.root
    bench.fail("root", Fate.MEASUREMENT)

    choice = await bench.selector().select(bench.candidates(both=False))

    [check] = choice.checks
    assert choice.chosen == check.candidate and choice.root is not None and choice.root.value is None
    assert check.gain_pct is None and check.curve[CONC] == pytest.approx(1040.0)
    assert "measurement_failed" in choice.root.error and len(bench.root_starts()) == 1
    assert f"the root was not measured beside the candidates: {choice.root.error}" in caplog.text


async def test_a_candidate_that_is_the_root_is_what_the_other_one_s_gain_is_over(tmp_path: Path) -> None:
    curves: Curves = {frozenset({"c7"}): {MAIN_POINT: 1060.0}}
    bench = await Bench(tmp_path).build(curves)
    curves[frozenset()] = {MAIN_POINT: 1020.0}
    root = (await _root_candidates(bench)).integration

    choice = await bench.selector().select(replace(bench.candidates(), integration=root))

    of_root, of_branch = choice.checks
    assert choice.root is not None and choice.root.value == of_root.curve[CONC] == pytest.approx(1020.0)
    assert (of_root.gain_pct, of_branch.gain_pct) == (pytest.approx(0.0), pytest.approx((1060 / 1020 - 1) * 100))
    assert [test.kind for test in bench.root_starts().values()].count(TestKind.TEST) == 1, "its reproduction alone"


@pytest.mark.parametrize(
    ("fault", "says"), [("extra_failed_requests", "refused by extra_failed_requests"), ("", "accuracy failed")]
)
async def test_a_candidate_that_is_the_root_and_that_the_gate_refuses_is_nothing_to_take_a_gain_over(
    tmp_path: Path, fault: str, says: str
) -> None:
    curves: Curves = {}
    bench = await Bench(tmp_path).build(curves)
    curves[frozenset()] = {MAIN_POINT: BASELINE_VALUE * 0.8}
    gate = bench.handle(Role.GATE)
    if fault:
        bench.gate = AgentXRefusingGate(gate, bench.toolbox, (fault,))
    else:
        bench.gate = RefusingAccuracyGate(gate, bench.toolbox, InferenceXRule(gate, CONC), bench.toolbox)
    root = (await _root_candidates(bench)).integration

    choice = await bench.selector().select(replace(bench.candidates(), integration=root))

    assert choice.root is not None and choice.root.reference is None and says in choice.root.error
    assert [check.gain_pct for check in choice.checks] == [None, None]
