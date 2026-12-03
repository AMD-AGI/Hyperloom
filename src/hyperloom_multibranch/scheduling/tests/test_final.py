# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FINAL: which heads are candidates, how a candidate is validated, and which one is picked."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.common.gain_math import gain_pct
from hyperloom.common.perf_metric import DECODE_SPEED_P50, GRADED_INTVTY_P50, TOTAL_TOKEN_THROUGHPUT, TPOT_P50_MS

from hyperloom.contracts.measurement import (
    FailureClass,
    Purpose,
    RoundValue,
    TestKind,
    TestRequest,
    TestResult,
    Validity,
)
from hyperloom.contracts.recipe import Recipe
from hyperloom.measure.compile import LocalBlobStore
from hyperloom_multibranch.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom_multibranch.contracts.blackboard import INTEGRATION_BRANCH, Role, Writer
from hyperloom_multibranch.contracts.blackboard.records import BaselineRecord, BranchProgress, LineageEvent
from hyperloom_multibranch.contracts.blackboard.vocab import LineageKind
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.codec import decode, encode
from hyperloom_multibranch.repo.git_repo import GitExperimentRepo
from hyperloom_multibranch.rulegate.gate import RuleGate
from hyperloom_multibranch.rulegate.inferencex import BASELINE_TESTS, DROPPED_REQUESTS, GAIN_BELOW_THRESHOLD
from hyperloom_multibranch.rulegate.agentx import AgentXObjective
from hyperloom_multibranch.rulegate.rules import AgentXRule, InferenceXRule
from hyperloom_multibranch.rulegate.service import GateService
from hyperloom.common.agentx_objective import DECODE_SPEED_BELOW_ROOT
from hyperloom_multibranch.scheduling.final import (
    BELOW_REPRODUCTION_TOLERANCE,
    CandidateCheck,
    FinalCandidate,
    FinalCandidates,
    FinalChoice,
    NONE_PASSED,
    PRIMARY_POINT_ONLY,
    FinalSelector,
    choose_candidates,
    pick_final,
    sweep_curve,
)
from hyperloom_multibranch.scheduling.settings import InferenceXShape, KernelOptimizer, Workload, sweep_concs
from hyperloom_multibranch.scheduling.requests import SessionChecks, SessionTests, integration_test_request
from hyperloom_multibranch.scheduling.tests.peer_fakes import (
    BASE_IMAGE_DIGEST,
    BASELINE_VALUE,
    MAIN_POINT,
    Curves,
    FakeRegressionCheck,
    NoForks,
    RecordingToolbox,
    VirtualClock,
    judged,
    recipe_effect,
    session_gate,
    tagged,
)
from hyperloom_multibranch.tests.fakes import quick_polls  # noqa: F401
from hyperloom_multibranch.toolbox.tests.fake_model import Fate

METRIC = "output_throughput"
CONC = 64
WORKLOAD = Workload("org/model", "vllm", 8, CONC, "fp8", "mi355x", KernelOptimizer.FORGE, InferenceXShape(1024, 1024))
START = 100.0
#: Far longer than FINAL's reserve of any budget the tests set.
VALIDATION_SECONDS = 24 * 3600.0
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
        progress, _row(INTEGRATION_BRANCH, bench.root, 1040.0), METRIC, bench.repo, await bench.baseline()
    )

    assert candidates.integration == FinalCandidate("integration", INTEGRATION_BRANCH, bench.root, 1040.0, root=True)
    assert candidates.best_branch == FinalCandidate("best_branch", "b01", bench.commits["i1"], 1100.0)
    assert candidates.baseline_value == BASELINE_VALUE


async def test_the_branch_whose_recipe_the_integration_head_already_carries_is_no_candidate(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    twin = await bench.commit_on("b03", "i1", 1040.0)
    progress = (_row("b02", bench.commits["c7"], 1060.0), _row("b03", twin, 1200.0))

    candidates = await choose_candidates(
        progress, _row(INTEGRATION_BRANCH, bench.commits["i1"], 1040.0), METRIC, bench.repo, await bench.baseline()
    )

    assert twin != bench.commits["i1"]
    assert candidates.best_branch == FinalCandidate("best_branch", "b02", bench.commits["c7"], 1060.0)


async def test_without_a_committed_branch_only_the_integration_head_is_a_candidate(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    rows = (_row(INTEGRATION_BRANCH, bench.root, 1040.0), _row("b01", "c0", None, commits=0))

    candidates = await choose_candidates(
        rows, _row(INTEGRATION_BRANCH, bench.root, None), METRIC, bench.repo, await bench.baseline()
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


class AgentXRefusingGate(GateService):
    """The rule gate's session service on the AgentX rule, which judges every cold start 2% below its record and
    refused by ``refused_by``; a failure double, not a placeholder. The fake toolbox measures no AgentX error rate, so
    the accuracy gate passes every test."""

    def __init__(self, blackboard: LocalBlackboard, toolbox: RecordingToolbox, refused_by: tuple[str, ...]) -> None:
        super().__init__(blackboard, toolbox, AgentXRule(AgentXObjective.P50_INTERACTIVITY), toolbox)
        self.refused_by = refused_by

    async def compare(self, request_id: str) -> Judgement:
        recorded = {METRIC: BASELINE_VALUE * 0.98}
        return Judgement(Verdict.REGRESSED, -2.0, 1.0, (request_id,), recorded, AccuracyVerdict.PASSED, self.refused_by)

    async def accuracy_passes(self, request_id: str) -> bool:
        return True


class InteractivityGate(GateService):
    """The rule gate's session service, whose judgement records the throughput the fake toolbox measured under the
    AgentX metric as well, as the AgentX rule records the metric it grades; the comparison is otherwise the real one."""

    async def compare(self, request_id: str) -> Judgement:
        judgement = await super().compare(request_id)
        recorded = {**judgement.recorded_value, GRADED_INTVTY_P50: judgement.recorded_value[METRIC]}
        return replace(judgement, recorded_value=recorded)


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
        self.settler = RuleGate(self.handle(Role.GATE), self.repo, NoForks(), self.toolbox)
        self.scheduler = scheduler
        for branch, tag, value in (("b01", "i1", 1040.0), ("b02", "c7", 1060.0)):
            self.commits[tag] = await self.commit_on(branch, tag, value)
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

    def candidates(self, both: bool = True, baseline_values: dict[str, float] | None = None) -> FinalCandidates:
        integration = replace(INTEGRATION, commit=self.commits["i1"])
        branch = replace(BRANCH, commit=self.commits["c7"]) if both else None
        return FinalCandidates(integration, branch, BASELINE_VALUE, baseline_values or {})

    async def baseline(self) -> BaselineRecord:
        return await self.handle(Role.OBSERVER).baseline()

    def selector(self, workload: Workload = WORKLOAD) -> FinalSelector:
        return FinalSelector(SessionChecks(self.tests, self.gate, self.regression), workload, 1)

    def fail(self, tag: str, fate: Fate, kind: TestKind | None = None) -> None:
        """Every FINAL test of ``tag``'s commit (of ``kind`` when given) ends in ``fate``."""

        commit = self.commits[tag]

        def matches(request: TestRequest) -> bool:
            final = request.purpose is Purpose.FINAL and request.parent_commit == commit
            return final and kind in (None, request.kind)

        self.toolbox.script(matches, [fate] * 4)

    def final_tests(self) -> dict[str, TestRequest]:
        return {rid: test for rid, test in self.toolbox.requests.items() if test.purpose is Purpose.FINAL}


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
    bench.gate = InteractivityGate(gate, bench.toolbox, InferenceXRule(gate, CONC), bench.toolbox)

    choice = await bench.selector(replace(WORKLOAD, inferencex=None)).select(bench.candidates())

    assert sorted(test.kind for test in bench.final_tests().values()) == [TestKind.TEST, TestKind.TEST]
    assert (choice.chosen, choice.metric) == (bench.candidates().best_branch, GRADED_INTVTY_P50)
    assert choice.reason == (
        f"the higher {GRADED_INTVTY_P50} at conc {CONC} (best_branch 1060.00, integration 1040.00); {PRIMARY_POINT_ONLY}"
    )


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
    return await choose_candidates((integration,), integration, METRIC, bench.repo, await bench.baseline())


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


ROOT_DECODE_SPEED = 50.0
#: An AgentX workload graded on P50 interactivity, whose guards hold decode speed.
AGENTX = replace(WORKLOAD, inferencex=None)
ROOT_BASELINE = {GRADED_INTVTY_P50: BASELINE_VALUE, DECODE_SPEED_P50: ROOT_DECODE_SPEED}


class DecodeSpeedGate(InteractivityGate):
    """The rule gate's session service, whose judgement records the throughput the fake toolbox measured under either
    AgentX objective's metric and the P50 decode speed ``speeds`` names for the commit the test measured, none for a
    commit it does not name; the comparison is otherwise the real one."""

    def __init__(self, bench: Bench, speeds: dict[str, float]) -> None:
        gate = bench.handle(Role.GATE)
        super().__init__(gate, bench.toolbox, InferenceXRule(gate, CONC), bench.toolbox)
        self.measured = bench.toolbox
        self.speeds = speeds

    async def compare(self, request_id: str) -> Judgement:
        judgement = await super().compare(request_id)
        recorded = {**judgement.recorded_value, TOTAL_TOKEN_THROUGHPUT: judgement.recorded_value[METRIC]}
        speed = self.speeds.get(self.measured.requests[request_id].parent_commit)
        if speed is not None:
            recorded[DECODE_SPEED_P50] = speed
        return replace(judgement, recorded_value=recorded)


async def _decode_speed_bench(tmp_path: Path, integration: float | None, branch: float | None) -> Bench:
    """A bench whose integration head (recorded at 1040) and higher best branch (1060) reproduce at those decode speeds
    in percent of the root's, ``None`` for one that reports none."""

    bench = await Bench(tmp_path).build(CURVES)
    speeds = {
        bench.commits[tag]: ROOT_DECODE_SPEED * (1.0 + pct / 100.0)
        for tag, pct in (("i1", integration), ("c7", branch))
        if pct is not None
    }
    bench.gate = DecodeSpeedGate(bench, speeds)
    return bench


async def test_a_candidate_whose_decode_speed_fell_more_than_the_floor_below_the_root_is_refused(
    tmp_path: Path,
) -> None:
    bench = await _decode_speed_bench(tmp_path, 0.0, -6.0)

    choice = await bench.selector(AGENTX).select(bench.candidates(baseline_values=ROOT_BASELINE))

    integration, branch = choice.checks
    assert choice.chosen == bench.candidates().integration
    assert branch.reproduced and branch.accuracy_passed and branch.regression_passed and not branch.eligible
    assert branch.below_root == (DECODE_SPEED_BELOW_ROOT,) and branch.decode_speed_pct == pytest.approx(-6.0)
    assert branch.refusal == f"{DECODE_SPEED_BELOW_ROOT} (-6.0% against the root's decode speed)"
    assert integration.eligible and integration.below_root == () and integration.decode_speed_pct == pytest.approx(0)


async def test_a_candidate_whose_decode_speed_stayed_within_the_floor_of_the_root_is_eligible(tmp_path: Path) -> None:
    bench = await _decode_speed_bench(tmp_path, 0.0, -4.0)

    choice = await bench.selector(AGENTX).select(bench.candidates(baseline_values=ROOT_BASELINE))

    assert choice.chosen == bench.candidates().best_branch
    assert choice.checks[1].below_root == () and choice.checks[1].decode_speed_pct == pytest.approx(-4.0)


async def test_when_every_candidate_is_below_the_roots_decode_speed_nothing_is_chosen_and_the_reason_says_why(
    tmp_path: Path,
) -> None:
    bench = await _decode_speed_bench(tmp_path, -8.0, None)

    choice = await bench.selector(AGENTX).select(bench.candidates(baseline_values=ROOT_BASELINE))

    assert choice.chosen is None
    assert [check.below_root for check in choice.checks] == [(DECODE_SPEED_BELOW_ROOT,)] * 2
    assert choice.reason.startswith(
        f"{NONE_PASSED}: integration {DECODE_SPEED_BELOW_ROOT} (-8.0% against the root's decode speed); "
        f"best_branch {DECODE_SPEED_BELOW_ROOT} (none reported against the root's decode speed)"
    )


async def test_the_root_is_not_held_to_its_own_decode_speed(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({})
    bench.gate = DecodeSpeedGate(bench, {bench.root: ROOT_DECODE_SPEED * 0.8})
    candidates = replace(await _root_candidates(bench), baseline_values=ROOT_BASELINE)

    choice = await bench.selector(AGENTX).select(candidates)

    [check] = choice.checks
    assert choice.chosen == candidates.integration
    assert check.below_root == () and check.decode_speed_pct is None


async def test_a_baseline_without_a_decode_speed_holds_no_candidate_to_one(tmp_path: Path) -> None:
    bench = await _decode_speed_bench(tmp_path, 0.0, -20.0)

    choice = await bench.selector(AGENTX).select(bench.candidates(baseline_values={GRADED_INTVTY_P50: BASELINE_VALUE}))

    assert choice.chosen == bench.candidates().best_branch
    assert [(check.below_root, check.decode_speed_pct) for check in choice.checks] == [((), None)] * 2


async def test_a_baseline_written_before_the_decode_speed_has_it_derived_from_its_tpot(tmp_path: Path) -> None:
    bench = await _decode_speed_bench(tmp_path, 0.0, -6.0)
    older = {GRADED_INTVTY_P50: BASELINE_VALUE, TPOT_P50_MS: 1000.0 / ROOT_DECODE_SPEED}

    choice = await bench.selector(AGENTX).select(bench.candidates(baseline_values=older))

    assert choice.chosen == bench.candidates().integration
    assert choice.checks[1].below_root == (DECODE_SPEED_BELOW_ROOT,)


@pytest.mark.parametrize(
    "workload",
    [replace(AGENTX, agentx_objective=AgentXObjective.TOTAL_TOKEN_THROUGHPUT), WORKLOAD],
    ids=["total_token_throughput", "inferencex"],
)
async def test_a_workload_whose_objective_does_not_guard_decode_speed_holds_no_candidate_to_the_roots(
    tmp_path: Path, workload: Workload
) -> None:
    bench = await _decode_speed_bench(tmp_path, 0.0, -20.0)
    baseline = {**ROOT_BASELINE, workload.metric: BASELINE_VALUE}

    choice = await bench.selector(workload).select(bench.candidates(baseline_values=baseline))

    assert choice.chosen == bench.candidates().best_branch
    assert [(check.below_root, check.decode_speed_pct) for check in choice.checks] == [((), None)] * 2


def test_a_check_recorded_before_the_decode_speed_check_reads_as_one_it_did_not_refuse() -> None:
    check = CandidateCheck(INTEGRATION, {}, True, True, True, gain_pct=4.0)
    stored = encode(FinalChoice(INTEGRATION, (check,), "the higher", METRIC, CONC))
    for field_name in ("decode_speed_pct", "below_root"):
        del stored["checks"][0][field_name]

    [read] = decode(FinalChoice, stored).checks

    assert read == check and read.eligible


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
        await asyncio.sleep(0)

    selecting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await selecting

    assert bench.toolbox.withdrawn.keys() == bench.final_tests().keys()


async def test_a_withdrawn_test_cancels_the_candidates_other_measurements(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build({})
    bench.toolbox.executor.gate.clear()
    selecting = asyncio.ensure_future(bench.selector().select(bench.candidates(both=False)))
    while len(bench.final_tests()) < 2:
        await asyncio.sleep(0)
    [sweep] = [rid for rid, request in bench.final_tests().items() if request.kind is TestKind.SWEEP]

    await bench.toolbox.cancel(sweep)
    choice = await selecting

    assert "withdrawn" in choice.checks[0].error
    assert bench.toolbox.withdrawn.keys() == bench.final_tests().keys()
