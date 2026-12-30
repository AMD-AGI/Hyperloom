# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import dataclasses

import pytest

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.common.perf_metric import (
    DECODE_SPEED_P50,
    GRADED_INTVTY_P50,
    TPOT_P50_MS,
)
from hyperloom.contracts.measurement import JitCacheState, Purpose, TestKind, TestRequest
from hyperloom.contracts.recipe import LaunchConfig, Recipe, RecipeDelta
from hyperloom.contracts.gate import AccuracyGrade, NotMeasured, ResultUnverified
from hyperloom.contracts.judgement import Verdict
from hyperloom.contracts.blackboard import Role, Writer
from hyperloom.contracts.blackboard.interfaces import NotRecorded
from hyperloom.contracts.blackboard.records import LineageEvent
from hyperloom.contracts.blackboard.vocab import INTEGRATION_BRANCH, LineageKind
from hyperloom.blackboard import LocalBlackboard
from hyperloom.blackboard.tests.factories import delta
from hyperloom.rulegate import regression
from hyperloom.common.agentx_objective import DECODE_SPEED_BELOW_ROOT, AgentXObjective
from hyperloom.rulegate.accuracy import agentx_accuracy_grade
from hyperloom.rulegate.power import PowerBudget
from hyperloom.rulegate.rules import AgentXRule, InferenceXRule, root_values
from hyperloom.rulegate.service import GateService
from hyperloom.tests.fakes import RecordingVerifier, quick_polls  # noqa: F401
from hyperloom.toolbox.tests.fake import FakeToolbox
from hyperloom.toolbox.tests.fake_model import (
    DEFAULT_DIRECTIONS,
    Direction,
    Fate,
    FakeToolboxConfig,
    NoiseModel,
)

ROOT, CONC = "c0", 64
RECIPE = Recipe("rocm/vllm@sha256:" + "c" * 64, LaunchConfig(server_args="--max-num-seqs 128"))
QUIET = NoiseModel(node_bias_median=0.0, node_bias_p90=0.0, test_noise_sigma=0.0)
FAST, FLAT, WRONG, SLOW_DECODE = (delta(f"--max-num-seqs {n}") for n in (256, 136, 512, 192))
EFFECTS = {
    FAST.fingerprint(): 0.05,
    WRONG.fingerprint(): 0.05,
    FLAT.fingerprint(): 0.005,
    SLOW_DECODE.fingerprint(): 0.08,
}


def _request(
    purpose: Purpose,
    change: RecipeDelta | None = None,
    *,
    kind: TestKind = TestKind.TEST,
    concurrency: tuple[int, ...] = (),
) -> TestRequest:
    return TestRequest(
        kind=kind,
        purpose=purpose,
        branch_id=INTEGRATION_BRANCH,
        parent_commit=ROOT,
        delta=change or RecipeDelta(),
        accuracy=True,
        concurrency=concurrency,
    )


class _Session:
    """The scheduler's side of a session: it submits tests to the fake toolbox and asks the gate about them.

    Nothing is measured before the first drain; from then on every test is measured as soon as it is queued.
    """

    def __init__(self, root, accuracy_score: float = 0.93, *, agentx: bool = False, directions=None):
        self.agentx = agentx
        self.toolbox = FakeToolbox(
            FakeToolboxConfig(
                noise=QUIET,
                directions=dict(directions or DEFAULT_DIRECTIONS),
                accuracy_metric=ACCURACY_METRICS[0],
                effects=EFFECTS,
                accuracy_score=accuracy_score,
                accuracy_scores={WRONG.fingerprint(): 0.80},
            ),
            blackboard=LocalBlackboard(root, Writer(Role.TOOLBOX, "toolbox")),
            autorun=False,
        )
        self.scheduler = LocalBlackboard(root, Writer(Role.SCHEDULER, "scheduler"))
        self.blackboard = LocalBlackboard(root, Writer(Role.GATE, "gate"))
        self.verifier = RecordingVerifier()
        self.gate = self.new_gate()

    def new_gate(self) -> GateService:
        rule = AgentXRule(AgentXObjective.P50_INTERACTIVITY) if self.agentx else InferenceXRule(self.blackboard, CONC)
        return GateService(self.blackboard, self.toolbox, rule, self.verifier)

    async def record_root(self) -> None:
        event = LineageEvent(LineageKind.ROOT, INTEGRATION_BRANCH, commit_id=ROOT, recipe_digest=RECIPE.digest())
        await self.scheduler.record_lineage(event)

    async def root_tests(self, failing: int = 0) -> list[str]:
        """PRELUDE's root tests, measured, the first ``failing`` of them failing to measure."""
        await self.record_root()
        count = await self.gate.baseline_test_count()
        ids = [await self.toolbox.submit_test(_request(Purpose.BASELINE)) for _ in range(count)]
        self.toolbox.script(lambda request: request.request_id in ids[:failing], [Fate.MEASUREMENT])
        await self.toolbox.drain()
        return ids

    def retests(self) -> list[TestRequest]:
        return [request for request in self.toolbox.requests.values() if request.purpose is Purpose.CONFIRM]


@pytest.fixture
async def session(tmp_path):
    session = _Session(tmp_path / "blackboard")
    await session.gate.establish_baseline(ROOT, await session.root_tests())
    yield session
    await session.toolbox.close()


async def test_prelude_sets_the_bar_from_the_root_tests_that_measured(tmp_path):
    session = _Session(tmp_path / "blackboard")
    ids = await session.root_tests(failing=1)

    record = await session.gate.establish_baseline(ROOT, ids)

    assert record.request_ids == tuple(ids[1:])
    assert await session.blackboard.baseline() == record
    assert session.verifier.asked == ids[1:]
    await session.toolbox.close()


async def test_prelude_with_a_root_test_that_does_not_re_verify_sets_no_bar(tmp_path):
    session = _Session(tmp_path / "blackboard")
    ids = await session.root_tests()
    session.verifier.rejects = frozenset(ids[1:2])

    with pytest.raises(ResultUnverified, match=f"{ids[1]} did not re-verify"):
        await session.gate.establish_baseline(ROOT, ids)
    with pytest.raises(NotRecorded):
        await session.blackboard.baseline()
    await session.toolbox.close()


async def test_prelude_on_root_tests_scoring_below_the_floor_sets_no_bar(tmp_path):
    session = _Session(tmp_path / "blackboard", accuracy_score=0.3)
    ids = await session.root_tests()

    with pytest.raises(NotMeasured, match="below the floor"):
        await session.gate.establish_baseline(ROOT, ids)
    await session.toolbox.close()


@pytest.mark.parametrize("agentx", [False, True], ids=["inferencex", "agentx"])
async def test_prelude_on_root_tests_that_do_not_keep_the_power_budget_sets_no_bar(tmp_path, agentx):
    """The fake toolbox's rounds report no power, so under a budget every root test is unmeasured."""
    session = _Session(tmp_path / "blackboard", agentx=agentx)
    budget = PowerBudget(total_w=4000.0)
    held = (
        AgentXRule(AgentXObjective.P50_INTERACTIVITY, budget)
        if agentx
        else InferenceXRule(session.blackboard, CONC, budget)
    )
    session.gate = GateService(session.blackboard, session.toolbox, held, session.verifier)
    ids = await session.root_tests()

    with pytest.raises(NotMeasured, match=f"the root test {ids[0]} is power_unmeasured"):
        await session.gate.establish_baseline(ROOT, ids)
    with pytest.raises(NotRecorded):
        await session.blackboard.baseline()
    await session.toolbox.close()


async def test_prelude_with_one_root_test_measured_sets_no_bar(tmp_path):
    session = _Session(tmp_path / "blackboard")
    ids = await session.root_tests(failing=2)

    with pytest.raises(NotMeasured, match="1 of 3 root tests measured"):
        await session.gate.establish_baseline(ROOT, ids)
    await session.toolbox.close()


async def test_the_gate_reads_a_test_in_flight_again_after_the_poll_interval(tmp_path, monkeypatch):
    session = _Session(tmp_path / "blackboard", agentx=True)
    await session.record_root()
    request_id = await session.toolbox.submit_test(_request(Purpose.BASELINE))
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        await session.toolbox.drain()

    monkeypatch.setattr(regression, "sleep", sleep)

    await session.gate.establish_baseline(ROOT, [request_id])

    assert slept == [regression.POLL_SECONDS]
    await session.toolbox.close()


async def test_an_agentx_prelude_asks_for_one_root_test(tmp_path):
    session = _Session(tmp_path / "blackboard", agentx=True)

    assert await session.gate.baseline_test_count() == 1
    assert len(await session.root_tests()) == 1
    await session.toolbox.close()


async def test_an_agentx_gate_asks_for_no_confirm_ahead_of_a_judgement(tmp_path):
    session = _Session(tmp_path / "blackboard", agentx=True)
    await session.record_root()
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FAST))

    assert await session.gate.request_confirm(merge) == ""
    assert session.retests() == []
    await session.toolbox.close()


async def _agentx_root_test(session: _Session, fate: Fate | None = None) -> str:
    """The one root test PRELUDE submits for an AgentX baseline, measured or failing as ``fate`` says."""
    await session.record_root()
    request_id = await session.toolbox.submit_test(_request(Purpose.BASELINE))
    if fate is not None:
        session.toolbox.script(lambda request: request.request_id == request_id, [fate])
    await session.toolbox.drain()
    return request_id


async def test_an_agentx_baseline_is_one_root_test_and_names_it(tmp_path):
    session = _Session(tmp_path / "blackboard", agentx=True)
    request_id = await _agentx_root_test(session)

    record = await session.gate.establish_baseline(ROOT, [request_id])

    measured = (await session.blackboard.record(request_id)).result
    assert record.request_ids == (request_id,)
    metrics = measured.rounds[-1].metrics
    assert record.values == {**metrics, DECODE_SPEED_P50: pytest.approx(1000.0 / metrics[TPOT_P50_MS])}
    assert record.threshold_pct == {GRADED_INTVTY_P50: 2.0}
    assert session.verifier.asked == [request_id]
    assert await session.blackboard.baseline() == record
    await session.toolbox.close()


async def test_an_agentx_root_test_that_did_not_measure_anchors_nothing(tmp_path):
    session = _Session(tmp_path / "blackboard", agentx=True)
    request_id = await _agentx_root_test(session, Fate.MEASUREMENT)

    with pytest.raises(NotMeasured, match="0 of 1 root tests measured; the baseline needs 1"):
        await session.gate.establish_baseline(ROOT, [request_id])
    await session.toolbox.close()


async def test_an_agentx_gate_holds_a_gain_to_the_root_s_decode_speed(tmp_path):
    """A faster candidate whose median TPOT rises 8% gains on P50 interactivity and falls below the root's decode
    speed: the gate reads the root's baseline for it, and the retest blocks the gain."""
    session = _Session(
        tmp_path / "blackboard", agentx=True, directions={**DEFAULT_DIRECTIONS, TPOT_P50_MS: Direction.UP}
    )
    await session.gate.establish_baseline(ROOT, [await _agentx_root_test(session)])
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, SLOW_DECODE))

    judgement = await session.gate.compare(merge)

    assert judgement.verdict is Verdict.BLOCKED
    assert DECODE_SPEED_BELOW_ROOT in judgement.refused_by
    await session.toolbox.close()


async def test_a_test_of_the_root_unchanged_is_not_held_to_the_root(tmp_path):
    session = _Session(tmp_path / "blackboard", agentx=True)
    baseline = await session.gate.establish_baseline(ROOT, [await _agentx_root_test(session)])
    root = await session.toolbox.submit_test(_request(Purpose.FINAL))
    child = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FAST))
    await session.toolbox.drain()

    assert await root_values(session.blackboard, await session.blackboard.record(root)) == {}
    assert await root_values(session.blackboard, await session.blackboard.record(child)) == baseline.values
    await session.toolbox.close()


async def test_a_merge_gain_counts_once_another_node_repeats_it(session):
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FAST))

    judgement = await session.gate.compare(merge)

    (retest,) = session.retests()
    assert (judgement.verdict, judgement.request_ids) == (Verdict.IMPROVED, (merge, retest.request_id))
    assert retest.avoid_nodes == ((await session.blackboard.record(merge)).result.sandbox.node_name,)
    assert session.verifier.asked[-2:] == [merge, retest.request_id]


async def test_a_merge_whose_retest_does_not_re_verify_cannot_be_judged(session):
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FAST))
    await session.gate.compare(merge)
    (retest,) = session.retests()
    session.verifier.rejects = frozenset({retest.request_id})

    with pytest.raises(NotMeasured, match=f"{retest.request_id} did not re-verify"):
        await session.new_gate().compare(merge)


async def test_a_flat_merge_is_judged_without_a_retest(session):
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FLAT))

    assert (await session.gate.compare(merge)).verdict is Verdict.FLAT
    assert session.retests() == []


async def test_a_reading_is_what_one_test_measured_with_no_retest_whatever_its_speed(session):
    root = await session.toolbox.submit_test(_request(Purpose.FINAL))
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FAST))

    read, faster = await session.gate.reading(root), await session.gate.reading(merge)

    metric = (await session.gate.compare(root)).recorded_value
    assert read == metric and session.retests() == []
    assert faster["output_throughput"] > read["output_throughput"]


async def test_a_test_that_failed_its_accuracy_gives_no_reading(session):
    wrong = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, WRONG))

    with pytest.raises(NotMeasured, match="its accuracy failed"):
        await session.gate.reading(wrong)


async def test_asking_again_after_a_restart_reuses_the_retest_asked_for(session):
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FAST))
    judgement = await session.gate.compare(merge)

    assert await session.new_gate().compare(merge) == judgement
    assert len(session.retests()) == 1


async def test_a_confirm_asked_before_the_first_is_measured_is_the_retest_its_gain_is_judged_with(session):
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FAST))

    confirm = await session.gate.request_confirm(merge)
    judgement = await session.gate.compare(merge)

    (retest,) = session.retests()
    assert (retest.request_id, retest.retest_of) == (confirm, merge)
    assert (judgement.verdict, judgement.request_ids) == (Verdict.IMPROVED, (merge, confirm))


async def test_a_flat_first_is_judged_without_the_confirm_asked_ahead_of_it(session):
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FLAT))

    confirm = await session.gate.request_confirm(merge)
    judgement = await session.gate.compare(merge)

    assert (judgement.verdict, judgement.request_ids) == (Verdict.FLAT, (merge,))
    assert [retest.request_id for retest in session.retests()] == [confirm]


async def test_a_withdrawn_test_is_not_measured(tmp_path):
    session = _Session(tmp_path / "blackboard")
    await session.record_root()
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FAST))
    await session.toolbox.cancel(merge)

    with pytest.raises(NotMeasured, match="withdrawn"):
        await session.gate.compare(merge)
    await session.toolbox.close()


async def test_a_merge_measured_off_the_graded_concurrency_is_not_measured(session):
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FAST, concurrency=(CONC // 8,)))

    with pytest.raises(NotMeasured, match=f"no measure-phase round at concurrency {CONC}"):
        await session.gate.compare(merge)


@pytest.mark.parametrize(("change", "passes"), [(FAST, True), (WRONG, False)], ids=["accurate", "inaccurate"])
async def test_an_accuracy_test_is_judged_on_its_eval_score(session, change, passes):
    check = await session.toolbox.submit_test(_request(Purpose.ACCURACY, change, kind=TestKind.ACCURACY))

    assert await session.gate.accuracy_passes(check) is passes


@pytest.mark.parametrize(
    ("score", "floor", "root", "refused"),
    [
        (0.93, 0.90, 0.975, ""),
        (0.92, 0.90, 0.975, "GSM8K accuracy 0.920 is more than 0.05 below the root's 0.975"),
        (0.899, 0.90, 0.93, "GSM8K accuracy 0.899 is below the floor 0.90"),
        (0.93, 0.94, 0.96, "GSM8K accuracy 0.930 is below the floor 0.94"),
        (0.81, 0.5, 0.85, ""),
        (0.79, 0.5, 0.85, "GSM8K accuracy 0.790 is more than 0.05 below the root's 0.850"),
        (0.90, 0.90, None, ""),
    ],
)
def test_an_agentx_score_is_held_to_the_floor_and_to_the_allowed_drop_under_the_root(score, floor, root, refused):
    assert agentx_accuracy_grade(score, floor, root) == AccuracyGrade(not refused, score, refused)


async def test_an_accuracy_test_that_does_not_re_verify_is_not_judged(session):
    check = await session.toolbox.submit_test(_request(Purpose.ACCURACY, FAST, kind=TestKind.ACCURACY))
    session.verifier.rejects = frozenset({check})

    with pytest.raises(ResultUnverified):
        await session.gate.accuracy_passes(check)


def _with_cache_states(session: _Session, states: dict[str, str]) -> None:
    """Every record the gate reads carries the compiled-code cache state ``states`` names for its request, ``"hit"``
    for any other: as hosted results record what their signed manifests state."""
    read = session.blackboard.record

    async def record(request_id: str):
        found = await read(request_id)
        if found.result is None:
            return found
        state = JitCacheState("aiter_jit", states.get(request_id, "hit"))
        return dataclasses.replace(found, result=dataclasses.replace(found.result, jit_cache=(state,)))

    session.blackboard.record = record  # type: ignore[method-assign]


async def test_a_candidate_that_met_the_cache_cold_while_its_parents_tests_met_it_warm_is_flagged(session):
    merge = await session.toolbox.submit_test(_request(Purpose.INTEGRATION, FLAT))
    _with_cache_states(session, {merge: "miss"})

    judgement = await session.gate.compare(merge)

    assert judgement.verdict is Verdict.FLAT, "the flag changes no verdict"
    assert judgement.cache_states_differ == ("aiter_jit: miss vs hit",)
