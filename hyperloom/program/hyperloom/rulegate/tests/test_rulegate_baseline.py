# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import dataclasses

import pytest

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.common.perf_metric import (
    DECODE_SPEED_P50,
    GRADED_DURATION,
    GRADED_ERROR_RATE,
    GRADED_INTVTY,
    GRADED_INTVTY_P50,
    GRADED_OUTPUT,
    TOTAL_TOKEN_THROUGHPUT,
    TPOT_P50_MS,
)
from hyperloom.contracts.measurement import AccuracyValue, Purpose, RoundValue, TestKind, TestRequest
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.contracts.judgement import ACCURACY_SCORE
from hyperloom.contracts.blackboard import NotRecorded, Role, Writer
from hyperloom.contracts.blackboard.vocab import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import BaselineRecord
from hyperloom.blackboard import LocalBlackboard, codec
from hyperloom.blackboard.tests.factories import delta, result
from hyperloom.rulegate.accuracy import BaselineAccuracyError
from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom.rulegate.baseline import (
    BaselinePowerError,
    write_agentx_baseline,
    read_inferencex_baseline,
    write_inferencex_baseline,
)
from hyperloom.rulegate.power import (
    GPU_POWER_BUDGET_EXCEEDED,
    GPU_POWER_MAX_W,
    GPU_POWER_TOTAL_W,
    POWER_BUDGET_EXCEEDED,
    POWER_UNMEASURED,
    PowerBudget,
)
from hyperloom.rulegate.readings import UnreadableResult

ROOT = "c0"
CONC = 64
STRICT = ACCURACY_METRICS[0]
AGENTX = {
    GRADED_INTVTY_P50: 40.0,
    GRADED_INTVTY: 30.0,
    GRADED_OUTPUT: 900.0,
    GRADED_DURATION: 600.0,
    GRADED_ERROR_RATE: 1.0,
    TOTAL_TOKEN_THROUGHPUT: 4000.0,
    TPOT_P50_MS: 25.0,
}
#: What the gate reads from ``AGENTX``: the round metrics and the decode speed derived from their TPOT.
AGENTX_READING = {**AGENTX, DECODE_SPEED_P50: 40.0}


class _Session:
    """The toolbox writes the measured baselines; the gate reads them and writes the baseline record."""

    def __init__(self, root):
        self.toolbox = LocalBlackboard(root, Writer(Role.TOOLBOX, "toolbox"))
        self.gate = LocalBlackboard(root, Writer(Role.GATE, "gate"))

    async def measured(self, request_id, *, metrics, score=None, change=None, parent=ROOT, purpose=Purpose.BASELINE):
        await self.toolbox.write_request(
            TestRequest(
                kind=TestKind.TEST,
                purpose=purpose,
                branch_id=INTEGRATION_BRANCH,
                parent_commit=parent,
                delta=change or RecipeDelta(),
                accuracy=score is not None,
                request_id=request_id,
            )
        )
        rounds = (RoundValue("measure", CONC if score is not None else None, metrics),)
        accuracy = () if score is None else (AccuracyValue("gsm8k", STRICT, score),)
        measured = dataclasses.replace(result(request_id), rounds=rounds, accuracy=accuracy)
        await self.toolbox.write_result(measured)
        return await self.gate.record(request_id)

    async def inferencex(self, request_id, throughput, score=0.90, **fields):
        return await self.measured(request_id, metrics={GRADED_OUTPUT: throughput}, score=score, **fields)


@pytest.fixture
def session(tmp_path):
    return _Session(tmp_path / "blackboard")


async def _prelude(session, throughputs=(1000.0, 1010.0, 990.0), scores=(0.90, 0.91, 0.89)):
    baselines = [
        await session.inferencex(f"b{i}", t, s) for i, (t, s) in enumerate(zip(throughputs, scores, strict=True))
    ]
    return await write_inferencex_baseline(session.gate, ROOT, baselines, CONC)


async def test_the_prelude_baselines_become_the_record_the_gate_judges_by(session):
    record = await _prelude(session)

    assert record.values == {GRADED_OUTPUT: 1000.0, ACCURACY_SCORE: pytest.approx(0.90)}
    assert record.dispersion_pct == {GRADED_OUTPUT: pytest.approx(1.0)}
    assert record.threshold_pct == {GRADED_OUTPUT: pytest.approx(2.0)}
    assert record.request_ids == ("b0", "b1", "b2")
    assert await session.gate.baseline() == record
    baseline = await read_inferencex_baseline(session.gate)
    assert baseline.bar_pct == pytest.approx(2.0)
    assert baseline.accuracy == pytest.approx(0.90)


@pytest.mark.parametrize(
    ("throughputs", "scores", "error"),
    [((1000.0,), (0.90,), ValueError), ((1000.0, 1010.0), (0.45, 0.46), BaselineAccuracyError)],
    ids=["one-baseline", "score-below-floor"],
)
async def test_prelude_fails_on_too_few_baselines_or_an_eval_score_below_the_floor(session, throughputs, scores, error):
    with pytest.raises(error):
        await _prelude(session, throughputs, scores)


@pytest.mark.parametrize(
    "fields",
    [{"purpose": Purpose.EXPLORE, "change": delta()}, {"purpose": Purpose.HEALTH}, {"parent": "c1"}],
    ids=["a-candidate", "a-spot-check", "another-commit"],
)
async def test_only_a_prelude_baseline_of_the_root_is_a_baseline(session, fields):
    baselines = [await session.inferencex("b0", 1000.0), await session.inferencex("b1", 1010.0, **fields)]
    with pytest.raises(ValueError, match="is not a baseline test of the root"):
        await write_inferencex_baseline(session.gate, ROOT, baselines, CONC)


async def _agentx_root_tests(session, *metrics):
    """Root tests that measured ``metrics``, one after another; two alike for one reading."""
    readings = metrics if len(metrics) > 1 else metrics * 2
    return [await session.measured(f"b{i}", metrics=reading) for i, reading in enumerate(readings)]


async def test_an_agentx_baseline_is_the_median_of_its_root_tests_metric_by_metric(session):
    slow = {**AGENTX, GRADED_INTVTY_P50: 36.0, TOTAL_TOKEN_THROUGHPUT: 4100.0}
    without_output = {key: value for key, value in AGENTX.items() if key != GRADED_OUTPUT}
    root_tests = await _agentx_root_tests(session, slow, AGENTX, without_output)

    record = await write_agentx_baseline(session.gate, ROOT, root_tests, AgentXObjective.P50_INTERACTIVITY)

    assert record.values == {key: value for key, value in AGENTX_READING.items() if key != GRADED_OUTPUT}
    assert record.request_ids == ("b0", "b1", "b2")
    assert record.dispersion_pct == {GRADED_INTVTY_P50: pytest.approx(5.97, abs=0.01)}


async def test_an_agentx_baseline_of_two_tests_alike_is_what_they_read(session):
    root_tests = await _agentx_root_tests(session, AGENTX)

    record = await write_agentx_baseline(session.gate, ROOT, root_tests, AgentXObjective.P50_INTERACTIVITY)

    assert (record.values, record.request_ids) == (AGENTX_READING, ("b0", "b1"))
    assert record.dispersion_pct == {GRADED_INTVTY_P50: 0.0}
    assert record.threshold_pct == {GRADED_INTVTY_P50: 2.0}
    assert await session.gate.baseline() == record


@pytest.mark.parametrize(
    ("objective", "dropped"),
    [
        *((AgentXObjective.P50_INTERACTIVITY, key) for key in AGENTX if key not in (GRADED_OUTPUT, TPOT_P50_MS)),
        *((AgentXObjective.TOTAL_TOKEN_THROUGHPUT, key) for key in AGENTX if key not in (GRADED_OUTPUT, TPOT_P50_MS)),
    ],
)
async def test_an_agentx_root_test_without_what_every_comparison_reads_anchors_nothing(session, objective, dropped):
    partial = {key: value for key, value in AGENTX.items() if key != dropped}
    root_tests = await _agentx_root_tests(session, partial)
    with pytest.raises(UnreadableResult, match=dropped):
        await write_agentx_baseline(session.gate, ROOT, root_tests, objective)


@pytest.mark.parametrize("objective", list(AgentXObjective))
async def test_an_agentx_root_test_without_output_throughput_still_anchors_the_session(session, objective):
    partial = {key: value for key, value in AGENTX.items() if key != GRADED_OUTPUT}
    root_tests = await _agentx_root_tests(session, partial)

    record = await write_agentx_baseline(session.gate, ROOT, root_tests, objective)

    assert record.values == {**partial, DECODE_SPEED_P50: 40.0}


async def test_a_p50_interactivity_root_test_without_a_tpot_has_no_decode_speed_and_anchors_nothing(session):
    partial = {key: value for key, value in AGENTX.items() if key != TPOT_P50_MS}
    root_tests = await _agentx_root_tests(session, partial)
    with pytest.raises(UnreadableResult, match=DECODE_SPEED_P50):
        await write_agentx_baseline(session.gate, ROOT, root_tests, AgentXObjective.P50_INTERACTIVITY)


async def test_a_total_throughput_root_test_without_a_tpot_still_anchors_the_session(session):
    partial = {key: value for key, value in AGENTX.items() if key != TPOT_P50_MS}
    root_tests = await _agentx_root_tests(session, partial)

    record = await write_agentx_baseline(session.gate, ROOT, root_tests, AgentXObjective.TOTAL_TOKEN_THROUGHPUT)

    assert record.values == partial


async def test_a_total_throughput_agentx_baseline_sets_its_bar_on_total_token_throughput(session):
    root_tests = await _agentx_root_tests(session, {**AGENTX, TOTAL_TOKEN_THROUGHPUT: 5000.0})

    record = await write_agentx_baseline(session.gate, ROOT, root_tests, AgentXObjective.TOTAL_TOKEN_THROUGHPUT)

    assert record.threshold_pct == {TOTAL_TOKEN_THROUGHPUT: 2.0}
    assert record.values[TOTAL_TOKEN_THROUGHPUT] == 5000.0


def _powered(throughput: float, total: float | None, highest: float | None) -> dict[str, float]:
    """A round's metrics: its throughput and, where given, the two figures a power budget reads."""
    power = {GPU_POWER_TOTAL_W: total, GPU_POWER_MAX_W: highest}
    return {GRADED_OUTPUT: throughput, **{key: value for key, value in power.items() if value is not None}}


async def _powered_baselines(session, third=(3400.0, 860.0)):
    """Three root tests, the third drawing ``third`` in total and on its highest card (``None``: not measured)."""
    drawn = ((3300.0, 840.0), (3350.0, 850.0), third)
    return [
        await session.measured(f"b{i}", metrics=_powered(1000.0 + 10.0 * i, *power), score=0.90)
        for i, power in enumerate(drawn)
    ]


@pytest.mark.parametrize(
    "budget",
    [PowerBudget(total_w=3400.0), PowerBudget(per_gpu_w=860.0), PowerBudget(3400.0, 860.0)],
    ids=["total", "per-gpu", "both"],
)
async def test_baselines_that_all_keep_the_power_budget_anchor_the_session_as_without_one(session, budget):
    record = await write_inferencex_baseline(session.gate, ROOT, await _powered_baselines(session), CONC, budget)

    assert record.values == {GRADED_OUTPUT: 1010.0, ACCURACY_SCORE: pytest.approx(0.90)}
    assert record.request_ids == ("b0", "b1", "b2")
    assert await session.gate.baseline() == record


@pytest.mark.parametrize(
    ("budget", "defect", "ceilings"),
    [
        (PowerBudget(total_w=3399.0), POWER_BUDGET_EXCEEDED, "3399 W in total (--max-power-w)"),
        (PowerBudget(per_gpu_w=859.5), GPU_POWER_BUDGET_EXCEEDED, "859.5 W per GPU (--max-per-gpu-power-w)"),
        (
            PowerBudget(3399.0, 859.5),
            GPU_POWER_BUDGET_EXCEEDED,
            "3399 W in total (--max-power-w) and 859.5 W per GPU (--max-per-gpu-power-w)",
        ),
    ],
    ids=["total", "per-gpu", "both"],
)
async def test_one_baseline_over_the_power_budget_fails_prelude_naming_it_what_it_drew_and_the_budget(
    session, budget, defect, ceilings
):
    with pytest.raises(BaselinePowerError) as refusal:
        await write_inferencex_baseline(session.gate, ROOT, await _powered_baselines(session), CONC, budget)

    assert str(refusal.value) == (
        f"the root test b2 is {defect}: its serving cards drew 3400.0 W in total and 860.0 W on the highest card, "
        f"under a power budget of {ceilings}"
    )
    with pytest.raises(NotRecorded):
        await session.gate.baseline()


async def test_one_baseline_whose_power_was_not_measured_fails_prelude_under_a_budget_and_not_without_one(session):
    baselines = await _powered_baselines(session, third=(None, None))

    with pytest.raises(BaselinePowerError) as refusal:
        await write_inferencex_baseline(session.gate, ROOT, baselines, CONC, PowerBudget(total_w=4000.0))

    assert str(refusal.value) == (
        f"the root test b2 is {POWER_UNMEASURED}: its measured rounds report no valid power (see reasons in the power "
        "section of their report.json), under a power budget of 4000 W in total (--max-power-w)"
    )
    record = await write_inferencex_baseline(session.gate, ROOT, baselines, CONC)
    assert record.request_ids == ("b0", "b1", "b2")


async def test_a_baseline_the_bar_leaves_out_is_held_to_the_power_budget_too(session):
    """The third root test is far off the others, so the bar is read from the first two; it is still a root test."""
    baselines = [
        await session.measured("b0", metrics=_powered(6224.0, 3300.0, 840.0), score=0.90),
        await session.measured("b1", metrics=_powered(6217.0, 3350.0, 850.0), score=0.90),
        await session.measured("b2", metrics=_powered(5113.0, 3500.0, 900.0), score=0.90),
    ]
    with pytest.raises(BaselinePowerError, match="the root test b2 is gpu_power_budget_exceeded"):
        await write_inferencex_baseline(session.gate, ROOT, baselines, CONC, PowerBudget(per_gpu_w=860.0))


async def test_an_agentx_baseline_keeps_the_power_its_root_tests_drew_and_is_held_to_the_budget(session):
    drawn = {GPU_POWER_TOTAL_W: 3350.0, GPU_POWER_MAX_W: 850.0}
    root_tests = await _agentx_root_tests(session, {**AGENTX, **drawn})
    objective = AgentXObjective.P50_INTERACTIVITY

    record = await write_agentx_baseline(session.gate, ROOT, root_tests, objective, PowerBudget(3350.0, 850.0))

    assert record.values == {**AGENTX_READING, **drawn}
    with pytest.raises(BaselinePowerError, match="the root test b0 is power_budget_exceeded: .* 3350.0 W in total"):
        await write_agentx_baseline(session.gate, ROOT, root_tests, objective, PowerBudget(total_w=3349.0))


async def test_an_agentx_root_test_whose_power_was_not_measured_fails_prelude_only_under_a_budget(session):
    root_tests = await _agentx_root_tests(session, AGENTX)
    objective = AgentXObjective.P50_INTERACTIVITY

    with pytest.raises(BaselinePowerError, match="the root test b0 is power_unmeasured"):
        await write_agentx_baseline(session.gate, ROOT, root_tests, objective, PowerBudget(per_gpu_w=900.0))
    assert (await write_agentx_baseline(session.gate, ROOT, root_tests, objective)).values == AGENTX_READING


def test_a_baseline_written_with_the_short_prompt_floor_reads_back_without_it():
    stored = codec.encode(BaselineRecord(ROOT, AGENTX, {}, {GRADED_INTVTY_P50: 1.0}, ("b0",)))
    stored["short_prompt_floor"] = 3

    decoded = codec.decode(BaselineRecord, stored)

    assert decoded == BaselineRecord(ROOT, AGENTX, {}, {GRADED_INTVTY_P50: 1.0}, ("b0",))
