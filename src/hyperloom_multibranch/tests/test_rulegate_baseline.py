# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import dataclasses

import pytest

from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.common.perf_metric import (
    GRADED_DURATION,
    GRADED_ERROR_RATE,
    GRADED_INTVTY,
    GRADED_INTVTY_P50,
    GRADED_OUTPUT,
    TOTAL_TOKEN_THROUGHPUT,
)
from hyperloom.contracts.measurement import AccuracyValue, Purpose, RoundValue, TestKind, TestRequest
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom_multibranch.contracts.judgement import ACCURACY_SCORE, WARMUP_OUTPUT
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.blackboard.vocab import INTEGRATION_BRANCH
from hyperloom_multibranch.contracts.blackboard.records import BaselineRecord
from hyperloom_multibranch.blackboard import LocalBlackboard, codec
from hyperloom_multibranch.blackboard.tests.factories import delta, result
from hyperloom_multibranch.rulegate.accuracy import BaselineAccuracyError
from hyperloom_multibranch.rulegate.agentx import AgentXObjective
from hyperloom_multibranch.rulegate.baseline import (
    write_agentx_baseline,
    read_inferencex_baseline,
    write_inferencex_baseline,
)
from hyperloom_multibranch.rulegate.readings import UnreadableResult
from hyperloom_multibranch.tests.short_prompt_checks import short_prompt_check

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
}


class _Session:
    """The toolbox writes the measured baselines; the gate reads them and writes the baseline record."""

    def __init__(self, root):
        self.toolbox = LocalBlackboard(root, Writer(Role.TOOLBOX, "toolbox"))
        self.gate = LocalBlackboard(root, Writer(Role.GATE, "gate"))

    async def measured(
        self,
        request_id,
        *,
        metrics,
        score=None,
        change=None,
        parent=ROOT,
        purpose=Purpose.BASELINE,
        check=None,
        warmup=None,
    ):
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
        concurrency = CONC if score is not None else None
        rounds = (RoundValue("measure", concurrency, metrics),)
        if warmup is not None:
            rounds = (RoundValue("warmup", concurrency, {GRADED_OUTPUT: warmup}), *rounds)
        accuracy = () if score is None else (AccuracyValue("gsm8k", STRICT, score),)
        measured = dataclasses.replace(result(request_id), rounds=rounds, accuracy=accuracy)
        await self.toolbox.write_result(dataclasses.replace(measured, short_prompt_consistency=check))
        return await self.gate.record(request_id)

    async def inferencex(self, request_id, throughput, score=0.90, **fields):
        return await self.measured(request_id, metrics={GRADED_OUTPUT: throughput}, score=score, **fields)


@pytest.fixture
def session(tmp_path):
    return _Session(tmp_path / "blackboard")


async def _prelude(session, throughputs=(1000.0, 1010.0, 990.0), scores=(0.90, 0.91, 0.89), checks=None):
    checks = checks or (None,) * len(throughputs)
    baselines = [
        await session.inferencex(f"b{i}", t, s, check=c)
        for i, (t, s, c) in enumerate(zip(throughputs, scores, checks, strict=True))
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
    ("throughputs", "warmups", "warmup"),
    [
        ((1000.0, 1010.0, 990.0), (980.0, 990.0, 970.0), 980.0),
        ((6224.0, 6217.0, 5113.0), (6100.0, 6090.0, 3000.0), 6095.0),
        ((1000.0, 1010.0, 990.0), (980.0, None, 970.0), None),
    ],
    ids=["every-baseline", "one-left-out", "one-without-a-warmup"],
)
async def test_the_baseline_records_the_warmup_throughput_of_the_baselines_it_keeps(
    session, throughputs, warmups, warmup
):
    baselines = [
        await session.inferencex(f"b{i}", t, warmup=w)
        for i, (t, w) in enumerate(zip(throughputs, warmups, strict=True))
    ]

    record = await write_inferencex_baseline(session.gate, ROOT, baselines, CONC)

    assert record.values.get(WARMUP_OUTPUT) == (None if warmup is None else pytest.approx(warmup))


async def test_the_baseline_is_written_whatever_the_root_tests_short_prompt_checks_answered(session):
    checks = (short_prompt_check(0, 1, 0, 0, 0, 0), short_prompt_check(0, 0, 2, 0, 0, 0), None)

    record = await _prelude(session, checks=checks)

    assert record.request_ids == ("b0", "b1", "b2")
    assert await session.gate.baseline() == record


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


async def test_an_agentx_baseline_is_its_one_root_test(session):
    root_test = await session.measured("b0", metrics=AGENTX)

    record = await write_agentx_baseline(session.gate, ROOT, root_test, AgentXObjective.P50_INTERACTIVITY)

    assert (record.values, record.request_ids, record.dispersion_pct) == (AGENTX, ("b0",), {})
    assert record.threshold_pct == {GRADED_INTVTY_P50: 2.0}
    assert (record.source, record.wall_seconds) == ("", None)
    assert await session.gate.baseline() == record


@pytest.mark.parametrize(
    ("objective", "dropped"),
    [
        *((AgentXObjective.P50_INTERACTIVITY, key) for key in AGENTX if key != GRADED_OUTPUT),
        *((AgentXObjective.TOTAL_TOKEN_THROUGHPUT, key) for key in AGENTX if key != GRADED_OUTPUT),
    ],
)
async def test_an_agentx_root_test_without_what_every_comparison_reads_anchors_nothing(session, objective, dropped):
    partial = {key: value for key, value in AGENTX.items() if key != dropped}
    root_test = await session.measured("b0", metrics=partial)
    with pytest.raises(UnreadableResult, match=dropped):
        await write_agentx_baseline(session.gate, ROOT, root_test, objective)


@pytest.mark.parametrize("objective", list(AgentXObjective))
async def test_an_agentx_root_test_without_output_throughput_still_anchors_the_session(session, objective):
    partial = {key: value for key, value in AGENTX.items() if key != GRADED_OUTPUT}
    root_test = await session.measured("b0", metrics=partial)

    record = await write_agentx_baseline(session.gate, ROOT, root_test, objective)

    assert record.values == partial


async def test_a_total_throughput_agentx_baseline_sets_its_bar_on_total_token_throughput(session):
    root_test = await session.measured("b0", metrics={**AGENTX, TOTAL_TOKEN_THROUGHPUT: 5000.0})

    record = await write_agentx_baseline(session.gate, ROOT, root_test, AgentXObjective.TOTAL_TOKEN_THROUGHPUT)

    assert record.threshold_pct == {TOTAL_TOKEN_THROUGHPUT: 2.0}
    assert record.values[TOTAL_TOKEN_THROUGHPUT] == 5000.0


def test_a_baseline_written_before_it_named_a_source_reads_back_with_none():
    """An older record: no source or wall time, and the short-prompt floor the gate no longer writes."""

    stored = codec.encode(BaselineRecord(ROOT, AGENTX, {}, {GRADED_INTVTY_P50: 1.0}, ("b0",)))
    del stored["source"], stored["wall_seconds"]
    stored["short_prompt_floor"] = 3

    decoded = codec.decode(BaselineRecord, stored)

    assert decoded == BaselineRecord(ROOT, AGENTX, {}, {GRADED_INTVTY_P50: 1.0}, ("b0",))
