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
from hyperloom_multibranch.contracts.judgement import ACCURACY_SCORE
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


async def test_an_agentx_baseline_is_its_one_root_test(session):
    root_test = await session.measured("b0", metrics=AGENTX)

    record = await write_agentx_baseline(session.gate, ROOT, root_test, AgentXObjective.P50_INTERACTIVITY)

    assert (record.values, record.request_ids, record.dispersion_pct) == (AGENTX_READING, ("b0",), {})
    assert record.threshold_pct == {GRADED_INTVTY_P50: 2.0}
    assert (record.source, record.wall_seconds) == ("", None)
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
    root_test = await session.measured("b0", metrics=partial)
    with pytest.raises(UnreadableResult, match=dropped):
        await write_agentx_baseline(session.gate, ROOT, root_test, objective)


@pytest.mark.parametrize("objective", list(AgentXObjective))
async def test_an_agentx_root_test_without_output_throughput_still_anchors_the_session(session, objective):
    partial = {key: value for key, value in AGENTX.items() if key != GRADED_OUTPUT}
    root_test = await session.measured("b0", metrics=partial)

    record = await write_agentx_baseline(session.gate, ROOT, root_test, objective)

    assert record.values == {**partial, DECODE_SPEED_P50: 40.0}


async def test_a_p50_interactivity_root_test_without_a_tpot_has_no_decode_speed_and_anchors_nothing(session):
    partial = {key: value for key, value in AGENTX.items() if key != TPOT_P50_MS}
    root_test = await session.measured("b0", metrics=partial)
    with pytest.raises(UnreadableResult, match=DECODE_SPEED_P50):
        await write_agentx_baseline(session.gate, ROOT, root_test, AgentXObjective.P50_INTERACTIVITY)


async def test_a_total_throughput_root_test_without_a_tpot_still_anchors_the_session(session):
    partial = {key: value for key, value in AGENTX.items() if key != TPOT_P50_MS}
    root_test = await session.measured("b0", metrics=partial)

    record = await write_agentx_baseline(session.gate, ROOT, root_test, AgentXObjective.TOTAL_TOKEN_THROUGHPUT)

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
