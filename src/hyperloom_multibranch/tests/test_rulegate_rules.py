# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from dataclasses import replace

import pytest

from hyperloom.common.gain_math import ACCURACY_METRICS, AGENTX_ERROR_RATE_THRESHOLD_PCT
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
from hyperloom.contracts.long_context import (
    LongContextResult,
    LongContextRoot,
)
from hyperloom.contracts.measurement import AccuracyValue, AttachmentRef, Purpose, RoundValue
from hyperloom.contracts.tests.long_context_checks import long_context_check
from hyperloom_multibranch.contracts.judgement import ACCURACY_SCORE, AccuracyVerdict, Judgement, Verdict
from hyperloom_multibranch.contracts.blackboard.records import BaselineRecord, TestRecord
from hyperloom_multibranch.blackboard.tests.factories import intent, request, result
from hyperloom_multibranch.rulegate.decision import Action, decide
from hyperloom_multibranch.rulegate.agentx import P50_BELOW_THRESHOLD, AgentXObjective
from hyperloom_multibranch.rulegate.fix_case import FIX_CASE_ID
from hyperloom_multibranch.rulegate.inferencex import DROPPED_REQUESTS, GAIN_BELOW_THRESHOLD, LONG_CONTEXT_DROPPED
from hyperloom_multibranch.rulegate.power import (
    GPU_POWER_BUDGET_EXCEEDED,
    GPU_POWER_MAX_W,
    GPU_POWER_TOTAL_W,
    POWER_BUDGET_EXCEEDED,
    POWER_UNMEASURED,
    PowerBudget,
)
from hyperloom_multibranch.rulegate.readings import UnreadableResult
from hyperloom_multibranch.rulegate.rules import (
    RETRACTION_ID,
    AgentXRule,
    InferenceXRule,
    ScriptableRule,
    lands_as_retraction,
    retest_request,
    retracts,
)
from hyperloom_multibranch.specialist.fix_check import declares_fix


def _measured(metrics: dict[str, float]) -> TestRecord:
    rounds = (RoundValue("measure", 8, {GRADED_INTVTY_P50: 40.0, **metrics}),)
    return TestRecord(request("r1", intent("s1", "c0")), replace(result("r1"), rounds=rounds))


@pytest.mark.parametrize(
    ("metrics", "passes"),
    [({GRADED_ERROR_RATE: 0.0}, True), ({GRADED_ERROR_RATE: AGENTX_ERROR_RATE_THRESHOLD_PCT + 1}, False), ({}, False)],
    ids=["clean", "erroring", "unreported"],
)
async def test_an_agentx_run_is_accurate_while_its_error_rate_stays_within_the_bar(metrics, passes):
    assert await AgentXRule(AgentXObjective.P50_INTERACTIVITY).accuracy_passes(_measured(metrics)) is passes


def _unscored(purpose: Purpose, accuracy: bool) -> TestRecord:
    retest_of = "r0" if purpose is Purpose.CONFIRM else None
    asked = replace(request("r1", intent("s1", "c0")), purpose=purpose, accuracy=accuracy, retest_of=retest_of)
    rounds = (RoundValue("measure", 64, {GRADED_OUTPUT: 1000.0}, failed_requests=0),)
    return TestRecord(asked, replace(result("r1"), rounds=rounds, accuracy=()))


@pytest.mark.parametrize(
    ("purpose", "accuracy"),
    [
        (Purpose.EXPLORE, True),
        (Purpose.CONFIRM, True),
        (Purpose.INTEGRATION, True),
        (Purpose.FINAL, True),
        (Purpose.CONFIRM, False),
        (Purpose.INTEGRATION, False),
    ],
)
async def test_an_inferencex_test_without_a_score_is_unreadable_unless_it_is_an_explore_that_skipped_its_eval(
    purpose, accuracy
):
    with pytest.raises(UnreadableResult, match="no eval score"):
        await InferenceXRule(_Baseline(), 64).first(_unscored(purpose, accuracy), {GRADED_OUTPUT: 1000.0}, {})


PARENT = {GRADED_OUTPUT: 1000.0}


class _Baseline:
    """The session's baseline record."""

    def __init__(self, values: dict[str, float] | None = None):
        values = values or {GRADED_OUTPUT: 1000.0, ACCURACY_SCORE: 0.90}
        self.record = BaselineRecord("c0", values, {}, {GRADED_OUTPUT: 2.0}, ("b0", "b1", "b2"))

    async def baseline(self):
        return self.record


def _checked(throughput, *, request_id="r1", retest_of=None, long_context=None) -> TestRecord:
    purpose = Purpose.EXPLORE if retest_of is None else Purpose.CONFIRM
    asked = replace(request(request_id, intent("s1", "c0")), purpose=purpose, accuracy=True, retest_of=retest_of)
    rounds = (RoundValue("measure", 64, {GRADED_OUTPUT: throughput}, failed_requests=0),)
    scores = (AccuracyValue("gsm8k", ACCURACY_METRICS[0], 0.90),)
    measured = replace(result(request_id), rounds=rounds, accuracy=scores, long_context=long_context)
    return TestRecord(asked, measured)


SHA = "a" * 64
TASK = "niah_single"
#: 64 of 64 on the root: the lower end of its 95% interval is 0.94, so a candidate is refused below 58 of 64.
ROOT = LongContextRoot(SHA, ("b0", "b1", "b2"), 64, 64, 1.0, 0.94, 1.0)


def _long_context(passed, *, root=ROOT, sha=SHA, errored=0, n=64) -> LongContextResult:
    """A check of ``n`` prompts, the first ``passed`` passed and the last ``errored`` not answered."""
    return long_context_check(n, passed, errored=errored, sha=sha, root=root)


@pytest.mark.parametrize(
    ("check", "refused"),
    [
        (_long_context(57), True),
        (_long_context(58), False),
        (_long_context(10, root=None), False),
        (_long_context(10, sha="b" * 64), False),
        (_long_context(10, errored=1), False),
        (None, False),
    ],
    ids=["below-the-bar", "at-the-bar", "no-root-reading", "another-prompt-set", "incomplete", "no-check"],
)
async def test_an_inferencex_candidate_is_refused_on_a_long_context_drop_beyond_the_checks_noise(check, refused):
    judgement = await InferenceXRule(_Baseline(), 64).first(_checked(1000.0, long_context=check), PARENT, {})

    assert (LONG_CONTEXT_DROPPED in judgement.refused_by) is refused
    assert judgement.verdict is (Verdict.REGRESSED if refused else Verdict.FLAT)


async def test_a_gain_with_a_long_context_drop_on_both_measurements_is_blocked():
    rule = InferenceXRule(_Baseline(), 64)
    first = await rule.first(_checked(1100.0, long_context=_long_context(50)), PARENT, {})
    assert first.verdict is Verdict.NEEDS_CONFIRM and first.refused_by == (LONG_CONTEXT_DROPPED,)

    retest = _checked(1100.0, request_id="r2", retest_of="r1", long_context=_long_context(50))
    settled = await rule.retest(first, retest, PARENT, {})

    assert (settled.verdict, decide(settled)) == (Verdict.BLOCKED, Action.DIAGNOSE)


def test_a_retest_asked_before_its_first_has_a_result_runs_on_any_node():
    unmeasured = replace(_checked(1100.0), result=None)

    retest = retest_request(unmeasured, InferenceXRule(None, 64))

    assert (retest.retest_of, retest.avoid_nodes, retest.purpose) == ("r1", (), Purpose.CONFIRM)


def _refused(verdict: Verdict, accuracy: AccuracyVerdict, *refused_by: str) -> Judgement:
    return Judgement(verdict, -4.0, 1.0, ("r1",), {GRADED_OUTPUT: 96.0}, accuracy, refused_by)


@pytest.mark.parametrize(
    ("rule", "judgement", "lands"),
    [
        (InferenceXRule(None, 64), _refused(Verdict.REGRESSED, AccuracyVerdict.PASSED, GAIN_BELOW_THRESHOLD), True),
        (InferenceXRule(None, 64), _refused(Verdict.FLAT, AccuracyVerdict.PASSED, GAIN_BELOW_THRESHOLD), True),
        (
            AgentXRule(AgentXObjective.P50_INTERACTIVITY),
            _refused(Verdict.REGRESSED, AccuracyVerdict.PASSED, "p90_regressed", P50_BELOW_THRESHOLD),
            True,
        ),
        (InferenceXRule(None, 64), _refused(Verdict.REGRESSED, AccuracyVerdict.FAILED, GAIN_BELOW_THRESHOLD), False),
        (InferenceXRule(None, 64), _refused(Verdict.REGRESSED, AccuracyVerdict.NOT_MEASURED), False),
        (InferenceXRule(None, 64), _refused(Verdict.REGRESSED, AccuracyVerdict.PASSED, LONG_CONTEXT_DROPPED), False),
        (InferenceXRule(None, 64), _refused(Verdict.REGRESSED, AccuracyVerdict.PASSED, DROPPED_REQUESTS), False),
        (
            AgentXRule(AgentXObjective.P50_INTERACTIVITY),
            _refused(Verdict.REGRESSED, AccuracyVerdict.PASSED, "extra_failed_requests"),
            False,
        ),
        (
            InferenceXRule(None, 64, PowerBudget(per_gpu_w=900.0)),
            _refused(Verdict.REGRESSED, AccuracyVerdict.PASSED, GPU_POWER_BUDGET_EXCEEDED, GAIN_BELOW_THRESHOLD),
            False,
        ),
        (
            AgentXRule(AgentXObjective.P50_INTERACTIVITY, PowerBudget(total_w=3000.0)),
            _refused(Verdict.REGRESSED, AccuracyVerdict.PASSED, POWER_BUDGET_EXCEEDED, P50_BELOW_THRESHOLD),
            False,
        ),
        (InferenceXRule(None, 64), _refused(Verdict.NEEDS_CONFIRM, AccuracyVerdict.PASSED), False),
    ],
    ids=[
        "slower",
        "flat",
        "agentx-slower",
        "accuracy-failed",
        "accuracy-unmeasured",
        "long-context-dropped",
        "dropped-requests",
        "agentx-failed-requests",
        "over-the-power-budget",
        "agentx-over-the-power-budget",
        "provisional",
    ],
)
def test_a_retraction_lands_when_only_the_speed_gates_refused_it_on_passed_accuracy(rule, judgement, lands):
    assert lands_as_retraction(_checked(96.0, long_context=_long_context(64)), judgement, rule) is lands


def test_an_agentx_retraction_whose_long_context_check_drops_does_not_land():
    slower = _refused(Verdict.REGRESSED, AccuracyVerdict.PASSED, P50_BELOW_THRESHOLD)

    assert not lands_as_retraction(
        _checked(96.0, long_context=_long_context(57)), slower, AgentXRule(AgentXObjective.P50_INTERACTIVITY)
    )


def _retraction_record(long_context, forced: bool = True) -> TestRecord:
    record = _checked(96.0, long_context=long_context)
    marked = (AttachmentRef(RETRACTION_ID, "file", "b" * 64),)
    asked = replace(record.request, attachments=marked, long_context_check=forced)
    return replace(record, request=asked)


@pytest.mark.parametrize(
    ("record", "counts"),
    [
        (_retraction_record(_long_context(64)), True),
        (_retraction_record(_long_context(64), forced=False), False),
        (_retraction_record(_long_context(63, errored=1)), False),
        (_retraction_record(None), False),
    ],
    ids=["check-ran", "check-not-forced", "check-incomplete", "no-check"],
)
def test_a_test_counts_as_a_retraction_only_when_its_forced_check_ran_to_the_end(record, counts):
    assert retracts(record, InferenceXRule(None, 64)) is counts


@pytest.mark.parametrize(
    ("record", "counts"),
    [
        (_retraction_record(_long_context(63, errored=1)), True),
        (_retraction_record(_long_context(63, errored=1), forced=False), False),
    ],
    ids=["check-incomplete", "check-not-forced"],
)
def test_an_agentx_retraction_counts_with_its_check_incomplete_since_an_agentx_test_cannot_run_it(record, counts):
    assert retracts(record, AgentXRule(AgentXObjective.P50_INTERACTIVITY)) is counts


async def test_an_inferencex_rule_holds_nothing_to_the_root_s_decode_speed():
    rule = InferenceXRule(_Baseline(), 64)
    root = {DECODE_SPEED_P50: 1.0e9}
    assert await rule.first(_checked(1000.0), PARENT, root) == await rule.first(_checked(1000.0), PARENT, {})


def _drawing(throughput, total, highest, *, request_id="r1", retest_of=None) -> TestRecord:
    """An InferenceX test whose graded round drew ``total`` W on its serving cards and ``highest`` W on one of them;
    ``None`` for a round whose power was not measured."""
    record = _checked(throughput, request_id=request_id, retest_of=retest_of)
    (measured,) = record.result.rounds
    power = {} if total is None else {GPU_POWER_TOTAL_W: total, GPU_POWER_MAX_W: highest}
    rounds = (replace(measured, metrics={**measured.metrics, **power}),)
    return replace(record, result=replace(record.result, rounds=rounds))


async def test_an_inferencex_rule_holds_the_first_measurement_and_the_retest_to_its_power_budget():
    rule = InferenceXRule(_Baseline(), 64, PowerBudget(per_gpu_w=900.0))
    first = await rule.first(_drawing(1100.0, 3600.0, 950.0), PARENT, {})
    assert (first.verdict, first.refused_by) == (Verdict.NEEDS_CONFIRM, (GPU_POWER_BUDGET_EXCEEDED,))

    over_again = _drawing(1100.0, 3600.0, 950.0, request_id="r2", retest_of="r1")
    settled = await rule.retest(first, over_again, PARENT, {})
    assert (settled.verdict, decide(settled)) == (Verdict.BLOCKED, Action.DIAGNOSE)
    within = _drawing(1100.0, 3500.0, 900.0, request_id="r2", retest_of="r1")
    assert (await rule.retest(first, within, PARENT, {})).verdict is Verdict.INCONCLUSIVE


async def test_an_inferencex_test_whose_power_was_not_measured_is_refused_only_under_a_budget():
    unmeasured = _drawing(1000.0, None, None)
    held = await InferenceXRule(_Baseline(), 64, PowerBudget(total_w=4000.0)).first(unmeasured, PARENT, {})
    free = await InferenceXRule(_Baseline(), 64).first(unmeasured, PARENT, {})

    assert (held.verdict, held.refused_by) == (Verdict.REGRESSED, (POWER_UNMEASURED, GAIN_BELOW_THRESHOLD))
    assert (free.verdict, free.refused_by) == (Verdict.FLAT, (GAIN_BELOW_THRESHOLD,))


async def test_an_inferencex_test_within_its_power_budget_is_judged_as_without_one():
    drawn = _drawing(1000.0, 3350.0, 850.0)
    held = await InferenceXRule(_Baseline(), 64, PowerBudget(3350.0, 850.0)).first(drawn, PARENT, {})

    assert held == await InferenceXRule(_Baseline(), 64).first(drawn, PARENT, {})


@pytest.mark.parametrize(
    ("total", "highest", "refusal"),
    [
        (3600.0, 950.0, GPU_POWER_BUDGET_EXCEEDED),
        (3600.0, 900.0, POWER_BUDGET_EXCEEDED),
        (None, None, POWER_UNMEASURED),
    ],
    ids=["card-over", "sum-over", "unmeasured"],
)
async def test_a_correctness_fix_the_power_budget_refuses_is_neither_committed_nor_forked(total, highest, refusal):
    rule = InferenceXRule(_Baseline(), 64, PowerBudget(3500.0, 900.0))
    case = (AttachmentRef(FIX_CASE_ID, "dir", "a" * 64),)
    over, within = _drawing(1000.0, total, highest), _drawing(1000.0, 3500.0, 900.0)
    over, within = (replace(record, request=replace(record.request, attachments=case)) for record in (over, within))
    refused = await rule.first(over, PARENT, {})

    assert refusal in refused.refused_by and not declares_fix(over.request, refused)
    assert declares_fix(within.request, await rule.first(within, PARENT, {}))


AGENTX_PARENT = {
    GRADED_INTVTY_P50: 100.0,
    GRADED_INTVTY: 80.0,
    GRADED_OUTPUT: 1000.0,
    GRADED_DURATION: 600.0,
    GRADED_ERROR_RATE: 0.2,
    TOTAL_TOKEN_THROUGHPUT: 5000.0,
    TPOT_P50_MS: 20.0,
    DECODE_SPEED_P50: 50.0,
}


def _agentx_run(p50, total, highest, request_id="r1") -> TestRecord:
    """An AgentX test that measured ``AGENTX_PARENT`` but for a P50 interactivity of ``p50``, its serving cards drawing
    ``total`` W and ``highest`` W on one of them; ``None`` for a run whose power was not measured."""
    metrics = {key: value for key, value in AGENTX_PARENT.items() if key != DECODE_SPEED_P50}
    power = {} if total is None else {GPU_POWER_TOTAL_W: total, GPU_POWER_MAX_W: highest}
    rounds = (RoundValue("measure", 8, {**metrics, GRADED_INTVTY_P50: p50, **power}),)
    return TestRecord(request(request_id, intent("s1", "c0")), replace(result(request_id), rounds=rounds))


async def test_an_agentx_rule_holds_the_first_measurement_and_the_retest_to_its_power_budget():
    rule = AgentXRule(AgentXObjective.P50_INTERACTIVITY, PowerBudget(total_w=3000.0))
    first = await rule.first(_agentx_run(104.0, 3350.0, 850.0), AGENTX_PARENT, {})
    assert (first.verdict, first.refused_by) == (Verdict.NEEDS_CONFIRM, (POWER_BUDGET_EXCEEDED,))

    settled = await rule.retest(first, _agentx_run(105.0, 3350.0, 850.0, "r2"), AGENTX_PARENT, {})
    assert (settled.verdict, decide(settled)) == (Verdict.BLOCKED, Action.DIAGNOSE)
    within = await rule.retest(first, _agentx_run(105.0, 3000.0, 760.0, "r2"), AGENTX_PARENT, {})
    assert within.verdict is Verdict.INCONCLUSIVE


async def test_an_agentx_run_whose_power_was_not_measured_is_refused_only_under_a_budget():
    unmeasured = _agentx_run(104.0, None, None)
    held = await AgentXRule(AgentXObjective.P50_INTERACTIVITY, PowerBudget(per_gpu_w=900.0)).first(
        unmeasured, AGENTX_PARENT, {}
    )
    free = await AgentXRule(AgentXObjective.P50_INTERACTIVITY).first(unmeasured, AGENTX_PARENT, {})

    assert (held.verdict, held.refused_by) == (Verdict.NEEDS_CONFIRM, (POWER_UNMEASURED,))
    assert (free.verdict, free.refused_by) == (Verdict.IMPROVED, ())


def _scriptable(images_per_second: float, quality: float, *, completed: int = 1, requested: int = 25) -> TestRecord:
    """A scriptable test: its round made ``completed`` images over the ``requested`` runs it timed."""
    asked = replace(request("r1", intent("s1", "c0")), accuracy=True)
    rounds = (RoundValue("measure", 1, {GRADED_OUTPUT: images_per_second}, failed_requests=requested - completed),)
    scores = (AccuracyValue("quality_gate", "acc,none", quality),)
    return TestRecord(asked, replace(result("r1"), rounds=rounds, accuracy=scores))


def _scriptable_baseline() -> _Baseline:
    return _Baseline({GRADED_OUTPUT: 0.5, ACCURACY_SCORE: 1.0})


async def test_a_scriptable_test_counts_no_dropped_request_and_is_judged_on_its_images_per_second():
    judgement = await ScriptableRule(_scriptable_baseline(), 1).first(_scriptable(0.6, 1.0), {GRADED_OUTPUT: 0.5}, {})

    assert DROPPED_REQUESTS not in judgement.refused_by
    assert judgement.verdict is Verdict.NEEDS_CONFIRM


async def test_a_scriptable_test_whose_image_failed_the_quality_gate_fails_its_accuracy_however_fast():
    judgement = await ScriptableRule(_scriptable_baseline(), 1).first(_scriptable(0.9, 0.0), {GRADED_OUTPUT: 0.5}, {})

    assert judgement.accuracy is AccuracyVerdict.FAILED
    assert await ScriptableRule(_scriptable_baseline(), 1).accuracy_passes(_scriptable(0.6, 0.0)) is False


def test_a_scriptable_test_holds_no_server_for_a_long_context_check():
    assert ScriptableRule(None, 1).runs_consistency_checks is False


async def test_a_scriptable_rule_takes_no_power_budget_and_reads_no_power():
    with pytest.raises(TypeError):
        ScriptableRule(_scriptable_baseline(), 1, power_budget=PowerBudget(total_w=100.0))
    rule = ScriptableRule(_scriptable_baseline(), 1)

    judgement = await rule.first(_scriptable(0.6, 1.0), {GRADED_OUTPUT: 0.5}, {})

    assert not rule.power_budget
    assert (judgement.verdict, judgement.refused_by) == (Verdict.NEEDS_CONFIRM, ())
