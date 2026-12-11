# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--max-latency-ms`` on a scriptable session: every path that keeps a change refuses one over the budget or without
a measured latency, the baseline over it fails PRELUDE, and a session without it judges as it always did."""

from dataclasses import replace

import pytest

from hyperloom.common.perf_metric import E2EL_MEAN_MS, GRADED_OUTPUT, LATENCY_BUDGET_EXCEEDED, LATENCY_UNMEASURED
from hyperloom.contracts.measurement import AccuracyValue, AttachmentRef, Purpose, RoundValue, TestKind, TestRequest
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom_multibranch.blackboard import LocalBlackboard
from hyperloom_multibranch.blackboard.tests.factories import intent, request, result
from hyperloom_multibranch.contracts.blackboard import Role, Writer
from hyperloom_multibranch.contracts.blackboard.interfaces import NotRecorded
from hyperloom_multibranch.contracts.blackboard.records import BaselineRecord, TestRecord
from hyperloom_multibranch.contracts.blackboard.vocab import INTEGRATION_BRANCH
from hyperloom_multibranch.contracts.gate import NotMeasured
from hyperloom_multibranch.contracts.judgement import ACCURACY_SCORE, Verdict
from hyperloom_multibranch.rulegate.decision import Action, decide
from hyperloom_multibranch.rulegate.fix_case import FIX_CASE_ID
from hyperloom_multibranch.rulegate.inferencex import GAIN_BELOW_THRESHOLD
from hyperloom_multibranch.rulegate.rules import RETRACTION_ID, ScriptableRule, lands_as_retraction
from hyperloom_multibranch.rulegate.service import GateService
from hyperloom_multibranch.scheduling.integrator import not_stackable_reason
from hyperloom_multibranch.specialist.fix_check import declares_fix
from hyperloom_multibranch.tests.fakes import RecordingVerifier

ROOT = "c0"
BUDGET_MS = 1000.0
PARENT = {GRADED_OUTPUT: 0.5, ACCURACY_SCORE: 1.0}
QUALITY = (AccuracyValue("quality_gate", "acc,none", 1.0),)
FAST, LEVEL = 0.6, 0.5
OVER, WITHIN = 1100.0, 900.0


class _Baseline:
    """The session's PRELUDE baseline: images per second 0.5, a 2% bar."""

    async def baseline(self) -> BaselineRecord:
        return BaselineRecord(ROOT, PARENT, {}, {GRADED_OUTPUT: 2.0}, ("b0", "b1"))


def _rounds(images_per_second: float, latency_ms: float | None) -> tuple[RoundValue, ...]:
    latency = {} if latency_ms is None else {E2EL_MEAN_MS: latency_ms}
    return (RoundValue("measure", 1, {GRADED_OUTPUT: images_per_second, **latency}, failed_requests=0),)


def _tested(
    images_per_second: float, latency_ms: float | None, *, request_id: str = "r1", attachments=()
) -> TestRecord:
    asked = replace(request(request_id, intent("s1", ROOT), attachments=attachments), accuracy=True)
    measured = replace(result(request_id), rounds=_rounds(images_per_second, latency_ms), accuracy=QUALITY)
    return TestRecord(asked, measured)


def _rule(budget_ms: float = BUDGET_MS) -> ScriptableRule:
    return ScriptableRule(_Baseline(), 1, budget_ms)


async def _settled(first: TestRecord, retest: TestRecord | None = None, budget_ms: float = BUDGET_MS):
    rule = _rule(budget_ms)
    judgement = await rule.first(first, PARENT, {})
    if retest is not None:
        judgement = await rule.retest(judgement, retest, PARENT, {})
    return judgement


@pytest.mark.parametrize(
    ("latency_ms", "refusal"),
    [(OVER, LATENCY_BUDGET_EXCEEDED), (None, LATENCY_UNMEASURED)],
    ids=["over", "unmeasured"],
)
async def test_a_first_test_over_the_budget_or_without_a_latency_carries_the_veto_whatever_it_gains(
    latency_ms, refusal
):
    gained = await _settled(_tested(FAST, latency_ms))
    level = await _settled(_tested(LEVEL, latency_ms))

    assert gained.verdict is Verdict.NEEDS_CONFIRM and gained.refused_by == (refusal,)
    assert level.verdict is Verdict.REGRESSED and level.refused_by == (refusal, GAIN_BELOW_THRESHOLD)


@pytest.mark.parametrize("images_per_second", [FAST, LEVEL])
async def test_a_test_within_the_budget_is_judged_as_without_one(images_per_second):
    within = await _settled(_tested(images_per_second, WITHIN))

    assert within == await _settled(_tested(images_per_second, WITHIN), budget_ms=0.0)
    assert not set(within.refused_by) & {LATENCY_BUDGET_EXCEEDED, LATENCY_UNMEASURED}


@pytest.mark.parametrize("latency_ms", [OVER, None], ids=["over", "unmeasured"])
async def test_a_session_without_a_budget_reads_no_latency(latency_ms):
    unbudgeted = await _settled(_tested(LEVEL, latency_ms), budget_ms=0.0)

    assert unbudgeted == await ScriptableRule(_Baseline(), 1).first(_tested(LEVEL, latency_ms), PARENT, {})
    assert unbudgeted.verdict is Verdict.FLAT and unbudgeted.refused_by == (GAIN_BELOW_THRESHOLD,)


@pytest.mark.parametrize(
    ("first_ms", "retest_ms", "verdict", "action"),
    [
        (OVER, OVER, Verdict.BLOCKED, Action.DIAGNOSE),
        (OVER, WITHIN, Verdict.INCONCLUSIVE, Action.RECORD_ONLY),
        (WITHIN, None, Verdict.INCONCLUSIVE, Action.RECORD_ONLY),
        (WITHIN, WITHIN, Verdict.IMPROVED, Action.COMMIT),
    ],
    ids=["both-over", "first-over", "retest-unmeasured", "both-within"],
)
async def test_a_confirmed_gain_commits_only_when_both_measurements_held_the_budget(
    first_ms, retest_ms, verdict, action
):
    retest = _tested(FAST, retest_ms, request_id="r2")

    judgement = await _settled(_tested(FAST, first_ms), retest)

    assert judgement.verdict is verdict and decide(judgement) is action


async def test_a_merge_test_over_the_budget_is_not_stackable_even_as_a_foundation_fix():
    blocked = await _settled(_tested(FAST, OVER), _tested(FAST, OVER, request_id="r2"))
    level = await _settled(_tested(LEVEL, OVER))

    assert not_stackable_reason(blocked, foundation_fix=False) == "blocked +20.00% on the integration head"
    assert LATENCY_BUDGET_EXCEEDED in not_stackable_reason(level, foundation_fix=True)
    assert not_stackable_reason(await _settled(_tested(LEVEL, WITHIN)), foundation_fix=True) == ""


async def test_a_retraction_over_the_budget_does_not_land():
    retraction = _tested(LEVEL, OVER, attachments=(AttachmentRef(RETRACTION_ID, "file", "a" * 64),))
    within = replace(retraction, result=replace(retraction.result, rounds=_rounds(LEVEL, WITHIN)))

    assert not lands_as_retraction(retraction, await _settled(retraction), _rule())
    assert lands_as_retraction(within, await _settled(within), _rule())


async def test_a_correctness_fix_over_the_budget_is_neither_committed_nor_forked():
    case = (AttachmentRef(FIX_CASE_ID, "dir", "a" * 64),)
    over, within = _tested(LEVEL, OVER, attachments=case), _tested(LEVEL, WITHIN, attachments=case)

    assert not declares_fix(over.request, await _settled(over))
    assert declares_fix(within.request, await _settled(within))


async def _root_tests(tmp_path, latencies: tuple[float | None, ...]) -> tuple[LocalBlackboard, list[str]]:
    toolbox = LocalBlackboard(tmp_path, Writer(Role.TOOLBOX, "toolbox"))
    ids = []
    for index, latency_ms in enumerate(latencies):
        request_id = f"b{index}"
        asked = TestRequest(
            kind=TestKind.TEST,
            purpose=Purpose.BASELINE,
            branch_id=INTEGRATION_BRANCH,
            parent_commit=ROOT,
            delta=RecipeDelta(),
            accuracy=True,
            request_id=request_id,
        )
        await toolbox.write_request(asked)
        await toolbox.write_result(replace(result(request_id), rounds=_rounds(0.5, latency_ms), accuracy=QUALITY))
        ids.append(request_id)
    return LocalBlackboard(tmp_path, Writer(Role.GATE, "gate")), ids


@pytest.mark.parametrize(
    ("latencies", "said"),
    [
        ((1050.0, 1150.0), "(latency_budget_exceeded): the budget is 1000 ms and the baseline measured 1100.0 ms"),
        ((900.0, None), "(latency_unmeasured): the budget is 1000 ms and the baseline reported no end-to-end latency"),
    ],
    ids=["over", "unmeasured"],
)
async def test_a_baseline_over_the_budget_fails_prelude_and_records_no_baseline(tmp_path, latencies, said):
    blackboard, ids = await _root_tests(tmp_path, latencies)
    gate = GateService(blackboard, None, ScriptableRule(blackboard, 1, BUDGET_MS), RecordingVerifier())

    with pytest.raises(NotMeasured) as refused:
        await gate.establish_baseline(ROOT, ids)

    assert str(refused.value).startswith(f"baseline_over_latency_budget {said}. The baseline's own mean")
    assert "make the workload's entrypoint write mean_e2el_ms;" in str(refused.value)
    with pytest.raises(NotRecorded):
        await blackboard.baseline()


async def test_a_baseline_within_the_budget_is_the_one_a_session_without_a_budget_writes(tmp_path):
    budgeted, ids = await _root_tests(tmp_path / "budgeted", (900.0, 950.0))
    unbudgeted, _ = await _root_tests(tmp_path / "unbudgeted", (900.0, 950.0))

    record = await ScriptableRule(budgeted, 1, BUDGET_MS).baseline(
        budgeted, ROOT, [await budgeted.record(i) for i in ids]
    )
    unbound = await ScriptableRule(unbudgeted, 1).baseline(unbudgeted, ROOT, [await unbudgeted.record(i) for i in ids])

    assert record == unbound == await budgeted.baseline()
