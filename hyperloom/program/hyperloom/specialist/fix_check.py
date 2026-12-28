# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Checking the correctness fix a candidate declares with its repro case, before the gate settles the candidate.

The case runs on the candidate's parent, on the candidate and on the session's root (``prove_fix``). A fix is proven
when the case reproduces the defect on the parent and runs clean on the candidate. A proven fix the gate would
otherwise only record (flat or regressed) counts as a fix and lands or forks as one; a proven gain lands on its gain
and keeps its case as a regression case. A fix that is not proven leaves the candidate judged on its performance alone,
and says why.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from hyperloom.common.perf_metric import LATENCY_VETO_REASONS
from hyperloom.contracts.measurement import TestRequest
from hyperloom.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom.contracts.blackboard.interfaces import CommitQuery
from hyperloom.rulegate.fix_case import FIX_CASE_ID, CaseError, case_of
from hyperloom.rulegate.power import POWER_REFUSALS
from hyperloom.rulegate.regression import FixNotProven, FixProof, ReproRunner, prove_fix

#: A fix is checked only on a final verdict the gate would land or record; the rest wait for their retest.
CHECKED = (Verdict.FLAT, Verdict.REGRESSED, Verdict.IMPROVED)


@dataclass(frozen=True)
class FixCheck:
    """What the check settles the candidate with: the judgement (a fix when it counts), the proof the gate registers
    the case from, and why the candidate is judged on its performance alone, empty when it is not."""

    judgement: Judgement
    proof: FixProof | None
    alone: str = ""


def declares_fix(request: TestRequest, judgement: Judgement) -> bool:
    """Whether the candidate carries a case, or an attachment under the case's id, and its judgement is one a fix is
    checked on: none the session's latency budget or its power budget refused, which bind a fix's commit or fork as
    they bind any other."""
    declared = any(attachment.id == FIX_CASE_ID for attachment in request.attachments)
    vetoed = not (LATENCY_VETO_REASONS | POWER_REFUSALS).isdisjoint(judgement.refused_by)
    return declared and not vetoed and judgement.verdict in CHECKED and judgement.accuracy is AccuracyVerdict.PASSED


async def check_fix(
    runner: ReproRunner, blackboard: CommitQuery, request: TestRequest, judgement: Judgement
) -> FixCheck:
    """Prove the fix ``request`` declares, its repro tests run through ``runner``; unless it gained, a proven fix
    counts as one."""
    try:
        case = case_of(request)
    except CaseError as error:
        return FixCheck(judgement, None, f"its case is unusable: {error}")
    if case is None:
        raise ValueError(f"{request.request_id} declares no fix")
    try:
        proof = await prove_fix(runner, blackboard, request, (case,))
    except FixNotProven as error:
        return FixCheck(judgement, None, f"its fix is not proven: {error.reason}")
    if judgement.verdict is Verdict.IMPROVED:
        return FixCheck(judgement, proof)
    return FixCheck(replace(judgement, fixes_correctness=True, foundation_fix=proof.foundation), proof)


__all__ = ["CHECKED", "FixCheck", "check_fix", "declares_fix"]
