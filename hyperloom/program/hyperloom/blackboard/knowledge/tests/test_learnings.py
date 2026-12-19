# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which of a specialist's learnings are current, and whether a test a learning cites measured what it says."""

from __future__ import annotations

import dataclasses

from hyperloom.contracts.intent import IntentLayer
from hyperloom.contracts.blackboard.records import Learning, LearningRecord, BlackboardSnapshot
from hyperloom.contracts.blackboard.vocab import Conclusion, LearningKind
from hyperloom.blackboard.knowledge.learnings import measures
from hyperloom.blackboard.learning_search import current_learnings
from hyperloom.blackboard.tests.factories import START

GEMM = Learning(
    "s1",
    LearningKind.INSIGHT,
    "the MoE GEMM is bound by memory bandwidth at conc 64",
    "moe gemm",
    "tuned kernel",
    IntentLayer.KERNEL,
    ("r1",),
)
WARMUP = Learning("s2", LearningKind.PITFALL, "chunked prefill crashes the server during warmup", request_ids=("r3",))
FLAG = Learning("s2", LearningKind.TOOLING, "vLLM 0.11 ignores VLLM_USE_V1=0 on this image")
OLD = Learning("s1", LearningKind.INSIGHT, "attention dominates decode at this concurrency")


def _with_learnings(snapshot: BlackboardSnapshot) -> BlackboardSnapshot:
    records = (
        LearningRecord("s1:1", START + 10, OLD),
        LearningRecord("s1:2", START + 20, GEMM),
        LearningRecord("s2:1", START + 30, WARMUP),
        LearningRecord("s2:2", START + 40, FLAG),
        LearningRecord(
            "s1:3",
            START + 50,
            dataclasses.replace(OLD, content="gemm, not attention, dominates decode", supersedes="s1:1"),
        ),
    )
    return dataclasses.replace(snapshot, learnings=records)


def test_a_superseded_learning_is_not_current(snapshot: BlackboardSnapshot) -> None:
    assert [record.entry_id for record in current_learnings(_with_learnings(snapshot))] == [
        "s1:2",
        "s2:1",
        "s2:2",
        "s1:3",
    ]


def test_a_test_measured_what_a_learning_says_when_it_was_judged_or_its_candidate_failed(
    snapshot: BlackboardSnapshot,
) -> None:
    tests = {record.request_id: record for record in snapshot.records}
    unverified = dataclasses.replace(tests["r1"], conclusion=Conclusion.UNVERIFIED, commit_id=None)

    assert tests["r1"].judgement is not None and tests["r3"].judgement is None
    assert (measures(tests["r1"]), measures(tests["r3"]), measures(unverified)) == (True, True, False)
