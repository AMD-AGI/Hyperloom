# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Failures in three tiers and the directions that keep failing, read from the scripted session."""

from __future__ import annotations

from hyperloom_multibranch.contracts.blackboard.records import BlackboardSnapshot
from hyperloom_multibranch.blackboard.rsi.analysis import FailedTest, FailureTier, failures_at, repeated_failures


def _failures(snapshot: BlackboardSnapshot, branch: str) -> tuple[FailedTest, ...]:
    head = next((node.head_commit for node in snapshot.lineage.branches if node.branch == branch), "")
    return failures_at(snapshot, head)


def _tiers(snapshot: BlackboardSnapshot, branch: str) -> list[tuple[str, FailureTier]]:
    return [(item.request_id, item.tier) for item in _failures(snapshot, branch)]


def test_failures_are_tiered_by_how_close_their_state_is_to_the_branch_head(snapshot: BlackboardSnapshot) -> None:
    assert _tiers(snapshot, "s1") == [
        ("r4", FailureTier.SAME_STATE),
        ("r2", FailureTier.ANCESTOR),
        ("r3", FailureTier.ANCESTOR),
        ("r5", FailureTier.ANCESTOR),
    ]
    assert _tiers(snapshot, "s2") == [
        ("r2", FailureTier.SAME_STATE),
        ("r3", FailureTier.SAME_STATE),
        ("r5", FailureTier.SAME_STATE),
        ("r4", FailureTier.ELSEWHERE),
    ]
    assert {tier for _, tier in _tiers(snapshot, "unknown")} == {FailureTier.ELSEWHERE}


def test_a_direction_that_keeps_failing_is_named_once_with_its_count() -> None:
    failed = [
        FailedTest(FailureTier.SAME_STATE, f"r{index}", "c0", "attention / split kv", "flat") for index in range(3)
    ]
    other = FailedTest(FailureTier.ELSEWHERE, "r9", "c0", "sampler / fused topk", "flat")

    assert repeated_failures([*failed, other]) == (("attention / split kv", 3),)
