"""Which claimed speedups the shared warm-start search refuses to try."""

from __future__ import annotations

from kernelforge.knowledge.kb_store import warmstart_policy as policy


def test_a_claim_under_the_floor_is_refused():
    assert policy.below_floor(0.0047) is True
    assert policy.below_floor(0.29) is True


def test_a_claim_at_or_over_the_floor_stands():
    assert policy.below_floor(0.3) is False
    assert policy.below_floor(1.5) is False


def test_a_candidate_that_claims_nothing_is_not_under_the_floor():
    """Nothing was claimed, so nothing is contradicted.

    Such a record still has to earn its place by measurement; it just is not thrown out before being measured.
    """
    assert policy.below_floor(None) is False
