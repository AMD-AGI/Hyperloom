"""Tests for hyperloom.agents.quantization.driver.outcomes: the status each outcome leaves a run in."""

from __future__ import annotations

import pytest

from hyperloom.agents.quantization.driver.outcomes import RETRYABLE, OutcomeId, status_of

_FAILED = {
    OutcomeId.quark_root_missing,
    OutcomeId.sdk_runtime_error,
    OutcomeId.unclassified_failure,
    OutcomeId.blocked,
    OutcomeId.must_have_weights_missing,
    OutcomeId.must_have_config_missing_or_invalid,
    OutcomeId.must_have_tokenizer_missing,
    OutcomeId.must_validate_md5_mismatch,
    OutcomeId.fuzzy_check_failed,
    OutcomeId.quantized_load_failed,
}
_PARTIAL = {
    OutcomeId.manifest_artifact_invalid_or_missing,
    OutcomeId.validation_report_absent,
    OutcomeId.must_validate_config_mismatch,
    OutcomeId.should_have_aux_missing,
    OutcomeId.eval_oom,
    OutcomeId.eval_env_unavailable,
    OutcomeId.eval_gap_exceeded,
}


@pytest.mark.parametrize("outcome", sorted(_FAILED | _PARTIAL | {OutcomeId.eval_gap_accepted, None}, key=str))
def test_every_outcome_leaves_one_status_whatever_the_strictness(outcome) -> None:
    expected = "failed" if outcome in _FAILED else "partial" if outcome in _PARTIAL else "success"
    assert status_of(outcome, strict_validation=True) == expected
    assert status_of(outcome, strict_validation=False) == expected


@pytest.mark.parametrize(("strict", "expected"), [(True, "failed"), (False, "partial")])
def test_a_skipped_check_fails_only_under_strict_validation(strict, expected) -> None:
    assert status_of(OutcomeId.must_validate_skipped, strict_validation=strict) == expected


def test_every_outcome_has_a_status_and_only_failed_ones_are_retried() -> None:
    assert set(OutcomeId) == _FAILED | _PARTIAL | {OutcomeId.eval_gap_accepted, OutcomeId.must_validate_skipped}
    assert RETRYABLE == {
        OutcomeId.unclassified_failure,
        OutcomeId.blocked,
        OutcomeId.must_have_weights_missing,
        OutcomeId.fuzzy_check_failed,
    }
