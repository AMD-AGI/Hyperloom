"""What a quantization attempt ended on, the status each outcome leaves a run in, and which are retried."""

from __future__ import annotations

from enum import Enum


class OutcomeId(str, Enum):
    """Why an attempt fell short of a clean success; a clean success is ``None``."""

    # No Quark checkout: no attempt ran.
    quark_root_missing = "quark_root_missing"
    # The agent's session failed on the model API or its connection (rate limit, authentication, context length,
    # connection, timeout).
    sdk_runtime_error = "sdk_runtime_error"
    # The agent's session wrote no end (no blocked.md, eval_report.json or eval_skipped.txt), or raised with nothing
    # else to say.
    unclassified_failure = "unclassified_failure"
    # The agent stopped and said why in blocked.md.
    blocked = "blocked"
    # run_manifest.yaml is absent, unreadable, or names no model directory inside the run.
    manifest_artifact_invalid_or_missing = "manifest_artifact_invalid_or_missing"
    # The model directory the manifest names is absent or holds no weights.
    must_have_weights_missing = "must_have_weights_missing"
    must_have_config_missing_or_invalid = "must_have_config_missing_or_invalid"
    must_have_tokenizer_missing = "must_have_tokenizer_missing"
    # What the validator's report says.
    validation_report_absent = "validation_report_absent"
    must_validate_md5_mismatch = "must_validate_md5_mismatch"
    must_validate_config_mismatch = "must_validate_config_mismatch"
    fuzzy_check_failed = "fuzzy_check_failed"
    should_have_aux_missing = "should_have_aux_missing"
    must_validate_skipped = "must_validate_skipped"
    # Eval: the quantized model would not load, eval ran out of memory, or it could not run or report.
    quantized_load_failed = "quantized_load_failed"
    eval_oom = "eval_oom"
    eval_env_unavailable = "eval_env_unavailable"
    eval_gap_exceeded = "eval_gap_exceeded"
    # A gap within the threshold worth naming, or an exceeded one the operator accepted.
    eval_gap_accepted = "eval_gap_accepted"


#: Outcomes that leave no model the caller can use.
_FAILED: frozenset[OutcomeId] = frozenset(
    {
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
)

#: Failed outcomes another attempt may fix, when the agent wrote a fix hypothesis for it. The rest are hard stops.
RETRYABLE: frozenset[OutcomeId] = frozenset(
    {
        OutcomeId.unclassified_failure,
        OutcomeId.blocked,
        OutcomeId.must_have_weights_missing,
        OutcomeId.fuzzy_check_failed,
    }
)

#: Outcomes that count as a success.
SUCCESS_TAGS: frozenset[OutcomeId | None] = frozenset({None, OutcomeId.eval_gap_accepted})


def status_of(outcome: OutcomeId | None, *, strict_validation: bool) -> str:
    """The public status an attempt ending on ``outcome`` leaves: ``success``, ``partial`` (the model is complete and
    its audit or eval is not, or no model is named) or ``failed``. A skipped MD5 or config.json check fails under
    strict validation."""
    if outcome in SUCCESS_TAGS:
        return "success"
    if outcome in _FAILED or (outcome is OutcomeId.must_validate_skipped and strict_validation):
        return "failed"
    return "partial"


__all__ = ["RETRYABLE", "SUCCESS_TAGS", "OutcomeId", "status_of"]
