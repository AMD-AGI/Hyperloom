"""Tests for hyperloom.agents.quantization.driver.assessment: judging an attempt on the files it left."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from hyperloom.agents.quantization.driver.assessment import build_assessment, judge_attempt
from hyperloom.agents.quantization.driver.outcomes import OutcomeId
from hyperloom.agents.quantization.driver.result_collector import collect_artifacts


def _judge(ws: Path, **kwargs) -> OutcomeId | None:
    return judge_attempt(collect_artifacts(ws), **kwargs)


def test_a_complete_validated_and_evaluated_model_is_a_clean_success(build_workspace) -> None:
    assert _judge(build_workspace()) is None


@pytest.mark.parametrize(("gap", "expected"), [(0.01, OutcomeId.eval_gap_accepted), (0.00005, None)])
def test_a_gap_within_the_threshold_is_named_only_when_it_is_worth_naming(build_workspace, gap, expected) -> None:
    ws = build_workspace(eval_report={"source_score": 1.0, "quantized_score": 1.0 - gap, "relative_gap": gap})
    assert _judge(ws, acceptable_eval_gap=0.03) is expected


def test_blocked_wins_over_everything_the_directory_holds(build_workspace) -> None:
    ws = build_workspace(blocked_md="Calibration dataset unreachable.\n")
    assert _judge(ws, sdk_error="ProcessError: exit 1") == OutcomeId.blocked


@pytest.mark.parametrize("sdk_error", ["CLIConnectionError: lost", "APIError: rate limit exceeded"])
def test_a_session_that_failed_on_the_api_fails_whatever_the_agent_wrote(build_workspace, sdk_error) -> None:
    assert _judge(build_workspace(blocked_md="stop\n"), sdk_error=sdk_error) == OutcomeId.sdk_runtime_error
    assert _judge(build_workspace(), sdk_error=sdk_error) == OutcomeId.sdk_runtime_error


@pytest.mark.parametrize("sdk_error", ["", "ProcessError: exit 1"])
def test_an_attempt_without_an_end_is_unfinished_whatever_the_directory_holds(build_workspace, sdk_error) -> None:
    ws = build_workspace(include_eval_report=False)
    assert _judge(ws, sdk_error=sdk_error) == OutcomeId.unclassified_failure


@pytest.mark.parametrize(
    ("sdk_error", "expected"),
    [
        ("ProcessError: exit 1", OutcomeId.eval_env_unavailable),
        ("RuntimeError: CUDA out of memory", OutcomeId.eval_oom),
        ("RuntimeError: vllm engine died", OutcomeId.quantized_load_failed),
    ],
)
def test_a_session_that_raised_after_its_end_is_judged_as_an_eval_that_did_not_run(
    build_workspace, sdk_error, expected
) -> None:
    assert _judge(build_workspace(), sdk_error=sdk_error) == expected


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"include_manifest": False}, OutcomeId.manifest_artifact_invalid_or_missing),
        ({"include_quantized_dir": False}, OutcomeId.must_have_weights_missing),
        ({"include_weights": False}, OutcomeId.must_have_weights_missing),
        ({"include_config": False}, OutcomeId.must_have_config_missing_or_invalid),
        ({"include_tokenizer": False}, OutcomeId.must_have_tokenizer_missing),
    ],
)
def test_the_model_the_manifest_names_is_checked(build_workspace, overrides, expected) -> None:
    assert _judge(build_workspace(**overrides)) == expected


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"include_validation_report": False}, OutcomeId.validation_report_absent),
        ({"validation_tag": "md5_fail"}, OutcomeId.must_validate_md5_mismatch),
        ({"validation_tag": "config_fail"}, OutcomeId.must_validate_config_mismatch),
        ({"validation_tag": "fuzzy_fail"}, OutcomeId.fuzzy_check_failed),
        ({"validation_tag": "aux_fail"}, OutcomeId.should_have_aux_missing),
        ({"validation_tag": "must_validate_skipped"}, OutcomeId.must_validate_skipped),
    ],
)
def test_the_validators_report_is_checked(build_workspace, overrides, expected) -> None:
    assert _judge(build_workspace(**overrides)) == expected


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("docker is not available", OutcomeId.eval_env_unavailable),
        ("eval ran out of memory twice", OutcomeId.eval_oom),
        ("vLLM failed to load the quantized model: KeyError weight_scale", OutcomeId.quantized_load_failed),
        ("vLLM: CUDA out of memory", OutcomeId.eval_oom),
    ],
)
def test_the_reason_eval_did_not_run_is_checked(build_workspace, reason, expected) -> None:
    ws = build_workspace(include_eval_report=False, eval_skipped_reason=reason)
    assert _judge(ws) == expected


def test_an_exceeded_gap_is_named(build_workspace) -> None:
    ws = build_workspace(eval_report={"source_score": 0.5, "quantized_score": 0.4, "relative_gap": 0.2})
    assert _judge(ws, acceptable_eval_gap=0.03) == OutcomeId.eval_gap_exceeded


@pytest.mark.parametrize(
    "report",
    [
        {"source_score": 0.5, "quantized_score": 0.4},
        # The agent's gap contradicts the scores it summarises.
        {"source_score": 0.5, "quantized_score": 0.4, "relative_gap": 0.0},
    ],
)
def test_an_eval_report_that_cannot_be_checked_is_an_eval_that_did_not_run(build_workspace, report) -> None:
    assert _judge(build_workspace(eval_report=report)) == OutcomeId.eval_env_unavailable


def test_build_assessment_empty_and_bad_gap(tmp_path) -> None:
    with pytest.raises(ValueError, match="attempts must be non-empty"):
        build_assessment([], artifacts=collect_artifacts(tmp_path))

    art = dataclasses.replace(collect_artifacts(tmp_path), eval_report_data={"relative_gap": "not-a-float"})
    assert build_assessment([OutcomeId.eval_gap_accepted], artifacts=art).eval_gap is None


def test_build_assessment_recovered_after_failure(build_workspace) -> None:
    assessment = build_assessment([OutcomeId.blocked, None], artifacts=collect_artifacts(build_workspace()))
    assert assessment.recovered is True
    assert assessment.to_dict() == {
        "final": None,
        "attempts": ["blocked", None],
        "recovered": True,
        "eval_gap": 0.0,
        "notes": [],
    }


def test_a_failed_assessment_prints_its_final_outcomes_id(build_workspace) -> None:
    assessment = build_assessment([OutcomeId.unclassified_failure], artifacts=collect_artifacts(build_workspace()))
    assert assessment.to_dict()["final"] == "unclassified_failure"
