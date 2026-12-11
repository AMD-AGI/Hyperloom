# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A score carries the eval definition digest it was taken under, and the baseline keeps it beside its score."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from hyperloom.rounds import accuracy_gate as ag
from inference_suite.contracts import RunLayout
from inference_suite.contracts.base_launch import DIGEST_PREFIX
from inference_suite.contracts.launch import EvalInvocation
from inference_suite.tests.test_compose import _launch

BASELINE_DIGEST = DIGEST_PREFIX + "a" * 64
OTHER_DIGEST = DIGEST_PREFIX + "b" * 64


def suite_eval(run_dir: Path, score: float, digest: str) -> Path:
    """Leave the launch and lm-eval result an inference_suite round with an eval under ``digest`` writes."""
    layout = RunLayout(run_dir)
    results = layout.eval_dir / "model"
    results.mkdir(parents=True)
    (results / "results_2026.json").write_text(
        json.dumps({"results": {"gsm8k": {"exact_match,strict-match": score}}}), encoding="utf-8"
    )
    launch = dataclasses.replace(_launch(), eval=EvalInvocation(("python",), digest))
    layout.launch.write_text(json.dumps(launch.to_document()), encoding="utf-8")
    return run_dir


@pytest.fixture(autouse=True)
def _native_backend(monkeypatch):
    monkeypatch.delenv("HYPERLOOM_AGENTIC_BACKEND", raising=False)


def test_an_agentx_score_carries_the_digest_of_its_accuracy_round(tmp_path):
    suite_eval(tmp_path / ag.ACCURACY_DIR, 0.945, BASELINE_DIGEST)
    out = ag.parse_eval_results(tmp_path, framework="vllm", benchmark_mode="agentx")
    assert (out["accuracy"], out[ag.EVAL_DEFINITION_DIGEST_KEY]) == (0.945, BASELINE_DIGEST)


def test_a_score_no_inference_suite_round_took_carries_no_digest(tmp_path):
    (tmp_path / "results.json").write_text(
        json.dumps({"results": {"gsm8k": {"exact_match,strict-match": 0.9}}}), encoding="utf-8"
    )
    out = ag.parse_eval_results(tmp_path, framework="vllm")
    assert (out["accuracy"], out[ag.EVAL_DEFINITION_DIGEST_KEY]) == (0.9, "")


@pytest.mark.parametrize(
    ("digest", "expected"),
    [(BASELINE_DIGEST, False), (OTHER_DIGEST, None)],
    ids=["same_definition", "other_definition"],
)
def test_a_candidate_is_graded_only_under_the_baselines_definition(tmp_path, digest, expected):
    """A drop to 0.0 under the baseline's definition is a regression; under another it is no score at all."""
    suite_eval(tmp_path / ag.ACCURACY_DIR, 0.0, digest)
    reference = ag.AccuracyReference(0.945, BASELINE_DIGEST)
    assert ag.grade_accuracy(str(tmp_path), reference, framework="vllm", benchmark_mode="agentx") is expected


def test_a_reference_no_inference_suite_round_took_does_not_compare_with_one_that_did(tmp_path):
    suite_eval(tmp_path / ag.ACCURACY_DIR, 0.94, BASELINE_DIGEST)
    results = ag.parse_eval_results(tmp_path, framework="vllm", benchmark_mode="agentx")
    assert ag.AccuracyReference(0.945, "").comparable(results) is None
    assert ag.AccuracyReference(0.945, BASELINE_DIGEST).comparable(results) == 0.94
