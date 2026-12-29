# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The accuracy of a round is read from its run_dir's report; nothing else below the directory is a score."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import AccuracyValue
from hyperloom.common.gain_math import ACCURACY_METRICS
from hyperloom.measure.accuracy import (
    QUALITY_GATE_METRIC,
    QUALITY_GATE_TASK,
    accuracy_notes,
    read_accuracy,
    scored_accuracy,
)
from hyperloom.measure.tests.run_dirs import (
    run_dir_report,
    write_client_run_dir,
    write_run_dir,
    write_scriptable_run_dir,
)
from inference_suite.contracts import ClientAccuracy, RunLayout

STRICT, FLEX = "exact_match,strict-match", "exact_match,flexible-extract"
VERSION = "lm_eval=0.4.9;gsm8k=3"


def _lm_eval_file(directory: Path, score: float) -> None:
    results = directory / "eval" / "results_2000-01-01T10-00-00.json"
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps({"results": {"gsm8k": {FLEX: score}}}), encoding="utf-8")


def test_every_recognised_metric_the_report_holds_becomes_a_value_with_its_version(tmp_path: Path) -> None:
    write_run_dir(tmp_path, scores={STRICT: 0.61, FLEX: 0.64, "exact_match_stderr,strict-match": 0.01})
    assert read_accuracy(tmp_path) == (
        AccuracyValue("gsm8k", STRICT, 0.61, VERSION),
        AccuracyValue("gsm8k", FLEX, 0.64, VERSION),
    )


def test_a_report_without_a_task_version_names_only_the_harness(tmp_path: Path) -> None:
    directory = tmp_path / "run"
    directory.mkdir()
    RunLayout(directory).report.write_bytes(run_dir_report(scores={FLEX: 0.64}, task_version=None))
    assert {v.version for v in read_accuracy(directory)} == {"lm_eval=0.4.9"}


def test_a_directory_that_is_no_run_dir_has_no_accuracy_even_beside_an_lm_eval_file(tmp_path: Path) -> None:
    _lm_eval_file(tmp_path, 0.64)
    assert read_accuracy(tmp_path) == ()


def test_a_round_that_did_not_evaluate_has_no_accuracy_even_beside_an_lm_eval_file(tmp_path: Path) -> None:
    write_run_dir(tmp_path)
    _lm_eval_file(tmp_path, 0.64)
    assert read_accuracy(tmp_path) == ()


def test_an_unreadable_report_has_no_accuracy(tmp_path: Path) -> None:
    tmp_path.joinpath("report.json").write_text("{not json", encoding="utf-8")
    assert read_accuracy(tmp_path) == ()


def test_a_missing_directory_has_no_accuracy(tmp_path: Path) -> None:
    assert read_accuracy(tmp_path / "nope") == ()


@pytest.mark.parametrize(
    ("gate", "score"),
    [
        ({"lpips": 0.05, "ssim": 0.95, "mse": 0.001}, 1.0),
        ({"lpips": 0.40, "ssim": 0.95, "mse": 0.001}, 0.0),
        ({"lpips": None, "ssim": 0.80, "mse": 0.001}, 0.0),
        ({"lpips": 0.10, "lpips_max": 0.05}, 0.0),
        ({"lpips": 0.01, "lpips_max": 0.05}, 1.0),
        ({"passed": True}, 1.0),
        ({"passed": False}, 0.0),
        ({"skipped": True, "reason": "reference_established"}, 1.0),
        ({"skipped": True, "reason": "no_image"}, 0.0),
        ({"passed": True, "skipped": True, "reason": "reference_missing"}, 0.0),
        ({"note": "n/a"}, 0.0),
        ({}, 0.0),
        (None, 0.0),
    ],
)
def test_a_scriptable_round_reports_its_quality_gate_as_a_pass_or_a_failure(
    tmp_path: Path, gate: dict | None, score: float
) -> None:
    values = read_accuracy(write_scriptable_run_dir(tmp_path, gate))
    version = "quality_gate=lpips_max=0.15;ssim_min=0.85;mse_max=0.006"
    assert [(v.task, v.metric, v.score, v.version) for v in values] == [
        (QUALITY_GATE_TASK, QUALITY_GATE_METRIC, score, version)
    ]


@pytest.mark.parametrize("metric", ACCURACY_METRICS)
def test_a_client_commands_score_under_a_metric_the_rule_gate_reads_is_the_rounds_accuracy(
    tmp_path: Path, metric: str
) -> None:
    accuracy = ClientAccuracy("suite", metric, 0.91, measured_score=0.93, veto="held back")

    assert read_accuracy(write_client_run_dir(tmp_path, accuracy)) == (
        AccuracyValue("suite", metric, 0.91, "client_command"),
    )


UNREAD = (
    "the client command scored suite under the metric 'bleu', which the accuracy gate does not read: it reads "
    "exact_match,strict-match, exact_match,flexible-extract, exact_match,none, acc,none"
)


def test_a_client_commands_score_under_a_metric_the_rule_gate_does_not_read_is_no_accuracy_and_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run_dir = write_client_run_dir(tmp_path, ClientAccuracy("suite", "bleu", 0.91))

    assert read_accuracy(run_dir) == ()
    assert accuracy_notes(run_dir) == (UNREAD,)
    assert caplog.records == [], "only the round's read logs the note"
    assert scored_accuracy(run_dir) == ((), (UNREAD,))
    assert [(record.levelname, record.getMessage()) for record in caplog.records] == [("WARNING", UNREAD)]


def test_a_client_command_that_scored_nothing_is_no_accuracy_and_needs_no_note(tmp_path: Path) -> None:
    run_dir = write_client_run_dir(tmp_path, ClientAccuracy("suite", None, None, error="the eval timed out"))

    assert (read_accuracy(run_dir), accuracy_notes(run_dir)) == ((), ())
    assert accuracy_notes(tmp_path / "no-run-dir") == ()


def test_the_quality_gate_fills_a_metric_the_rule_gate_reads() -> None:
    assert QUALITY_GATE_METRIC in ACCURACY_METRICS
