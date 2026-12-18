# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the MLPerf harness's output mapped into the InferenceX result schema, against upstream's real output.

The fixtures are one smoke run's ``result_summary.json`` and ``scores.json`` from ``inference-endpoint``, with only
the per-turn lists trimmed.
"""

from __future__ import annotations

import copy
import json

import pytest

from inference_suite.load.mlperf_report import MlperfReportError, map_mlperf
from inference_suite.tests.recorded import RECORDED

_FIXTURES = RECORDED / "mlperf_agentic_smoke"


def _report() -> dict:
    return json.loads((_FIXTURES / "result_summary.json").read_text(encoding="utf-8"))


def _scores() -> dict:
    return json.loads((_FIXTURES / "scores.json").read_text(encoding="utf-8"))


def _map(report=None, scores=None, **kw):
    return map_mlperf(
        _report() if report is None else report,
        corpus=kw.pop("corpus", "agentic_combined_v6"),
        scores=scores,
    )


def test_upstream_percentile_keys_carry_real_latencies():
    """Upstream keys percentiles as ``"50.0"``; a reader looking up ``"50"`` wrote 0.0 for all of them."""
    mapped = _map()
    assert mapped["median_ttft_ms"] == pytest.approx(3325.72024)
    assert mapped["p90_ttft_ms"] == pytest.approx(8220.389053)
    assert mapped["p99_ttft_ms"] == pytest.approx(42970.906161)
    assert mapped["median_tpot_ms"] == pytest.approx(76.69808934675615)
    assert mapped["p90_tpot_ms"] == pytest.approx(1012.8065783333334)
    assert mapped["median_e2el_ms"] == pytest.approx(22622.874268)
    assert mapped["p99_e2el_ms"] == pytest.approx(277600.946081)
    assert mapped["std_ttft_ms"] == pytest.approx(9251.136500507198)
    assert mapped["mean_e2el_ms"] == pytest.approx(43923.38362456977)


def test_throughput_and_counts_come_from_the_report():
    mapped = _map()
    assert mapped["output_throughput"] == pytest.approx(78.98510974994119)
    assert mapped["request_throughput"] == pytest.approx(0.25808204553552216)
    assert mapped["duration"] == pytest.approx(666.454730096)
    assert mapped["completed"] == 172
    assert mapped["total_output_tokens"] == 52640
    assert mapped["request_error_rate"] == 0.0
    assert mapped["submission_valid"] is True
    assert mapped["osl_distribution"]["p50"] == 30


def test_the_corpus_is_recorded():
    assert _map(corpus="agentic_combined_v6")["corpus_loader"] == "agentic_combined_v6"


def test_no_interactivity_key_is_written():
    """The harness has no per-request OSL/E2EL series; 1/TPOT is not that axis."""
    mapped = _map()
    assert not [key for key in mapped if key.startswith("e2e_norm_intvty")]


def test_inline_accuracy_and_unscored_turns():
    mapped = _map(scores=_scores())
    assert mapped["accuracy_score"] == pytest.approx(0.7178)
    assert mapped["accuracy_missing_turns"] == 0


def test_no_scores_file_leaves_accuracy_absent():
    assert "accuracy_score" not in _map()


@pytest.mark.parametrize(
    "state,complete,reasons",
    [
        ("interrupted", True, ["interrupted"]),
        ("completed", False, ["incomplete_run"]),
        ("interrupted", False, ["interrupted", "incomplete_run"]),
        ("completed", True, []),
    ],
)
def test_the_submission_verdict_is_mapped(state, complete, reasons):
    report = _report()
    report.update(complete=complete, state=state)
    mapped = _map(report)
    assert mapped["submission_valid"] is (not reasons)
    assert mapped["submission_invalid_reasons"] == reasons


def test_failed_samples_are_an_error_rate_over_issued():
    report = _report()
    report["n_samples_failed"] = 43
    assert _map(report)["request_error_rate"] == pytest.approx(25.0)


def test_a_series_with_no_samples_is_absent_not_zero():
    report = _report()
    report["ttft"] = {}
    mapped = _map(report)
    assert "median_ttft_ms" not in mapped
    assert mapped["median_tpot_ms"] > 0


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda r: r.pop("n_samples_completed"), id="missing-counter"),
        pytest.param(lambda r: r["ttft"]["percentiles"].pop("50.0"), id="missing-p50"),
        pytest.param(lambda r: r["ttft"].pop("std_dev"), id="std-renamed"),
        pytest.param(lambda r: r.__setitem__("tps", "78.9"), id="non-numeric-tps"),
    ],
)
def test_a_schema_mismatch_raises_instead_of_mapping_zeros(mutate):
    report = copy.deepcopy(_report())
    mutate(report)
    with pytest.raises(MlperfReportError):
        _map(report)


def test_a_scores_file_without_turns_raises():
    with pytest.raises(MlperfReportError):
        _map(scores={"score": 0.7})
