# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Baseline accuracy-eval handling: eval-rooted failure classification, enablement routing and the accuracy stop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


# --- baseline accuracy missing -> stop the whole run -----------------------


# --- the eval reader ---------------------------------------------------------
def _write_gsm8k_results(round_dir: Path, score: float) -> None:
    """Write a minimal lm-eval ``results*.json`` under a round dir."""
    d = round_dir / "benchmark_vllm_x"
    d.mkdir(parents=True, exist_ok=True)
    (d / "results_x.json").write_text(
        json.dumps({"results": {"gsm8k": {"exact_match,strict-match": score}}}),
        encoding="utf-8",
    )


def test_the_eval_reader_prefers_a_measured_rounds_file_over_a_warmups(tmp_path):
    attempt = tmp_path / "runs" / "baseline" / "786a793e"
    _write_gsm8k_results(attempt / "warmup_round", 0.10)
    _write_gsm8k_results(attempt / "measure_round", 0.90)

    from hyperloom.rounds.accuracy_gate import parse_eval_results

    parsed = parse_eval_results(attempt, framework="vllm")
    assert parsed["accuracy"] == pytest.approx(0.90)


# --- eval-origin enablement routing (flag on) ------------------------------
