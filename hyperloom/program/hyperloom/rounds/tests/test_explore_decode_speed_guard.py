# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An explore variant is graded on the P50 decode speed its round measured, against an anchor that carries one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.common.perf_metric import TPOT_P50_MS, decode_speed_of
from hyperloom.rounds.benchmark_result import extract_benchmark_measurement
from hyperloom.rounds.tests.test_round_measurement import _agentx, _agentx_result
from inference_suite.contracts import RunLayout
from inference_suite.contracts.report import AGENTX_LATENCY_KEYS


def _round_measurement(tmp_path: Path, *, tpot_p50_sec: float) -> dict:
    """What a grader reads off the run_dir of an AgentX round whose report states a median TPOT of ``tpot_p50_sec``."""
    latency = {**dict.fromkeys(AGENTX_LATENCY_KEYS), "tpot_p50": tpot_p50_sec}
    layout = RunLayout(tmp_path / "run")
    layout.report.parent.mkdir(parents=True, exist_ok=True)
    report = _agentx(_agentx_result(latency_seconds=latency))
    layout.report.write_text(json.dumps(report.to_document()), encoding="utf-8")
    return extract_benchmark_measurement(layout.root)


def test_the_rounds_measurement_carries_the_round_s_p50_tpot(tmp_path):
    measurement = _round_measurement(tmp_path, tpot_p50_sec=0.021)

    assert measurement[TPOT_P50_MS] == pytest.approx(21.0)
    assert decode_speed_of(measurement) == pytest.approx(1000.0 / 21.0)
