# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the per-round GPU telemetry artifact."""

from __future__ import annotations

import json
import logging
from dataclasses import replace

from hyperloom.rounds.gpu import gpu_metrics as gpu_metrics_module
from hyperloom.rounds.gpu.gpu_metrics import GPU_ARTIFACT_NAME, gpu_metrics, write_gpu_metrics
from inference_suite.contracts import GPU_METRIC_KEYS, GpuMonitorBlock, MetricStats

# Two cards of one production round, so the weighting below is real. The monitor of that round sampled neither
# utilization nor VRAM.
BLOCK = GpuMonitorBlock(
    gpu=0,
    sample_count=35,
    power_watts=MetricStats(min=253.0, max=943.0, avg=476.5),
    temperature_c=MetricStats(min=56.0, max=63.0, avg=58.6),
    gpu_clock_mhz=MetricStats(min=94, max=2402, avg=1030.1),
    mem_clock_mhz=MetricStats(min=2000, max=2000, avg=2000.0),
)
BLOCK_2 = GpuMonitorBlock(
    gpu=1,
    sample_count=126,
    power_watts=MetricStats(min=253.0, max=848.0, avg=471.6),
    temperature_c=MetricStats(min=56.0, max=63.0, avg=58.8),
    gpu_clock_mhz=MetricStats(min=94, max=2400, avg=1682.3),
    mem_clock_mhz=MetricStats(min=2000, max=2000, avg=2000.0),
)


def test_one_block_yields_its_numbers():
    out = gpu_metrics((BLOCK,))

    assert out["avg_power_w"] == 476.5
    assert out["max_power_w"] == 943.0
    assert out["avg_temp_c"] == 58.6
    assert out["max_temp_c"] == 63.0
    assert out["avg_clock_mhz"] == 1030.1
    assert out["avg_mem_clock_mhz"] == 2000.0
    assert out["samples"] == 35
    assert out["blocks"] == 1


def test_means_are_weighted_by_sample_count():
    """A 35-sample block must not pull the round's mean as hard as a 126-sample one."""
    out = gpu_metrics((BLOCK, BLOCK_2))

    # Weighted mean: (476.5*35 + 471.6*126) / 161
    assert out["avg_power_w"] == 472.67
    assert out["avg_temp_c"] == 58.76
    assert out["max_power_w"] == 943.0
    assert out["samples"] == 161
    assert out["blocks"] == 2


def test_an_unread_metric_is_null_not_zero():
    """A 0% utilization reading asserts the GPU sat idle through the round, the opposite of an unsampled metric."""
    out = gpu_metrics((BLOCK,))

    assert out["avg_gpu_util_pct"] is None
    assert out["max_gpu_util_pct"] is None
    assert out["avg_vram_pct"] is None
    assert out["max_vram_pct"] is None


def test_a_measured_zero_is_not_a_missing_reading():
    out = gpu_metrics((replace(BLOCK, power_watts=MetricStats(min=0.0, max=0.0, avg=0.0)),))

    assert out["avg_power_w"] == 0.0
    assert out["max_power_w"] == 0.0


def test_every_metric_a_block_carries_is_read():
    stats = MetricStats(min=1.0, max=3.0, avg=2.0)
    out = gpu_metrics((GpuMonitorBlock(0, 10, **dict.fromkeys(GPU_METRIC_KEYS, stats)),))

    assert {key: value for key, value in out.items() if value is None} == {}


def test_a_block_that_measured_nothing_is_not_counted_as_a_sample():
    """``sample_count`` beside no metric would put a large count next to a row of nulls."""
    out = gpu_metrics((GpuMonitorBlock(gpu=0, sample_count=27000), BLOCK))

    assert out["blocks"] == 2
    assert out["samples"] == 35
    assert out["avg_power_w"] == 476.5


def test_a_report_without_gpu_monitor_yields_nothing():
    """Absence of a block is a different answer from a block full of nulls."""
    assert gpu_metrics(()) == {}


def test_the_artifact_is_written_into_the_round(tmp_path):
    path = write_gpu_metrics(tmp_path, (BLOCK,), source="report.json")

    assert path == str(tmp_path / GPU_ARTIFACT_NAME)
    payload = json.loads((tmp_path / GPU_ARTIFACT_NAME).read_text(encoding="utf-8"))
    assert payload["avg_power_w"] == 476.5
    assert payload["schema_version"] == 1
    assert payload["source"] == "report.json"


def test_a_report_without_telemetry_writes_no_artifact_and_stays_quiet(tmp_path, caplog):
    """An empty artifact would claim the question was answered; a warning here would drown the failed-write one."""
    with caplog.at_level(logging.WARNING):
        assert write_gpu_metrics(tmp_path, (), source="report.json") is None
    assert not (tmp_path / GPU_ARTIFACT_NAME).exists()
    assert caplog.text == ""


def test_a_failed_write_is_reported_not_swallowed(tmp_path, monkeypatch, caplog):
    """Telemetry that was read but could not be written is a defect, and has to be audible."""

    def explode(*_a, **_k):
        raise OSError("read-only workspace")

    monkeypatch.setattr(gpu_metrics_module, "atomic_write_json", explode)

    with caplog.at_level(logging.WARNING):
        assert write_gpu_metrics(tmp_path, (BLOCK,), source="report.json") is None
    assert "could not be written" in caplog.text
