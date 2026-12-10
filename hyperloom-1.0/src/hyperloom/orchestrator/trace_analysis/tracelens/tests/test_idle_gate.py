###############################################################################
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for the shared trace-health gate helpers (_idle_gate)."""

from __future__ import annotations

from pathlib import Path

from hyperloom.orchestrator.trace_analysis.tracelens import _idle_gate as ig


def test_high_idle_warning_shape():
    w = ig.build_high_idle_warning(
        idle_pct=91.234,
        threshold_pct=80.0,
        report_path=Path("/tmp/analysis.md"),
    )
    assert w["code"] == "high_gpu_idle_pct"
    assert w["severity"] == "warning"
    assert w["idle_pct"] == 91.23  # rounded to 2 dp
    assert w["threshold_pct"] == 80.0
    assert w["source"] == "/tmp/analysis.md"
    assert "GPU was idle 91.23%" in w["message"]
    assert "parameter optimization" in w["message"]


# Low-compute gate


def test_low_compute_warning_shape():
    w = ig.build_low_compute_warning(
        compute_pct=3.994,
        threshold_pct=10.0,
        report_path=Path("/tmp/analysis.md"),
        exposed_comm_pct=95.991,
    )
    assert w["code"] == "low_gpu_compute_pct"
    assert w["severity"] == "warning"
    assert w["compute_pct"] == 3.99  # rounded to 2 dp
    assert w["threshold_pct"] == 10.0
    assert w["exposed_comm_pct"] == 95.99
    assert w["source"] == "/tmp/analysis.md"
    assert "Only 3.99% of trace wall time is compute" in w["message"]
    assert "95.99%" in w["message"]
    # The warning must name the spin-wait failure mode, since a near-zero idle share is exactly what lets this trace
    # slip past the idle gate.
    assert "spin-waiting collective" in w["message"]


def test_low_compute_warning_omits_comm_when_unknown():
    w = ig.build_low_compute_warning(
        compute_pct=5.0,
        threshold_pct=10.0,
        report_path=Path("/tmp/analysis.md"),
    )
    assert "exposed_comm_pct" not in w
    assert "Exposed communication accounts for" not in w["message"]
