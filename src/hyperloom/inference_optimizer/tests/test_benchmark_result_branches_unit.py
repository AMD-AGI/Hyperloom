# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Measurement validity."""

from __future__ import annotations

from hyperloom.orchestrator.actions.executors import benchmark_result as br


# ---- is_valid_measurement -------------------------------------------------
def test_is_valid_measurement():
    assert br.is_valid_measurement(None) is False
    assert br.is_valid_measurement("nope") is False
    assert br.is_valid_measurement({"output_throughput": 10.0, "completed_requests": 5}) is True
    assert br.is_valid_measurement({"output_throughput": 0.0, "completed_requests": 5}) is False
    assert br.is_valid_measurement({"output_throughput": 10.0, "completed_requests": 0}) is False


# ---- is_valid_measurement, scriptable runs --------------------------------
def test_is_valid_measurement_scriptable_gate(monkeypatch):
    # Scriptable run: valid on positive throughput when the quality gate passes.
    assert br.is_valid_measurement({"quality_gate": {"passed": True}, "output_throughput": 5.0}) is True
    # Scriptable run whose quality gate fails is not selectable.
    monkeypatch.setattr(br, "quality_gate_passed", lambda qg, require=False: False, raising=False)
    import hyperloom.orchestrator.actions.executors._accuracy_gate as ag

    monkeypatch.setattr(ag, "quality_gate_passed", lambda qg, require=False: False)
    assert br.is_valid_measurement({"quality_gate": {"passed": False}, "output_throughput": 5.0}) is False
