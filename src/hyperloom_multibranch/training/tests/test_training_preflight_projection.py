# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Preflight and projection, read from the outputs Primus wrote on cluster-b for Qwen3-235B-A22B FP8 (fixtures/)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom_multibranch.training.preflight import (
    NetBaseline,
    Quarantine,
    read_inter_node,
    read_smoke,
    window_verdict,
)
from hyperloom_multibranch.training.projection import (
    read_memory,
    read_projection,
    simulation_error,
    target_peak_gb,
)

FIXTURES = Path(__file__).with_name("fixtures")


def _smoke(status="PASS", host="node-a", reasons=()):
    return {
        **json.loads((FIXTURES / "node_smoke_pass.json").read_text()),
        "status": status,
        "host": host,
        "fail_reasons": list(reasons),
    }


def test_the_inter_node_report_reads_as_bandwidths_by_collective_nodes_and_size():
    bandwidths = read_inter_node((FIXTURES / "preflight_2n_perf.md").read_text())
    assert bandwidths == {
        ("allreduce", 2, 64): 200.89,
        ("allreduce", 2, 1024): 354.73,
        ("alltoall", 2, 64): 79.07,
        ("alltoall", 2, 1024): 90.69,
    }


def test_a_window_is_measured_on_only_with_every_node_passing_and_the_network_at_its_baseline(tmp_path):
    baseline = read_inter_node((FIXTURES / "preflight_2n_perf.md").read_text())
    healthy = read_smoke([_smoke(host="node-a"), _smoke(host="node-b")])
    assert healthy.passing == ("node-a", "node-b") and window_verdict(healthy, baseline, baseline) == (True, ())
    slow = {**baseline, ("alltoall", 2, 1024): 60.0}
    ok, why = window_verdict(healthy, slow, baseline)
    assert not ok and why == ("alltoall over 2 nodes at 1024 MB: 60.0 GB/s, baseline 90.7",)
    sick = read_smoke([_smoke(host="node-a"), _smoke("FAIL", "node-b", ["gpu3: HBM busy"])])
    assert window_verdict(sick, baseline, baseline) == (False, ("node-b: node smoke failed (gpu3: HBM busy)",))
    held = Quarantine(tmp_path / "quarantine.json")
    held.add("node-a", "hung in all_to_all")
    assert window_verdict(healthy, baseline, baseline, held.hosts()) == (False, ("node-a is quarantined",))
    assert window_verdict(healthy, {("inter-p2p", 2, 64): 1.0}, baseline)[0], "a collective without a baseline"


def test_the_projection_reads_the_target_step_and_the_simulator_s_error():
    simulated = read_projection((FIXTURES / "projection_simulate.txt").read_text())
    measured = read_projection((FIXTURES / "projection_both.txt").read_text())
    assert (measured.target_nodes, measured.microbatches, measured.tokens_per_gpu) == (8, 4, 2013.0)
    assert (measured.iteration_ms, measured.grad_sync_ms, measured.moe_layer_ms) == (4069.783, 331.2, 9.79)
    assert simulated.moe_layer_ms == 5.19 and simulation_error(simulated, measured) == pytest.approx(1.886, abs=0.001)
    assert measured.compute_share == pytest.approx(0.914, abs=0.001)
    assert measured.target_gain(10.0) == pytest.approx(9.06, abs=0.01)
    with pytest.raises(ValueError, match="no target configuration"):
        read_projection("Traceback: origami is not installed")


def test_the_memory_projection_reads_as_state_activations_and_total():
    memory = read_memory((FIXTURES / "memory_simulate_1n.txt").read_text())
    assert (memory.state_gb, memory.activation_gb, memory.total_gb) == (69.211, 10.4219, 79.6329)
    with pytest.raises(ValueError):
        read_memory("torchrun exited with code 1")


def test_the_target_s_peak_carries_the_gap_the_proxy_measures_over_its_projection():
    proxy = read_memory((FIXTURES / "memory_simulate_1n.txt").read_text())
    target = read_memory(
        "  Param+Optimizer Memory: 175.8402 GB\n"
        "  Activation Memory (per batch size 1, seq len 4096): 65.5156 GB\n"
        "  Projected Total Memory: 241.3558 GB\n"
    )
    # Qwen3-235B FP8 at sequence 4096: the 12-layer proxy peaked at 111.78 GB on one node.
    assert target_peak_gb(111.78, proxy, target) == pytest.approx(273.5, abs=0.05)


def test_the_network_baseline_is_the_median_of_the_latest_readings(tmp_path):
    baseline = NetBaseline(tmp_path / "net.json")
    assert baseline.values() == {}
    for value in [100.0, 300.0, 200.0] + [250.0] * 10:
        baseline.record({("allreduce", 2, 1024): value})
    assert baseline.values() == {("allreduce", 2, 1024): 250.0}
    baseline.record({("allreduce", 2, 1024): 50.0})
    assert baseline.values()[("allreduce", 2, 1024)] == 250.0
