# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.measure — pure gate logic, no Docker."""

from __future__ import annotations

from arbor.measure import Kept, Reading, run_gate

OBJECTIVE_MAX = {
    "kind": "maximize_perf",
    "metric": "output_throughput",
    "direction": "max",
    "measurement": {"count": 1, "threshold_rel": 1.01},
}

OBJECTIVE_MIN = {
    "kind": "maximize_perf",
    "metric": "mean_case_ms",
    "direction": "min",
    "measurement": {"count": 1, "threshold_rel": 1.01},
}

OBJECTIVE_WITNESS = {
    "kind": "find_witness",
    "metric": "witness_found",
    "direction": "max",
}

OK_CORRECTNESS = {"passed": True, "score": 1.0}
FAIL_CORRECTNESS = {"passed": False, "score": 0.0, "error": "2+2=5"}


def test_keep_on_improvement():
    bench = {"output_throughput": 110.0, "status": "ok"}
    r = run_gate(OBJECTIVE_MAX, Reading(bench, OK_CORRECTNESS, True), Kept(100.0))
    assert r.decision == "KEEP"
    assert r.delta_pct > 0


def test_revert_below_threshold():
    bench = {"output_throughput": 100.5, "status": "ok"}
    r = run_gate(OBJECTIVE_MAX, Reading(bench, OK_CORRECTNESS, True), Kept(100.0))
    assert r.decision == "REVERT"


def test_revert_on_correctness_fail():
    bench = {"output_throughput": 200.0, "status": "ok"}
    r = run_gate(OBJECTIVE_MAX, Reading(bench, FAIL_CORRECTNESS, True), Kept(100.0))
    assert r.decision == "REVERT"
    assert not r.correctness_passed


def test_integrity_fail_is_not_measured():
    """A moved instrument invalidates the measurement, not the change."""
    bench = {"output_throughput": 200.0, "status": "ok"}
    r = run_gate(OBJECTIVE_MAX, Reading(bench, OK_CORRECTNESS, False), Kept(100.0))
    assert r.decision == "INVALID"
    assert r.revert_tree is False
    assert not r.integrity_ok


def test_bench_fail_is_not_measured():
    """A bench that never ran says nothing about the change."""
    bench = {"status": "failed", "error": "timeout"}
    r = run_gate(OBJECTIVE_MAX, Reading(bench, OK_CORRECTNESS, True), Kept(100.0))
    assert r.decision == "INVALID"
    assert r.revert_tree is False


def test_first_measurement_is_keep():
    bench = {"output_throughput": 50.0, "status": "ok"}
    r = run_gate(OBJECTIVE_MAX, Reading(bench, OK_CORRECTNESS, True), Kept(None))
    assert r.decision == "KEEP"


def test_minimize_direction():
    bench = {"mean_case_ms": 25.0, "status": "ok"}
    r = run_gate(OBJECTIVE_MIN, Reading(bench, OK_CORRECTNESS, True), Kept(30.0))
    assert r.decision == "KEEP"
    assert r.delta_pct > 0


def test_minimize_revert_on_regression():
    bench = {"mean_case_ms": 31.0, "status": "ok"}
    r = run_gate(OBJECTIVE_MIN, Reading(bench, OK_CORRECTNESS, True), Kept(30.0))
    assert r.decision == "REVERT"


def test_find_witness_keep():
    bench = {"witness_found": 1, "status": "ok"}
    r = run_gate(OBJECTIVE_WITNESS, Reading(bench, OK_CORRECTNESS, True), Kept(None))
    assert r.decision == "KEEP"


def test_find_witness_revert():
    bench = {"witness_found": 0, "status": "ok"}
    r = run_gate(OBJECTIVE_WITNESS, Reading(bench, OK_CORRECTNESS, True), Kept(None))
    assert r.decision == "REVERT"


def test_the_gates_runner_hands_the_gate_what_it_measured_and_the_kept_trees_reading(tmp_path, monkeypatch):
    """run_full_gate itself, with its probes of the container replaced: the reported metric, the correctness
    check's result and the instrument's check reach the gate, and so does the kept tree's reading."""
    from types import SimpleNamespace

    from arbor.measure import runner

    digests = {"/v/bench.sh": "abc"}
    monkeypatch.setattr(runner, "snapshot_digests", lambda container, paths: dict(digests))
    results = iter([OK_CORRECTNESS, FAIL_CORRECTNESS])
    monkeypatch.setattr(runner, "run_correctness", lambda config, iter_dir: next(results))
    campaign = SimpleNamespace(config={"docker_container": "c"}, pack=SimpleNamespace(objective=OBJECTIVE_MAX))
    state = SimpleNamespace(validator_digests=digests, best_metric=100.0)

    kept = runner.run_full_gate(campaign, state, tmp_path, 1, reported_metric=110.0)
    assert (kept.decision, kept.metric_value, kept.best, kept.correctness_passed) == ("KEEP", 110.0, 100.0, True)

    failed = runner.run_full_gate(campaign, state, tmp_path, 2, reported_metric=110.0)
    assert failed.decision == "REVERT" and "2+2=5" in failed.reason and failed.best == 100.0
