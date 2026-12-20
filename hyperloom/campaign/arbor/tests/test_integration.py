# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""End-to-end integration test — simulates a full campaign flow.

No Docker, no GPU, no LLM. Exercises the actual call chain:
  load_campaign → init state → render_program → run_gate → record → escalation → repeat
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import yaml

from arbor.measure import Kept, Reading, run_gate
from arbor.pack import load_campaign, render_program, validate_campaign
from arbor.state import CampaignState, Recorded


# ---------------------------------------------------------------------------
# Fixtures — build a complete pack + config on disk
# ---------------------------------------------------------------------------

PACK_YAML = {
    "name": "test-serving",
    "description": "Test serving pack",
    "objective": {
        "kind": "maximize_perf",
        "metric": "output_throughput",
        "direction": "max",
        "measurement": {"count": 1, "threshold_rel": 1.01},
    },
    "validator": {
        "bench": "validator/bench.sh",
        "correctness": "validator/correctness.sh",
        "protected": ["validator/"],
    },
    "workload": {"kind": "serving"},
    "constraints": [
        "Go deep — knobs are warmup only.",
        "Do not modify the validator.",
    ],
}


def _build_test_env(tmp: Path) -> Path:
    """Build a complete pack + harness knowledge + config on disk. Return config path."""
    # Pack
    pack_dir = tmp / "packs" / "test-serving"
    (pack_dir / "knowledge").mkdir(parents=True)
    (pack_dir / "validator").mkdir(parents=True)
    (pack_dir / "pack.yaml").write_text(yaml.dump(PACK_YAML))
    (pack_dir / "validator" / "bench.sh").write_text("#!/bin/bash\necho ok")
    (pack_dir / "validator" / "correctness.sh").write_text("#!/bin/bash\necho ok")
    (pack_dir / "knowledge" / "serving.md").write_text(
        "# Serving\n\nPack-level knowledge for serving workloads."
    )

    # Harness knowledge
    hk = tmp / "arbor" / "knowledge"
    hk.mkdir(parents=True)
    (hk / "general.md").write_text("# General\n\nHarness-level MI355X knowledge.")

    # Config
    config = {
        "pack": "test-serving",
        "identity": "test:serving:mi355x",
        "goal": "Maximize throughput",
        "docker_container": "test_container",
        "bench_script": "validator/bench.sh",
        "correctness_script": "validator/correctness.sh",
        "workspace_root": str(tmp),
        "model_name": "TestModel",
        "model_path": "/models/TestModel",
        "space": {
            "levels": ["config", "framework", "kernel", "feature"],
            "knobs": ["FLAG_A", "FLAG_B"],
        },
        "session_root": str(tmp / "sessions" / "test"),
    }
    config_path = tmp / "config.json"
    config_path.write_text(json.dumps(config))

    # Session dir
    (tmp / "sessions" / "test").mkdir(parents=True)

    return config_path


# ---------------------------------------------------------------------------
# The simulation
# ---------------------------------------------------------------------------

def test_full_campaign_simulation():
    """Simulate 8 iterations: 2 config KEEPs, 1 config REVERT, escalation,
    3 framework REVERTs, escalation to kernel, 1 kernel KEEP, 1 kernel REVERT."""

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        config_path = _build_test_env(tmp)
        session_dir = tmp / "sessions" / "test"
        state_path = session_dir / "session.json"

        # --- Load campaign ---
        campaign = load_campaign(str(config_path), str(tmp))
        errors = validate_campaign(campaign)
        assert errors == [], f"Validation errors: {errors}"

        # --- Init state ---
        state = CampaignState.from_campaign(campaign)

        # --- Iteration 1: config KEEP ---
        doc = render_program(campaign, state, str(tmp))
        assert "Harness-level" in doc
        assert "Pack-level" in doc
        assert "Go deep" in doc
        assert state.tier == "config"

        bench_result = {"output_throughput": 100.0, "status": "ok"}
        correctness = {"passed": True, "score": 1.0}
        gate = run_gate(campaign.pack.objective, Reading(bench_result, correctness, True), Kept(state.best_metric))
        assert gate.decision == "KEEP"

        state.record_keep(Recorded(iteration=1, metric=100.0, change="FLAG_A=1", tier="config"))
        state.save(state_path)
        assert state.best_metric == 100.0
        assert state.null_streak == 0
        assert state.tier_iters == 1

        # --- Iteration 2: config KEEP ---
        bench_result = {"output_throughput": 105.0, "status": "ok"}
        gate = run_gate(campaign.pack.objective, Reading(bench_result, correctness, True), Kept(state.best_metric))
        assert gate.decision == "KEEP"

        state.record_keep(Recorded(iteration=2, metric=105.0, change="FLAG_B=2", tier="config"))
        state.save(state_path)
        assert state.tier_iters == 2

        # --- Iteration 3: config REVERT ---
        bench_result = {"output_throughput": 104.0, "status": "ok"}
        gate = run_gate(campaign.pack.objective, Reading(bench_result, correctness, True), Kept(state.best_metric))
        assert gate.decision == "REVERT"

        state.record_revert(
            Recorded(iteration=3, metric=104.0, change="FLAG_C=1", tier="config", reason="below threshold")
        )
        state.save(state_path)
        assert state.null_streak == 1
        assert state.tier_iters == 3  # 3 iters in config

        # --- Iteration 4: escalation fires, render_program shows ESCALATION block ---
        levels = campaign.space.get("levels", [])
        escalation = state.check_escalation(levels)
        assert escalation == "framework", "Escalation should fire after 3 config iterations"
        state.apply_escalation(escalation)
        assert state.tier == "framework"
        assert state.null_streak == 0
        assert state.tier_iters == 0
        doc = render_program(campaign, state, str(tmp), escalation=escalation)
        assert "ESCALATION" in doc, "Program must contain ESCALATION block when escalation fired"
        assert "framework" in doc
        state.save(state_path)

        # --- Iterations 5-7: framework REVERTs ---
        for i in range(5, 8):
            bench_result = {"output_throughput": 103.0, "status": "ok"}
            gate = run_gate(campaign.pack.objective, Reading(bench_result, correctness, True), Kept(state.best_metric))
            assert gate.decision == "REVERT"
            state.record_revert(
                Recorded(iteration=i, metric=103.0, change=f"fw_patch_{i}", tier="framework", reason="no gain")
            )
            state.save(state_path)

        assert state.null_streak == 3
        assert state.tier == "framework"

        # --- Iteration 8: escalation to kernel ---
        escalation = state.check_escalation(levels)
        assert escalation == "kernel"
        state.apply_escalation(escalation)
        assert state.tier == "kernel"
        doc = render_program(campaign, state, str(tmp), escalation=escalation)
        assert "ESCALATION" in doc, "Program must contain ESCALATION block when escalation fired"
        assert "kernel" in doc
        state.save(state_path)

        # --- Iteration 9: kernel KEEP ---
        bench_result = {"output_throughput": 120.0, "status": "ok"}
        gate = run_gate(campaign.pack.objective, Reading(bench_result, correctness, True), Kept(state.best_metric))
        assert gate.decision == "KEEP"
        assert gate.delta_pct > 10

        state.record_keep(Recorded(iteration=9, metric=120.0, change="fused_moe_kernel", tier="kernel"))
        state.save(state_path)
        assert state.best_metric == 120.0

        # --- Verify state persists ---
        loaded = CampaignState.load(state_path)
        assert loaded.best_metric == 120.0
        assert loaded.tier == "kernel"
        assert loaded.iteration == 9

        # Count decisions
        keeps = [l for l in loaded.lessons if l.get("decision") == "KEEP"]
        reverts = [l for l in loaded.lessons if l.get("decision") == "REVERT"]
        escalations = [l for l in loaded.lessons if l.get("decision") == "ESCALATE"]
        assert len(keeps) == 3
        assert len(reverts) == 4
        assert len(escalations) == 2

        # --- Verify the program doc has the right content ---
        doc = render_program(campaign, loaded, str(tmp))
        assert "kernel" in doc
        assert "120.0" in doc or "120" in doc
        assert "fused_moe_kernel" in doc  # in history


def test_integrity_wired_to_gate():
    """Verify that integrity failure causes REVERT even with great bench results."""
    bench_result = {"output_throughput": 200.0, "status": "ok"}
    correctness = {"passed": True, "score": 1.0}
    objective = PACK_YAML["objective"]

    # Integrity OK → KEEP
    gate = run_gate(objective, Reading(bench_result, correctness, integrity_ok=True), Kept(100.0))
    assert gate.decision == "KEEP"

    # Integrity FAIL → INVALID (not measured; the tree is preserved)
    gate = run_gate(objective, Reading(bench_result, correctness, integrity_ok=False), Kept(100.0))
    assert gate.decision == "INVALID"
    assert gate.revert_tree is False
    assert not gate.integrity_ok
    assert "integrity" in gate.reason.lower()


def test_find_witness_flow():
    """Simulate a find_witness campaign (NaN reproducer-style)."""
    objective = {
        "kind": "find_witness",
        "metric": "witness_found",
        "direction": "max",
        "measurement": {"count": 1, "threshold_rel": 1.0},
    }
    correctness = {"passed": True, "score": 1.0}

    # No witness → REVERT
    bench = {"witness_found": 0, "status": "ok"}
    gate = run_gate(objective, Reading(bench, correctness, True), Kept(None))
    assert gate.decision == "REVERT"

    # Witness found → KEEP
    bench = {"witness_found": 1, "status": "ok"}
    gate = run_gate(objective, Reading(bench, correctness, True), Kept(None))
    assert gate.decision == "KEEP"


def test_minimize_direction_flow():
    """Simulate a minimize_metric campaign (kernel latency)."""
    objective = {
        "kind": "maximize_perf",
        "metric": "mean_case_ms",
        "direction": "min",
        "measurement": {"count": 1, "threshold_rel": 1.01},
    }
    correctness = {"passed": True, "score": 1.0}

    # Faster → KEEP
    bench = {"mean_case_ms": 25.0, "status": "ok"}
    gate = run_gate(objective, Reading(bench, correctness, True), Kept(30.0))
    assert gate.decision == "KEEP"
    assert gate.delta_pct > 0

    # Slower → REVERT
    bench = {"mean_case_ms": 31.0, "status": "ok"}
    gate = run_gate(objective, Reading(bench, correctness, True), Kept(30.0))
    assert gate.decision == "REVERT"

    # Within threshold → REVERT
    bench = {"mean_case_ms": 29.8, "status": "ok"}
    gate = run_gate(objective, Reading(bench, correctness, True), Kept(30.0))
    assert gate.decision == "REVERT"  # 0.67% < 1% threshold


def test_driver_escalation_between_sessions():
    """Simulate what driver.py does between sessions: load state, check escalation."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        state_path = tmp / "session.json"

        # Session 1 leaves state at config with 3 null streak
        state = CampaignState(tier="config", tier_iters=4, null_streak=3, best_metric=100.0)
        state.save(state_path)

        # Driver reloads and checks escalation (what driver.py does)
        loaded = CampaignState.load(state_path)
        levels = ["config", "framework", "kernel", "feature"]
        escalation = loaded.check_escalation(levels)
        assert escalation == "framework"

        loaded.apply_escalation(escalation)
        loaded.save(state_path)

        # Session 2 picks up at framework tier
        session2_state = CampaignState.load(state_path)
        assert session2_state.tier == "framework"
        assert session2_state.null_streak == 0
        assert session2_state.tier_iters == 0
