# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Real Arbor loop — 3 iterations with real bench, real git, real gate.

Server must be running. Does NOT restart the server.
Tests the harness mechanics: commit → bench → gate → keep/revert → escalation.

Usage:
    PYTHONPATH=. python3 arbor/tests/run_real_loop.py --config configs/<campaign>.json
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from arbor.execute.bench import run_bench, run_correctness
from arbor.execute import commit, revert, changed_files, save_patch
from arbor.measure import Kept, Reading, run_gate, snapshot_digests, verify_unchanged
from arbor.pack import load_campaign, render_program
from arbor.state import CampaignState, Recorded


def run_iteration(campaign, state, state_path, n, change_desc, change_cmd):
    """Run one iteration: edit → commit → bench → gate → keep/revert."""
    config = campaign.config
    container = config["docker_container"]
    workspace = config.get("workspace_root", "")
    session_dir = Path(str(campaign.session_root))
    iter_dir = session_dir / f"iter_{n}"
    iter_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'─' * 50}")
    print(f"  ITERATION {n} — {change_desc}")
    print(f"{'─' * 50}")

    doc = render_program(campaign, state, str(Path(state_path).parent.parent.parent))
    print(f"  Program: {len(doc)} chars, tier={state.tier}")

    subprocess.run(
        ["docker", "exec", container, "bash", "-c", change_cmd],
        check=True, capture_output=True,
    )

    sha = commit(container, workspace, f"iter-{n}: {change_desc}")
    files = changed_files(container, workspace)
    print(f"  Committed: {sha[:12]}  files={files}")

    current = snapshot_digests(container, list(state.validator_digests.keys()))
    integrity = verify_unchanged(state.validator_digests, current)
    print(f"  Integrity: {integrity.ok}")

    correctness = run_correctness(config, str(iter_dir))
    print(f"  Correctness: passed={correctness.get('passed')}")

    t0 = time.time()
    bench_result = run_bench(config, str(iter_dir))
    elapsed = time.time() - t0
    metric_key = campaign.pack.objective.get("metric", "output_throughput")
    value = bench_result.get(metric_key, 0)
    print(f"  Bench: {value} in {elapsed:.1f}s")

    gate = run_gate(campaign.pack.objective, Reading(bench_result, correctness, integrity.ok), Kept(state.best_metric))
    print(f"  Gate: {gate.decision} — {gate.reason}")

    if gate.decision == "KEEP":
        state.record_keep(Recorded(iteration=n, metric=gate.metric_value,
                          change=change_desc, tier=state.tier))
        save_patch(container, workspace, str(iter_dir / "patch.diff"))
        print(f"  → KEEP  {gate.delta_pct:+.1f}%")
    else:
        state.record_revert(Recorded(iteration=n, metric=gate.metric_value,
                            change=change_desc, tier=state.tier, reason=gate.reason))
        revert(container, workspace)
        print(f"  → REVERT  {gate.reason}")

    state.save(str(state_path))
    return gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    from arbor.cli.iterate import _find_arbor_root
    arbor_root = _find_arbor_root(config_path)
    campaign = load_campaign(str(config_path), str(arbor_root))
    config = campaign.config
    container = config["docker_container"]
    workspace = config.get("workspace_root", "")

    session_dir = Path(str(campaign.session_root))
    session_dir.mkdir(parents=True, exist_ok=True)
    state_path = session_dir / "session.json"

    state = CampaignState.from_campaign(campaign)

    validator_paths = campaign.pack.validator.get("protected", [])
    if workspace and validator_paths:
        state.validator_digests = snapshot_digests(
            container, [f"{workspace}/{p}" for p in validator_paths]
        )

    # Baseline (iter 0)
    print("=" * 50)
    print("  BASELINE")
    print("=" * 50)
    iter_dir = session_dir / "iter_0"
    iter_dir.mkdir(parents=True, exist_ok=True)
    bench_result = run_bench(config, str(iter_dir))
    metric_key = campaign.pack.objective.get("metric", "output_throughput")
    baseline = bench_result.get(metric_key, 0)
    state.record_baseline(baseline)
    state.save(str(state_path))
    print(f"  Baseline: {baseline} {state.metric_unit}")

    # 3 iterations with trivial changes
    run_iteration(campaign, state, state_path, 1,
        "trivial change 1",
        f"echo '# iter 1' >> {workspace}/ARBOR_TEST.txt")
    run_iteration(campaign, state, state_path, 2,
        "trivial change 2",
        f"echo '# iter 2' >> {workspace}/ARBOR_TEST.txt")
    run_iteration(campaign, state, state_path, 3,
        "trivial change 3",
        f"echo '# iter 3' >> {workspace}/ARBOR_TEST.txt")

    # Summary
    final = CampaignState.load(str(state_path))
    keeps = sum(1 for l in final.lessons if l.get("decision") == "KEEP")
    reverts = sum(1 for l in final.lessons if l.get("decision") == "REVERT")
    escalations = sum(1 for l in final.lessons if l.get("decision") == "ESCALATE")

    print(f"\n{'=' * 50}")
    print("  RESULT")
    print(f"{'=' * 50}")
    print(f"  Baseline: {final.baseline} {final.metric_unit}")
    print(f"  Best:     {final.best_metric} {final.metric_unit}")
    print(f"  Tier:     {final.tier}")
    print(f"  KEEPs={keeps}  REVERTs={reverts}  ESCALATIONs={escalations}")
    for l in final.lessons:
        print(f"    [{l['decision']}] {l.get('change', '?')} → {l.get('metric', '?')}")


if __name__ == "__main__":
    main()
