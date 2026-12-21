# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Dry-run mode — exercises the full harness loop without GPU, server, or container.

Uses a local temp git repo as workspace, synthetic bench results, and real
state management / escalation / gate logic. Completes in ~20 seconds.

    python3 -m arbor run --config <campaign config>.json --dry-run

The temp repo is local, so its commits run here (``@host``): no docker needed.
"""

from __future__ import annotations

import json
import random
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from arbor.cli.iterate import _find_arbor_root
from arbor.execute import workspace
from arbor.measure.gate import Kept, Reading, run_gate
from arbor.pack import load_campaign, render_program
from arbor.state import CampaignState, Recorded

#: The program.
_GIT = "git"
#: The function of ``arbor.execute.workspace`` that a dry run replaces.
_WORKSPACE_GIT = "git"
#: The folder of the workspace that holds the config.
_CONFIG_DIR = "arbor"


def _make_local_repo(tmp: Path) -> Path:
    repo = tmp / "workspace"
    repo.mkdir()
    subprocess.run([_GIT, "init"], cwd=repo, capture_output=True, check=True)
    subprocess.run([_GIT, "config", "user.email", "arbor-dry-run@test"],
                   cwd=repo, capture_output=True, check=True)
    subprocess.run([_GIT, "config", "user.name", "Arbor Dry Run"],
                   cwd=repo, capture_output=True, check=True)
    (repo / _CONFIG_DIR).mkdir()
    (repo / _CONFIG_DIR / "config.json").write_text('{"server_env": {}, "server_flags": ""}')
    subprocess.run([_GIT, "add", "-A"], cwd=repo, capture_output=True, check=True)
    subprocess.run([_GIT, "commit", "-m", "initial"],
                   cwd=repo, capture_output=True, check=True)
    return repo


def _local_git(_container: str, workspace_dir: str, *args: str) -> str:
    r = subprocess.run([_GIT, *args], cwd=workspace_dir,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {(r.stderr or r.stdout).strip()}")
    return r.stdout.strip()


def _mock_has_changes(_container: str, workspace_dir: str) -> bool:
    r = subprocess.run([_GIT, "status", "--porcelain"], cwd=workspace_dir,
                       capture_output=True, text=True)
    return bool(r.stdout.strip())


def parser():
    """``arbor run --dry-run``'s parser, built without parsing (arbor/cli/payload.py makes its argv and schema)."""
    import argparse
    parser = argparse.ArgumentParser(prog="arbor dry-run")
    parser.add_argument("--config", required=True, help="Campaign config JSON")
    parser.add_argument("--max-iters", type=int, default=10, help="iterations on synthetic numbers")
    parser.add_argument("--cooldown", type=int, default=1, help="Seconds between iterations")
    parser.add_argument("--seed", type=int, default=42, help="the synthetic numbers' random seed")
    parser.add_argument("--opt-objective", default=None, metavar="TEXT",
                        help="the metric to optimize in place of the pack's, as `arbor run --opt-objective` takes it")
    return parser


#: The changes a dry run pretends an agent made, one an iteration, in turn.
_CHANGES = (
    "set VLLM_ROCM_USE_AITER=1",
    "set --speculative-eagle-topk 3",
    "export HIP_FORCE_DEV_KERNARG=1",
    "patch sglang/srt/layers/moe.py — fused gate",
    "rewrite attention backward kernel",
    "add persistent MoE dispatch",
    "enable flash decoding v2",
    "tune NCCL_ALGO=Ring",
    "set HIPBLASLT_TUNING_FILE=/tmp/gemm.csv",
    "add custom all-reduce kernel",
)


def _agent_edit(repo: Path, i: int, change: str) -> None:
    """Simulate the agent's edit of iteration ``i``, and commit it using real workspace code (mocked to local
    git)."""
    cfg_path = repo / _CONFIG_DIR / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg.setdefault("server_env", {})
    cfg["server_env"][f"DRY_RUN_ITER_{i}"] = "1"
    cfg_path.write_text(json.dumps(cfg, indent=2))

    with patch.object(workspace, _WORKSPACE_GIT, side_effect=lambda c, w, *a: _local_git(c, str(repo), *a)):
        sha = workspace.commit(workspace.HOST, str(repo), f"iter-{i}: {change}")
    print(f"[dry-run] Committed: {sha[:12]}")


def _synthetic_bench(rng: random.Random, state, baseline: float, keys: tuple) -> dict:
    """A synthetic bench result — some better, some worse.

    The metric key comes from the PACK, not a literal. Hardcoding "output_throughput" made this whole dry run
    vacuous for any pack gating on something else: with a pack that gates on mean_interactivity, every iteration
    returned "bench output missing metric key" and the run exercised nothing but the not-measured path while
    still exiting 0. ``keys``: the pack's metric, and its second one or None."""
    metric_key, secondary_key = keys
    noise = rng.gauss(0, 3)
    if rng.random() < 0.4:
        noise += 5  # 40% chance of improvement
    metric = (state.best_metric or baseline) + noise
    bench_result = {metric_key: round(metric, 1), "status": "ok",
                    "num_requests_successful": 100, "num_requests_total": 100}
    if secondary_key:
        # Loosely correlated with the primary, so frontier trades occur.
        bench_result[secondary_key] = round(
            (state.best_secondary or baseline / 2)
            + rng.gauss(0, 2) - noise * 0.3, 1)
    return bench_result


def _book(state, gate, i: int, change: str, places: tuple[Path, Path]) -> None:
    """Record the gate's verdict in ``state`` as the loop does; ``places`` are the local repository and the
    iteration's folder. A KEEP saves its patch, a REVERT reverts the tree, both with the real workspace code."""
    repo, iter_dir = places
    if gate.decision == "KEEP":
        with patch.object(workspace, _WORKSPACE_GIT, side_effect=lambda c, w, *a: _local_git(c, str(repo), *a)):
            workspace.save_patch(workspace.HOST, str(repo), str(iter_dir / "patch.diff"))
        state.record_keep(Recorded(iteration=i, metric=gate.metric_value,
                                   change=change, tier=state.tier,
                                   advanced_metric=gate.booked,
                                   secondary=gate.secondary_value,
                                   frontier=gate.frontier))
        shape = " [frontier]" if gate.frontier else \
                ("" if gate.booked else " [kept, not booked]")
        print(f"[dry-run] KEEP: {gate.metric_value:.1f} "
              f"({gate.delta_pct:+.1f}%){shape}")
    elif gate.decision == "INVALID":
        state.record_invalid(Recorded(iteration=i, change=change, tier=state.tier,
                                      reason=gate.reason))
        print(f"[dry-run] INVALID (not measured): {gate.reason}")
    else:
        with patch.object(workspace, _WORKSPACE_GIT, side_effect=lambda c, w, *a: _local_git(c, str(repo), *a)):
            workspace.revert(workspace.HOST, str(repo))
        state.record_revert(Recorded(iteration=i, metric=gate.metric_value,
                                     change=change, tier=state.tier, reason=gate.reason))
        print(f"[dry-run] REVERT: {gate.reason}")


def _summary(final, session_dir: Path) -> None:
    """What the dry run did, for a person: the counts, each lesson, and the artifacts the session holds."""
    keeps = sum(1 for l in final.lessons if l.get("decision") == "KEEP")
    reverts = sum(1 for l in final.lessons if l.get("decision") == "REVERT")
    escalations = sum(1 for l in final.lessons if l.get("decision") == "ESCALATE")

    print(f"\n{'=' * 50}")
    print("  DRY-RUN COMPLETE")
    print(f"{'=' * 50}")
    print(f"  Iterations: {final.iteration}")
    print(f"  Baseline:   {final.baseline} {final.metric_unit}")
    print(f"  Best:       {final.best_metric} {final.metric_unit}")
    print(f"  Tier:       {final.tier}")
    print(f"  KEEPs={keeps}  REVERTs={reverts}  ESCALATIONs={escalations}")
    for l in final.lessons:
        d = l.get("decision", "?")
        c = l.get("change", "?")
        m = l.get("metric", "?")
        t = l.get("tier", "?")
        r = l.get("reason", "")
        line = f"    [{d}] [{t}] {c} → {m}"
        if r:
            line += f" ({r})"
        print(line)

    # Verify session dir has expected artifacts
    patches = list(session_dir.glob("iter_*/patch.diff"))
    benches = list(session_dir.glob("iter_*/bench_output.json"))
    print(f"\n  Artifacts: {len(patches)} patches, {len(benches)} bench outputs")


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    if args.opt_objective:
        import arbor
        from arbor import objective
        arbor.set_by_this_run(objective.ENV, args.opt_objective)

    rng = random.Random(args.seed)
    config_path = str(Path(args.config).resolve())
    arbor_root = str(_find_arbor_root(Path(config_path)))
    campaign = load_campaign(config_path, arbor_root)

    with tempfile.TemporaryDirectory(prefix="arbor-dry-run-") as tmp:
        tmp = Path(tmp)
        repo = _make_local_repo(tmp)
        session_dir = tmp / "session"
        session_dir.mkdir()

        state = CampaignState.from_campaign(campaign)
        state_path = session_dir / "session.json"

        # Pin validator digests (synthetic — no Docker)
        state.validator_digests = {"validator/bench.sh": "aaa", "validator/correctness.sh": "bbb"}

        # Baseline
        baseline = 100.0
        state.record_baseline(baseline)
        state.save(state_path)
        print(f"[dry-run] Baseline: {baseline} {state.metric_unit}")

        levels = campaign.space.get("levels", [])
        metric_key = campaign.pack.objective["metric"]
        secondary_key = campaign.pack.objective.get(
            "measurement", {}).get("secondary_metric")

        for i in range(1, args.max_iters + 1):
            state = CampaignState.load(state_path)

            # Escalation
            escalation = state.check_escalation(levels)
            if escalation:
                state.apply_escalation(escalation)
                print(f"[dry-run] ESCALATION → {escalation}")

            # Render program (exercises real render logic)
            program = render_program(campaign, state, arbor_root, escalation=escalation)

            change = _CHANGES[(i - 1) % len(_CHANGES)]
            print(f"\n[dry-run] === Iteration {i} === tier={state.tier} null_streak={state.null_streak}")
            print(f"[dry-run] Change: {change}")

            _agent_edit(repo, i, change)
            bench_result = _synthetic_bench(rng, state, baseline, (metric_key, secondary_key))
            correctness = {"passed": True, "score": 1.0}

            # Gate using real gate logic
            gate = run_gate(campaign.pack.objective, Reading(bench_result, correctness, integrity_ok=True),
                            Kept(state.best_metric, secondary_best=state.best_secondary))

            iter_dir = session_dir / f"iter_{i}"
            iter_dir.mkdir(exist_ok=True)
            (iter_dir / "bench_output.json").write_text(json.dumps(bench_result, indent=2))

            _book(state, gate, i, change, (repo, iter_dir))

            state.save(state_path)
            time.sleep(args.cooldown)

        _summary(CampaignState.load(state_path), session_dir)
        print(f"  Program doc: {len(program)} chars")

    return 0
