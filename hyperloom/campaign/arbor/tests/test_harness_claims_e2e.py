# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The four claim checks end to end, through run_iteration, with no GPU.

A `document` campaign on a host workspace, as in test_document.py: the agent
and the critic are stubs, and init, commit, the pack's validators, the gate,
revert and the ledger run for real. The workspace carries an arbor/config.json,
so the arm's settings (env and flags) are what the bundle and accuracy checks
read, and the pack turns both on. There is no server on this path, so the arm
check itself is not exercised here (test_armcheck.py covers it).

1. A bundle declared with one member missing is NOT_MEASURED, and the full
   eval is not spent on it.
2. A change to a numerics knob runs the full eval; below the baseline's score
   it is a REVERT about accuracy, with a dead end scoped to its image.
3. The next iteration, on another image, reads that dead end as stale.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from arbor.knowledge import ledger
from arbor.cli.iterate import cmd_init
from arbor.execute.workspace import HOST
from arbor.measure import scope as _scope
from arbor.policy import claude_loop
from arbor.state import CampaignState
from arbor.tests.fake_agent import FakeAgent

QR = "vllm-int4-quick-reduce-decode"
PACK = {
    "name": "claims-pack",
    "description": "Write a plan; tune the served env.",
    "objective": {
        "kind": "maximize_perf",
        "metric": "plan_score",
        "direction": "max",
        "unit": "points",
        "measurement": {"count": 1, "threshold_rel": 1.001, "noise_band_pct": 0.0},
    },
    "validator": {
        "bench": "validator/bench.sh",
        "correctness": "validator/correctness.sh",
        "protected": ["validator/"],
    },
    "workload": {"kind": "document"},
    "constraints": ["Write the plan in plan.md."],
    "policy": {"bundles": True, "accuracy_gate": True},
}
BENCH = 'n=$(grep -c "^## " "$WORKSPACE_ROOT/plan.md"); echo "{\\"plan_score\\": $((n * 10))}" > "$BENCH_OUTPUT"\n'
# The iteration's own check passes; the full set (GSM8K_LIMIT=1319) scores $FAKE_GSM8K.
CORRECTNESS = (
    'if [ "${GSM8K_LIMIT:-}" = 1319 ]; then s=${FAKE_GSM8K:-0.95}; else s=1.0; fi\n'
    'echo "{\\"passed\\": true, \\"score\\": $s}" > "$CORRECTNESS_OUTPUT"\n'
)
BASE_ENV = {"VLLM_ROCM_USE_AITER": "1"}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def campaign(tmp_path: Path, monkeypatch):
    root = tmp_path / "arbor"
    pack = root / "packs" / "claims-pack"
    (pack / "knowledge").mkdir(parents=True)
    (pack / "validator").mkdir()
    (pack / "pack.yaml").write_text(yaml.dump(PACK))
    (pack / "knowledge" / "how.md").write_text("# How\n")
    (pack / "validator" / "bench.sh").write_text(BENCH)
    (pack / "validator" / "correctness.sh").write_text(CORRECTNESS)
    ws = tmp_path / "workspace"
    (ws / "arbor").mkdir(parents=True)
    (ws / "plan.md").write_text("# Plan\n")
    (ws / "arbor" / "config.json").write_text(json.dumps({"server_env": BASE_ENV, "server_flags": ""}))
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "t")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "template")
    config = {
        "pack": "claims-pack",
        "identity": "claims:test",
        "goal": "a plan",
        "docker_container": HOST,
        "workspace_root": str(ws),
        "framework": "vllm",
        "concurrency": 32,
        "server_env": BASE_ENV,
        "bench_script": str(pack / "validator" / "bench.sh"),
        "correctness_script": str(pack / "validator" / "correctness.sh"),
        "baseline_record": {"correctness_full": {"passed": True, "score": 0.95}},
        "session_root": str(tmp_path / "sessions" / "claims"),
    }
    cfg = root / "configs" / "claims.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps(config))
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0

    turns: list = []  # one callable per agent turn: edits the workspace, returns its output
    prompts: list = []  # what each agent turn was shown

    # A document iteration runs the agent and the critic only: any other turn fails the test.
    FakeAgent(
        monkeypatch,
        agent=lambda prompt, **kw: prompts.append(prompt) or turns.pop(0)(ws),
        critic="DECISION: UPHOLD\nREASON: fine",
    )
    image = {"id": "sha256:aaaa"}
    monkeypatch.setattr(_scope, "image_of", lambda config, runner=None: image["id"])
    session = Path(config["session_root"])

    def iterate(n: int) -> dict:
        return claude_loop.run_iteration(str(cfg), str(root), str(session), n)

    return iterate, turns, prompts, image, session, ws


def _set_env(ws: Path, heading: str, **env) -> None:
    """The agent's edit: a heading in the plan, and env in arbor/config.json."""
    (ws / "plan.md").write_text((ws / "plan.md").read_text() + f"\n## {heading}\n\nText.\n")
    cfg_path = ws / "arbor" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["server_env"].update(env)
    cfg_path.write_text(json.dumps(cfg))


def test_bundle_accuracy_and_scope_end_to_end(campaign, monkeypatch):
    iterate, turns, prompts, image, session, ws = campaign
    monkeypatch.setenv("FAKE_GSM8K", "0.90")

    def half_a_bundle(ws: Path) -> str:
        _set_env(ws, "1. Quick-reduce", VLLM_ROCM_QUICK_REDUCE_QUANTIZATION="INT4")
        return f"DONE: INT4 quick-reduce for decode\nINTENT: WIN\nBUNDLE: {QR}"

    def min_size(ws: Path) -> str:
        _set_env(ws, "2. Min size", VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB="256")
        return "DONE: quick-reduce minimum size 256 KB\nINTENT: WIN"

    def nothing(ws: Path) -> str:
        return "DONE: read the ledger\nINTENT: WIN"

    turns += [half_a_bundle, min_size, nothing]

    # (i) The bundle names a member the arm does not set: not measured, tree kept,
    # and no full eval spent on an arm that is not the bundle.
    r1 = iterate(1)
    assert r1["decision"] == "INVALID"
    assert "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB=256 not applied" in r1["reason"]
    assert not (session / "iter_1" / "accuracy").exists()
    row1 = CampaignState.load(session / "session.json").lessons[-1]
    assert row1["bundle"]["id"] == QR and row1["scope"]["image"] == "sha256:aaaa"

    # (ii) A numerics knob moved: the full set runs, scores under 0.95 − 0.015,
    # and the change is reverted for accuracy.
    r2 = iterate(2)
    assert r2["decision"] == "REVERT"
    state = CampaignState.load(session / "session.json")
    row2 = state.lessons[-1]
    assert row2["reason"].startswith("accuracy: 0.9 < 0.95 − 0.015")
    assert row2["accuracy"]["by"] == ["VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB"]
    assert json.loads((session / "iter_2" / "accuracy" / "correctness_output.json").read_text())["score"] == 0.9
    assert "MIN_SIZE_KB" not in (ws / "arbor" / "config.json").read_text()  # reverted
    (dead,) = [f for f in ledger.load(ledger.ledger_path(session)) if f.id == "iter-2-reverted"]
    assert "accuracy failed" in dead.evidence
    assert dead.scope["image"] == "sha256:aaaa" and dead.scope["concurrency"] == 32

    # (iii) A new image: the next program reads that dead end as stale.
    image["id"] = "sha256:bbbb"
    iterate(3)
    shown = prompts[-1]
    line = next(l for l in shown.splitlines() if l.startswith("- **iter-2-reverted**"))
    assert "[STALE: image changed, re-test]" in line
    # And the program carried both claim blocks, since the pack turns them on.
    assert "## Bundles: one claim" in shown and f"`{QR}`" in shown
    assert "## Accuracy gate" in shown
