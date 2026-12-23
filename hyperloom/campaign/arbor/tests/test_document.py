# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A `document` campaign on a host workspace: no container, no server, no bench agent.

The agent and the critic are replaced by stubs; everything else (init, commit,
the pack's validators, integrity, the gate, revert, patches) runs for real.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from arbor.cli.iterate import cmd_init
from arbor.execute.workspace import HOST
from arbor.pack import load_pack, validate_pack
from arbor.policy import claude_loop
from arbor.state import CampaignState
from arbor.tests.fake_agent import FakeAgent

PACK = {
    "name": "doc-pack",
    "description": "Write a plan.",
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
}
# The score: ten points per section heading in the draft.
BENCH = 'n=$(grep -c "^## " "$WORKSPACE_ROOT/plan.md"); echo "{\\"plan_score\\": $((n * 10))}" > "$BENCH_OUTPUT"\n'
CORRECTNESS = (
    'if grep -q FORBIDDEN "$WORKSPACE_ROOT/plan.md"; then p=false; else p=true; fi\n'
    'echo "{\\"passed\\": $p, \\"score\\": 1.0, \\"error\\": \\"forbidden text\\"}" > "$CORRECTNESS_OUTPUT"\n'
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def doc_campaign(tmp_path: Path, monkeypatch):
    root = tmp_path / "arbor"
    pack = root / "packs" / "doc-pack"
    (pack / "knowledge").mkdir(parents=True)
    (pack / "validator").mkdir()
    (pack / "pack.yaml").write_text(yaml.dump(PACK))
    (pack / "knowledge" / "how.md").write_text("# How\n")
    (pack / "validator" / "bench.sh").write_text(BENCH)
    (pack / "validator" / "correctness.sh").write_text(CORRECTNESS)
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "plan.md").write_text("# Plan\n")
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "t")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "template")
    config = {
        "pack": "doc-pack",
        "identity": "plan:test",
        "goal": "a plan",
        "docker_container": HOST,
        "workspace_root": str(ws),
        "bench_script": str(pack / "validator" / "bench.sh"),
        "correctness_script": str(pack / "validator" / "correctness.sh"),
        "session_root": str(tmp_path / "sessions" / "doc"),
    }
    cfg = root / "configs" / "doc.json"  # under the Arbor root, which is found from it
    cfg.parent.mkdir()
    cfg.write_text(json.dumps(config))
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0

    edits: list = []  # one callable per agent turn: edits the draft, returns its output

    # A document iteration runs the agent and the critic only: any other turn fails the test.
    FakeAgent(
        monkeypatch, agent=lambda prompt, **kw: edits.pop(0)(ws / "plan.md"), critic="DECISION: UPHOLD\nREASON: fine"
    )
    return cfg, root, Path(config["session_root"]), ws, edits


def _iterate(cfg, root, session, n):
    return claude_loop.run_iteration(str(cfg), str(root), str(session), n)


def test_document_pack_validates():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        pack = Path(tmp) / "packs" / "doc-pack"
        (pack / "knowledge").mkdir(parents=True)
        (pack / "validator").mkdir()
        (pack / "pack.yaml").write_text(yaml.dump(PACK))
        (pack / "validator" / "bench.sh").write_text(BENCH)
        (pack / "validator" / "correctness.sh").write_text(CORRECTNESS)
        assert validate_pack(load_pack(pack)) == []


def test_document_iterations(doc_campaign):
    cfg, root, session, ws, edits = doc_campaign
    state = CampaignState.load(session / "session.json")
    assert state.validator_digests and all(str(root) in p for p in state.validator_digests)

    def add(heading, cls="B"):
        def edit(plan: Path) -> str:
            plan.write_text(plan.read_text() + f"\n## {heading}\n\nText.\n")
            return f"DONE: add {heading}\nCLASS: {cls}"

        return edit

    def drop_last(plan: Path) -> str:
        lines = plan.read_text().splitlines()
        i = max(i for i, l in enumerate(lines) if l.startswith("## "))
        plan.write_text("\n".join(lines[:i]) + "\n")
        return "DONE: shorten the draft\nCLASS: B"

    def forbidden(plan: Path) -> str:
        plan.write_text(plan.read_text() + "\n## 3. Gates\n\nFORBIDDEN\n")
        return "DONE: gates\nCLASS: B"

    edits += [add("1. Objective"), add("2. Evidence"), drop_last, forbidden]

    r1 = _iterate(cfg, root, session, 1)
    assert (r1["decision"], r1["metric"]) == ("KEEP", 10)  # the first measurement is the bar
    r2 = _iterate(cfg, root, session, 2)
    assert (r2["decision"], r2["metric"]) == ("KEEP", 20)
    r3 = _iterate(cfg, root, session, 3)
    assert r3["decision"] == "REVERT"
    assert (ws / "plan.md").read_text().count("\n## ") == 2  # the tree is back at the best draft
    r4 = _iterate(cfg, root, session, 4)
    assert r4["decision"] == "REVERT" and "FORBIDDEN" not in (ws / "plan.md").read_text()

    state = CampaignState.load(session / "session.json")
    assert state.best_metric == 20
    # Verdicts only: two REVERTs also make the harness record a tier ESCALATE.
    assert [l["decision"] for l in state.lessons if l["decision"] in ("KEEP", "REVERT")] == [
        "KEEP",
        "KEEP",
        "REVERT",
        "REVERT",
    ]
    assert json.loads((session / "iter_2" / "bench_output.json").read_text()) == {"plan_score": 20}
    assert "2. Evidence" in (session / "iter_2" / "patch.diff").read_text()
    assert "1. Objective" in (session / "landed.patch").read_text()


def test_the_program_names_the_host_workspace(doc_campaign):
    from arbor.pack import load_campaign, render_program

    cfg, root, session, ws, _ = doc_campaign
    doc = render_program(load_campaign(cfg, root), CampaignState.load(session / "session.json"), root)
    assert f"Workspace on this host (git-tracked by the harness): `{ws}`" in doc
    assert "Container:" not in doc
