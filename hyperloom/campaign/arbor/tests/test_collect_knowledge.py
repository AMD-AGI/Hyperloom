# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for the knowledge collector (arbor/collect/knowledge.py): outcome kinds, staging, the size limit.

A file of its own that imports the knowledge collector alone, so that these tests stay where the other
collectors are not. The synthetic campaign here is the one the other collectors' tests use too
(test_collect.py takes the fixture from this file).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arbor.collect import knowledge

# -- a synthetic campaign ----------------------------------------------------

LESSONS = [
    {"iteration": 0, "decision": "BASELINE", "metric": 100.0, "change": "baseline measurement"},
    {
        "iteration": 1,
        "decision": "KEEP",
        "verdict": "KEEP",
        "intent": "WIN",
        "metric": 103.0,
        "change": "tile 64 for the MoE",
        "booked": True,
        "findings": [],
    },
    {
        "iteration": 2,
        "decision": "REVERT",
        "verdict": "REVERT",
        "intent": "WIN",
        "metric": 99.0,
        "change": "fuse the norm",
        "reason": "below the bar (0.97)",
    },
    {
        "iteration": 3,
        "decision": "PROBE",
        "verdict": "KEEP",
        "intent": "LEARN",
        "metric": 0.0,
        "change": "measure the indexer share",
        "findings": ["indexer is 4.6% of decode"],
    },
    {
        "iteration": 4,
        "decision": "INVALID",
        "verdict": "NOT_MEASURED",
        "intent": "WIN",
        "change": "fp8 o_proj",
        "reason": "server did not start",
    },
]


@pytest.fixture
def campaign(tmp_path: Path) -> Path:
    s = tmp_path / "dsr1-c32-test"
    s.mkdir()
    (s / "session.json").write_text(
        json.dumps(
            {
                "identity": "inference:agentx:mi355x:vllm:fp4:dsr1:c32:test",
                "pack_name": "agentx-dsr1-a",
                "goal": "go fast",
                "iteration": 4,
                "metric_name": "p50_interactivity",
                "baseline": 100.0,
                "best_metric": 103.0,
                "lessons": LESSONS,
            }
        )
    )
    (s / "ledger.jsonl").write_text(
        json.dumps({"id": "f1", "type": "ASSUMPTION", "claim": "MoE is memory bound"})
        + "\n"
        + json.dumps({"id": "f1", "type": "FACT", "claim": "MoE is memory bound", "evidence": "counters"})
        + "\n"
        + json.dumps({"id": "d1", "type": "DEAD_END", "claim": "fusing the norm", "revisit_if": "new AITER"})
        + "\n"
    )
    (s / "landed.patch").write_text("diff --git a b\n")
    for i in (1, 2):
        (s / f"iter_{i}").mkdir()
        (s / f"iter_{i}" / "patch.diff").write_text(f"patch {i}\n")
        (s / f"iter_{i}" / "bench_output.json").write_text("{}\n")
    prof = s / "profiles" / "c32-decode"
    prof.mkdir(parents=True)
    (prof / "PROFILE.md").write_text("# DSR1 C32 decode\n\n## Candidates\n1. MoE: 23%\n\n## What this cannot say\nx\n")
    (prof / "kernel_summary.csv").write_text("kernel,ms\n")
    (prof / "trace.json").write_text("{}")  # raw: never collected
    return s


def test_outcome_kinds_and_why():
    rows = knowledge.outcomes(LESSONS)
    assert [(r["iteration"], r["kind"]) for r in rows] == [
        (1, "keep"),
        (2, "revert"),
        (3, "probe"),
        (4, "not_measured"),
    ]
    why = {r["kind"]: r["why"] for r in rows}
    assert why == {
        "keep": "moved the bar",
        "revert": "below the bar (0.97)",
        "probe": "indexer is 4.6% of decode",
        "not_measured": "server did not start",
    }


def test_knowledge_stage(campaign: Path, tmp_path: Path):
    out = tmp_path / "out"
    dossier = tmp_path / "dossier"
    dossier.mkdir()
    (dossier / "README.md").write_text("# Dossier\n")
    manifest = knowledge.stage(
        campaign,
        out,
        {"project": "deepseek-r1", "user": "u", "campaign": campaign.name, "host": "h"},
        knowledge.Given(dossier),
    )
    paths = {f["path"] for f in manifest["files"]}
    assert {
        "outcomes/OUTCOMES.md",
        "outcomes/outcomes.jsonl",
        "findings/FINDINGS.md",
        "profiles/c32-decode/PROFILE.md",
        "profiles/c32-decode/kernel_summary.csv",
        "dossier/README.md",
        "artifacts/session.json",
        "artifacts/landed.patch",
        "artifacts/iter_1/patch.diff",
        "artifacts/iter_2/patch.diff",
        "artifacts/iter_1/bench_output.json",
        "summary/SUMMARY.md",
    } <= paths
    assert "profiles/c32-decode/trace.json" not in paths
    # Only the kept iteration's bench output.
    assert "artifacts/iter_2/bench_output.json" not in paths
    # The ledger's current view: f1 superseded by the FACT.
    findings = [json.loads(l) for l in (out / "findings" / "findings.jsonl").read_text().splitlines()]
    assert {(f["id"], f["type"]) for f in findings} == {("f1", "FACT"), ("d1", "DEAD_END")}
    summary = (out / "summary" / "SUMMARY.md").read_text()
    assert "MoE: 23%" in summary and "keep 1" in summary
    assert (out / "summary" / "manifest.json").is_file()


def test_knowledge_size_limit(campaign: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(knowledge, "MAX_FILE_BYTES", 5)
    manifest = knowledge.stage(campaign, tmp_path / "out", {"campaign": "c"}, types=("artifacts",))
    assert any(s["path"].endswith("session.json") for s in manifest["skipped"])


def test_knowledge_stage_takes_profiles_kept_outside_the_session(campaign: Path, tmp_path: Path):
    outside = tmp_path / "elsewhere" / "c8-decode"
    outside.mkdir(parents=True)
    (outside / "PROFILE.md").write_text("# DSR1 C8 decode\n\n## Findings\n- attention: 31%\n")
    (outside / "trace.json").write_text("{}")
    out = tmp_path / "out"
    manifest = knowledge.stage(campaign, out, {"campaign": "c"}, knowledge.Given(profile_dirs=[outside]))
    paths = {f["path"] for f in manifest["files"]}
    assert {"profiles/c32-decode/PROFILE.md", "profiles/c8-decode/PROFILE.md"} <= paths
    assert "profiles/c8-decode/trace.json" not in paths
    summary = (out / "summary" / "SUMMARY.md").read_text()
    assert "- `c8-decode`" in summary and "attention: 31%" in summary
    assert "- Dossier: none given" in summary


def test_knowledge_stage_refuses_a_dossier_given_bare_before_anything_is_staged(campaign: Path, tmp_path: Path):
    """The dossier and the profile folders come as one value: a path in its place is refused, and nothing is written."""
    dossier = tmp_path / "dossier"
    dossier.mkdir()
    out = tmp_path / "out"
    with pytest.raises(AttributeError, match="profile_dirs"):
        knowledge.stage(campaign, out, {"campaign": "c"}, dossier)
    assert not out.exists()


def test_knowledge_stage_refuses_a_type_it_does_not_know_before_anything_is_staged(campaign: Path, tmp_path: Path):
    """A name that is no type is refused, and so is the old call's form with the profile folders by position, where
    they would land among the types and nothing would be staged, without a word."""
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="does not know"):
        knowledge.stage(campaign, out, {"campaign": "c"}, types=("outcomes", "bogus"))
    with pytest.raises(ValueError, match="does not know"):
        knowledge.stage(campaign, out, {"campaign": "c"}, None, [tmp_path / "elsewhere"])
    assert not out.exists()
