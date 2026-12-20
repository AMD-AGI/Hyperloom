# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.pack — pure Python, uses temp dirs."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import yaml

from arbor.pack import (
    load_campaign,
    load_pack,
    render_program,
    validate_campaign,
    validate_pack,
)
from arbor.state import CampaignState, Recorded

MINIMAL_PACK_YAML = {
    "name": "test-pack",
    "description": "A test pack",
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
    "constraints": ["Do not break things."],
}


def _make_pack(tmp: Path) -> Path:
    pack_dir = tmp / "packs" / "test-pack"
    (pack_dir / "knowledge").mkdir(parents=True)
    (pack_dir / "validator").mkdir(parents=True)
    (pack_dir / "pack.yaml").write_text(yaml.dump(MINIMAL_PACK_YAML))
    (pack_dir / "validator" / "bench.sh").write_text("#!/bin/bash\necho ok")
    (pack_dir / "validator" / "correctness.sh").write_text("#!/bin/bash\necho ok")
    (pack_dir / "knowledge" / "guide.md").write_text("# Guide\n\nSome knowledge.")
    return pack_dir


def _make_campaign(tmp: Path) -> Path:
    pack_dir = _make_pack(tmp)
    config = {
        "pack": "test-pack",
        "identity": "test:identity",
        "goal": "go fast",
        "docker_container": "test_container",
        "bench_script": "validator/bench.sh",
        "correctness_script": "validator/correctness.sh",
        "workspace_root": str(tmp),
        "space": {"levels": ["config", "kernel"], "knobs": ["FLAG_A"]},
        "session_root": str(tmp / "sessions"),
    }
    config_path = tmp / "config.json"
    config_path.write_text(json.dumps(config))
    return config_path


def test_load_pack():
    with tempfile.TemporaryDirectory() as tmp:
        pack_dir = _make_pack(Path(tmp))
        pack = load_pack(pack_dir)
        assert pack.name == "test-pack"
        assert pack.objective["kind"] == "maximize_perf"
        assert pack.workload["kind"] == "serving"


def test_validate_pack_ok():
    with tempfile.TemporaryDirectory() as tmp:
        pack_dir = _make_pack(Path(tmp))
        pack = load_pack(pack_dir)
        errors = validate_pack(pack)
        assert errors == []


def test_validate_pack_missing_validator():
    with tempfile.TemporaryDirectory() as tmp:
        pack_dir = _make_pack(Path(tmp))
        (pack_dir / "validator" / "bench.sh").unlink()
        pack = load_pack(pack_dir)
        errors = validate_pack(pack)
        assert any("bench" in e for e in errors)


def test_validate_pack_bad_objective_kind():
    with tempfile.TemporaryDirectory() as tmp:
        pack_dir = _make_pack(Path(tmp))
        bad = MINIMAL_PACK_YAML.copy()
        bad["objective"] = {**bad["objective"], "kind": "unknown"}
        (pack_dir / "pack.yaml").write_text(yaml.dump(bad))
        pack = load_pack(pack_dir)
        errors = validate_pack(pack)
        assert any("objective.kind" in e for e in errors)


def test_validate_pack_extra_dir():
    with tempfile.TemporaryDirectory() as tmp:
        pack_dir = _make_pack(Path(tmp))
        (pack_dir / "rogue_dir").mkdir()
        pack = load_pack(pack_dir)
        errors = validate_pack(pack)
        assert any("rogue_dir" in e for e in errors)


def test_a_packs_results_dir_needs_an_explicit_opt_in():
    # Some packs keep results/ in the pack; refused unless
    # the user passes --allow-pack-results.
    with tempfile.TemporaryDirectory() as tmp:
        pack_dir = _make_pack(Path(tmp))
        (pack_dir / "results").mkdir()
        pack = load_pack(pack_dir)
        [err] = validate_pack(pack)
        assert err.startswith("results/ inside the pack is refused by default: a pack is the "
                              "contract every campaign of its kind shares")
        assert "--allow-pack-results" in err and "Keep results in the session" in err
        assert validate_pack(pack, allow_results=True) == []
        (pack_dir / "rogue_dir").mkdir()          # the opt-in is for results/ alone
        assert validate_pack(pack, allow_results=True) == ["unrecognized directory: rogue_dir/"]


def test_load_campaign():
    with tempfile.TemporaryDirectory() as tmp:
        config_path = _make_campaign(Path(tmp))
        campaign = load_campaign(config_path, Path(tmp))
        assert campaign.pack.name == "test-pack"
        assert campaign.identity == "test:identity"
        assert campaign.goal == "go fast"
        assert campaign.space["levels"] == ["config", "kernel"]


def test_validate_campaign_ok():
    with tempfile.TemporaryDirectory() as tmp:
        config_path = _make_campaign(Path(tmp))
        campaign = load_campaign(config_path, Path(tmp))
        errors = validate_campaign(campaign)
        assert errors == []


def test_render_program_includes_all_layers():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        config_path = _make_campaign(tmp)

        # Harness knowledge
        hk = tmp / "arbor" / "knowledge"
        hk.mkdir(parents=True)
        (hk / "general.md").write_text("# General\n\nHarness-level knowledge.")

        campaign = load_campaign(config_path, tmp)
        state = CampaignState(baseline=100.0, best_metric=105.0, tier="kernel")
        state.record_keep(Recorded(iteration=1, metric=105.0, change="fused op", tier="kernel"))

        doc = render_program(campaign, state, tmp)

        # Harness knowledge present
        assert "Harness-level knowledge" in doc
        # Pack knowledge present
        assert "Some knowledge" in doc
        # Objective present
        assert "output_throughput" in doc
        # Constraints present
        assert "Do not break things" in doc
        # Search space present
        assert "config" in doc and "kernel" in doc
        # History present
        assert "KEEP" in doc
        assert "fused op" in doc
