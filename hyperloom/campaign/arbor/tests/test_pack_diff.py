# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How two packs differ (arbor/pack/diff.py): the keys, the rules and the files a copy changed."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from arbor.pack import diff as pack_diff

ROOT = Path(__file__).resolve().parent.parent.parent


def _copy(tmp_path: Path, name: str, edit=None) -> Path:
    target = tmp_path / "packs" / name
    shutil.copytree(ROOT / "packs" / "serving", target)
    if edit:
        doc = yaml.safe_load((target / "pack.yaml").read_text())
        edit(doc)
        (target / "pack.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return target


def test_a_copy_that_changed_nothing_but_its_name_is_at_no_distance(tmp_path):
    base = _copy(tmp_path, "base", lambda doc: None)
    copy = _copy(tmp_path, "copy", lambda doc: doc.update(name="copy"))
    found = pack_diff.diff(copy, base)
    assert found["keys"] == {"added": {}, "dropped": [], "changed": {}} and not found["items"]
    assert found["files"]["changed"] == found["files"]["added"] == found["files"]["dropped"] == []
    assert found["distance"] == 2, "its name's line, taken out and put in"


def test_the_diff_says_the_keys_the_rules_and_the_files_a_copy_changed(tmp_path):
    base = _copy(tmp_path, "base", lambda doc: None)

    def edit(doc):
        doc["name"] = "variant"
        doc["objective"]["measurement"]["threshold_rel"] = 1.02
        doc["objective"]["measurement"]["bench_repeats"] = 2
        del doc["objective"]["measurement"]["noise_band_pct"]
        doc["constraints"] = [*doc["constraints"][1:], "A rule of the variant's own."]

    variant = _copy(tmp_path, "variant", edit)
    (variant / "validator" / "correctness.sh").write_text("#!/bin/bash\n# the variant's\n")
    (variant / "eval").mkdir(exist_ok=True)
    (variant / "eval" / "probe.py").write_text("print('probe')\n")
    (variant / "validator" / "bench.sh").unlink()
    found = pack_diff.diff(variant, base)
    assert found["keys"]["changed"]["objective.measurement.threshold_rel"]["pack"] == 1.02
    assert found["keys"]["added"] == {"objective.measurement.bench_repeats": 2}
    assert found["keys"]["dropped"] == ["objective.measurement.noise_band_pct"]
    rules = found["items"]["constraints"]
    assert rules["added"] == ["A rule of the variant's own."] and len(rules["dropped"]) == 1 and rules["kept"] > 0
    assert found["files"]["changed"] == ["validator/correctness.sh"]
    assert found["files"]["added"] == ["eval/probe.py"] and found["files"]["dropped"] == ["validator/bench.sh"]
    assert found["distance"] >= 30
    said = pack_diff.text(found)
    assert "variant against base" in said and "file changed: validator/correctness.sh" in said
    assert "objective.measurement.threshold_rel: 1.02" in said and "A rule of the variant's own." in said


def test_nearest_places_each_pack_by_the_pack_it_changed_least(tmp_path):
    base = _copy(tmp_path, "base", lambda doc: None)
    near = _copy(tmp_path, "near", lambda doc: doc["objective"]["measurement"].update(threshold_rel=1.02))
    far = _copy(tmp_path, "far", lambda doc: doc.update(constraints=["one rule"], description="another campaign"))
    found = {f["pack"]: f for f in pack_diff.nearest([near, far], [base, near, far])}
    assert found["near"]["base"] == "base" and found["near"]["distance"] < found["far"]["distance"]
    table = pack_diff.table(list(found.values()))
    assert table.splitlines()[0].startswith("pack") and "near" in table and "far" in table


def test_the_command_prints_the_diff_and_the_tree_s_copies_differ_as_they_say():
    def run(*args):
        return subprocess.run([sys.executable, "-m", "arbor.pack", "diff", *args], capture_output=True, text=True,
                              cwd=ROOT)

    found = json.loads(run("serving-qwen", "serving", "--json").stdout)
    assert found["schema"] == "arbor.pack_diff/1" and found["files"]["changed"] == ["validator/correctness.sh"]
    assert found["files"]["added"] == ["knowledge/chat-template.md"] and not found["files"]["dropped"]
    assert run("serving-qwen", "serving").stdout.startswith("serving-qwen against serving: ")
    assert run("serving").returncode == 2
    placed = run("--nearest", "serving-qwen").stdout
    assert "serving-qwen" in placed and placed.splitlines()[0].split()[:2] == ["pack", "nearest"]
