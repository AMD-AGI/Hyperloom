# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A pack that extends another (arbor/pack/schema.py ``resolve``): it holds what differs, and the resolved pack is the
pack. What the driver reads of a derived pack is what it reads of the whole copy the pack replaces."""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from arbor.pack import diff as pack_diff
from arbor.pack import loader, schema
from arbor.pack.loader import load_pack, validate_pack

ROOT = Path(__file__).resolve().parent.parent.parent
RULE = "PROBE BEFORE YOU BUILD, in a note of the variant's own."


def _root(tmp_path: Path) -> Path:
    """A checkout-shaped root with the serving template in it, as ``base``."""
    root = tmp_path / "root"
    shutil.copytree(ROOT / "packs" / "serving", root / "packs" / "base")
    doc = yaml.safe_load((root / "packs" / "base" / "pack.yaml").read_text())
    doc["name"] = "base"
    (root / "packs" / "base" / "pack.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    (root / ".claude").mkdir()
    (root / ".claude" / "skills").symlink_to(ROOT / ".claude" / "skills", target_is_directory=True)
    return root


def _derived(root: Path, doc: dict, files: dict[str, str] | None = None, name: str = "variant") -> Path:
    pack = root / "packs" / name
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "pack.yaml").write_text(
        yaml.safe_dump({"schema": schema.ID, "name": name, "extends": "base", **doc}, sort_keys=False)
    )
    for rel, text in (files or {}).items():
        (pack / rel).parent.mkdir(parents=True, exist_ok=True)
        (pack / rel).write_text(text)
    return pack


def _base(root: Path) -> dict:
    return yaml.safe_load((root / "packs" / "base" / "pack.yaml").read_text())


def _kinds(found) -> list[str]:
    return [f.kind for f in found]


# ── the merge ────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_mapping_merges_a_value_or_a_list_replaces_and_null_takes_a_key_out():
    base = {"a": 1, "m": {"x": 1, "y": 2}, "l": [1, 2], "gone": True}
    assert schema.merged(base, {"m": {"y": 3, "z": 4}, "l": [9], "gone": None, "new": "n"}) == {
        "a": 1,
        "m": {"x": 1, "y": 3, "z": 4},
        "l": [9],
        "new": "n",
    }
    assert base == {"a": 1, "m": {"x": 1, "y": 2}, "l": [1, 2], "gone": True}, "the base is not changed"


def test_a_list_of_the_base_s_is_edited_in_place_by_add_drop_and_replace():
    base = {"rules": ["ONE: the first rule.", "TWO: the second.", "THREE: the third."]}
    misses: list = []
    found = schema.merged(
        base,
        {
            "rules": {
                "replace": {"TWO": "TWO, AGAIN."},
                "drop": ["THREE: the third."],
                "add": ["FOUR."],
                "prepend": ["ZERO.", "HALF."],
            }
        },
        misses,
    )
    assert found == {"rules": ["ZERO.", "HALF.", "ONE: the first rule.", "TWO, AGAIN.", "FOUR."]} and not misses
    # An item is named whole, or by a beginning only it has. What names none, or several, is left out and reported.
    schema.merged(
        {"rules": ["T one", "T two"]}, {"rules": {"drop": ["T", "X"], "replace": {"Y": "y"}, "add": ["T one"]}}, misses
    )
    assert misses == [
        ("rules", "replace", "Y"),
        ("rules", "drop", "T"),
        ("rules", "drop", "X"),
        ("rules", "add", "T one"),
    ]
    # A mapping of the base's whose keys happen to be add or drop is a mapping, merged as one.
    assert schema.merged({"m": {"add": 1}}, {"m": {"drop": 2}}) == {"m": {"add": 1, "drop": 2}}


# ── a derived pack is its hand-merged copy ───────────────────────────────────────────────────────────────────────────


def test_a_derived_pack_loads_as_the_whole_copy_it_stands_for(tmp_path):
    root = _root(tmp_path)
    base = _base(root)
    first = base["constraints"][0]
    derived = _derived(
        root,
        {
            "objective": {"measurement": {"threshold_rel": 1.02}},
            "constraints": {"replace": {first: RULE}, "add": ["A RULE OF ITS OWN."]},
            "tools": None,
        },
        {
            "knowledge/own.md": "## A note of the variant's own\n",
            "validator/correctness.sh": "#!/bin/bash\necho its own check\n",
        },
    )
    # The same pack written whole, by hand.
    whole = root / "packs" / "whole"
    shutil.copytree(root / "packs" / "base", whole)
    doc = dict(base, name="variant")
    doc["objective"]["measurement"]["threshold_rel"] = 1.02
    doc["constraints"] = [RULE, *base["constraints"][1:], "A RULE OF ITS OWN."]
    doc.pop("tools", None)
    (whole / "pack.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    (whole / "knowledge" / "own.md").write_text("## A note of the variant's own\n")
    (whole / "validator" / "correctness.sh").write_text("#!/bin/bash\necho its own check\n")

    a, b = load_pack(derived), load_pack(whole)
    own = {"pack_dir", "knowledge_dir", "base", "base_dir", "manifest"}
    for f in dataclasses.fields(a):
        if f.name not in own:
            assert getattr(a, f.name) == getattr(b, f.name), f.name
    assert a.manifest == b.manifest and (a.base, a.base_dir) == ("base", root / "packs" / "base")
    assert b.base == "" and b.base_dir is None and b.dirs == [whole]
    assert validate_pack(a) == validate_pack(b) == []
    # Its files: its own first, then its base's.
    assert [(p.name, p.read_text()) for p in a.files("knowledge", "*.md")] == [
        (p.name, p.read_text()) for p in b.files("knowledge", "*.md")
    ]
    assert a.find("validator/correctness.sh") == derived / "validator" / "correctness.sh"
    assert a.find("validator/bench.sh") == root / "packs" / "base" / "validator" / "bench.sh"
    assert a.find("validator/none.sh") is None
    # And against its base, the diff is what it holds.
    found = pack_diff.diff(derived, root / "packs" / "base")
    assert found["files"]["changed"] == ["validator/correctness.sh"] and found["files"]["added"] == ["knowledge/own.md"]
    assert not found["files"]["dropped"] and found["keys"]["dropped"] == ["tools"] or "tools" not in base
    assert pack_diff.diff(derived, whole)["distance"] == 0


def test_the_program_reads_a_derived_pack_s_knowledge_from_both(tmp_path):
    from arbor.pack.loader import pack_files

    root = _root(tmp_path)
    derived = _derived(root, {}, {"knowledge/own.md": "own"})
    names = [p.name for p in pack_files(load_pack(derived), "knowledge", "*.md")]
    assert "own.md" in names and "operating-point.md" in names and names == sorted(names)
    # A stand-in for a pack, with a directory and nothing else, has its own files.
    fake = types.SimpleNamespace(pack_dir=derived, knowledge_dir=derived / "knowledge")
    assert [p.name for p in pack_files(fake, "knowledge", "*.md")] == ["own.md"]
    assert loader.pack_dirs(fake) == [derived]


# ── what is wrong with an extension ──────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "extends, kind",
    [
        ("nowhere", "extends.base"),
        ("variant", "extends.base"),
        ("../base", "extends.base"),
        (3, "extends.base"),
        ("middle", "extends.chain"),
    ],
)
def test_an_extension_that_cannot_be_used_refuses_a_start(tmp_path, extends, kind):
    root = _root(tmp_path)
    _derived(root, {}, name="middle")
    derived = _derived(root, {})
    doc = yaml.safe_load((derived / "pack.yaml").read_text())
    doc["extends"] = extends
    (derived / "pack.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    report = schema.check(derived)
    assert kind in _kinds(report.findings)
    assert schema.KINDS[kind].type == schema.UNREADABLE
    for mode in ("standalone", "component"):
        refused, _ = schema.start(derived, mode)
        assert any("extends" in line for line in refused), (mode, refused)
    with pytest.raises(ValueError, match="extends"):
        load_pack(derived)


def test_a_derived_pack_that_repeats_its_base_or_edits_what_it_lacks_is_warned_of(tmp_path):
    root = _root(tmp_path)
    base = _base(root)
    theirs = root / "packs" / "base"
    derived = _derived(
        root,
        {
            "validator": {"bench": base["validator"]["bench"]},
            "constraints": {"drop": ["NO RULE BEGINS SO"], "add": [base["constraints"][0]]},
            "skills": {"add": "not-a-list"},
        },
        {
            "validator/bench.sh": (theirs / "validator" / "bench.sh").read_text(),
            "knowledge/operating-point.md": (theirs / "knowledge" / "operating-point.md").read_text(),
        },
    )
    report = schema.check(derived)
    said = {(f.kind, f.key) for f in report.findings}
    assert {
        ("extends.same", "validator.bench"),
        ("extends.same", "knowledge/operating-point.md"),
        ("extends.same", "constraints"),
        ("extends.item", "constraints"),
        ("extends.item", "skills"),
    } <= said
    # A script the same as the base's is no finding: scripts that call each other are kept together.
    assert ("extends.same", "validator/bench.sh") not in said
    refused, warnings = schema.start(derived, "component")
    assert not refused and any("NO RULE BEGINS SO" in line for line in warnings)
    # The base's list stays where an edit could not be applied.
    assert load_pack(derived).constraints == base["constraints"]


def test_a_derived_pack_states_its_own_schema_and_its_base_the_same(tmp_path):
    root = _root(tmp_path)
    derived = _derived(root, {})
    assert schema.check(derived).findings == [] and schema.check(derived).base == "base"
    doc = _base(root)
    doc.pop("schema")
    (root / "packs" / "base" / "pack.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    found = schema.check(derived).findings
    assert _kinds(found) == ["extends.schema"] and schema.KINDS["extends.schema"].type == schema.STALE
    # Its name and its schema are its own: the base's do not stand in for them.
    (derived / "pack.yaml").write_text("extends: base\n")
    kinds = _kinds(schema.check(derived).findings)
    assert "key.required" in kinds and "schema.missing" in kinds


# ── the config, the pins and the records ─────────────────────────────────────────────────────────────────────────────


def test_a_config_names_the_derived_pack_for_a_script_its_base_holds(tmp_path):
    root = _root(tmp_path)
    derived = _derived(root, {}, {"validator/correctness.sh": "#!/bin/bash\n"})
    pack = load_pack(derived)
    config = {
        "bench_script": "/work/Arbor/packs/variant/validator/bench.sh",
        "correctness_script": "/work/Arbor/packs/variant/validator/correctness.sh",
        "baseline_script": "/elsewhere/baseline.sh",
    }
    turned = loader.resolve_scripts(pack, config)
    assert turned == {"bench_script": "/work/Arbor/packs/variant/validator/bench.sh"}
    assert config == {
        "bench_script": "/work/Arbor/packs/base/validator/bench.sh",
        "correctness_script": "/work/Arbor/packs/variant/validator/correctness.sh",
        "baseline_script": "/elsewhere/baseline.sh",
    }
    # A pack that extends nothing is left as the config wrote it, whatever is missing.
    plain = {"bench_script": "/work/Arbor/packs/base/validator/none.sh"}
    assert (
        loader.resolve_scripts(load_pack(root / "packs" / "base"), plain) == {} and "none.sh" in plain["bench_script"]
    )


def test_the_pins_cover_a_derived_pack_s_own_files_and_its_base_s(tmp_path):
    root = _root(tmp_path)
    derived = _derived(
        root, {"validator": {"protected": {"add": ["tools/"]}}}, {"validator/correctness.sh": "#!/bin/bash\n"}
    )
    pack = load_pack(derived)
    for bench in ("/work/Arbor/packs/base/validator/bench.sh", "/work/Arbor/packs/variant/validator/bench.sh"):
        assert loader.protected_paths(pack, bench) == [
            "/work/Arbor/packs/variant/validator/",
            "/work/Arbor/packs/base/validator/",
            f"{Path(bench).parent.parent.as_posix()}/tools/",
        ]
    base = load_pack(root / "packs" / "base")
    assert loader.protected_paths(base, "/c/packs/base/validator/bench.sh") == ["/c/packs/base/validator/"]


def test_a_session_s_records_hold_the_base_too(tmp_path):
    from arbor.policy import prompts

    root = _root(tmp_path)
    derived = _derived(root, {}, {"knowledge/own.md": "own"})
    campaign = types.SimpleNamespace(pack=load_pack(derived), config={})
    before = prompts.provenance(campaign)["pack_digest"]
    assert before and before != prompts.tree_digest(derived)
    (root / "packs" / "base" / "knowledge" / "operating-point.md").write_text("changed")
    assert prompts.provenance(campaign)["pack_digest"] != before, "a change to the base is a change to the pack"


# ── the command ──────────────────────────────────────────────────────────────────────────────────────────────────────


def _run(*args):
    return subprocess.run([sys.executable, "-m", "arbor", "pack", *args], capture_output=True, text=True, cwd=ROOT)


def test_show_prints_a_pack_as_it_is_loaded_and_where_each_part_comes_from(tmp_path):
    root = _root(tmp_path)
    first = _base(root)["constraints"][0]
    derived = _derived(
        root, {"constraints": {"replace": {first: RULE}}, "description": "its own"}, {"knowledge/own.md": "own"}
    )
    found = json.loads(_run("show", str(derived), "--json").stdout)
    assert found["pack"] == "variant" and found["extends"] == "base"
    assert found["manifest"]["constraints"][0] == RULE and found["manifest"]["description"] == "its own"
    assert found["keys"]["description"] == "variant" and found["keys"]["constraints"] == "base, edited by variant"
    assert found["keys"]["validator.bench"] == "base"
    assert found["files"]["knowledge/own.md"] == "variant" and found["files"]["validator/bench.sh"] == "base"
    said = _run("show", str(derived)).stdout
    assert said.startswith("# variant, which extends base") and "validator/bench.sh   (base)" in said
    assert yaml.safe_load(said)["constraints"][0] == RULE, "what it prints is a pack.yaml"
    whole = _run("show", "serving").stdout
    assert "it extends nothing" in whole and yaml.safe_load(whole)["name"] == "serving"


# ── the tree's derived packs ─────────────────────────────────────────────────────────────────────────────────────────

DERIVED = {
    "serving-qwen": {"pack.yaml", "validator/correctness.sh", "knowledge/chat-template.md"},
    "serving-m10": {"pack.yaml"},
    "serving-knowledge": {"pack.yaml"},
}


@pytest.mark.parametrize("name", sorted(DERIVED))
def test_the_serving_template_s_variants_hold_only_what_differs(name):
    pack = ROOT / "packs" / name
    assert {p.relative_to(pack).as_posix() for p in pack.rglob("*") if p.is_file()} == DERIVED[name]
    report = schema.check(pack)
    assert report.base == "serving" and report.findings == [], [f.message for f in report.findings]
    loaded = load_pack(pack)
    assert validate_pack(loaded) == [] and loaded.name == name
    assert loaded.find("validator/bench.sh") == ROOT / "packs" / "serving" / "validator" / "bench.sh"


def test_serving_qwen_is_the_serving_template_with_its_own_check_and_a_note():
    serving, qwen = load_pack(ROOT / "packs" / "serving"), load_pack(ROOT / "packs" / "serving-qwen")
    assert {k: v for k, v in qwen.manifest.items() if k != "name"} == {
        k: v for k, v in serving.manifest.items() if k != "name"
    }
    assert qwen.find("validator/correctness.sh").parent.parent.name == "serving-qwen"
    assert "chat-template.md" in [p.name for p in qwen.files("knowledge", "*.md")]


def test_the_lifecycle_variants_replace_two_rules_in_place_and_load_their_skills():
    serving = load_pack(ROOT / "packs" / "serving")
    for name in ("serving-m10", "serving-knowledge"):
        pack = load_pack(ROOT / "packs" / name)
        assert "skills" not in pack.manifest and pack.manifest["lifecycle"]["load"]
        assert len(pack.constraints) == len(serving.constraints)
        moved = [i for i, (a, b) in enumerate(zip(pack.constraints, serving.constraints)) if a != b]
        assert len(moved) == 2 and all("dossier" in pack.constraints[i] for i in moved)
    assert "knowledge:search" in load_pack(ROOT / "packs" / "serving-knowledge").manifest["lifecycle"]["load"]


def test_no_pack_of_the_tree_extends_a_pack_that_extends():
    for pack in schema.packs(ROOT):
        resolved = schema.resolve(pack)
        assert not [f for f in resolved.findings if f.type == schema.UNREADABLE], pack.name
