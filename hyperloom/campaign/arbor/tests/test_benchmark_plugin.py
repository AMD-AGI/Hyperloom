# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The benchmark plugin (plugins/benchmark/), its study's checker (arbor.benchmarks), and a pack's component.lifecycle,
which replaces chapters under a host (arbor.lifecycle.declared)."""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import yaml

from arbor import benchmarks, chapters, lifecycle, skillcheck
from arbor.pack import load_pack, validate_pack
from arbor.tests.test_pack import MINIMAL_PACK_YAML, _make_pack

REPO = Path(__file__).resolve().parents[2]
WORDS = " ".join(["word"] * benchmarks.MIN_WORDS)
RULES = {
    "benchmark": "inferencex-agentx",
    "revision": "a1b2c3d",
    "rules": [
        {
            "id": "golden-acceptance",
            "kind": "requires",
            "what": "acceptance on the golden curve",
            "setting": "SGLANG_SIMULATE_ACC_LEN",
            "source": "InferenceX PR checklist",
            "checked_by": "host-gate",
        },
        {
            "id": "fixed-conc",
            "kind": "fixes",
            "what": "the client's concurrency",
            "value": "64",
            "source": "recipe",
            "checked_by": "nobody",
        },
    ],
}


def _study(directory: Path, rules: dict | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("README.md", "reference.md", "metric.md"):
        (directory / name).write_text(f"# {name}\n\n{WORDS}\n")
    (directory / "rules.yaml").write_text(yaml.safe_dump(RULES if rules is None else rules, sort_keys=False))
    return directory


def test_the_plugin_s_study_skill_runs_in_the_benchmark_chapter_and_produces_the_study_s_files():
    skill = skillcheck.find(REPO)["benchmark:study"]

    assert skillcheck.family_problems(REPO / ".claude" / "skills" / "benchmark") == []
    assert skillcheck.skill_problems(skill) == ([], [])
    assert (skill.modes, skill.arbor["chapter"]) == (("run",), "benchmark")
    assert [p.split("/")[-1] for p in skill.arbor["produces"]] == list(benchmarks.FILES)
    assert (skill.path / "contract.md").is_file()


def test_a_written_study_passes_and_its_rules_read(tmp_path, capsys):
    study = _study(tmp_path / "agentx")

    found, errors = benchmarks.rules(study)

    assert errors == [] and benchmarks.check(study) == []
    assert [(r.id, r.kind, r.checked_by, r.value) for r in found] == [
        ("golden-acceptance", "requires", "host-gate", ""),
        ("fixed-conc", "fixes", "nobody", "64"),
    ]
    assert benchmarks.main(["check", str(study)]) == 0
    assert "2 rules (1 checked by nobody); 0 errors" in capsys.readouterr().out


def test_a_study_with_missing_files_or_bad_rules_fails_with_every_reason(tmp_path):
    bad = {
        "rules": [
            {"id": "a", "kind": "permits", "what": "x", "source": "s", "checked_by": "someone"},
            {"id": "a", "kind": "fixes", "what": "x", "source": "s", "checked_by": "nobody"},
            {"kind": "fixes"},
        ]
    }
    study = _study(tmp_path / "bad", bad)
    (study / "metric.md").unlink()
    (study / "reference.md").write_text("# stub\n")

    errors = benchmarks.check(study)

    assert errors == [
        f"{study / 'reference.md'}: fewer than {benchmarks.MIN_WORDS} words",
        f"{study / 'metric.md'}: missing",
        f"{study / 'rules.yaml'}: rule 1: kind 'permits' is not one of fixes, forbids, requires",
        f"{study / 'rules.yaml'}: rule 1: checked_by 'someone' is not one of host-gate, arbor-gate, validator, nobody",
        f"{study / 'rules.yaml'}: rule 3: no id",
        f"{study / 'rules.yaml'}: rule 3: no what",
        f"{study / 'rules.yaml'}: rule 3: no source",
        f"{study / 'rules.yaml'}: rule 3: no checked_by",
    ]
    assert benchmarks.main(["check", str(study)]) == 1 and benchmarks.main(["nonsense"]) == 2


# ── component.lifecycle: what changes under a host ─────────────────────────────

LOAD = ["benchmark:study", "profiler"]


def _hosted(tmp: Path, component: dict | None) -> Path:
    shutil.copytree(REPO / ".claude" / "skills" / "benchmark", tmp / ".claude" / "skills" / "benchmark")
    profiler = tmp / ".claude" / "skills" / "profiler"
    profiler.mkdir(parents=True)
    (profiler / "SKILL.md").write_text("---\nname: profiler\ndescription: profiles\n---\n")
    pack_dir = _make_pack(tmp)
    manifest = {**MINIMAL_PACK_YAML, "lifecycle": {"load": LOAD}}
    if component is not None:
        manifest["component"] = component
    (pack_dir / "pack.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    return pack_dir


def test_under_a_host_a_pack_s_component_lifecycle_replaces_its_load_list(tmp_path):
    pack = load_pack(_hosted(tmp_path, {"lifecycle": {"load": []}}))
    standalone = SimpleNamespace(pack=pack, mode="standalone", config={})
    hosted = SimpleNamespace(pack=pack, mode="component", config={})

    assert validate_pack(pack) == []
    assert lifecycle.declared(standalone).runs("benchmark") == ("benchmark:study",)
    assert lifecycle.declared(hosted).runs("benchmark") == () and lifecycle.declared(hosted).uses("iterate") == ()
    assert [r.skill for r in chapters.turn_runs(standalone, "map", tmp_path)] == ["benchmark:study"]
    assert chapters.turn_runs(hosted, "map", tmp_path) == []


def test_a_component_section_with_unbuilt_keys_or_no_lifecycle_to_replace_is_refused(tmp_path):
    pack = load_pack(_hosted(tmp_path / "a", {"objective": {"metric": "p90"}, "lifecycle": {"mapping": {}}}))
    old = load_pack(_hosted(tmp_path / "d", {"lifecycle": {"benchmark": {}}}))
    bare_dir = _make_pack(tmp_path / "b")
    (bare_dir / "pack.yaml").write_text(yaml.safe_dump({**MINIMAL_PACK_YAML, "component": {"lifecycle": {}}}))
    missing = load_pack(_hosted(tmp_path / "c", {"lifecycle": {"load": ["nonesuch"]}}))

    assert validate_pack(pack) == [
        "component.objective is not built yet; Arbor reads only lifecycle",
        "component.lifecycle: unknown key 'mapping'; it takes only load",
        "component.lifecycle: no load list",
    ]
    assert validate_pack(old) == [
        "component.lifecycle: chapters with run and use lists are gone; list the skills to load, lifecycle: "
        "{load: [skill, ...]}, and each skill's metadata places it"
    ]
    assert validate_pack(load_pack(bare_dir)) == [
        "component.lifecycle replaces lifecycle.load, which the pack does not declare"
    ]
    assert validate_pack(missing) == ["skill not found: nonesuch (no .claude/skills/nonesuch/SKILL.md)"]
