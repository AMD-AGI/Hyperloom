# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The pack check's finding for an owed skill (arbor/lifecycle/owed.py) that no agent turn of the pack can pay."""

from __future__ import annotations

import textwrap
from pathlib import Path

from arbor import skillcheck
from arbor.lifecycle import owed
from arbor.pack import schema

ROOT = Path(__file__).resolve().parents[2]


def _skill(root: Path, name: str, arbor: str) -> None:
    path = root / ".claude" / "skills" / name
    path.mkdir(parents=True)
    (path / "SKILL.md").write_text(
        "---\nname: "
        + name
        + '\ndescription: "a skill for the test"\nmetadata:\n  arbor:\n'
        + textwrap.indent(textwrap.dedent(arbor).strip("\n"), "    ")
        + "\n---\nbody\n",
        encoding="utf-8",
    )


def _world(tmp_path: Path) -> dict:
    _skill(tmp_path, "in-iterate", "modes: [use]\nchapters: [iterate]\nowed: [first]")
    _skill(tmp_path, "in-measure", "modes: [use]\nchapters: [map.measure]\nowed: [first]")
    _skill(tmp_path, "anywhere", "modes: [use]\nowed: [{every: 5}]")
    _skill(tmp_path, "not-owed", "modes: [use]\nchapters: [map.measure]")
    _skill(tmp_path, "measures", "modes: [run]\nchapter: map.measure\nproduces: [06-baseline.md]")
    return skillcheck.find(tmp_path)


def test_an_owed_skill_used_only_where_no_agent_takes_a_turn_can_never_be_paid(tmp_path):
    found = _world(tmp_path)
    lost = owed.never_paid(["in-iterate", "in-measure", "anywhere", "not-owed"], found)
    assert [e["skill"] for e in lost] == ["in-measure"], "the iteration always has a turn; map.measure has none here"
    # With a skill that runs in that chapter, an agent takes a turn there, and the debt can be paid.
    assert owed.never_paid(["in-measure", "measures"], found) == []
    assert owed.never_paid([], found) == [] and owed.never_paid(None, found) == []


def test_the_pack_check_names_the_skill_and_its_chapters(tmp_path):
    _world(tmp_path)
    pack = tmp_path / "packs" / "p"
    found = schema.owed_findings(pack, {"lifecycle": {"load": ["in-iterate", "in-measure"]}})
    assert [f.kind for f in found] == ["skills.owed_nowhere"]
    assert "`in-measure`" in found[0].message and "map.measure" in found[0].message
    assert schema.owed_findings(pack, {"lifecycle": {"load": ["in-measure", "measures"]}}) == []
    # A pack that states no lifecycle, or loads nothing, has nothing to find; nor has one whose skills do not read.
    assert schema.owed_findings(pack, {}) == [] and schema.owed_findings(pack, {"lifecycle": {"load": []}}) == []
    assert schema.owed_findings(tmp_path / "elsewhere" / "packs" / "p", {"lifecycle": {"load": ["in-measure"]}}) == []


def test_the_finding_is_a_kind_the_check_knows_and_no_shipped_pack_has_it():
    assert "skills.owed_nowhere" in schema.KINDS
    for pack in schema.packs(ROOT):
        assert not [f for f in schema.check(pack).findings if f.kind == "skills.owed_nowhere"], pack.name
