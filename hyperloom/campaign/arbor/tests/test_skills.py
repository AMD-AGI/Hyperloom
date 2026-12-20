# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for a pack's `skills:` field: loading, validation, rendering, SDK options."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

import arbor.pack.loader as loader
from arbor.pack import agent_skills, load_campaign, load_pack, render_program, validate_pack
from arbor.policy.claude_loop import _skill_options
from arbor.state import CampaignState
from arbor.tests.test_pack import MINIMAL_PACK_YAML, _make_campaign, _make_pack


def _with_skills(pack_dir: Path, skills, opt_out=None) -> None:
    manifest = {**MINIMAL_PACK_YAML, "skills": skills}
    if skills is None:
        del manifest["skills"]
    if opt_out is not None:
        manifest["opt-out-skills"] = opt_out
    (pack_dir / "pack.yaml").write_text(yaml.dump(manifest))


def _add_skill(arbor_root: Path, name: str, description: str = "does a thing") -> None:
    d = arbor_root / ".claude" / "skills" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n")


def test_skills_absent_is_none():
    with tempfile.TemporaryDirectory() as tmp:
        pack = load_pack(_make_pack(Path(tmp)))
        assert pack.skills is None
        assert validate_pack(pack) == []


def test_skills_listed_and_present():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pack_dir = _make_pack(tmp)
        _add_skill(tmp, "profiler")
        _with_skills(pack_dir, ["profiler"])
        pack = load_pack(pack_dir)
        assert pack.skills == ["profiler"]
        assert validate_pack(pack) == []


def test_skills_missing_skill_is_an_error():
    with tempfile.TemporaryDirectory() as tmp:
        pack_dir = _make_pack(Path(tmp))
        _with_skills(pack_dir, ["nonesuch"])
        errors = validate_pack(load_pack(pack_dir))
        assert any("skill not found: nonesuch" in e for e in errors)


def test_skills_must_be_a_list_of_names():
    for bad in ("profiler", [""], [" profiler"], [3]):
        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = _make_pack(Path(tmp))
            _with_skills(pack_dir, bad)
            errors = validate_pack(load_pack(pack_dir))
            assert any("skills must be a list" in e for e in errors), bad


def test_render_skills_section():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        config_path = _make_campaign(tmp)
        _add_skill(tmp, "profiler")
        _add_skill(tmp, "other", "reads the tea leaves")
        _with_skills(tmp / "packs" / "test-pack", ["profiler", "other"])
        doc = render_program(load_campaign(config_path, tmp), CampaignState(baseline=1.0), tmp)
        assert "## Skills" in doc
        # The profiler rule states its precedence over the pack's own profiling.
        assert "takes precedence over any profiling procedure" in doc
        # A skill without a rule is described by its own SKILL.md.
        assert "`other`: reads the tea leaves" in doc
        # After the constraints, so it can override what they and the knowledge say.
        assert doc.index("## Constraints") < doc.index("## Skills")


def test_default_on_list_is_empty_for_now():
    # The mechanism, with nothing on by default yet.
    assert loader.DEFAULT_ON_SKILLS == ()


def test_agent_skills_resolution():
    with tempfile.TemporaryDirectory() as tmp:
        pack_dir = _make_pack(Path(tmp))
        dflt = ("profiler", "dossier")

        def resolve(skills, opt_out, default_on):
            _with_skills(pack_dir, skills, opt_out)
            return agent_skills(load_pack(pack_dir), default_on)

        # Nothing declared, nothing default-on: the SDK's defaults, as before.
        assert resolve(None, None, ()) is None
        # Default-on skills reach every pack that does not opt out.
        assert resolve(None, None, dflt) == ["profiler", "dossier"]
        assert resolve(None, ["dossier"], dflt) == ["profiler"]
        # Opting out of everything is an explicit empty set, never the SDK default.
        assert resolve(None, ["profiler", "dossier"], dflt) == []
        # Opt-ins add to the defaults, once each.
        assert resolve(["other", "profiler"], None, dflt) == ["profiler", "dossier", "other"]
        assert resolve(["other"], None, ()) == ["other"]


def test_validate_opt_out():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pack_dir = _make_pack(tmp)
        _add_skill(tmp, "profiler")
        _add_skill(tmp, "dossier")
        dflt = ("profiler", "dossier")

        _with_skills(pack_dir, None, ["dossier"])
        assert validate_pack(load_pack(pack_dir), dflt) == []

        # Not default-on: a typo, or a pack older than the list.
        _with_skills(pack_dir, None, ["profiller"])
        assert any("profiller is not default-on" in e for e in validate_pack(load_pack(pack_dir), dflt))
        # In both lists.
        _with_skills(pack_dir, ["dossier"], ["dossier"])
        assert any("both skills and opt-out-skills" in e for e in validate_pack(load_pack(pack_dir), dflt))
        # Not a list of names.
        _with_skills(pack_dir, None, "dossier")
        assert any("opt-out-skills must be a list" in e for e in validate_pack(load_pack(pack_dir), dflt))
        # A default-on skill that does not exist fails every pack that gets it.
        _with_skills(pack_dir, None, None)
        assert any("skill not found: ghost" in e
                   for e in validate_pack(load_pack(pack_dir), ("profiler", "ghost")))


def test_render_default_on_skills():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        config_path = _make_campaign(tmp)
        _add_skill(tmp, "profiler")
        saved = loader.DEFAULT_ON_SKILLS
        loader.DEFAULT_ON_SKILLS = ("profiler",)
        try:
            doc = render_program(load_campaign(config_path, tmp), CampaignState(baseline=1.0), tmp)
            assert "## Skills" in doc and "`profiler`" in doc
            _with_skills(tmp / "packs" / "test-pack", None, ["profiler"])
            doc = render_program(load_campaign(config_path, tmp), CampaignState(baseline=1.0), tmp)
            assert "## Skills" not in doc
        finally:
            loader.DEFAULT_ON_SKILLS = saved


def test_render_without_skills_is_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        doc = render_program(load_campaign(_make_campaign(tmp), tmp), CampaignState(baseline=1.0), tmp)
        assert "## Skills" not in doc


@dataclass
class _SdkNew:
    allowed_tools: list = field(default_factory=list)
    setting_sources: list | None = None
    skills: object = None


@dataclass
class _SdkNoSkillsOption:
    allowed_tools: list = field(default_factory=list)
    setting_sources: list | None = None


@dataclass
class _SdkNoSettingSources:
    allowed_tools: list = field(default_factory=list)


def test_skill_options_absent_leaves_defaults():
    for cls in (_SdkNew, _SdkNoSkillsOption, _SdkNoSettingSources):
        assert _skill_options(cls, None, ["Bash"]) == ({}, ["Bash"])


def test_skill_options_current_sdk():
    opts, tools = _skill_options(_SdkNew, ["profiler"], ["Bash"])
    assert opts == {"setting_sources": ["project"], "skills": ["profiler"]}
    assert tools == ["Bash"]
    # An empty list is "no skills", stated to the SDK, not the SDK's default.
    assert _skill_options(_SdkNew, [], ["Bash"])[0]["skills"] == []


def test_skill_options_sdk_without_skills_option():
    opts, tools = _skill_options(_SdkNoSkillsOption, ["profiler"], ["Bash"])
    assert opts == {"setting_sources": ["project"]}
    assert tools == ["Bash", "Skill"]


def test_skill_options_sdk_without_setting_sources():
    assert _skill_options(_SdkNoSettingSources, ["profiler"], ["Bash"]) == ({}, ["Bash"])
