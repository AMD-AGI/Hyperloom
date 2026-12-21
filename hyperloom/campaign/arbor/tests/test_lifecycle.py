# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor's lifecycle (chapters, events, the run/trigger/use modes), a pack's load list and how each skill's metadata
places it, and the skill and family checker (arbor/lifecycle/__init__.py, arbor/skillcheck.py)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import yaml

from arbor import directions, lifecycle, skillcheck
from arbor.lifecycle import CHAPTER_NAMES, EVENT_NAMES, Lifecycle, from_pack
from arbor.pack import load_pack, validate_pack
from arbor.pack.render import _skill_description
from arbor.policy.claude_loop import _skill_options
from arbor.tests.test_pack import MINIMAL_PACK_YAML, _make_pack
from arbor.tests.test_skills import _SdkNew


@dataclass
class _SdkPlugins:
    allowed_tools: list = field(default_factory=list)
    setting_sources: list | None = None
    skills: object = None
    plugins: list | None = None


REPO = Path(__file__).resolve().parents[2]


def _skill(directory: Path, front: dict, body: str = "# A skill\n") -> Path:
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(f"---\n{yaml.safe_dump(front, sort_keys=False)}---\n\n{body}")
    return directory


def _family(root: Path, name: str, skills: dict[str, dict], manifest: dict | None = None) -> Path:
    path = root / ".claude" / "skills" / name
    path.mkdir(parents=True)
    family = {"name": name, "description": f"the {name} family"} if manifest is None else manifest
    (path / "family.json").write_text(json.dumps(family))
    for skill, front in skills.items():
        _skill(path / skill, {"name": skill, **front})
    return path


def _run_skill(chapter: str, **arbor) -> dict:
    return {
        "description": "writes a part",
        "disable-model-invocation": True,
        "metadata": {"arbor": {"modes": ["run"], "chapter": chapter, "produces": ["{dossier}/01-model.md"], **arbor}},
    }


def _use_skill(*chapters: str) -> dict:
    arbor = {"modes": ["use"], **({"chapters": list(chapters)} if chapters else {})}
    return {"description": "helps", "metadata": {"arbor": arbor}}


def _flat(root: Path, name: str, front: dict) -> Path:
    return _skill(root / ".claude" / "skills" / name, {"name": name, **front})


def _pack(tmp: Path, **sections) -> Path:
    pack_dir = _make_pack(tmp)
    (pack_dir / "pack.yaml").write_text(yaml.safe_dump({**MINIMAL_PACK_YAML, **sections}, sort_keys=False))
    return pack_dir


def _root_with_skills(tmp: Path) -> None:
    _flat(tmp, "profiler", _use_skill("map.measure", "iterate"))
    _flat(tmp, "hardware", {"description": "facts"})  # no metadata: use, in every chapter
    _flat(tmp, "kernels", _use_skill("iterate"))
    _flat(
        tmp,
        "collector",
        {"description": "collects", "metadata": {"arbor": {"modes": ["trigger"], "triggers": ["keep", "end"]}}},
    )
    _family(
        tmp,
        "dossier",
        {
            "discover": _run_skill("map.discover"),
            "measure": _run_skill("map.measure", after=["dossier:discover"]),
            "read": _use_skill("iterate"),
        },
    )


def _campaign(tmp: Path, workload: str = "serving", **sections) -> SimpleNamespace:
    pack_dir = _pack(tmp, **{**sections, "workload": {"kind": workload}}) if sections else _make_pack(tmp)
    return SimpleNamespace(pack=load_pack(pack_dir), config={}, session_root=tmp / "session")


def test_chapters_events_modes_and_types_are_each_named_once() -> None:
    for names in (CHAPTER_NAMES, EVENT_NAMES, lifecycle.MODES, lifecycle.TYPES):
        assert len(set(names)) == len(names)
    assert CHAPTER_NAMES[0] == "review" and CHAPTER_NAMES[-1] == "end" and "on" not in lifecycle.MODES
    assert lifecycle.TYPES == ("runtime", "development", "launcher")
    assert set(lifecycle.OUTSIDE) == {"development", "launcher"}, "a campaign loads runtime skills alone"


def test_a_pack_without_a_lifecycle_uses_its_skills_in_every_chapter_as_before() -> None:
    plan = from_pack(None, ["profiler", "dossier-v1"])

    assert all(plan.uses(chapter) == ("profiler", "dossier-v1") for chapter in CHAPTER_NAMES)
    assert plan.runs("map.discover") == () and plan.triggered("keep") == ()
    assert plan.load == ("profiler", "dossier-v1") and from_pack(None, None) == Lifecycle()


def test_a_pack_loads_skills_and_each_one_s_metadata_places_it(tmp_path: Path) -> None:
    _root_with_skills(tmp_path)
    load = ["dossier:measure", "dossier:discover", "dossier:read", "profiler", "collector", "hardware"]
    campaign = _campaign(tmp_path, lifecycle={"load": load})

    plan = lifecycle.declared(campaign)

    assert validate_pack(campaign.pack) == []
    assert plan.load == tuple(load) and plan.named() == tuple(load)
    assert plan.runs("map.discover") == ("dossier:discover",)
    assert plan.runs("map.measure") == ("dossier:measure",)
    assert plan.uses("iterate") == ("dossier:read", "profiler", "hardware")
    assert plan.uses("map.measure") == ("profiler", "hardware")
    assert plan.uses("review") == ("hardware",), "a use skill that names no chapter is in every one"
    assert plan.triggered("keep") == ("collector",) and plan.triggered("end") == ("collector",)


def test_run_skills_follow_after_and_before_with_ties_in_load_order_and_a_cycle_is_refused(tmp_path: Path) -> None:
    _family(
        tmp_path,
        "f",
        {
            "x": _run_skill("map.discover", after=["f:z"]),
            "y": _run_skill("map.discover"),
            "z": _run_skill("map.discover", before=["f:y"]),
            "w": _run_skill("map.discover"),
        },
    )
    _family(tmp_path, "c", {"p": _run_skill("iterate", after=["c:q"]), "q": _run_skill("iterate", after=["c:p"])})
    found = skillcheck.find(tmp_path)

    plan, problems = lifecycle.place(["f:x", "f:y", "f:w", "f:z"], found)
    assert plan.runs("map.discover") == ("f:w", "f:z", "f:x", "f:y") and problems == []
    assert lifecycle.place(["f:y", "f:x"], found)[0].runs("map.discover") == ("f:y", "f:x"), (
        "an order on a skill not loaded is no order"
    )

    _plan, problems = lifecycle.place(["c:p", "c:q"], found)
    assert problems == [
        "lifecycle: iterate's run skills c:p, c:q must each come before another of them (after and before make a cycle)"
    ]


def test_a_pack_s_load_list_is_refused_with_every_reason(tmp_path: Path) -> None:
    _root_with_skills(tmp_path)
    _family(tmp_path, "arbor-dev", {"integrate": _develop()})
    _flat(
        tmp_path,
        "badrun",
        {"description": "runs", "disable-model-invocation": True, "metadata": {"arbor": {"modes": ["run"]}}},
    )
    load = ["dossier:discover", "nonesuch", "absent:thing", "arbor-dev:integrate", "badrun"]

    errors = validate_pack(load_pack(_pack(tmp_path, lifecycle={"load": load})))

    assert errors == [
        "skill not found: nonesuch (no .claude/skills/nonesuch/SKILL.md)",
        "skill not found: absent:thing (no .claude/skills/absent/thing/SKILL.md)",
        "skill arbor-dev:integrate is for developing Arbor, not for a campaign (its type is development)",
        "badrun: metadata.arbor.chapter: a run skill names the chapter it runs in",
    ]


def test_v0_9_2_s_keys_its_chapter_shape_and_an_on_key_are_refused(tmp_path: Path) -> None:
    pack_dir = _make_pack(tmp_path)
    manifest = yaml.safe_dump(
        {**MINIMAL_PACK_YAML, "plugins": ["dossier"], "lifecycle": {"map.discover": {"run": ["dossier:discover"]}}}
    )
    (pack_dir / "pack.yaml").write_text(f"{manifest}on:\n  keep: [x]\ntriggers:\n  keep: [x]\n")

    errors = validate_pack(load_pack(pack_dir))

    assert errors == [
        (
            "pack.yaml has an `on:` key, which YAML reads as true; a trigger skill names its events in its own metadata "
            "(metadata.arbor.triggers)"
        ),
        (
            "plugins: is gone: load a family's skills by name in lifecycle.load (dossier:discover); Arbor finds their "
            "family under .claude/skills/"
        ),
        (
            "triggers: is gone: a trigger skill names its events in its metadata (metadata.arbor.triggers); load it in "
            "lifecycle.load"
        ),
        (
            "lifecycle: chapters with run and use lists are gone; list the skills to load, lifecycle: {load: [skill, "
            "...]}, and each skill's metadata places it"
        ),
    ]
    assert lifecycle.errors({"load": "profiler"}) == ["lifecycle: load must be a list of skill names: 'profiler'"]
    assert lifecycle.errors({"load": ["a", "b", "a"]}) == ["lifecycle: load lists a twice"]
    assert lifecycle.errors({"load": [], "use": []}) == ["lifecycle: unknown key 'use'; it takes only load"]
    assert lifecycle.errors({}) == ["lifecycle: no load list"]
    assert lifecycle.errors(["a"])[0].startswith("lifecycle must be {load: [skill, ...]}")


def test_the_checker_finds_each_skill_s_and_family_s_problems(tmp_path: Path) -> None:
    flat = tmp_path / ".claude" / "skills"
    _skill(flat / "renamed", {"name": "other", "description": "x"})
    _skill(flat / "silent", {"name": "silent"})
    _skill(flat / "long", {"name": "long", "description": "x"}, "line\n" * (skillcheck.SKILL_LINES + 1))
    bad = {"modes": ["run", "on"], "chapter": "mapping", "triggers": ["kept"], "gpu": "yes", "color": 1}
    _skill(flat / "odd", {"name": "odd", "description": "x", "metadata": {"arbor": bad}})
    _flat(
        tmp_path,
        "nochapter",
        {"description": "x", "disable-model-invocation": True, "metadata": {"arbor": {"modes": ["run"]}}},
    )
    _flat(tmp_path, "typed", {"description": "x", "metadata": {"arbor": {"type": "tool", "chapters": ["mapping"]}}})
    _flat(tmp_path, "misplaced", {"description": "x", "metadata": {"arbor": {"chapter": "iterate"}}})
    (flat / "broken").mkdir()
    (flat / "broken" / "SKILL.md").write_text("---\nname: broken\ndescription: a: b\n---\n")
    _family(tmp_path, "empty", {}, {"name": "misnamed"})

    errors, warnings = skillcheck.check(tmp_path)

    assert errors == [
        ".claude/skills/empty: family.json's name must be 'empty', its folder's",
        ".claude/skills/empty: no <name>/SKILL.md",
        "broken: front matter is not YAML: mapping values are not allowed here",
        "misplaced: metadata.arbor.chapter places a run skill, and it does not declare the run mode",
        "nochapter: metadata.arbor.chapter: a run skill names the chapter it runs in",
        "odd: metadata.arbor: unknown key 'color'",
        "odd: metadata.arbor.modes: unknown mode 'on' (modes: run, trigger, use)",
        "odd: metadata.arbor.triggers places a trigger skill, and it does not declare the trigger mode",
        "odd: metadata.arbor.chapter: unknown chapter 'mapping'",
        "odd: metadata.arbor.triggers: unknown event 'kept'",
        "odd: metadata.arbor.gpu must be true or false",
        "renamed: name 'other' is not its directory's, 'renamed'",
        "silent: no description, which is what an agent chooses it by",
        "typed: metadata.arbor.type: unknown type 'tool' (types: runtime, development, launcher)",
        "typed: metadata.arbor.chapters: unknown chapter 'mapping'",
    ]
    assert warnings == [
        f"long: SKILL.md has {skillcheck.SKILL_LINES + 6} lines, over {skillcheck.SKILL_LINES}; "
        "move detail to linked files",
        "odd: a run skill without disable-model-invocation: true, so agents may pick it",
    ]


def _develop(**arbor) -> dict:
    return {"description": "helps develop Arbor", "metadata": {"arbor": {"type": "development", **arbor}}}


def test_a_development_skill_lives_alone_in_a_family_and_declares_nothing_of_a_campaign(tmp_path: Path) -> None:
    _family(tmp_path, "dev", {"guide": _develop()})
    _family(tmp_path, "mixed", {"guide": _develop(), "read": {"description": "reads"}})
    _family(tmp_path, "placed", {"guide": _develop(chapter="iterate", produces=["x.md"])})
    _family(tmp_path, "oldmode", {"both": {"description": "x", "metadata": {"arbor": {"modes": ["develop", "use"]}}}})
    _flat(tmp_path, "flat", _develop())

    errors, _warnings = skillcheck.check(tmp_path)

    assert errors == [
        ".claude/skills/mixed: mixes development and runtime skills; a family's skills are all one type",
        (
            "flat: a development skill belongs in a family, which a campaign never loads; a flat one loads "
            "with the project's skills"
        ),
        (
            "oldmode:both: metadata.arbor.modes: unknown mode 'develop' (modes: run, trigger, use); a skill for "
            "developing Arbor declares type: development"
        ),
        "placed:guide: metadata.arbor.produces: a development skill takes no part in a campaign",
        "placed:guide: metadata.arbor.chapter: a development skill takes no part in a campaign",
    ]
    assert skillcheck.development_families(tmp_path) == {"dev", "mixed", "placed"}
    assert skillcheck.find(tmp_path)["dev:guide"].modes == ()


def test_a_pack_cannot_load_a_development_skill_and_the_sdk_never_gets_its_family(tmp_path: Path) -> None:
    _root_with_skills(tmp_path)
    _family(tmp_path, "arbor-dev", {"integrate": _develop()})
    campaign = _campaign(tmp_path, lifecycle={"load": ["dossier:discover", "arbor-dev:integrate"]})

    assert validate_pack(campaign.pack) == [
        "skill arbor-dev:integrate is for developing Arbor, not for a campaign (its type is development)"
    ]
    assert lifecycle.plugin_paths(campaign, tmp_path, tmp_path / "s") == [str(tmp_path / "s/skills/plugins/dossier")]


def _launch(**arbor) -> dict:
    return {"description": "helps launch Arbor", "metadata": {"arbor": {"type": "launcher", **arbor}}}


def test_a_launcher_skill_lives_in_a_family_of_its_type_and_no_campaign_loads_it(tmp_path: Path) -> None:
    """A skill for launching or hosting Arbor, like one for developing it: alone in a family of its type, with nothing
    of a campaign's in its metadata; a pack that loads it is refused, and the agent never gets its family."""
    _root_with_skills(tmp_path)
    _family(tmp_path, "launcher", {"guide": _launch()})
    _family(tmp_path, "both", {"dev": _develop(), "guide": _launch()})
    _family(tmp_path, "placed", {"guide": _launch(triggers=["keep"])})
    _flat(tmp_path, "flat", _launch())
    campaign = _campaign(tmp_path, lifecycle={"load": ["dossier:discover", "launcher:guide"]})

    errors, _warnings = skillcheck.check(tmp_path)

    assert errors == [
        ".claude/skills/both: mixes development and launcher skills; a family's skills are all one type",
        (
            "flat: a launcher skill belongs in a family, which a campaign never loads; a flat one loads with the "
            "project's skills"
        ),
        "placed:guide: metadata.arbor.triggers: a launcher skill takes no part in a campaign",
    ]
    assert skillcheck.launcher_families(tmp_path) == {"both", "launcher", "placed"}
    assert skillcheck.outside_families(tmp_path) == {"both", "launcher", "placed"}
    assert skillcheck.find(tmp_path)["launcher:guide"].modes == ()
    assert validate_pack(campaign.pack) == [
        "skill launcher:guide is for launching or hosting Arbor, not for a campaign (its type is launcher)"
    ]
    assert lifecycle.plugin_paths(campaign, tmp_path, tmp_path / "s") == [str(tmp_path / "s/skills/plugins/dossier")]


def test_a_folded_description_renders_as_its_text_and_a_family_s_skill_is_found(tmp_path: Path) -> None:
    flat = tmp_path / ".claude" / "skills" / "tuning"
    flat.mkdir(parents=True)
    (flat / "SKILL.md").write_text("---\nname: tuning\ndescription: >-\n  Tune the GEMMs\n  of a model.\n---\n")
    _family(tmp_path, "dossier", {"read": {"description": "Reads: the dossier"}})

    assert _skill_description(tmp_path, "tuning") == "Tune the GEMMs of a model."
    assert _skill_description(tmp_path, "dossier:read") == "Reads: the dossier"
    assert _skill_description(tmp_path, "nonesuch") == ""


# ── the chapter of a turn, its skills, and the journal ─────────────────────────

LOAD = ["dossier:discover", "profiler", "dossier:read", "kernels"]


def test_a_turn_s_chapter_follows_the_map_s_phase(tmp_path: Path, monkeypatch) -> None:
    campaign = _campaign(tmp_path)
    phases = {"bootstrap": "map", "unmapped": "map", "updating": "round_end", "fresh": "round_end"}
    for phase, chapter in {**phases, "active": "iterate", "verifying": "iterate", "stopped": "iterate"}.items():
        monkeypatch.setattr(directions, "current", lambda *_a, phase=phase: {"phase": phase})
        assert lifecycle.chapter_of(campaign) == chapter, phase
    monkeypatch.setattr(directions, "current", lambda *_a: None)

    assert lifecycle.chapter_of(campaign) == "iterate"
    assert lifecycle.chapter_of(_campaign(tmp_path / "doc", "document", skills=["dossier-v1"])) == "map"
    assert lifecycle.sub_chapters("map") == lifecycle.MAP_CHAPTERS and lifecycle.sub_chapters("end") == ("end",)


def test_a_turn_gets_its_chapter_s_use_skills_and_a_pack_without_a_lifecycle_gets_its_skills(
    tmp_path: Path, monkeypatch
) -> None:
    _root_with_skills(tmp_path)
    by_load = _campaign(tmp_path, lifecycle={"load": LOAD})
    by_skills = _campaign(tmp_path / "old", skills=["dossier-v1", "profiler"])
    seen = {}
    for phase in ("bootstrap", "active", "updating"):
        monkeypatch.setattr(directions, "current", lambda *_a, phase=phase: {"phase": phase})
        seen[phase] = (lifecycle.turn_skills(by_load), lifecycle.turn_skills(by_skills))

    assert seen["bootstrap"][0] == ("map", ["profiler"]), "the map's use skills, not its run skills"
    assert seen["active"][0] == ("iterate", ["profiler", "dossier:read", "kernels"])
    assert seen["updating"][0] == ("round_end", [])
    assert all(old == (new[0], ["dossier-v1", "profiler"]) for new, old in seen.values()), "as before, everywhere"
    assert lifecycle.plugin_paths(by_load, tmp_path, tmp_path / "s") == [str(tmp_path / "s/skills/plugins/dossier")]
    assert lifecycle.plugin_paths(by_skills, tmp_path, tmp_path / "s") == []


def test_entering_a_chapter_is_journaled_once_and_read_back(tmp_path: Path) -> None:
    assert lifecycle.last(tmp_path, "chapter") is None
    assert lifecycle.enter(tmp_path, "map", 1, ["profiler"]) is True
    assert lifecycle.enter(tmp_path, "map", 2, ["profiler"]) is False
    assert lifecycle.enter(tmp_path, "iterate", 5, None) is True

    lines = [json.loads(line) for line in (tmp_path / lifecycle.JOURNAL).read_text().splitlines()]
    assert [(e["kind"], e["name"], e["iteration"], e["skills"]) for e in lines] == [
        ("chapter", "map", 1, ["profiler"]),
        ("chapter", "iterate", 5, []),
    ]
    assert lifecycle.last(tmp_path, "chapter")["name"] == "iterate" and lines[0]["at"].endswith("Z")


def test_the_sdk_gets_the_pack_s_families_as_local_plugins(capsys) -> None:
    opts, tools = _skill_options(_SdkPlugins, ["dossier:read"], ["Bash"], ["/s/skills/plugins/dossier"])

    assert opts == {
        "setting_sources": ["project"],
        "skills": ["dossier:read"],
        "plugins": [{"type": "local", "path": "/s/skills/plugins/dossier"}],
    }
    assert tools == ["Bash"]
    assert "plugins" not in _skill_options(_SdkNew, ["x"], ["Bash"], ["/s/skills/plugins/dossier"])[0]
    assert "has no `plugins` option" in capsys.readouterr().err


def test_a_pack_gives_its_skills_one_way_and_maps_when_it_loads_a_skill_that_runs_in_a_map_chapter(
    tmp_path: Path,
) -> None:
    for root in (tmp_path, tmp_path / "x", tmp_path / "y"):
        _root_with_skills(root)
    both = _campaign(tmp_path, lifecycle={"load": LOAD}, skills=["profiler"])

    assert validate_pack(both.pack) == [
        "a pack gives its agent's skills with skills: (every chapter) or lifecycle: (loaded, and placed by their "
        "metadata), not both"
    ]
    assert directions.enabled(_campaign(tmp_path / "y", lifecycle={"load": LOAD})) is True
    assert directions.enabled(_campaign(tmp_path / "x", lifecycle={"load": ["kernels", "profiler"]})) is False, (
        "use skills, even in a map chapter, do not make a campaign map"
    )
