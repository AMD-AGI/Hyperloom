# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Two loaded skills that write the same thing, or say they overlap: detected, recorded, decided by a person (one side,
or an agent's merge) or merged without a pause, refused under a host, and applied to the session (arbor/lifecycle/conflicts.py)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import yaml

from arbor import chapters, lifecycle, skillcheck
from arbor.lifecycle import conflicts
from arbor.pack import load_pack, validate_pack
from arbor.tests.test_lifecycle import _family, _flat, _pack, _run_skill

LOAD = ["dossier:discover", "architecture:performance", "notes", "dossier:read"]


def _root(tmp: Path) -> None:
    _family(
        tmp,
        "dossier",
        {
            "discover": _run_skill("map.discover", produces=["{dossier}/01-model.md", "{dossier}/03-code.md"]),
            "read": {"description": "reads", "metadata": {"arbor": {"modes": ["use"], "chapters": ["iterate"]}}},
        },
    )
    _family(
        tmp,
        "architecture",
        {
            "performance": _run_skill(
                "map.discover",
                produces=["{dossier}/01-model.md", "{dossier}/13-architecture.md"],
                after=["dossier:discover"],
            )
        },
    )
    _flat(
        tmp,
        "notes",
        {"description": "keeps notes", "metadata": {"arbor": {"modes": ["use"], "overlaps": ["dossier:read"]}}},
    )


def _campaign(tmp: Path, load=LOAD, mode="standalone", config=None) -> SimpleNamespace:
    _root(tmp)
    pack = load_pack(_pack(tmp, lifecycle={"load": list(load)}))
    session = tmp / "session"
    session.mkdir(exist_ok=True)
    return SimpleNamespace(pack=pack, mode=mode, config=config or {}, session_root=session, identity="m on g")


def _merger(produces=None, chapter="map.discover"):
    """A stand-in for the merge turn: writes a merged skill where the prompt says, with the union of both skills'
    files unless told otherwise."""
    calls = []

    def run(prompt: str, label: str) -> str:
        calls.append(label)
        dest = Path(re.search(r"Write the merged skill into\*\* `([^`]+)/`", prompt).group(1))
        wanted = (
            produces
            if produces is not None
            else json.loads(re.search(r"with at least (\[.*?\]);", prompt).group(1).replace("'", '"'))
        )
        front = {
            "name": dest.name,
            "description": "both, merged",
            "disable-model-invocation": True,
            "metadata": {"arbor": {"modes": ["run"], "chapter": chapter, "produces": wanted}},
        }
        (dest / "SKILL.md").write_text(f"---\n{yaml.safe_dump(front, sort_keys=False)}---\n\n# Merged\n")
        return f"MERGED: {dest / 'SKILL.md'}"

    run.calls = calls
    return run


def test_the_same_file_a_folder_holding_it_and_a_declared_overlap_are_conflicts(tmp_path: Path) -> None:
    _root(tmp_path)
    _flat(tmp_path, "whole", _run_skill("map.measure", produces=["{dossier}/"]))
    _flat(tmp_path, "apart", _run_skill("map.measure", produces=["{dossier}/99-other.md"]))
    found = skillcheck.find(tmp_path)

    found_ = conflicts.detect([*LOAD, "apart"], found)
    assert [(c.skills, c.files, c.declared) for c in found_] == [
        (("dossier:discover", "architecture:performance"), ("{dossier}/01-model.md",), False),
        (("notes", "dossier:read"), (), True),
    ]
    assert found_[0].why() == "both write {dossier}/01-model.md"
    assert found_[1].why() == "one declares that it overlaps the other (metadata.arbor.overlaps)"
    whole = conflicts.detect(["whole", "apart"], found)
    assert [c.files for c in whole] == [("{dossier}/ and {dossier}/99-other.md",)]
    assert (
        conflicts.overlap("a/b.md", "a/b.md/")
        and not conflicts.overlap("a/b", "a/bc")
        and not conflicts.overlap("a/", "ab/c")
    )


def test_the_switch_reads_the_flag_then_the_environment_then_the_config() -> None:
    assert conflicts.policy({}, environ={}) == ("pause", "default")
    assert conflicts.policy({"skill_conflicts": "merge"}, environ={}) == ("merge", "config")
    assert conflicts.policy({"skill_conflicts": "merge"}, environ={conflicts.ENV: "pause"}) == ("pause", conflicts.ENV)
    assert conflicts.policy({}, "merge", environ={conflicts.ENV: "pause"}) == ("merge", "--skill-conflicts")
    assert conflicts.policy({"skill_conflicts": "maybe"}, environ={}) == ("pause", "config=maybe (unknown; pausing)")


def test_a_pick_drops_the_other_side_for_the_session_and_names_a_skill_edited_by_hand(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path)
    session = campaign.session_root

    open_ = conflicts.check(campaign, tmp_path, session)

    assert [r["id"] for r in open_] == ["c1", "c2"] and (session / conflicts.CONFLICTS_DOC).is_file()
    assert "architecture:performance" in lifecycle.declared(campaign).runs("map.discover")
    skill = tmp_path / ".claude/skills/architecture/performance/SKILL.md"
    skill.write_text(skill.read_text() + "\nWhat discover writes of the model goes here too.\n")  # a merge by hand

    picked = conflicts.Decision("pick", "architecture:performance", note="merged by hand", by="tester")
    assert conflicts.decide(session, "c1", picked, root=tmp_path) == []
    assert conflicts.decide(session, "c2", conflicts.Decision("pick", "nonesuch")) == [
        "keep one of notes, dossier:read, not 'nonesuch'"
    ]
    assert conflicts.decide(session, "c9", conflicts.Decision("pick", "x")) == [
        f"no conflict 'c9' in {session / 'conflicts.json'}"
    ]

    rec = conflicts.records(session)[0]
    assert (rec["status"], rec["keep"], rec["drop"], rec["by"], rec["changed"]) == (
        "picked",
        "architecture:performance",
        "dossier:discover",
        "tester",
        ["architecture:performance"],
    )
    plan = lifecycle.declared(campaign)
    assert plan.runs("map.discover") == ("architecture:performance",) and "dossier:discover" not in plan.load
    assert [r["id"] for r in conflicts.check(campaign, tmp_path, session)] == ["c2"], "a decision stays with its pair"


def test_standalone_pauses_until_a_person_decides_then_goes_on_and_journals_it(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path)
    session = campaign.session_root
    waited = []

    def person(session_dir, waiting=None):
        waited.append(len(conflicts.pending(session_dir)))
        conflicts.decide(session_dir, "c1", conflicts.Decision("pick", "dossier:discover", by="tester"))
        conflicts.decide(session_dir, "c2", conflicts.Decision("pick", "dossier:read", by="tester"))
        return "decided"

    assert conflicts.gate(campaign, tmp_path, session, conflicts.Gate(run_agent=_merger(), wait_for=person)) == (
        "go",
        [],
    )
    assert waited == [2]
    journal = [json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines()]
    assert [(e["kind"], e["name"], e["decision"], e["keep"]) for e in journal] == [
        ("conflict", "c1", "picked", "dossier:discover"),
        ("conflict", "c2", "picked", "dossier:read"),
    ]
    assert conflicts.gate(campaign, tmp_path, session, conflicts.Gate(run_agent=_merger(), wait_for=person)) == (
        "go",
        [],
    )
    assert waited == [2], "decided once, never asked again"


def test_a_stop_or_a_deadline_while_waiting_ends_the_gate(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path)

    stopped = conflicts.Gate(wait_for=lambda *a, **k: "stop")
    assert conflicts.gate(campaign, tmp_path, campaign.session_root, stopped) == ("stop", [])
    (campaign.session_root / "STOP").write_text("")
    assert conflicts.wait(campaign.session_root, conflicts.Waiting(sleep=lambda s: None)) == "stop"


def test_an_agent_merges_both_into_the_kept_skill_which_the_session_runs_and_delivers(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path, load=LOAD[:2])
    session = campaign.session_root
    merger = _merger()

    def person(session_dir, waiting=None):
        conflicts.decide(session_dir, "c1", conflicts.Decision("merge", by="tester"))
        return "decided"

    assert conflicts.gate(campaign, tmp_path, session, conflicts.Gate(run_agent=merger, wait_for=person)) == ("go", [])

    rec = conflicts.records(session)[0]
    assert merger.calls == ["merge:c1"] and (rec["status"], rec["keep"]) == ("merged", "dossier:discover")
    journal = [json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines()]
    assert [
        (e["name"], e["decision"], e["status"], e["drop"], e["by"]) for e in journal if e["kind"] == "conflict"
    ] == [("c1", "merge", "merged", "architecture:performance", "tester")], "one entry for one decision"
    plan = lifecycle.declared(campaign)
    assert plan.runs("map.discover") == ("dossier:discover",)
    [run] = chapters.turn_runs(campaign, "map", tmp_path)
    assert set(run.produces) == {"{dossier}/01-model.md", "{dossier}/03-code.md", "{dossier}/13-architecture.md"}
    [plugin] = lifecycle.plugin_paths(campaign, tmp_path, session)
    assert "both, merged" in (Path(plugin) / "skills" / "discover" / "SKILL.md").read_text()
    assert (Path(plugin) / "skills" / "read" / "SKILL.md").is_file(), "the rest of the family as it is"
    assert conflicts.dispatch(session, "dossier:discover") == "dossier:discover"


def test_a_merge_that_drops_a_file_is_pending_again_and_a_person_decides(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path, load=LOAD[:2])
    session = campaign.session_root
    asked = []

    def person(session_dir, waiting=None):
        asked.append([r.get("failed") for r in conflicts.records(session_dir)])
        conflicts.decide(session_dir, "c1", conflicts.Decision("pick", "dossier:discover", by="tester"))
        return "decided"

    outcome = conflicts.gate(
        campaign,
        tmp_path,
        session,
        conflicts.Gate(cli="merge", run_agent=_merger(produces=["{dossier}/01-model.md"]), wait_for=person),
    )

    assert outcome == ("go", [])
    assert asked == [[["it does not produce {dossier}/03-code.md, {dossier}/13-architecture.md"]]]
    assert conflicts.records(session)[0]["status"] == "picked"


def test_auto_merge_merges_without_a_pause(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path, load=LOAD[:2], config={"skill_conflicts": "merge"})
    merger = _merger()

    outcome = conflicts.gate(
        campaign,
        tmp_path,
        campaign.session_root,
        conflicts.Gate(run_agent=merger, wait_for=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no pause"))),
    )

    assert outcome == ("go", []) and merger.calls == ["merge:c1"]
    assert conflicts.records(campaign.session_root)[0]["by"] == "auto-merge (config)"


def test_under_a_host_a_conflict_is_refused_unless_auto_merge_is_set_and_succeeds(tmp_path: Path) -> None:
    hosted = _campaign(tmp_path / "a", load=LOAD[:2], mode="component")
    under_a_host = conflicts.Gate(hosted=True, run_agent=_merger())
    outcome, reasons = conflicts.gate(hosted, tmp_path / "a", hosted.session_root, under_a_host)
    assert outcome == "refuse" and reasons[0].startswith(
        "skill conflicts, and no person under a host to decide them: c1 dossier:discover and architecture:performance"
    )

    merged = _campaign(tmp_path / "b", load=LOAD[:2], mode="component", config={"skill_conflicts": "merge"})
    assert conflicts.gate(merged, tmp_path / "b", merged.session_root, under_a_host)[0] == "go"

    failed = _campaign(tmp_path / "c", load=LOAD[:2], mode="component", config={"skill_conflicts": "merge"})
    outcome, reasons = conflicts.gate(
        failed, tmp_path / "c", failed.session_root, conflicts.Gate(hosted=True, run_agent=_merger(chapter="iterate"))
    )
    assert outcome == "refuse" and "its chapter is 'iterate', not 'map.discover'" in reasons[0]


def test_a_merged_flat_skill_is_carried_by_the_session_s_merged_plugin(tmp_path: Path) -> None:
    _flat(tmp_path, "alpha", _run_skill("map.measure", produces=["{dossier}/06-baseline.md"]))
    _flat(tmp_path, "beta", _run_skill("map.measure", produces=["{dossier}/06-baseline.md"]))
    pack = load_pack(_pack(tmp_path, lifecycle={"load": ["alpha", "beta"]}))
    session = tmp_path / "session"
    campaign = SimpleNamespace(pack=pack, mode="standalone", config={"skill_conflicts": "merge"}, session_root=session)

    assert (
        conflicts.gate(campaign, tmp_path, session, conflicts.Gate(run_agent=_merger(chapter="map.measure")))[0] == "go"
    )

    assert conflicts.dispatch(session, "alpha") == "merged:alpha" and conflicts.dispatch(session, "beta") == "beta"
    assert lifecycle.declared(campaign).runs("map.measure") == ("alpha",)
    [plugin] = lifecycle.plugin_paths(campaign, tmp_path, session)
    assert Path(plugin).name == "merged" and (Path(plugin) / "skills" / "alpha" / "SKILL.md").is_file()


def test_the_command_shows_and_records_decisions(tmp_path: Path, capsys) -> None:
    campaign = _campaign(tmp_path)
    session = campaign.session_root
    conflicts.check(campaign, tmp_path, session)

    assert conflicts.main(["--session", str(session), "--root", str(tmp_path), "show"]) == 0
    shown = capsys.readouterr().out
    assert "c1  pending  dossier:discover  ~  architecture:performance" in shown
    assert conflicts.main(["--session", str(session), "--root", str(tmp_path), "pick", "c2", "notes"]) == 0
    assert conflicts.main(["--session", str(session), "merge", "c1", "--keep", "architecture:performance"]) == 0
    assert [(r["status"], r["keep"]) for r in conflicts.records(session)] == [
        ("merge", "architecture:performance"),
        ("picked", "notes"),
    ]
    assert conflicts.main(["--session", str(session), "pick", "c1", "elsewhere"]) == 1


def test_the_review_names_the_conflicts_and_the_checker_takes_overlaps(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path)
    conflicts.check(campaign, tmp_path, campaign.session_root)

    lines = conflicts.summary_lines(campaign.session_root)

    assert lines[0].startswith("**Skill conflicts:** 2, 2 undecided") and "pick <id> <skill>" in "\n".join(lines)
    assert validate_pack(campaign.pack) == [] and skillcheck.check(tmp_path)[0] == []
    assert conflicts.summary_lines(tmp_path / "none") == []


# ── through the driver ─────────────────────────────────────────────────────────


def _driver_world(tmp_path: Path, monkeypatch, **overrides) -> tuple[Path, Path, Path]:
    from arbor.tests.test_component_mode import SERVE_PACK, _world

    monkeypatch.delenv("ARBOR_ROLL", raising=False)
    cfg, root, session, _ws = _world(tmp_path, **overrides)
    _root(root)
    manifest = {**SERVE_PACK, "lifecycle": {"load": LOAD[:2]}}
    (root / "packs" / "serve-pack" / "pack.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    return cfg, root, session


def test_under_a_host_the_driver_refuses_a_campaign_whose_skills_conflict(tmp_path: Path, monkeypatch) -> None:
    from arbor import component, driver

    cfg, _root_dir, session = _driver_world(tmp_path, monkeypatch)

    assert driver.main(["--config", str(cfg), "--cooldown", "0"]) == component.EXIT_REFUSED
    reasons = json.loads((session / component.REFUSED_FILE).read_text())["reasons"]
    assert reasons[0].startswith("skill conflicts, and no person under a host to decide them")
    assert not (session / "session.json").exists(), "nothing ran"


def test_with_auto_merge_the_driver_merges_then_runs(tmp_path: Path, monkeypatch) -> None:
    from arbor import driver
    from arbor.tests.test_component_mode import _fake_iterations

    cfg, _root_dir, session = _driver_world(tmp_path, monkeypatch, skill_conflicts="merge")
    merger = _merger()
    beating = []

    def merge(prompt, label, **kw):
        from arbor import component

        beating.append((session / component.HEARTBEAT_FILE).is_file())  # the host's heartbeat covers the merge
        return merger(prompt, label)

    from arbor import master
    from arbor.tests.fake_agent import FakeAgent

    FakeAgent(monkeypatch, into=(master,), default=merge)  # the conflict gate is the master's
    ran: list = []
    _fake_iterations(monkeypatch, ran)

    assert driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "1"]) == 0
    assert merger.calls == ["merge:c1"] and ran == [1] and beating == [True]
    assert conflicts.records(session)[0]["status"] == "merged"


def test_a_decision_with_no_login_name_is_signed_unknown(monkeypatch) -> None:
    """``getpass.getuser`` raises KeyError for a uid with no entry (a container's), ImportError where there is no
    password database, and OSError from Python 3.13 on: each is a missing name, never a refused decision."""
    for error in (
        KeyError("getpwuid(): uid not found: 4242"),
        ImportError("no module named pwd"),
        OSError("no login name"),
    ):

        def no_name(error=error):
            raise error

        monkeypatch.setattr(conflicts.getpass, "getuser", no_name)
        assert conflicts._who(None) == "unknown" and conflicts._who("a name") == "a name"
