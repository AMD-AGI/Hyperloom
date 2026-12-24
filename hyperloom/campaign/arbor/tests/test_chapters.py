# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Arbor runs a chapter's ``run`` skills, each in a turn of its own (arbor/chapters.py): their order, briefs, checked
files, reuse, the journal, and a dossier round in a real iteration whose skills set the map."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from arbor import chapters, component, directions, lifecycle
from arbor.cli.iterate import cmd_init
from arbor.pack import load_pack, validate_pack
from arbor.policy import claude_loop
from arbor.tests.fake_agent import FakeAgent
from arbor.tests.test_component_mode import SERVE_PACK, _world
from arbor.tests.test_lifecycle import _family, _pack, _run_skill, _skill

DIRECTIONS = (
    'DIRECTIONS: [{"id": "m-attn", "kind": "increment", "title": "attention decode", "rank": 1, '
    '"ceiling": "+5%", "status": "open"}]'
)
LOAD = ["benchmark:study", "dossier:discover", "dossier:directions", "dossier:update", "profiler"]


def _produces(chapter: str, *files: str, reuse: list[str] | None = None) -> dict:
    front = _run_skill(chapter)
    front["metadata"]["arbor"]["produces"] = list(files)
    if reuse:
        front["metadata"]["arbor"]["reuse_key"] = reuse
    return front


def _families(root: Path) -> None:
    _skill(
        root / ".claude" / "skills" / "profiler",
        {
            "name": "profiler",
            "description": "profiles",
            "metadata": {"arbor": {"chapters": ["map.discover", "iterate"]}},
        },
    )
    _family(root, "benchmark", {"study": _produces("benchmark", "{benchmark}/rules.md", reuse=["framework"])})
    _family(
        root,
        "dossier",
        {
            "discover": _produces("map.discover", "{dossier}/01-model.md", "{dossier}/03-code.md"),
            "directions": _produces("map.directions", "{dossier}/11-directions.md"),
            "update": _produces("round_end", "{dossier}/11.u1-directions.md"),
        },
    )


def _campaign(tmp: Path, **config) -> SimpleNamespace:
    _families(tmp)
    pack_dir = _pack(tmp, lifecycle={"load": LOAD})
    return SimpleNamespace(pack=load_pack(pack_dir), identity="Qwen3-8B on MI350X", config=config)


def _scene(campaign, session, root) -> lifecycle.Scene:
    """Where a campaign of these tests runs, as ``run_turns`` takes it; none of them has a config file."""
    return lifecycle.Scene(campaign, session, root, None)


class _Agent:
    """A stand-in for the run turns: writes the files each skill's brief lists, unless told not to."""

    def __init__(self, skip=(), out=None):
        self.calls: list[tuple[str, list[str], str]] = []
        self.skip, self.out = set(skip), out or {}

    def __call__(self, prompt: str, skills: list[str], label: str) -> str:
        self.calls.append((prompt, skills, label))
        skill, brief = prompt[1:].split(" ", 1)
        if skill not in self.skip:
            for line in Path(brief).read_text().splitlines():
                if line.startswith("- `/") and line.endswith("`"):
                    path = Path(line[3:-1])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(f"written by {skill}\n")
        return self.out.get(skill, f"LEDGER: FACT {skill} wrote its parts")


def test_a_map_turn_runs_the_benchmark_s_then_the_map_chapters_run_skills_and_round_end_its_own(tmp_path):
    campaign = _campaign(tmp_path)

    runs = {
        chapter: [(r.chapter, r.skill) for r in chapters.turn_runs(campaign, chapter, tmp_path)]
        for chapter in ("map", "round_end", "iterate")
    }

    assert runs == {
        "map": [
            ("benchmark", "benchmark:study"),
            ("map.discover", "dossier:discover"),
            ("map.directions", "dossier:directions"),
        ],
        "round_end": [("round_end", "dossier:update")],
        "iterate": [],
    }
    assert validate_pack(campaign.pack) == []
    old = SimpleNamespace(pack=load_pack(_pack(tmp_path / "old", skills=["profiler"])), config={})
    assert chapters.turn_runs(old, "map", tmp_path) == []


def test_the_placeholders_name_the_dossier_benchmark_session_and_workspace(tmp_path):
    campaign = _campaign(tmp_path, workspace_root="/ws")
    named = _campaign(tmp_path / "n", dossier="model-a", benchmark="agentx")
    absolute = _campaign(tmp_path / "a", dossier=str(tmp_path / "elsewhere"))

    values = chapters.places(campaign, tmp_path / "s", tmp_path)

    assert values == {
        "dossier": str(tmp_path / "docs" / "dossier" / "qwen3-8b-on-mi350x"),
        "benchmark": str(tmp_path / "benchmarks" / "test-pack"),
        "session": str(tmp_path / "s"),
        "workspace": "/ws",
    }
    assert chapters.places(named, "s", tmp_path)["dossier"].endswith("docs/dossier/model-a")
    assert chapters.places(named, "s", tmp_path)["benchmark"].endswith("benchmarks/agentx")
    assert chapters.places(absolute, "s", tmp_path)["dossier"] == str(tmp_path / "elsewhere")
    assert chapters.resolve("{dossier}/01.md and {other}", {"dossier": "/d"}) == Path("/d/01.md and {other}")


def test_each_run_skill_gets_a_turn_and_a_brief_its_files_are_checked_and_journaled(tmp_path):
    campaign = _campaign(tmp_path, framework="vllm")
    session = tmp_path / "session"
    session.mkdir()
    agent = _Agent(out={"dossier:directions": DIRECTIONS})

    output = chapters.run_turns(_scene(campaign, session, tmp_path), "map", 3, "# the program", agent)

    assert [label for _p, _s, label in agent.calls] == [
        "run:benchmark:study",
        "run:dossier:discover",
        "run:dossier:directions",
    ]
    assert agent.calls[1][1] == ["profiler"], "the chapter's use skills"
    brief = Path(agent.calls[1][0].split(" ", 1)[1]).read_text()
    assert f"- `{tmp_path}/docs/dossier/qwen3-8b-on-mi350x/01-model.md`" in brief and "# the program" in brief
    assert output.endswith(
        "INTENT: LEARN\nDONE: chapter map: benchmark:study done; dossier:discover done; dossier:directions done"
    )
    assert DIRECTIONS in output
    record = json.loads((session / "runs" / "benchmark__study.json").read_text())
    assert (record["status"], record["reuse"], record["missing"]) == ("done", {"framework": "vllm"}, [])
    runs = [json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines()]
    assert [(e["kind"], e["name"], e["status"]) for e in runs] == [
        ("run", "benchmark:study", "done"),
        ("run", "dossier:discover", "done"),
        ("run", "dossier:directions", "done"),
    ]


def _same_pack(tmp: Path, **config) -> SimpleNamespace:
    return SimpleNamespace(pack=load_pack(tmp / "packs" / "test-pack"), identity="Qwen3-8B on MI350X", config=config)


def test_a_run_skill_whose_files_stand_is_skipped_until_its_reuse_key_changes(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    chapters.run_turns(_scene(_campaign(tmp_path, framework="vllm"), session, tmp_path), "map", 1, "", _Agent())
    again, changed = _Agent(), _Agent()

    output = chapters.run_turns(_scene(_same_pack(tmp_path, framework="vllm"), session, tmp_path), "map", 2, "", again)
    chapters.run_turns(_scene(_same_pack(tmp_path, framework="sglang"), session, tmp_path), "map", 3, "", changed)

    assert again.calls == [] and "benchmark:study fresh; dossier:discover fresh; dossier:directions fresh" in output
    assert [label for _p, _s, label in changed.calls] == ["run:benchmark:study"], "only its reuse key names framework"


def test_a_skill_that_names_its_launch_runs_again_when_the_served_launch_changes(tmp_path):
    """A measuring skill's files describe one launch. After a launch change the profile gate no longer counts its
    profile, and a skill found fresh left every pass with nothing to do while the set map waited."""
    _family(
        tmp_path,
        "dossier",
        {
            "discover": _produces("map.discover", "{dossier}/01-model.md", reuse=["framework"]),
            "measure": _produces("map.measure", "{dossier}/07-profile.md", reuse=["framework", "launch"]),
        },
    )
    pack = load_pack(_pack(tmp_path, lifecycle={"load": ["dossier:discover", "dossier:measure"]}))

    def campaign(**config):
        return SimpleNamespace(pack=pack, identity="Qwen3-8B on MI350X", config={"framework": "vllm", **config})

    session = tmp_path / "session"
    session.mkdir()
    chapters.run_turns(_scene(campaign(server_flags="--tp 4"), session, tmp_path), "map", 1, "", _Agent())
    record = json.loads((session / "runs" / "dossier__measure.json").read_text())
    from arbor import profile_gate

    assert record["reuse"] == {"framework": "vllm", "launch": profile_gate.launch_hash({"server_flags": "--tp 4"})}

    same, flags, env = _Agent(), _Agent(), _Agent()
    chapters.run_turns(_scene(campaign(server_flags="--tp 4"), session, tmp_path), "map", 2, "", same)
    chapters.run_turns(_scene(campaign(server_flags="--tp 8"), session, tmp_path), "map", 3, "", flags)
    with_env = campaign(server_flags="--tp 8", server_env={"X": "1"})
    chapters.run_turns(_scene(with_env, session, tmp_path), "map", 4, "", env)
    assert same.calls == []
    assert [label for _p, _s, label in flags.calls] == ["run:dossier:measure"], "the skill that names its launch"
    assert [label for _p, _s, label in env.calls] == ["run:dossier:measure"], "the environment is the launch too"

    # A run recorded before the skill named its launch stands, whatever the launch is now.
    path = session / "runs" / "dossier__measure.json"
    old = json.loads(path.read_text())
    del old["reuse"]["launch"]
    path.write_text(json.dumps(old))
    before = _Agent()
    chapters.run_turns(_scene(campaign(server_flags="--tp 16"), session, tmp_path), "map", 5, "", before)
    assert before.calls == []


def test_the_dossier_s_measure_skill_names_its_launch():
    from arbor import skills

    root = Path(__file__).resolve().parents[2]
    text = (root / ".claude" / "skills" / "dossier" / "measure" / "SKILL.md").read_text(encoding="utf-8")
    assert "reuse_key: [identity, framework, launch]" in text, skills.__name__


def _owing(tmp_path, **config):
    """A dossier whose measure skill owes a knowledge lookup, in a pack that loads the search for its chapter."""
    front = _produces("map.measure", "{dossier}/08-kernels.md")
    front["metadata"]["arbor"]["lookups"] = "owed"
    _family(tmp_path, "dossier", {"measure": front})
    _family(
        tmp_path,
        "knowledge",
        {"search": {"description": "search", "metadata": {"arbor": {"modes": ["use"], "chapters": ["map.measure"]}}}},
    )
    pack = load_pack(_pack(tmp_path, lifecycle={"load": ["dossier:measure", "knowledge:search"]}))
    return SimpleNamespace(pack=pack, identity="Qwen3-8B on MI350X", config=config)


class _Searcher:
    """A measure turn: it may call the search (a line in the session's log, as the command writes one) and cites
    what the call returned, or a page no call returned."""

    CITE = "hw@abcdef123456:cdna4/memory.md#L9-12"

    def __init__(self, session, calls: int, cites: str):
        self.session, self.calls, self.cites, self.seen = session, calls, cites, {}

    def __call__(self, prompt: str, skills: list[str], label: str) -> str:
        import os

        from arbor.knowledge import search

        self.seen = {
            "chapter": os.environ.get(search.ENV_CHAPTER),
            "skills": skills,
            "brief": Path(prompt.split(" ", 1)[1]).read_text(),
        }
        (self.session / "knowledge").mkdir(exist_ok=True)
        with (self.session / "knowledge" / search.LOG).open("a") as f:
            for _ in range(self.calls):
                f.write(
                    json.dumps(
                        {
                            "iteration": 1,
                            "chapter": self.seen["chapter"],
                            "verb": "find",
                            "query": "LDS",
                            "hits": [self.CITE],
                        }
                    )
                    + "\n"
                )
            f.write(
                json.dumps(
                    {"iteration": 1, "chapter": self.seen["chapter"], "verb": "find", "query": "x", "refused": True}
                )
                + "\n"
            )
        for line in self.seen["brief"].splitlines():
            if line.startswith("- `/") and line.endswith("`"):
                Path(line[3:-1]).parent.mkdir(parents=True, exist_ok=True)
                Path(line[3:-1]).write_text(f"| a kernel | what could run instead | {self.cites} |\n")
        return "LEDGER: FACT measured"


def test_a_run_skill_that_owes_a_lookup_is_told_so_and_its_record_says_whether_it_paid(tmp_path, monkeypatch):
    """The dossier's chapters owed nothing: one searched in a burst and the others not at all. The debt is the
    skill's to state; an unpaid one is said and does not stop a chapter whose turn is an hour long."""
    from arbor.knowledge import search

    monkeypatch.setenv(search.ENV_CHAPTER, "map")  # the iteration's own, as the loop sets it
    campaign = _owing(tmp_path)
    paid, unpaid, elsewhere = tmp_path / "paid", tmp_path / "unpaid", tmp_path / "elsewhere"
    for session in (paid, unpaid, elsewhere):
        session.mkdir()

    agent = _Searcher(paid, calls=2, cites=_Searcher.CITE)
    output = chapters.run_turns(_scene(campaign, paid, tmp_path), "map", 1, "", agent)
    assert agent.seen["chapter"] == "map.measure" and os_chapter() == "map", "the run skill's chapter, then put back"
    assert "## Owed" in agent.seen["brief"] and "a budget of its own: find 12, ask 4, get 6" in agent.seen["brief"]
    record = json.loads((paid / "runs" / "dossier__measure.json").read_text())
    assert record["lookups"] == {"owed": True, "calls": 2, "cited": 1, "state": "paid"} and record["status"] == "done"
    assert "its knowledge lookup: paid, 2 calls, 1 cited" in output

    # No call, and one whose page the file does not cite: unpaid, said, and the chapter is still done.
    chapters.run_turns(
        _scene(campaign, unpaid, tmp_path), "map", 1, "", _Searcher(unpaid, calls=0, cites=_Searcher.CITE)
    )
    record = json.loads((unpaid / "runs" / "dossier__measure.json").read_text())
    assert (record["lookups"]["state"], record["lookups"]["calls"], record["status"]) == ("unpaid", 0, "done")
    assert chapters.delivered(campaign, "map", unpaid, tmp_path)
    out = chapters.run_turns(
        _scene(campaign, elsewhere, tmp_path),
        "map",
        1,
        "",
        _Searcher(elsewhere, calls=1, cites="hw@abcdef123456:another/page.md#L1-2"),
    )
    assert "its knowledge lookup: unpaid, 1 calls, 0 cited" in out


def os_chapter():
    import os

    from arbor.knowledge import search

    return os.environ.get(search.ENV_CHAPTER)


def test_a_debt_is_owed_only_where_the_search_is_loaded_and_the_config_has_not_turned_it_off(tmp_path):
    off = _owing(tmp_path, knowledge={"lookups": "off"})
    session = tmp_path / "session"
    session.mkdir()
    agent = _Searcher(session, calls=0, cites="")
    chapters.run_turns(_scene(off, session, tmp_path), "map", 1, "", agent)
    assert "## Owed" not in agent.seen["brief"]
    assert "lookups" not in json.loads((session / "runs" / "dossier__measure.json").read_text())
    run = chapters.turn_runs(off, "map", tmp_path)[0]
    assert run.lookups and not chapters.owes_lookup(off, run, ["knowledge:search"])
    plain = SimpleNamespace(pack=off.pack, identity="x", config={})
    assert chapters.owes_lookup(plain, run, ["knowledge:search"]) and not chapters.owes_lookup(plain, run, ["profiler"])
    assert not chapters.owes_lookup(
        SimpleNamespace(pack=off.pack, identity="x", config={"skills_owed": False}), run, ["knowledge:search"]
    )


def test_the_dossier_s_measure_skill_owes_a_lookup_and_the_skill_check_knows_the_key(tmp_path):
    from arbor import skillcheck

    root = Path(__file__).resolve().parents[2]
    assert skillcheck.find(root)["dossier:measure"].arbor.get("lookups") == "owed"
    assert not [e for e in skillcheck.check(root)[0] if "dossier:measure" in e or "lookups" in e]
    front = _produces("map.measure", "{dossier}/08-kernels.md")
    front["metadata"]["arbor"]["lookups"] = "always"
    _family(tmp_path, "dossier", {"measure": front})
    assert any('lookups must be "owed"' in e for e in skillcheck.check(tmp_path)[0])


def test_a_chapter_delivered_when_each_of_its_run_skills_ended_done(tmp_path):
    campaign = _campaign(tmp_path)
    session = tmp_path / "session"
    session.mkdir()
    assert not chapters.delivered(campaign, "map", session, tmp_path), "nothing ran yet"
    chapters.run_turns(_scene(campaign, session, tmp_path), "map", 1, "", _Agent(skip={"dossier:discover"}))
    assert not chapters.delivered(campaign, "map", session, tmp_path), "a skill left a file unwritten"
    chapters.run_turns(_scene(campaign, session, tmp_path), "map", 2, "", _Agent())
    assert chapters.delivered(campaign, "map", session, tmp_path)
    chapters.run_turns(_scene(campaign, session, tmp_path), "map", 3, "", _Agent())  # each found fresh: still so
    assert chapters.delivered(campaign, "map", session, tmp_path)
    assert not chapters.delivered(campaign, "iterate", session, tmp_path), "a chapter with no run skills"


def test_a_run_skill_that_leaves_a_file_unwritten_stops_the_chapter_and_runs_again_next_turn(tmp_path):
    campaign = _campaign(tmp_path)
    session = tmp_path / "session"
    session.mkdir()
    first = _Agent(skip={"dossier:discover"})

    output = chapters.run_turns(_scene(campaign, session, tmp_path), "map", 1, "", first)
    second = _Agent()
    chapters.run_turns(_scene(campaign, session, tmp_path), "map", 2, "", second)

    assert [label for _p, _s, label in first.calls] == ["run:benchmark:study", "run:dossier:discover"]
    assert "dossier:discover incomplete (missing " in output and "01-model.md" in output
    assert [label for _p, _s, label in second.calls] == ["run:dossier:discover", "run:dossier:directions"]


def test_run_skills_run_in_their_declared_order_whatever_the_load_order(tmp_path):
    _families(tmp_path)
    _family(
        tmp_path,
        "extra",
        {
            "late": {
                **_produces("map.discover", "{dossier}/x.md"),
                "metadata": {"arbor": {"modes": ["run"], "chapter": "map.discover", "after": ["dossier:discover"]}},
            }
        },
    )
    pack = load_pack(_pack(tmp_path, lifecycle={"load": ["extra:late", "dossier:discover"]}))
    campaign = SimpleNamespace(pack=pack, config={})

    assert validate_pack(pack) == []
    assert [r.skill for r in chapters.turn_runs(campaign, "map", tmp_path)] == ["dossier:discover", "extra:late"]


def test_a_dossier_round_in_a_real_iteration_is_its_run_skills_and_their_directions_set_the_map(tmp_path, monkeypatch):
    cfg, root, session, _ws = _world(tmp_path, component={"host": "mb", "seconds": 36000, "stop_at": "map"})
    _families(root)
    manifest = {**SERVE_PACK, "lifecycle": {"load": LOAD}}
    (root / "packs" / "serve-pack" / "pack.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    component.resolve_deadline(json.loads(cfg.read_text()), session)
    agent = _Agent(out={"dossier:directions": DIRECTIONS})
    turns = FakeAgent(
        monkeypatch,
        default=lambda prompt, label, asks: (
            agent(prompt, asks.skills, label) if label.startswith("run:") else "DONE: nothing\nINTENT: LEARN"
        ),
    )
    claude_loop.run_iteration(str(cfg), str(root), str(session), 1)

    labels = [label for label, _prompt, _kw in turns.calls]
    assert labels == ["run:benchmark:study", "run:dossier:discover", "run:dossier:directions"], "no main agent"
    doc, _ = directions.load(session)
    assert [d["id"] for d in (doc.get("pending") or {}).get("directions") or doc.get("directions") or []] == ["m-attn"]
    journal = [json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines()]
    assert journal[0]["kind"] == "chapter" and journal[0]["name"] == "map"
    assert (root / "docs" / "dossier" / "serve-test" / "11-directions.md").is_file()
