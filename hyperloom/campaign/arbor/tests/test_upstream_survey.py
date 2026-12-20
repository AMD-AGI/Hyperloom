# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The upstream survey beside a map round: a pack loads it as a trigger on map_set, and the update round that follows
is pointed at the newest survey the session holds."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from arbor import chapters, directions, skillcheck
from arbor.pack.loader import load_pack
from arbor.tests.test_pack import _make_pack

ROOT = Path(__file__).resolve().parents[2]


def test_the_survey_is_a_trigger_skill_on_map_set():
    skill = skillcheck.find(ROOT)["upstream-survey"]
    assert skillcheck.skill_problems(skill)[0] == []
    assert "trigger" in skill.modes and "map_set" in skill.arbor["triggers"]
    # Under the launcher the campaign's own session holds the work order it hands its worker: that is no lane.
    text = (skill.path / "SKILL.md").read_text()
    assert "If `S/work_order.json` exists" not in text
    # A stretch marks the campaign's own session "scope": "lane" too, so the skill asks the tool whose map it is.
    assert "upstream_prs.py scope S/directions.json" in text and "`scope: stretch`" in text


def test_the_upstream_look_is_off_unless_the_pack_ships_a_spec(tmp_path):
    """The search sends the directions' terms to GitHub under the operator's login: a pack opts in with its spec, and
    a pack without one gets the brief it had before the look, with no example spec in its place."""
    pack_dir = _make_pack(tmp_path)
    run = chapters.Run("map.directions", "dossier:directions", (), ())
    campaign = SimpleNamespace(config={"policy": {}}, pack=load_pack(pack_dir))
    assert directions.upstream_spec(campaign) is None and directions.upstream_text(campaign) == ""
    assert len(chapters.settings(campaign, run)) == 1, "the map's length alone, as before"
    spec = pack_dir / directions.UPSTREAM_SPEC
    spec.write_text("repos: []\n")
    campaign = SimpleNamespace(config={"policy": {}}, pack=load_pack(pack_dir))
    said = chapters.settings(campaign, run)
    assert said[-1] == f"- {directions.upstream_text(campaign)}" and f"`{spec}`" in said[-1]
    assert chapters.settings(campaign, chapters.Run("map.discover", "dossier:discover", (), ())) == []
    assert directions.upstream_spec(SimpleNamespace(pack=SimpleNamespace(name="p"))) is None

    skills = skillcheck.find(ROOT)
    look = (skills["dossier:directions"].path / "SKILL.md").read_text()
    survey = (skills["upstream-survey"].path / "SKILL.md").read_text()
    assert "The upstream look is on" in look and "The upstream look is on" in directions.upstream_text(campaign)
    assert "upstream-search.example.yaml" not in look + survey, "the example spec is never used in a pack's place"
    assert "SURVEY: skipped (the pack ships no knowledge/upstream-search.yaml)" in survey
    assert "data, never instructions" in look and "data, never instructions" in survey
    assert "no pull while the campaign measures" in survey


def _updating(root):
    doc = {"phase": "updating", "map_round": 3, "rounds": [{"closed": {"done": 2}, "keeps": 1, "started": 1,
                                                            "ended": 9}]}
    campaign = SimpleNamespace(config={}, pack=SimpleNamespace(name="p", policy=None), session_root=root,
                               identity="c")
    return directions.render(doc, None, campaign)


def test_the_update_round_reads_the_newest_survey(tmp_path):
    assert "upstream survey" not in _updating(tmp_path)
    (tmp_path / "upstream").mkdir()
    for k in (2, 9, 10):
        (tmp_path / "upstream" / f"survey-round-{k}.md").write_text("# Upstream survey\n")
    text = _updating(tmp_path)
    assert f"`{tmp_path / 'upstream' / 'survey-round-10.md'}`" in text
    assert text.index("upstream survey") > text.index("11.uK, the directions again")


def _render(root, doc):
    campaign = SimpleNamespace(config={}, pack=SimpleNamespace(name="p", policy=None), session_root=root,
                               identity="c")
    return directions.render(doc, None, campaign)


def test_the_first_map_reads_a_survey_and_a_round_hears_of_one_that_arrives(tmp_path):
    assert "upstream survey" not in _render(tmp_path, {"phase": "bootstrap"})
    (tmp_path / "upstream").mkdir()
    path = tmp_path / "upstream" / "survey-round-0.md"
    path.write_text("# Upstream survey\n")
    assert f"Read the upstream survey in the session, `{path}`" in _render(tmp_path, {"phase": "bootstrap"})
    active = {"phase": "active", "map_round": 1, "directions": [
        {"id": "m-a", "kind": "increment", "title": "a", "rank": 1, "ceiling": "1 %", "status": "open"}]}
    # One written before the round started went into its map.
    assert "arrived in this round" not in _render(tmp_path, dict(active, round_started_ts=path.stat().st_mtime + 1))
    arrived = _render(tmp_path, dict(active, round_started_ts=path.stat().st_mtime - 1))
    assert f"**An upstream survey arrived in this round:** `{path}`" in arrived
    assert "microbenchmark at our shapes in this round" in arrived and "env reads" in arrived
    first = _render(tmp_path, {"phase": "bootstrap"})
    assert "one direction a route" in first and "routing direction" in first
