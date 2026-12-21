# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.directions: the campaign's map, its checklist, and map rounds.

When every direction is explored, re-dossier and continue
like new; stop for the operator on a rewrites-only map or two dry rounds.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

from arbor import directions as d
from arbor.pack import load_campaign, render_program
from arbor.state import CampaignState
from arbor.tests.test_pack import _make_campaign

MAP3 = (
    'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "rank": 1, "ceiling": "+2%"}, '
    '{"id": "M-B", "kind": "increment", "title": "B", "rank": 2}, '
    '{"id": "m-r", "kind": "rewrite", "title": "R", "rank": 1}]'
)


def _campaign(root: Path, skills=("dossier-v1",), kind="serving", policy=None):
    pack = SimpleNamespace(skills=list(skills), opt_out_skills=None, workload={"kind": kind}, policy={})
    return SimpleNamespace(pack=pack, config={"policy": policy or {}}, session_root=root)


def _state(iteration=0, lessons=None):
    return CampaignState(iteration=iteration, lessons=list(lessons or []))


def _lesson(it, decision, change, findings=()):
    return {"iteration": it, "decision": decision, "change": change, "findings": list(findings)}


# ── parsing ───────────────────────────────────────────────────────────────────


def test_a_list_in_its_forms():
    p = d.parse_agent_lines("work...\n" + MAP3 + "\nDONE: wrote the map")
    assert [e["id"] for e in p.new_map] == ["m-a", "m-b", "m-r"]
    assert all(e["status"] == "open" for e in p.new_map) and p.new_map[0]["ceiling"] == "+2%"
    fenced = (
        '**DIRECTIONS:**\n```json\n{"source": "11.u1", "directions": [\n'
        '  {"id": "m-x", "kind": "rewrite", "title": "X", "status": "plan", "why": "plan file"}\n]}\n```'
    )
    p = d.parse_agent_lines(fenced)
    assert p.new_map[0]["status"] == "plan" and p.source == "11.u1" and not p.errors


def test_a_bad_entry_rejects_the_whole_list_and_says_why():
    bad = (
        'DIRECTIONS: [{"id": "D1", "kind": "increment", "title": "x"}, '
        '{"id": "m-a", "kind": "fix", "title": "y"}, '
        '{"id": "m-b", "kind": "increment", "title": "z", "status": "done|killed"}, '
        '{"id": "m-c", "kind": "increment", "title": "w", "status": "killed"}, '
        '{"id": "m-d", "kind": "increment", "title": "v", "status": "plan", "why": "p"}]'
    )
    p = d.parse_agent_lines(bad)
    assert p.new_map is None
    text = " ".join(p.errors)
    for why in ("not a map ID", "not increment or rewrite", "is not one of", "says why", "plan closes a rewrite"):
        assert why in text
    dup = (
        'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "a"}, {"id": "m-a", "kind": "rewrite", "title": "b"}]'
    )
    assert "appears twice" in " ".join(d.parse_agent_lines(dup).errors)


def test_the_last_valid_list_wins_and_direction_lines_are_read():
    out = (
        MAP3 + '\nDIRECTIONS: [{"id": "m-z", "kind": "increment", "title": "Z"}]\n'
        'DIRECTION: {"id": "m-a", "status": "killed", "why": "it 4, below the gate"}\n'
        'DIRECTION: {"id": "m-q"}\nDIRECTION: not json'
    )
    p = d.parse_agent_lines(out)
    assert [e["id"] for e in p.new_map] == ["m-z"]
    assert p.closes == [{"id": "m-a", "status": "killed", "why": "it 4, below the gate"}]
    assert len(p.errors) == 2


def test_citations_credit_the_longest_map_id():
    hits, stray = d.cited(
        "m-moe-experts-sweep, then `m-moe` and m-other; custom-op is not one", ["m-moe", "m-moe-experts"]
    )
    assert hits == ["m-moe-experts", "m-moe"] and stray == ["m-other"]


def test_the_loop_hands_a_turns_map_lines_to_the_map(tmp_path, capsys):
    """The loop's ``_iter_map_lines`` calls ``apply_output`` inside its own broad catch: a call in a form that
    function does not take is said as a warning, and the iteration goes on with no map line applied."""
    from arbor.policy import claude_loop

    c, s = _campaign(tmp_path), _state(0)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    it = SimpleNamespace(session_dir_p=tmp_path, campaign=c, iteration=1, scope=None)
    context = SimpleNamespace(at=SimpleNamespace(state=s), map_doc=doc)
    claude_loop._iter_map_lines(it, SimpleNamespace(prompted=SimpleNamespace(context=context), agent_output=MAP3))
    said = capsys.readouterr().err
    assert "map: OK a map of 3 directions" in said and "could not apply" not in said
    held, _ = d.load(tmp_path)
    assert [e["id"] for e in held["pending"]["directions"]] == ["m-a", "m-b", "m-r"]


# ── the round machine ─────────────────────────────────────────────────────────


def test_a_campaign_maps_works_closes_updates_and_starts_again(tmp_path):
    c = _campaign(tmp_path)
    s = _state(0)
    assert d.advance(c, s, tmp_path) is None
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "bootstrap" and d.waives_learn_cap(doc, c, s)
    assert "DIRECTIONS MISSING" in d.render(doc, s, c)

    # Iteration 1 writes the map; it starts at iteration 2, the streaks reset.
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 1)
    s.iteration, s.null_streak, s.barren_streak, s.probe_streak = 1, 3, 9, 2
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert (doc["phase"], doc["map_round"], doc["round_started"]) == ("active", 1, 2)
    assert (s.null_streak, s.barren_streak, s.probe_streak) == (0, 0, 0)
    assert s.lessons[-1]["decision"] == "MAP_ROUND" and s.lessons[-1]["phase"] == "start"

    # The DONE lines and findings mark directions worked; a KEEP is credited.
    s.lessons += [
        _lesson(2, "KEEP", "m-a — fused x"),
        _lesson(3, "REVERT", "m-b — tried y"),
        _lesson(4, "PROBE", "probe", ["m-b-floor"]),
        _lesson(4, "INVALID", "m-a never ran"),
    ]
    s.iteration = 4
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    by = {x["id"]: x for x in doc["directions"]}
    assert by["m-a"]["worked"] == [2] and by["m-a"]["keeps"] == [2] and by["m-b"]["worked"] == [3, 4]

    # Close all three: the next iteration is the update round, cap waived.
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-a", "status": "done", "why": "it 2 KEEP"}\n'
        'DIRECTION: {"id": "m-b", "status": "killed", "why": "it 3, 4"}\n'
        'DIRECTION: {"id": "m-r", "status": "plan", "why": "reports/11.u1-plan-r.md"}',
        5,
    )
    s.iteration = 5
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "updating" and doc["rounds"][-1]["keeps"] == 1
    assert isinstance(doc["rounds"][-1]["wall_s"], float) and doc["phase_started_ts"] <= time.time()
    assert d.waives_learn_cap(doc, c, s) and "MAP EXHAUSTED" in d.render(doc, s, c)
    assert s.lessons[-1]["phase"] == "exhausted"

    # The update round's new map starts round 2.
    d.apply_output(d.Run(c, s, tmp_path), MAP3.replace("m-a", "m-a2"), 6)
    s.iteration = 6
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["map_round"] == 2 and doc["phase"] == "active" and doc["round_started"] == 7


def _run_dry_round(tmp_path, c, s, it):
    """Close every direction of the current round over two iterations, without a KEEP."""
    s.lessons += [_lesson(it, "REVERT", "m-a — no"), _lesson(it + 1, "REVERT", "m-b — no")]
    d.apply_output(
        d.Run(c, s, tmp_path),
        "\n".join(
            f'DIRECTION: {{"id": "{i}", "status": "{st}", "why": "dry"}}'
            for i, st in (("m-a", "killed"), ("m-b", "below_floor"), ("m-r", "plan"))
        ),
        it + 1,
    )
    s.iteration = it + 1
    return d.advance(c, s, tmp_path)


def test_a_round_that_judged_nothing_is_no_dry_round_and_a_retraction_is_no_keep(tmp_path):
    """Two rounds in a row without a KEEP stop the campaign. A round whose every iteration was not measured (the node
    did not serve) says nothing about the map, so it does not count; and the row that takes a KEEP back is booked a
    KEEP for a host's count only."""
    c, s = _campaign(tmp_path), _state(0)
    d.advance(c, s, tmp_path)
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 1)
    s.iteration = 1
    d.advance(c, s, tmp_path)  # round 1
    assert _run_dry_round(tmp_path, c, s, 2) is None  # one dry round: update
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 4)
    s.iteration = 4
    d.advance(c, s, tmp_path)  # round 2: nothing is measured
    s.lessons += [
        {**_lesson(5, "INVALID", "m-a — the node did not serve"), "verdict": "NOT_MEASURED"},
        {**_lesson(6, "REVERT", "m-b — nothing changed"), "verdict": "NO_CANDIDATE"},
    ]
    d.apply_output(
        d.Run(c, s, tmp_path),
        "\n".join(
            f'DIRECTION: {{"id": "{i}", "status": "{st}", "why": "unmeasured"}}'
            for i, st in (("m-a", "killed"), ("m-b", "killed"), ("m-r", "plan"))
        ),
        6,
    )
    s.iteration = 6
    assert d.advance(c, s, tmp_path) is None, "a round that judged nothing is not the second dry one"
    doc, _ = d.load(tmp_path)
    assert [(r["round"], r["iterations"], r["judged"], r["keeps"]) for r in doc["rounds"][-2:]] == [
        (1, 2, 2, 0),
        (2, 2, 0, 0),
    ]
    assert not (tmp_path / "MAP_STOP.md").exists()

    took_back = [{**_lesson(8, "KEEP", "retract iteration 2"), "retracts": {"iteration": 2}}]
    assert d._round_keeps(took_back, 7) == 0 and d._round_evidence(took_back, 7) == 0
    assert d._round_keeps([_lesson(8, "KEEP", "m-a split-k")], 7) == 1
    unsure = [{**_lesson(8, "REVERT", "m-a +0.4%"), "cause": "inconclusive"}]
    assert d._round_evidence(unsure, 7) == 0, "a reading close under the bar judged nothing yet"


def test_two_dry_rounds_stop_the_campaign_for_the_operator(tmp_path):
    c, s = _campaign(tmp_path), _state(0)
    d.advance(c, s, tmp_path)
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 1)
    s.iteration = 1
    d.advance(c, s, tmp_path)  # round 1
    assert _run_dry_round(tmp_path, c, s, 2) is None  # one dry round: update
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 4)
    s.iteration = 4
    d.advance(c, s, tmp_path)  # round 2
    assert _run_dry_round(tmp_path, c, s, 5) == "stop"  # a second: stop
    assert (tmp_path / "STOP").read_text().startswith("map-stop:")
    assert "both ended without a KEEP" in (tmp_path / "MAP_STOP.md").read_text()
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "stopped" and s.lessons[-1]["phase"] == "stop"
    # The operator removes STOP: the map resumes with an update round.
    (tmp_path / "STOP").unlink()
    s.iteration = 7
    assert d.advance(c, s, tmp_path) is None
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "updating" and any(x.get("phase") == "resumed" for x in s.lessons)


REWRITES_ONLY = (
    'DIRECTIONS: [{"id": "m-r2", "kind": "rewrite", "title": "R2", "rank": 2}, '
    '{"id": "m-r3", "kind": "rewrite", "title": "R3", "rank": 1, "status": "plan", '
    '"why": "reports/11.u2-plan-r3.md"}, '
    '{"id": "m-a", "kind": "increment", "title": "A", "status": "killed", "why": "x"}]'
)


def _to_update_round(tmp_path, c, s):
    d.advance(c, s, tmp_path)
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 1)
    s.iteration = 1
    d.advance(c, s, tmp_path)
    s.lessons.append(_lesson(2, "KEEP", "m-a"))
    _run_dry_round(tmp_path, c, s, 2)  # has a KEEP: update round


def test_an_empty_map_starts_afresh_then_takes_the_top_planned_rewrite(tmp_path):
    """A campaign that stopped on such a map should have started like a new campaign."""
    c, s = _campaign(tmp_path), _state(0)
    _to_update_round(tmp_path, c, s)
    # The update round's map has no open increment: a fresh start, not a stop.
    d.apply_output(d.Run(c, s, tmp_path), REWRITES_ONLY, 4)
    s.iteration = 4
    assert d.advance(c, s, tmp_path) is None and not (tmp_path / "STOP").exists()
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "fresh" and doc["phase_iters"] == 1 and d.waives_learn_cap(doc, c, s)
    assert [x["id"] for x in doc["history"]] == ["m-r2", "m-r3", "m-a"]
    text = d.render(doc, s, c)
    assert "FRESH START" in text and "the code read again whole" in text and "killed: `m-a`" in text
    assert s.lessons[-1]["phase"] == "fresh"
    # The fresh map has none either: the round carries out the top planned rewrite (m-r3).
    d.apply_output(d.Run(c, s, tmp_path), REWRITES_ONLY, 5)
    s.iteration = 5
    assert d.advance(c, s, tmp_path) is None
    doc, _ = d.load(tmp_path)
    by = {x["id"]: x for x in doc["directions"]}
    assert (doc["phase"], doc["rewrite"], doc["round_started"]) == ("active", "m-r3", 6)
    assert by["m-r3"]["status"] == "open" and by["m-r3"]["taken"]["why_before"] == "reports/11.u2-plan-r3.md"
    assert by["m-r2"]["status"] == "open"  # left as written
    assert "carries out the rewrite `m-r3`" in d.render(doc, s, c) and "reports/11.u2-plan-r3.md" in d.render(doc, s, c)
    assert [x["phase"] for x in s.lessons[-2:]] == ["rewrite", "start"] and s.null_streak == 0
    # It is built, not re-planned.
    ev = d.apply_output(d.Run(c, s, tmp_path), 'DIRECTION: {"id": "m-r3", "status": "plan", "why": "again"}', 6)
    assert not ev[0]["ok"] and "carries out that plan" in ev[0]["error"]


def test_with_no_rewrite_left_the_campaign_stops_and_resumes_afresh(tmp_path):
    c, s = _campaign(tmp_path), _state(0)
    _to_update_round(tmp_path, c, s)
    none_left = (
        'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "status": "killed", "why": "x"}, '
        '{"id": "m-r", "kind": "rewrite", "title": "R", "status": "killed", "why": "y"}]'
    )
    d.apply_output(d.Run(c, s, tmp_path), none_left, 4)
    s.iteration = 4
    d.advance(c, s, tmp_path)  # fresh
    d.apply_output(d.Run(c, s, tmp_path), none_left, 5)
    s.iteration = 5
    assert d.advance(c, s, tmp_path) == "stop"
    assert "no planned rewrite is left" in (tmp_path / "MAP_STOP.md").read_text()
    doc, _ = d.load(tmp_path)
    assert doc["stop"]["kind"] == "empty"
    (tmp_path / "STOP").unlink()
    s.iteration = 6
    assert d.advance(c, s, tmp_path) is None
    assert d.load(tmp_path)[0]["phase"] == "fresh"


def test_a_stopped_map_resumes_afresh_and_finds_its_rewrite_in_the_history(tmp_path):
    """A campaign stopped by the old rule: its fresh map leaves the rewrites out."""
    c, s = _campaign(tmp_path), _state(56)
    d.save(
        tmp_path,
        {
            **d.new_doc(),
            "phase": "stopped",
            "map_round": 4,
            "round_started": 57,
            "stop": {
                "reason": "round 4's new map has no open increment (0 open rewrite(s)); rewrites are the operator's decision",
                "iteration": 56,
            },
            "directions": [
                {
                    "id": "m-skinny-gemm",
                    "kind": "rewrite",
                    "title": "skinny GEMM",
                    "rank": 1,
                    "status": "plan",
                    "why": "it 50: kernel plan at reports/11-plan-skinny-gemm.md",
                },
                {
                    "id": "m-moe-gemm-fuse",
                    "kind": "rewrite",
                    "title": "MoE GEMM fusion",
                    "rank": 2,
                    "status": "plan",
                    "why": "it 34: plan at reports/11-plan-moe-gemm-fuse.md",
                },
                {"id": "m-moe-requant-bw", "kind": "increment", "title": "requant", "status": "done", "why": "i51"},
            ],
        },
    )
    s.iteration = 57
    assert d.advance(c, s, tmp_path) is None
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "fresh" and len(doc["history"]) == 3
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTIONS: [{"id": "m-new", "kind": "increment", "title": "N", '
        '"status": "killed", "why": "a cheap control"}]',
        58,
    )
    s.iteration = 58
    assert d.advance(c, s, tmp_path) is None
    doc, _ = d.load(tmp_path)
    assert doc["rewrite"] == "m-skinny-gemm" and [x["id"] for x in doc["directions"]] == ["m-new", "m-skinny-gemm"]
    # The next empty fresh map takes the second; then nothing is left.
    assert d._next_rewrite({**doc, "directions": []})["id"] == "m-moe-gemm-fuse"


def test_a_bootstrap_map_with_nothing_open_is_updated_not_stopped(tmp_path):
    c, s = _campaign(tmp_path), _state(0)
    d.advance(c, s, tmp_path)
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "status": "done", "why": "C32 campaign"}]',
        1,
    )
    s.iteration = 1
    assert d.advance(c, s, tmp_path) is None
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "updating" and doc["rounds"][-1]["iterations"] == 0


def test_an_update_round_without_a_map_stops_and_a_bootstrap_never_does(tmp_path):
    c = _campaign(tmp_path / "u", policy={"map_update_max_iters": 2})
    (tmp_path / "u").mkdir()
    s = _state(0)
    d.save(
        tmp_path / "u",
        {
            **d.new_doc(),
            "phase": "updating",
            "map_round": 1,
            "directions": [{"id": "m-a", "kind": "increment", "status": "done"}],
        },
    )
    results = []
    for it in range(3):
        s.iteration = it
        results.append(d.advance(c, s, tmp_path / "u"))
    assert results == [None, None, "stop"]
    c_b, s_b = _campaign(tmp_path / "b"), _state(0)
    (tmp_path / "b").mkdir()
    for it in range(10):
        s_b.iteration = it
        assert d.advance(c_b, s_b, tmp_path / "b") is None
    doc, _ = d.load(tmp_path / "b")
    assert doc["phase"] == "unmapped" and not d.waives_learn_cap(doc, c_b, s_b)


def test_directions_added_inside_a_round_are_capped(tmp_path):
    c, s = _campaign(tmp_path, policy={"map_round_additions": 1}), _state(0)
    d.advance(c, s, tmp_path)
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 1)
    s.iteration = 1
    d.advance(c, s, tmp_path)
    ev = d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-new", "kind": "increment", "title": "N"}\n'
        'DIRECTION: {"id": "m-new2", "kind": "increment", "title": "N2"}\n'
        'DIRECTION: {"id": "m-ghost", "status": "done", "why": "x"}',
        2,
    )
    assert [e["ok"] for e in ev] == [True, False, False]
    doc, _ = d.load(tmp_path)
    assert [x["id"] for x in doc["directions"]][-1] == "m-new"
    assert "Rejected last iteration" in d.render(doc, s, c)


def test_flagged_and_unmapped_show_in_the_checklist(tmp_path):
    c, s = _campaign(tmp_path), _state(0)
    d.advance(c, s, tmp_path)
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 1)
    s.iteration = 1
    d.advance(c, s, tmp_path)
    s.lessons += [_lesson(i, "REVERT", "m-a — again") for i in range(2, 6)] + [_lesson(6, "REVERT", "m-zz")]
    s.iteration = 6
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    text = d.render(doc, s, c)
    assert "round 1: 0 of 3 directions closed" in text
    assert "`m-a` was worked 4 times and is still open" in text and "`m-zz`" in text


def test_wall_time_per_iteration_direction_and_round():
    s = CampaignState(iteration=2)
    s.iteration_started = time.time() - 600
    s._lesson(iteration=2, decision="REVERT", change="m-a — tried")
    assert 599 <= s.lessons[-1]["wall_s"] <= 610 and s.iteration_started == 0.0
    s._lesson(iteration=3, decision="REVERT", change="m-a — again")  # nothing set the start: no clock
    assert "wall_s" not in s.lessons[-1]
    doc = {
        **d.new_doc(),
        "round_started": 2,
        "directions": [
            {"id": "m-a", "kind": "increment", "status": "open"},
            {"id": "m-b", "kind": "increment", "status": "open"},
        ],
    }
    d.reconcile(
        doc,
        [
            {**_lesson(2, "REVERT", "m-a and m-b"), "wall_s": 3600},
            {**_lesson(3, "KEEP", "m-a"), "wall_s": 1800},
            {**_lesson(4, "INVALID", "m-b never ran"), "wall_s": 60},
        ],
    )
    by = {x["id"]: x for x in doc["directions"]}
    assert (by["m-a"]["wall_s"], by["m-b"]["wall_s"], doc["round_wall_s"]) == (5400, 3600, 5460)
    assert "1h30m" in d._line(by["m-a"])
    assert (d.dur(50), d.dur(2520), d.dur(11100), d.dur(None)) == ("50s", "42m", "3h05m", "")


def test_off_for_packs_without_the_dossier_and_for_documents(tmp_path):
    for c in (
        _campaign(tmp_path, skills=()),
        _campaign(tmp_path, kind="document"),
        _campaign(tmp_path, policy={"map_rounds": 0}),
    ):
        assert d.advance(c, _state(0), tmp_path) is None
    assert not (tmp_path / d.FILE).exists()


def test_an_unreadable_map_is_left_alone(tmp_path):
    (tmp_path / d.FILE).write_text("{not json")
    assert d.advance(_campaign(tmp_path), _state(0), tmp_path) is None
    assert (tmp_path / d.FILE).read_text() == "{not json"


def test_check_cli(tmp_path, capsys):
    f = tmp_path / "list.json"
    f.write_text(MAP3.split(":", 1)[1])
    assert d.main(["check", str(f)]) == 0
    assert "OK: a map of 3 directions (2 increments, 1 rewrites); 3 open" in capsys.readouterr().out
    f.write_text('[{"id": "D1"}]')
    assert d.main(["check", str(f)]) == 1


# ── version 2: the fields a parallel run needs ────────────────────────────────

MAP_V2 = (
    'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "rank": 1, "nodes": 1}, '
    '{"id": "m-r", "kind": "rewrite", "title": "R", "rank": 1, "lane": "kernel-plan", '
    '"plan": "11.u1-plan-r.md", "depends_on": ["m-a"], "nodes": 2}, '
    '{"id": "m-u", "kind": "increment", "title": "U", "rank": 2, "lane": "upstream", '
    '"upstream": {"repo": "ROCm/aiter", "pr": 123, "commit": "abc1234"}, '
    '"reopens": {"round": 1, "why": "the new tree removes the reason it died"}}]'
)


def test_v1_lines_and_files_read_as_before(tmp_path):
    p = d.parse_agent_lines(MAP3)
    assert p.new_map[0] == {
        "id": "m-a",
        "kind": "increment",
        "title": "A",
        "status": "open",
        "rank": 1,
        "ceiling": "+2%",
    }
    assert d.lane_of(p.new_map[0]) == "increment" and d.lane_of(p.new_map[2]) == "kernel-plan"
    v1 = {
        "version": 1,
        "map_round": 1,
        "phase": "active",
        "round_started": 1,
        "directions": [{"id": "m-a", "kind": "increment", "title": "A", "status": "open"}],
    }
    (tmp_path / d.FILE).write_text(json.dumps(v1))
    doc, err = d.load(tmp_path)
    assert err is None and doc["version"] == 1 and doc["scope"] == "campaign" and doc["proposals"] == []
    c, s = _campaign(tmp_path), _state(1)
    assert d.advance(c, s, tmp_path) is None and d.load(tmp_path)[0]["phase"] == "active"


def test_v2_fields_survive_both_copy_sites(tmp_path):
    c, s = _campaign(tmp_path), _state(0)
    d.advance(c, s, tmp_path)
    d.apply_output(d.Run(c, s, tmp_path), MAP_V2, 1)
    s.iteration = 1
    d.advance(c, s, tmp_path)  # the pending map becomes round 1
    doc, _ = d.load(tmp_path)
    by = {x["id"]: x for x in doc["directions"]}
    assert (by["m-r"]["lane"], by["m-r"]["plan"], by["m-r"]["depends_on"], by["m-r"]["nodes"]) == (
        "kernel-plan",
        "11.u1-plan-r.md",
        ["m-a"],
        2,
    )
    assert by["m-u"]["upstream"] == {"repo": "ROCm/aiter", "pr": "123", "commit": "abc1234"}
    assert by["m-u"]["reopens"]["round"] == 1 and "lane" not in by["m-a"]
    # The in-round add keeps them too, and a close keeps its evidence.
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-n", "kind": "increment", "title": "N", '
        '"depends_on": ["m-a"], "nodes": 1}\n'
        'DIRECTION: {"id": "m-a", "status": "done", "why": "it 1", '
        '"evidence": {"iterations": [1], "ledger": ["f-a"]}}',
        2,
    )
    doc, _ = d.load(tmp_path)
    by = {x["id"]: x for x in doc["directions"]}
    assert by["m-n"]["depends_on"] == ["m-a"] and by["m-n"]["nodes"] == 1
    assert by["m-a"]["evidence"] == {"iterations": [1], "ledger": ["f-a"]}
    assert d.deps_met(doc, by["m-r"]) and "after m-a" in d._line(by["m-n"])
    ev = d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-n2", "kind": "increment", "title": "N2", "depends_on": ["m-zz"]}',
        3,
    )
    assert not ev[0]["ok"] and "not on the map" in ev[0]["error"]


def test_dependencies_and_lane_fields_are_checked():
    def errs(line):
        return " ".join(d.parse_agent_lines(line).errors)

    assert "depends on itself" in errs(
        'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "depends_on": ["m-a"]}]'
    )
    assert "m-a depends on m-zz, which is not on the list" in errs(
        'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "depends_on": "m-zz"}]'
    )
    cyc = errs(
        'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "depends_on": ["m-c"]}, '
        '{"id": "m-b", "kind": "increment", "title": "B", "depends_on": ["m-a"]}, '
        '{"id": "m-c", "kind": "increment", "title": "C", "depends_on": ["m-b"]}]'
    )
    assert "a dependency cycle: m-a -> m-c -> m-b -> m-a" in cyc
    assert "names its plan" in errs(
        'DIRECTIONS: [{"id": "m-r", "kind": "rewrite", "title": "R", "lane": "kernel-plan"}]'
    )
    assert "names its upstream" in errs(
        'DIRECTIONS: [{"id": "m-u", "kind": "increment", "title": "U", "lane": "upstream", "upstream": {"repo": "x"}}]'
    )
    assert "is not one of" in errs('DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "lane": "x"}]')
    assert "nodes" in errs('DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "nodes": 0}]')
    assert "reopens is" in errs(
        'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "reopens": {"round": 1}}]'
    )
    assert "cites nothing" in errs('DIRECTION: {"id": "m-a", "status": "done", "why": "x", "evidence": {}}')
    dirs = [{"id": "m-c", "rank": 1, "depends_on": ["m-b"]}, {"id": "m-b", "rank": 2}, {"id": "m-a", "rank": 1}]
    assert d.topo_order(dirs) == ["m-a", "m-b", "m-c"]
    assert d.topo_order([{"id": "m-a", "depends_on": ["m-b"]}, {"id": "m-b", "depends_on": ["m-a"]}]) == []


def test_check_cli_with_a_dossier(tmp_path, capsys):
    (tmp_path / "11.u1-plan-r.md").write_text(
        '## Items\n\nITEMS: [{"id": "s1", "stage": "S1"}, {"id": "s5", "stage": "S5", "after": ["s1"]}]\n'
    )
    f = tmp_path / "list.json"
    f.write_text(MAP_V2.split(":", 1)[1])
    assert d.main(["check", str(f), "--dossier", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "m-r: kernel-plan lane, open, after m-a, 2 node(s); plan 11.u1-plan-r.md: 2 items" in out
    assert "m-u: upstream lane" in out and "Order: m-a -> m-r -> m-u" in out
    (tmp_path / "11.u1-plan-r.md").write_text("no items\n")
    assert d.main(["check", str(f), "--dossier", str(tmp_path)]) == 1
    assert "no ITEMS block" in capsys.readouterr().out


# ── a lane's map ──────────────────────────────────────────────────────────────


def _lane(root: Path, items) -> None:
    d.save(
        root,
        {
            **d.new_doc(),
            "scope": "lane",
            "phase": "active",
            "map_round": 1,
            "round_started": 1,
            "round_started_ts": time.time(),
            "lane": {"run": "r1", "round": 1, "lane": "l1", "direction": "m-x", "kind": "increment"},
            "directions": [{"id": i, "kind": "increment", "title": i, "status": "open"} for i in items],
        },
    )


def test_a_lane_takes_no_list_reopens_nothing_and_proposes_additions(tmp_path):
    _lane(tmp_path, ["m-x.do", "m-x.more"])
    c, s = _campaign(tmp_path, skills=(), kind="document"), _state(0)  # on whatever the pack
    assert d.current(c, s) is not None
    ev = d.apply_output(
        d.Run(c, s, tmp_path),
        MAP3 + '\nDIRECTION: {"id": "m-y", "kind": "increment", "title": "Y", '
        '"why": "seen while working m-x.do"}\n'
        'DIRECTION: {"id": "m-x.do", "status": "killed", "why": "x"}',
        1,
    )
    errors = " ".join(e.get("error", "") for e in ev)
    assert "a lane's map is the coordinator's" in errors and "a lane closes on evidence" in errors
    doc, _ = d.load(tmp_path)
    assert [p["id"] for p in doc["proposals"]] == ["m-y"] and len(doc["directions"]) == 2
    d.close_item(doc, "m-x.more", d.Close("killed", "x", {"iterations": [1]}), 1)
    d.save(tmp_path, doc)
    ev = d.apply_output(d.Run(c, s, tmp_path), 'DIRECTION: {"id": "m-x.more", "status": "open"}', 2)
    assert "nothing reopens inside a run" in ev[0]["error"]
    assert "DIRECTIONS MISSING" not in d.render(doc, s, c)
    ev = d.apply_output(d.Run(c, s, tmp_path), 'STAGE: {"item": "m-x.do", "result": "pass"}', 3)
    assert "this lane has no stage items" in ev[0]["error"]


def test_a_lane_closes_on_checked_evidence_and_then_stops(tmp_path):
    _lane(tmp_path, ["m-x.do", "m-x.probe"])
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"id": "f-floor", "type": "FACT", "claim": "c"}) + "\n")
    (tmp_path / "iter_1").mkdir()
    (tmp_path / "iter_1" / "t.json").write_text("{}")
    c, s = _campaign(tmp_path), _state(0)
    # Iteration 1: "done" cites a REVERT, and a future iteration; "killed" cites what exists.
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-x.do", "status": "done", "why": "it 1", '
        '"evidence": {"iterations": [1, 5]}}\n'
        'DIRECTION: {"id": "m-x.probe", "status": "killed", "why": "the floor", '
        '"evidence": {"ledger": ["f-floor", "f-nope"], "artifacts": ["iter_1/t.json"]}}',
        1,
    )
    s.lessons.append(_lesson(1, "REVERT", "m-x.do — tried"))
    s.iteration = 1
    assert d.advance(c, s, tmp_path) is None
    doc, _ = d.load(tmp_path)
    errors = " ".join(e.get("error", "") for e in doc["events"])
    assert "iteration 5 is after this one (1)" in errors and "done needs a KEEP" in errors
    assert "not in the session's ledger: f-nope" in errors
    assert all(x["status"] == "open" for x in doc["directions"]) and doc["pending_closes"] == []
    # Iteration 2 KEEPs and cites the item; both close, and the lane with them: no update round.
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-x.do", "status": "done", "why": "it 2 KEEP", '
        '"evidence": {"iterations": [2]}}\n'
        'DIRECTION: {"id": "m-x.probe", "status": "killed", "why": "the floor", '
        '"evidence": {"ledger": ["f-floor"]}}',
        2,
    )
    s.lessons.append({**_lesson(2, "KEEP", "m-x.do — fused"), "wall_s": 1800})
    s.iteration = 2
    assert d.advance(c, s, tmp_path) == "stop"
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "closed" and not (tmp_path / d.STOP_FILE).exists()
    assert (tmp_path / "STOP").read_text().startswith("lane-closed: every item of m-x has its verdict")
    rec = json.loads((tmp_path / d.LANE_FILE).read_text())
    assert rec["counts"] == {"done": 1, "killed": 1} and rec["keeps"] == [2]
    assert {i["id"]: i["wall_s"] for i in rec["items"]} == {"m-x.do": 1800, "m-x.probe": 0.0}


# ── in the program ────────────────────────────────────────────────────────────


def _dossier_campaign(tmp_path: Path) -> Path:
    config_path = _make_campaign(tmp_path)
    pack_yaml = tmp_path / "packs" / "test-pack" / "pack.yaml"
    pack = yaml.safe_load(pack_yaml.read_text())
    pack["skills"] = ["dossier-v1"]
    pack_yaml.write_text(yaml.dump(pack))
    return config_path


def test_begin_asks_for_the_map_and_stops_on_a_guard(tmp_path, capsys):
    """cmd_begin, as run_iteration calls it: the map is advanced before the program renders."""
    from argparse import Namespace

    from arbor.cli.iterate import cmd_begin

    config_path = _dossier_campaign(tmp_path)
    root = tmp_path / "sessions"
    root.mkdir()
    CampaignState(baseline=100.0, best_metric=100.0, iteration=0).save(root / "session.json")
    ns = Namespace(config=str(config_path), session_dir=str(root), iter=1, branch_id=None, tier=None, hypothesis=None)
    assert cmd_begin(ns) == 0
    assert "DIRECTIONS MISSING" in capsys.readouterr().out
    assert d.load(root)[0]["phase"] == "bootstrap"
    # An update round that has used up its iterations: the begin stops the campaign.
    d.save(
        root,
        {
            **d.new_doc(),
            "phase": "updating",
            "phase_iters": 8,
            "map_round": 1,
            "directions": [{"id": "m-a", "kind": "increment", "status": "done", "why": "x"}],
        },
    )
    assert cmd_begin(ns) == 0
    assert "## " not in capsys.readouterr().out  # no program rendered
    assert (root / "STOP").read_text().startswith("map-stop:")
    saved = CampaignState.load(root / "session.json")
    assert saved.lessons[-1]["decision"] == "MAP_ROUND" and saved.lessons[-1]["phase"] == "stop"


def test_the_program_carries_the_map_and_waives_the_drought(tmp_path):
    config_path = _dossier_campaign(tmp_path)
    campaign = load_campaign(config_path, tmp_path)
    root = Path(campaign.session_root)
    root.mkdir(parents=True)
    state = CampaignState(baseline=100.0, best_metric=105.0, tier="kernel", barren_streak=20, iteration=3)
    d.save(
        root,
        {
            **d.new_doc(),
            "phase": "updating",
            "phase_iters": 1,
            "map_round": 1,
            "rounds": [{"round": 1, "started": 1, "ended": 3, "iterations": 3, "keeps": 1, "closed": {"done": 1}}],
            "directions": [{"id": "m-a", "kind": "increment", "status": "done", "why": "it 2"}],
        },
    )
    program = render_program(campaign, state, tmp_path)
    assert "MAP EXHAUSTED" in program and "LEARN budget — waived for the map round" in program
    assert "THE FRAME IS SUSPECT" not in program and "No booked advance" not in program
    doc, _ = d.load(root)
    d.save(
        root,
        {
            **doc,
            "phase": "active",
            "directions": [
                {"id": "m-a", "kind": "increment", "title": "A", "status": "open", "worked": [], "keeps": []}
            ],
        },
    )
    program = render_program(campaign, CampaignState(baseline=100.0, best_metric=105.0, iteration=3), tmp_path)
    assert "## The map — round 1: 0 of 1 directions closed" in program
    assert json.loads((root / d.FILE).read_text())["phase"] == "active"  # rendering never writes


def test_a_hand_edited_map_is_put_back_and_the_agent_told(tmp_path):
    """An agent's rejected list written into directions.json by hand."""
    c, s = _campaign(tmp_path), _state(0)
    _to_update_round(tmp_path, c, s)
    d.apply_output(d.Run(c, s, tmp_path), REWRITES_ONLY, 4)
    s.iteration = 4
    d.advance(c, s, tmp_path)  # fresh
    # A rejected list, then the agent writes its own map into the file.
    d.apply_output(
        d.Run(c, s, tmp_path), 'DIRECTIONS: [{"id": "m-x", "kind": "rewrite", "title": "X", "status": "plan"}]', 5
    )
    p = tmp_path / d.FILE
    hand = json.loads(p.read_text())
    hand["directions"] = [{"id": "m-mine", "kind": "rewrite", "title": "mine", "status": "open"}]
    p.write_text(json.dumps(hand))
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "fresh" and [x["id"] for x in doc["directions"]] != ["m-mine"]
    assert doc["hand_edit"] and "m-mine" not in p.read_text()  # the file is put back
    # The next program says so, and keeps the rejection shown after an iteration with no map.
    d.apply_output(d.Run(c, s, tmp_path), "DONE: read-only probe", 6)
    text = d.render(d.load(tmp_path)[0], s, c)
    assert "edited by hand, and the edit is undone" in text
    assert "no map accepted since" in text and "a closed direction says why" in text
    # An accepted map clears both.
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 7)
    s.iteration = 7
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and not doc["hand_edit"]
    text = d.render(doc, s, c)
    assert "edited by hand" not in text and "no map accepted since" not in text


def test_a_phase_that_wrote_no_map_in_time_resumes_itself(tmp_path):
    c, s = _campaign(tmp_path, policy={"map_fresh_max_iters": 2}), _state(0)
    _to_update_round(tmp_path, c, s)
    d.apply_output(d.Run(c, s, tmp_path), REWRITES_ONLY, 4)
    for it in (4, 5, 6):  # fresh at 4, then 5 and 6 without a map
        s.iteration = it
        result = d.advance(c, s, tmp_path)
    assert result == "stop" and "fresh start produced no valid map" in (tmp_path / "MAP_STOP.md").read_text()
    doc, _ = d.load(tmp_path)
    assert doc["stop"]["kind"] == "no_map" and doc["stop"]["phase"] == "fresh"
    # Whatever the file holds (an open direction here), the operator's resume is the fresh start again.
    doc["directions"].append({"id": "m-o", "kind": "rewrite", "title": "O", "status": "open"})
    d.save(tmp_path, doc)
    (tmp_path / "STOP").unlink()
    s.iteration = 7
    assert d.advance(c, s, tmp_path) is None
    doc, _ = d.load(tmp_path)
    assert (doc["phase"], doc["phase_iters"]) == ("fresh", 1) and [x["id"] for x in doc["history"]] == [
        "m-r2",
        "m-r3",
        "m-a",
    ]


def test_a_fresh_start_stop_resumes_fresh():
    """A campaign stopped before the stop carried its kind."""
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        c, s = _campaign(root), _state(66)
        d.save(
            root,
            {
                **d.new_doc(),
                "phase": "stopped",
                "map_round": 4,
                "round_started": 57,
                "history": [{"id": "m-skinny-gemm", "kind": "rewrite", "title": "S", "status": "plan", "why": "p"}],
                "stop": {"reason": "the fresh start produced no valid map in 10 iterations", "iteration": 66},
                "directions": [{"id": "m-attn-prefill-fmha", "kind": "rewrite", "title": "F", "status": "open"}],
            },
        )
        s.iteration = 67
        assert d.advance(c, s, root) is None
        doc, _ = d.load(root)
        assert doc["phase"] == "fresh" and doc["history"][0]["id"] == "m-skinny-gemm"


def test_a_pack_that_cannot_be_read_has_no_map_and_leaves_its_traceback_at_debug_level(caplog):
    """A broad catch here goes on as it always did (a broken pack is not this module's to report), and what it
    caught is a debug record with its traceback, for a host that turns debug logging on. Nothing is said without."""
    import logging

    with caplog.at_level(logging.DEBUG, logger="arbor.directions"):
        assert d.enabled(SimpleNamespace()) is False  # no pack at all: reading it raises

    records = [r for r in caplog.records if r.name == "arbor.directions"]
    assert [r.getMessage() for r in records] == ["whether the campaign has a map was not read from its pack"]
    assert records[0].levelno == logging.DEBUG and records[0].exc_info is not None
    assert issubclass(records[0].exc_info[0], AttributeError)
