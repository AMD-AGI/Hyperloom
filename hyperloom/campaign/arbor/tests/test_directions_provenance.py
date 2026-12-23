# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for a direction's provenance across map rounds (arbor.directions).

Each round's map builds its directions anew, so ``added_at`` is that round's. Where the campaign first had a direction
stays in ``first_added_at`` and ``first_round``, carried by id, and each round's record keeps its directions as the
round left them.
"""

from __future__ import annotations

import pytest

from arbor import directions as d
from arbor.tests.test_directions import MAP3, REWRITES_ONLY, _campaign, _lesson, _state, _to_update_round

FIRST_KEYS = ("first_added_at", "first_round")

# Round 2's map: m-a and m-n carried from round 1, m-new first seen here.
MAP_ROUND_2 = (
    'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A again", "rank": 1}, '
    '{"id": "m-n", "kind": "increment", "title": "N", "rank": 2}, '
    '{"id": "m-new", "kind": "increment", "title": "New", "rank": 3}]'
)


def _two_rounds(root) -> dict:
    """Round 1 (set at iteration 1; m-n added inside it at 3; all closed at 5), then round 2's map, set at 6."""
    c, s = _campaign(root), _state(0)
    d.advance(c, s, root)
    d.apply_output(d.Run(c, s, root), MAP3, 1)
    s.iteration = 1
    d.advance(c, s, root)
    s.lessons += [_lesson(2, "KEEP", "m-a — fused x")]
    d.apply_output(d.Run(c, s, root), 'DIRECTION: {"id": "m-n", "kind": "increment", "title": "N"}', 3)
    d.apply_output(
        d.Run(c, s, root),
        'DIRECTION: {"id": "m-a", "status": "done", "why": "it 2 KEEP", '
        '"evidence": {"iterations": [2]}}\n'
        'DIRECTION: {"id": "m-b", "status": "killed", "why": "it 3"}\n'
        'DIRECTION: {"id": "m-n", "status": "below_floor", "why": "it 4"}\n'
        'DIRECTION: {"id": "m-r", "status": "plan", "why": "reports/11.u1-plan-r.md"}',
        5,
    )
    s.iteration = 5
    d.advance(c, s, root)
    assert d.load(root)[0]["phase"] == "updating"
    d.apply_output(d.Run(c, s, root), MAP_ROUND_2, 6)
    s.iteration = 6
    d.advance(c, s, root)
    doc, _ = d.load(root)
    assert doc["map_round"] == 2 and doc["phase"] == "active"
    return doc


@pytest.mark.parametrize("key", FIRST_KEYS)
def test_an_update_round_carries_where_a_direction_was_first_seen(tmp_path, key):
    doc = _two_rounds(tmp_path)
    by = {x["id"]: x for x in doc["directions"]}
    # added_at stays the round's own: the iteration that set this map.
    assert [by[i]["added_at"] for i in ("m-a", "m-n", "m-new")] == [6, 6, 6]
    want = {
        "m-a": {"first_added_at": 1, "first_round": 1},  # on round 1's map
        "m-n": {"first_added_at": 3, "first_round": 1},  # added inside round 1
        "m-new": {"first_added_at": 6, "first_round": 2},
    }  # new in round 2
    assert {i: by[i].get(key) for i in want} == {i: want[i][key] for i in want}


@pytest.mark.parametrize("key", ("kind", "title", "why", "evidence", "added_at", "closed_at"))
def test_a_rounds_record_keeps_its_directions_as_the_round_left_them(tmp_path, key):
    doc = _two_rounds(tmp_path)
    record = {x["id"]: x for x in doc["rounds"][0]["directions"]}
    assert set(record) == {"m-a", "m-b", "m-r", "m-n"}
    want = {
        "kind": {"m-a": "increment", "m-r": "rewrite", "m-n": "increment"},
        "title": {"m-a": "A", "m-r": "R", "m-n": "N"},
        "why": {"m-a": "it 2 KEEP", "m-r": "reports/11.u1-plan-r.md", "m-n": "it 4"},
        "evidence": {"m-a": {"iterations": [2]}, "m-r": None, "m-n": None},
        "added_at": {"m-a": 1, "m-r": 1, "m-n": 3},
        "closed_at": {"m-a": 5, "m-r": 5, "m-n": 5},
    }[key]
    assert all(key in x for x in record.values())
    assert {i: record[i][key] for i in want} == want
    # What the record kept before is still there.
    assert record["m-a"]["status"] == "done" and "wall_s" in record["m-a"]


@pytest.mark.parametrize("key", FIRST_KEYS)
def test_a_fresh_start_carries_it_from_the_map_and_from_the_history(tmp_path, key):
    c, s = _campaign(tmp_path), _state(0)
    _to_update_round(tmp_path, c, s)  # round 1: MAP3 set at 1, closed at 3
    d.apply_output(d.Run(c, s, tmp_path), REWRITES_ONLY, 4)  # round 2's map has no open increment: a fresh start
    s.iteration = 4
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "fresh"
    hist = {x["id"]: x for x in doc["history"]}
    assert {i: hist[i].get(key) for i in ("m-a", "m-r2")} == {
        "m-a": {"first_added_at": 1, "first_round": 1}[key],
        "m-r2": {"first_added_at": 4, "first_round": 2}[key],
    }
    # The fresh map keeps m-a and leaves both rewrites out: only the history holds those two now.
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTIONS: [{"id": "m-a", "kind": "increment", "title": "A", "status": "killed", '
        '"why": "x"}, {"id": "m-fresh", "kind": "increment", "title": "F", '
        '"status": "killed", "why": "a control"}]',
        5,
    )
    s.iteration = 5
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert (doc["phase"], doc["map_round"], doc["rewrite"]) == ("active", 3, "m-r3")
    d.apply_output(d.Run(c, s, tmp_path), 'DIRECTION: {"id": "m-r2", "kind": "rewrite", "title": "R2, again"}', 6)
    doc, _ = d.load(tmp_path)
    by = {x["id"]: x for x in doc["directions"]}
    want = {
        "m-a": {"first_added_at": 1, "first_round": 1},  # from the map the fresh one replaced
        "m-fresh": {"first_added_at": 5, "first_round": 3},  # new in the fresh map
        "m-r3": {"first_added_at": 4, "first_round": 2},  # the rewrite put back from the history
        "m-r2": {"first_added_at": 4, "first_round": 2},
    }  # added inside the round, known to the history
    assert {i: by[i].get(key) for i in want} == {i: want[i][key] for i in want}
    assert by["m-a"]["added_at"] == 5 and by["m-r2"]["added_at"] == 6


@pytest.mark.parametrize("key", FIRST_KEYS)
def test_a_map_written_before_these_keys_counts_from_what_it_holds(tmp_path, key):
    c, s = _campaign(tmp_path), _state(8)
    d.save(
        tmp_path,
        {
            **d.new_doc(),
            "phase": "updating",
            "map_round": 3,
            "round_started": 5,
            "directions": [
                {
                    "id": "m-a",
                    "kind": "increment",
                    "title": "A",
                    "status": "done",
                    "why": "it 6",
                    "added_at": 4,
                    "closed_at": 6,
                }
            ],
        },
    )
    d.apply_output(d.Run(c, s, tmp_path), MAP_ROUND_2, 9)
    s.iteration = 9
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    by = {x["id"]: x for x in doc["directions"]}
    assert doc["map_round"] == 4
    assert (by["m-a"].get(key), by["m-new"].get(key)) == {"first_added_at": (4, 9), "first_round": (3, 4)}[key]


@pytest.mark.parametrize("key", FIRST_KEYS)
def test_a_lane_and_a_handed_in_map_set_them_too(tmp_path, key, monkeypatch):
    lane = tmp_path / "lane"
    lane.mkdir()
    doc = d.seed_lane(lane, [{"id": "m-a", "kind": "increment", "title": "A"}], {"kind": "host-plan"})
    assert doc["directions"][0].get(key) == 1
    assert d.deal_into_lane(lane, doc, [{"id": "m-b", "kind": "increment", "title": "B"}], 7) == ["m-b"]
    assert d.load(lane)[0]["directions"][1].get(key) == {"first_added_at": 7, "first_round": 1}[key]
    # A map handed to a session waits as a set map with its directions emptied: its entries carry theirs.
    from arbor import profile_gate

    monkeypatch.setattr(profile_gate, "ENFORCE", True)
    monkeypatch.setattr(profile_gate, "started_without_profile", lambda doc: False)
    monkeypatch.setattr(d, "_profile_held", lambda *a, **k: None)
    root = tmp_path / "fork"
    root.mkdir()
    _two_rounds(root)
    assert d.hand_in(root, "fork --directions m.json", 7) is True
    c, s = _campaign(root), _state(7)
    d.advance(c, s, root)
    doc, _ = d.load(root)
    by = {x["id"]: x for x in doc["directions"]}
    assert doc["map_round"] == 3 and doc["map_from"] == "handed-in" and by["m-n"]["added_at"] == 7
    assert (by["m-a"].get(key), by["m-n"].get(key), by["m-new"].get(key)) == {
        "first_added_at": (1, 3, 6),
        "first_round": (1, 1, 2),
    }[key]


def _round_three_s_map(tmp_path, monkeypatch, *more: dict, **first) -> None:
    """Round 3's map as a file, started at iteration 5, where the profile gate is on and holds nothing: its open
    increment ``m-a``, added at 4, with ``first`` after its other keys (the two keys, or none), then ``more``."""
    from arbor import profile_gate

    monkeypatch.setattr(profile_gate, "ENFORCE", True)
    monkeypatch.setattr(profile_gate, "started_without_profile", lambda doc: False)
    monkeypatch.setattr(d, "_profile_held", lambda *a, **k: None)
    d.save(
        tmp_path,
        {
            **d.new_doc(),
            "phase": "active",
            "map_round": 3,
            "round_started": 5,
            "directions": [
                {
                    "id": "m-a",
                    "kind": "increment",
                    "title": "A",
                    "status": "open",
                    "why": "",
                    "added_at": 4,
                    "closed_at": None,
                    **first,
                },
                *more,
            ],
        },
    )


@pytest.mark.parametrize("key", FIRST_KEYS)
def test_a_handed_in_map_written_before_these_keys_counts_from_what_it_holds(tmp_path, key, monkeypatch):
    _round_three_s_map(tmp_path, monkeypatch)
    assert d.hand_in(tmp_path, "fork", 9) is True
    c, s = _campaign(tmp_path), _state(9)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["map_from"] == "handed-in" and doc["directions"][0]["added_at"] == 9
    # As the same map gives through an update round: its own added_at, and the round it was the map of.
    assert doc["directions"][0].get(key) == {"first_added_at": 4, "first_round": 3}[key]


def _old_added_again(tmp_path, old: dict) -> tuple:
    """Round 4's map as a file (started at 7, where ``m-a`` was first seen) with ``old`` in its history, then the
    agent's DIRECTION at iteration 9 that adds ``m-old`` again: (campaign, state, the map as the file gives it)."""
    c, s = _campaign(tmp_path), _state(8)
    d.save(
        tmp_path,
        {
            **d.new_doc(),
            "phase": "active",
            "map_round": 4,
            "round_started": 7,
            "history": [old],
            "directions": [
                {
                    "id": "m-a",
                    "kind": "increment",
                    "title": "A",
                    "status": "open",
                    "why": "",
                    "added_at": 7,
                    "closed_at": None,
                    "first_added_at": 7,
                    "first_round": 4,
                }
            ],
        },
    )
    d.apply_output(d.Run(c, s, tmp_path), 'DIRECTION: {"id": "m-old", "kind": "increment", "title": "Old, again"}', 9)
    return c, s, d.load(tmp_path)[0]


def test_a_history_written_before_these_keys_leaves_the_round_unknown(tmp_path):
    old = {
        "id": "m-old",
        "kind": "increment",
        "title": "Old",
        "status": "killed",
        "why": "it 2",
        "added_at": 2,
        "closed_at": 3,
    }
    _c, _s, doc = _old_added_again(tmp_path, old)
    got = {x["id"]: x for x in doc["directions"]}["m-old"]
    # The history does not say which round an entry is from: its added_at is kept, the round is not guessed.
    assert (got["added_at"], got["first_added_at"], got["first_round"]) == (9, 2, None)


def _first(doc: dict, did: str) -> tuple:
    x = {x["id"]: x for x in doc["directions"]}[did]
    return tuple(x[k] for k in FIRST_KEYS)  # the keys are there: a KeyError is a failure


def test_a_first_written_as_not_known_stays_not_known(tmp_path):
    """An entry that carries the two keys, both None, is not one written before them: nothing is derived for it."""
    # A history entry written before the keys, and with no added_at: the file knows nothing of where it was first.
    old = {"id": "m-old", "kind": "increment", "title": "Old", "status": "killed", "why": "it 2"}
    c, s, doc = _old_added_again(tmp_path, old)
    assert _first(doc, "m-old") == (None, None) and doc["directions"][1]["added_at"] == 9
    # A later map round: m-old is on the map it replaces, whose round and added_at are not where it was first seen.
    d.save(tmp_path, {**doc, "phase": "updating"})
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTIONS: [{"id": "m-old", "kind": "increment", "title": "Old", "rank": 1}, '
        '{"id": "m-a", "kind": "increment", "title": "A", "rank": 2}]',
        10,
    )
    s.iteration = 10
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert (doc["map_round"], doc["phase"]) == (5, "active")
    assert _first(doc, "m-old") == (None, None) and _first(doc, "m-a") == (7, 4)
    # A fresh start: round 6's map, with no open increment, is kept as the history, and the fresh map leaves m-old out.
    d.save(tmp_path, {**doc, "phase": "updating"})
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTIONS: [{"id": "m-r3", "kind": "rewrite", "title": "R3", "rank": 1, '
        '"status": "plan", "why": "reports/11.u2-plan-r3.md"}, {"id": "m-old", '
        '"kind": "increment", "title": "Old", "status": "killed", "why": "x"}]',
        11,
    )
    s.iteration = 11
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "fresh"
    hist = {x["id"]: x for x in doc["history"]}["m-old"]
    assert (hist["added_at"], hist["first_added_at"], hist["first_round"]) == (11, None, None)
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTIONS: [{"id": "m-fresh", "kind": "increment", "title": "F", "status": "killed", "why": "a control"}]',
        12,
    )
    s.iteration = 12
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert (doc["phase"], doc["map_round"], doc["rewrite"]) == ("active", 7, "m-r3")
    assert "m-old" not in {x["id"] for x in doc["directions"]}
    # Added inside the round, known to the history only: the history's added_at (round 6's) is not its first.
    d.apply_output(d.Run(c, s, tmp_path), 'DIRECTION: {"id": "m-old", "kind": "increment", "title": "Old, again"}', 13)
    doc, _ = d.load(tmp_path)
    assert _first(doc, "m-old") == (None, None) and _first(doc, "m-r3") == (11, 6)


def test_a_handed_in_map_keeps_a_first_that_is_not_known(tmp_path, monkeypatch):
    # m-rw as a rewrite put back from a history written before the keys leaves it: no added_at, the first not known.
    _round_three_s_map(
        tmp_path,
        monkeypatch,
        {
            "id": "m-rw",
            "kind": "rewrite",
            "title": "RW",
            "status": "plan",
            "why": "plan.md",
            "added_at": None,
            "closed_at": None,
            "first_added_at": None,
            "first_round": None,
        },
        first_added_at=None,
        first_round=None,
    )
    assert d.hand_in(tmp_path, "fork", 9) is True
    pend = d.load(tmp_path)[0]["pending"]["directions"]
    assert [tuple(x[k] for k in FIRST_KEYS) for x in pend] == [(None, None), (None, None)]
    c, s = _campaign(tmp_path), _state(9)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["map_from"] == "handed-in" and doc["map_round"] == 4
    assert _first(doc, "m-a") == (None, None) and _first(doc, "m-rw") == (None, None)


def test_a_set_map_entry_with_one_key_only_keeps_it(tmp_path, monkeypatch):
    """No writer leaves one key without the other; a hand edit that does is still an entry that has the keys."""
    _round_three_s_map(tmp_path, monkeypatch, first_added_at=2, first_round=1)
    assert d.hand_in(tmp_path, "fork", 9) is True
    doc, _ = d.load(tmp_path)
    del doc["pending"]["directions"][0]["first_round"]  # the hand edit
    d.save(tmp_path, doc)
    d.advance(_campaign(tmp_path), _state(9), tmp_path)
    doc, _ = d.load(tmp_path)
    # Its own first_added_at, the round not known: not counted as new in the round that starts (9, 4).
    assert doc["map_round"] == 4 and _first(doc, "m-a") == (2, None)


def test_a_rewrite_put_back_from_the_history_keeps_what_the_history_says():
    put_back = {"id": "m-rw", "kind": "rewrite", "title": "RW", "status": "plan", "added_at": None}
    doc = {"map_round": 6, "directions": [], "history": [dict(put_back)]}  # written before the keys
    assert tuple(d._next_rewrite(doc)[k] for k in FIRST_KEYS) == (None, None)
    doc = {"map_round": 7, "directions": [], "history": [{**doc["directions"][0], "added_at": 30}]}
    assert tuple(d._next_rewrite(doc)[k] for k in FIRST_KEYS) == (None, None)  # not 30: that round was not its first


@pytest.mark.parametrize(
    "entry, known_round, want",
    [
        # Written before the keys (neither is in the entry): counted from what the file holds.
        ({"added_at": 4}, 3, (4, 3)),
        ({"added_at": 4}, None, (4, None)),  # in the history: the round is not known
        ({}, 3, (None, 3)),
        # The keys are there: the entry's own, None (a JSON null) being "not known" and not a missing key.
        ({"added_at": 4, "first_added_at": None, "first_round": None}, 3, (None, None)),
        ({"added_at": 4, "first_added_at": 2, "first_round": None}, 3, (2, None)),
        ({"added_at": 4, "first_added_at": 2, "first_round": 1}, 3, (2, 1)),
        # One key only, which no writer leaves (a hand edit): the other reads as not known.
        ({"added_at": 4, "first_round": 2}, 3, (None, 2)),
        ({"added_at": 4, "first_added_at": 2}, 3, (2, None)),
    ],
)
def test_an_entry_predates_the_keys_when_it_has_neither(tmp_path, entry, known_round, want):
    d.save(tmp_path, {**d.new_doc(), "directions": [{"id": "m-x", **entry}]})  # as the file gives it back
    held = d.load(tmp_path)[0]["directions"]
    got = d.first_seen("m-x", 9, 5, held, known_round=known_round)
    assert tuple(got[k] for k in FIRST_KEYS) == want
    assert d.first_seen("m-y", 9, 5, held, known_round=known_round) == {"first_added_at": 9, "first_round": 5}
