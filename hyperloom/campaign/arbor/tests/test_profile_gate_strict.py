# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The profile gate, tightened: a set map that waits too long stops the campaign and says why, a map handed to a
fork is a set map, a stamp that does not record its stack cannot be matched, a lane records who answers for its
profile, and unmeasured directions rank below measured ones (arbor/profile_gate.py, arbor/directions/)."""

from __future__ import annotations

import json

import pytest

from arbor import directions as d
from arbor import profile_gate as g
from arbor import roles
from arbor.tests.test_directions import MAP3, _campaign, _state
from arbor.tests.test_profile_gate import _kept, _profile, _record, _served, _set_map


@pytest.fixture(autouse=True)
def _gate_on(monkeypatch):
    """The suite turns the gate off (conftest.py); here it is the subject."""
    monkeypatch.setattr(g, "ENFORCE", True)


# ── a set map that waits too long ─────────────────────────────────────────────


def test_a_first_map_that_waits_too_long_stops_the_campaign_and_says_why(tmp_path):
    c, s = _served(_campaign(tmp_path, policy={"map_profile_wait_iters": 2})), _state(0)
    _kept(tmp_path, "aaa")
    _set_map(c, s, tmp_path)
    results = []
    for it in (1, 2, 3):
        s.iteration = it
        results.append(d.advance(c, s, tmp_path))
    assert results == [None, None, "stop"], "two held passes, then the stop: it does not run on without its map"
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "stopped" and doc["stop"]["kind"] == "no_map" and doc["stop"]["phase"] == "bootstrap"
    assert "waited 2 iterations for a profile of what is served" in doc["stop"]["reason"]
    assert "profile_before_map" in doc["stop"]["reason"], "the reason names the way out, too"
    assert "profile" in (tmp_path / "STOP").read_text()

    (tmp_path / "STOP").unlink()  # a person removes the stop: the wait starts again
    s.iteration = 4
    assert d.advance(c, s, tmp_path) is None
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "bootstrap" and doc["pending"] and doc["profile_gate"]["passes"] == 1

    _profile(tmp_path)
    _record(c, tmp_path)
    s.iteration = 5
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and doc["profile_gate"] == {"profile": "p1"}


def test_a_campaign_with_no_set_map_never_stops_for_a_profile(tmp_path):
    c, s = _served(_campaign(tmp_path, policy={"map_profile_wait_iters": 1})), _state(0)
    for it in range(8):
        s.iteration = it
        assert d.advance(c, s, tmp_path) is None
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "unmapped" and not doc.get("profile_gate")


def test_an_update_round_whose_map_waits_says_so_when_its_iterations_run_out(tmp_path):
    c = _served(_campaign(tmp_path, policy={"map_update_max_iters": 2, "map_profile_wait_iters": 9}))
    s = _state(0)
    _kept(tmp_path, "aaa")
    d.save(
        tmp_path,
        {
            **d.new_doc(),
            "phase": "updating",
            "map_round": 1,
            "directions": [{"id": "m-a", "kind": "increment", "status": "done"}],
        },
    )
    assert d.advance(c, s, tmp_path) is None
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 1)  # the round's map is set; no profile of the kept tree
    results = []
    for it in (1, 2):
        s.iteration = it
        results.append(d.advance(c, s, tmp_path))
    assert results == [None, "stop"]
    doc, _ = d.load(tmp_path)
    reason = doc["stop"]["reason"]
    assert "set a map that waited for a profile" in reason and "produced no valid map" not in reason
    assert doc["stop"]["kind"] == "no_map" and doc["pending"], "the map is still set: it starts once a profile counts"


# ── a map handed in, and a lane ───────────────────────────────────────────────


def _active(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _profile(tmp_path)
    _record(c, tmp_path)
    _set_map(c, s, tmp_path)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and doc["map_round"] == 1
    return c, s


def test_a_map_handed_to_a_fork_waits_for_a_profile_of_what_the_fork_serves(tmp_path):
    c, s = _active(tmp_path)
    _kept(tmp_path, "bbb", iteration=3, verdict="KEEP")  # the fork serves another tree than the profile measured

    assert d.hand_in(tmp_path, "fork --directions m.json", 3) is True
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "unmapped" and doc["directions"] == [] and "profile_gate" not in doc
    assert doc["pending"]["from"] == "handed-in" and [e["id"] for e in doc["pending"]["directions"]] == [
        "m-a",
        "m-b",
        "m-r",
    ]

    s.iteration = 4
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["pending"] and "waits for a profile" in doc["profile_gate"]["held"]

    _profile(tmp_path, "p2")
    _record(c, tmp_path, "p2")
    s.iteration = 5
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and doc["map_round"] == 2 and doc["profile_gate"] == {"profile": "p2"}
    assert [x["id"] for x in doc["directions"]] == ["m-a", "m-b", "m-r"] and doc["map_from"] == "handed-in"


def test_a_handed_in_map_starts_at_once_where_the_fork_serves_what_was_profiled(tmp_path):
    c, s = _active(tmp_path)
    assert d.hand_in(tmp_path, "fork --directions m.json", 1) is True
    s.iteration = 2
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and doc["profile_gate"] == {"profile": "p1"}


def test_what_hand_in_leaves_alone(tmp_path, monkeypatch):
    c, s = _active(tmp_path)
    monkeypatch.setattr(g, "ENFORCE", False)
    assert d.hand_in(tmp_path, "fork --directions m.json", 1) is False, "the suite's switch"
    monkeypatch.setattr(g, "ENFORCE", True)
    lane = tmp_path / "lane"
    lane.mkdir()
    d.seed_lane(lane, [{"id": "m-a", "kind": "increment", "title": "A"}], {"kind": "host-plan"})
    assert d.hand_in(lane, "fork --directions m.json", 1) is False, "a lane's gate is its maker's"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert d.hand_in(empty, "fork --directions m.json", 1) is False, "no map"


def test_a_lane_records_who_answers_for_its_map_s_profile(tmp_path):
    entry = [{"id": "m-a", "kind": "increment", "title": "A"}]
    for kind, word in (("host-plan", "host"), ("work-order", "master")):
        root = tmp_path / kind
        root.mkdir()
        doc = d.seed_lane(root, entry, {"kind": kind})
        assert word in doc["profile_gate"]["lane"]
        saved, _ = d.load(root)
        assert saved["profile_gate"] == doc["profile_gate"] and saved["phase"] == "active"
    by_hand = g.lane_note("seeded")["lane"]
    assert "seeded by hand" in by_hand and "no profile was checked" in by_hand
    assert "map step" in g.lane_note("parallel")["lane"]
    assert g.lane_note("something else") == g.lane_note("seeded"), "a maker Arbor does not know answers for nothing"


# ── what a stamp records ──────────────────────────────────────────────────────


def test_a_stamp_that_does_not_record_the_image_or_the_tree_cannot_be_matched():
    now = {
        "launch": "L",
        "heads": {"workspace": "aaa", "trees": {}},
        "scope": {"image": "sha256:1", "concurrency": 32, "isl": 1000, "osl": 200, "tp": 4},
    }

    def stamp(**scope):
        return {"launch": "L", "heads": {"workspace": "aaa", "trees": {}}, "scope": dict(now["scope"], **scope)}

    assert g.difference(stamp(), now) is None and g.matches(stamp(), now)
    assert g.difference(stamp(image=None), now) == ("unknown", "the image it measured")
    assert g.difference(dict(stamp(), heads=None), now) == ("unknown", "the tree it measured")
    assert g.difference(stamp(isl=None, osl=None), now) is None, "the lengths a bench refines later"
    assert g.difference(stamp(image="sha256:2"), now) == ("other", "another image")
    assert g.difference(stamp(tp=8), now) == ("other", "another tp")
    assert g.difference(dict(stamp(), launch="M"), now) == ("other", "another launch")
    assert g.difference(stamp(), dict(now, heads=None)) is None, "no kept point yet compares nothing"
    assert g.difference(stamp(), dict(now, scope=dict(now["scope"], image=None))) is None, (
        "an image docker cannot read now is unknown, not different"
    )


def test_the_gate_reads_the_image_before_a_bench_and_says_what_a_stamp_lacks(tmp_path, monkeypatch):
    c, s = _served(_campaign(tmp_path)), _state(0)
    c.config["docker_container"] = "srv"
    _kept(tmp_path, "aaa")
    monkeypatch.setattr("arbor.measure.scope.image_of", lambda config, runner=None: None)
    _profile(tmp_path)
    doc = _record(c, tmp_path)  # recorded where docker did not reach the container
    assert doc["scope"]["image"] is None and "does not record the image" in g.unrecorded(doc, c.config)

    monkeypatch.setattr("arbor.measure.scope.image_of", lambda config, runner=None: "sha256:abc")
    _set_map(c, s, tmp_path)
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["pending"] and "does not record the image it measured" in doc["profile_gate"]["held"]

    _profile(tmp_path, "p2")
    doc2 = _record(c, tmp_path, "p2")
    assert doc2["scope"]["image"] == "sha256:abc" and g.unrecorded(doc2, c.config) is None
    s.iteration = 2
    d.advance(c, s, tmp_path)
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "active" and doc["profile_gate"] == {"profile": "p2"}


def test_a_later_record_never_moves_a_stamp_to_what_is_served_now(tmp_path):
    c, s = _served(_campaign(tmp_path)), _state(0)
    _kept(tmp_path, "aaa")
    _profile(tmp_path)
    assert _record(c, tmp_path)["heads"]["workspace"] == "aaa"
    _kept(tmp_path, "bbb", iteration=3, verdict="KEEP")
    again = _record(c, tmp_path)  # the same capture, recorded again after a KEEP
    assert again["heads"]["workspace"] == "aaa", "an old capture does not pass for the newer tree"
    assert not g.matches(again, g.served(c, s, tmp_path))


def test_a_campaign_without_a_workspace_has_no_candidate_tree(tmp_path):
    c = _served(_campaign(tmp_path))
    _kept(tmp_path, "aaa")
    _profile(tmp_path)
    doc = _record(c, tmp_path)
    assert doc["candidate"] is False and doc["tree"] is False and g.content_problem(doc) is None
    c.config["workspace_root"] = str(tmp_path / "nowhere")  # git cannot reach it: unknown, so it does not count
    doc = _record(c, tmp_path, "p2")
    assert doc["candidate"] is None and doc["tree"] is True
    assert "cannot be told whether the tree" in g.content_problem(doc)


# ── unmeasured directions rank below measured ones ────────────────────────────


def test_unmeasured_directions_are_dealt_and_split_after_measured_ones():
    dirs = [
        {"id": "m-a", "kind": "increment", "title": "a", "rank": 1, "measured": False},
        {"id": "m-b", "kind": "increment", "title": "b", "rank": 2},
        {"id": "m-c", "kind": "increment", "title": "c", "rank": 3},
    ]
    assert d.unmeasured(dirs[0]) and not d.unmeasured(dirs[1]) and not d.unmeasured({"measured": True})

    shares = d.split(dirs, 2)
    assert [[x["id"] for x in share] for share in shares] == [["m-a", "m-b"], ["m-c"]], (
        "the measured b and c lead a share each; the unmeasured a follows"
    )
    measured = [dict(x, measured=True) for x in dirs]
    assert [[x["id"] for x in share] for share in d.split(measured, 2)] == [["m-a", "m-c"], ["m-b"]], "by rank alone"

    order = {
        "schema": roles.ORDER_SCHEMA,
        "id": "master1",
        "start_iteration": 3,
        "round": 1,
        "session": "/s",
        "campaign": {"config": "/c.json"},
        "map": {"directions": dirs, "open": [x["id"] for x in dirs]},
    }
    first = roles.deal(order)["map"]["open"]
    assert first[0] == "m-b", "the best-ranked measured direction is dealt first"
    order["map"]["directions"] = measured
    assert roles.deal(order)["map"]["open"][0] == "m-a"


def test_a_share_carries_measured(tmp_path):
    dirs = [
        {"id": "m-a", "kind": "increment", "title": "a", "rank": 1, "measured": False},
        {"id": "m-b", "kind": "increment", "title": "b", "rank": 2},
    ]
    (share,) = d.split(dirs, 1)
    assert json.dumps(share).count('"measured": false') == 1
