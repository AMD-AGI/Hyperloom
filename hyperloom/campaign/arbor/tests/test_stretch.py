# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A kernel stretch (arbor/stretch/): a campaign carries out a planned rewrite's stages, a few iterations at a
time, by swapping its session's map for a lane and back."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

from arbor import directions as d
from arbor import stages, stretch
from arbor.state import CampaignState
from arbor.tests.test_stages import PLAN, _artifact, _row, _stage


def _entry(did, kind="increment", status="open", **more):
    return {
        "id": did,
        "kind": kind,
        "title": did,
        "rank": 1,
        "status": status,
        "why": "",
        "added_at": 1,
        "closed_at": None if status == "open" else 1,
        "worked": [],
        "keeps": [],
        "flagged": False,
        **more,
    }


def _world(tmp_path, mode="turns", increments=("m-a",), **policy):
    """A campaign whose map is active: its increments, and a rewrite closed ``plan`` with its plan in the dossier."""
    root, dossier = tmp_path / "session", tmp_path / "dossier"
    root.mkdir()
    dossier.mkdir()
    (dossier / "11.u1-plan-x.md").write_text(PLAN)
    pack = SimpleNamespace(
        skills=["dossier-v1"], opt_out_skills=None, workload={"kind": "serving"}, policy={}, name="t"
    )
    campaign = SimpleNamespace(
        pack=pack,
        session_root=root,
        identity="t",
        config={"policy": {"kernel_lane": mode, **policy}, "dossier": str(dossier)},
    )
    doc = d.new_doc()
    doc.update(
        phase="active",
        map_round=1,
        round_started=1,
        round_started_ts=time.time(),
        directions=[
            *[_entry(i) for i in increments],
            _entry("m-x", "rewrite", "plan", why="planned in 11.u1", plan="11.u1-plan-x.md", lane="kernel-plan"),
        ],
    )
    d.save(root, doc)
    state = CampaignState(iteration=1, baseline=100.0, best_metric=100.0)  # the root was measured: a bar
    state.lessons.append(_row(1, "REVERT", "WIN", "m-a — a flag"))
    return root, campaign, state


def _pass(world, it, item="m-x.s1", measured=None):
    """Iteration ``it`` of a stretch: the stage declared passed, booked as a LEARN, then the next advance."""
    root, c, s = world
    out = _stage(item, "pass", measured or {"region_us": 104.0, "gap_x_gate": 4.0}, [_artifact(root, it)])
    d.apply_output(d.Run(c, s, root), out, it)
    s.lessons.append(_row(it, "PROBE", "LEARN", f"{item} — measured"))
    s.iteration = it
    return d.advance(c, s, root)


def _increment(world, it):
    """Iteration ``it`` on the campaign's own map: an increment tried and reverted, then the next advance."""
    root, c, s = world
    s.lessons.append(_row(it, "REVERT", "WIN", "m-a — another flag"))
    s.iteration = it
    return d.advance(c, s, root)


def _map(root):
    return d.load(root)[0]


def _rewrite(root):
    return next(x for x in stretch.campaign_map(_map(root))["directions"] if x["id"] == "m-x")


def test_with_the_knob_off_a_planned_rewrite_waits_as_it_always_did(tmp_path):
    root, c, s = _world(tmp_path, mode="off")
    assert d.advance(c, s, root) is None
    assert not stretch.running(_map(root)) and _rewrite(root)["status"] == "plan"
    assert stretch.mode(SimpleNamespace(pack=None, config={"policy": {"kernel_lane": "always"}})) == "off"


def test_a_stretch_starts_in_the_round_the_plan_is_ready_and_the_campaign_s_map_is_parked(tmp_path):
    root, c, s = _world(tmp_path)
    assert d.advance(c, s, root) is None

    lane = _map(root)
    assert stretch.running(lane) and d.is_lane(lane) and lane["lane"]["kind"] == "kernel-plan"
    assert [x["id"] for x in lane["directions"]] == ["m-x.s1", "m-x.c.s2", "m-x.c.s3", "m-x.c.s4", "m-x.c.s5"]
    assert {x["tier"] for x in lane["directions"]} == {"kernel"} and lane["round_started"] == 2
    parked = lane["parked"]
    assert (parked["rewrite"], parked["started"], parked["limit"]) == ("m-x", 2, 4)
    assert [x["id"] for x in parked["map"]["directions"]] == ["m-a", "m-x"], "the campaign's map, whole"
    assert (root / stages.PLAN_COPY).read_text() == PLAN and set(stages.load(root)["items"]) == {
        x["id"] for x in lane["directions"]
    }
    assert not (root / d.LANE_FILE).exists() and not (root / "STOP").exists()
    assert d.current(c, s)["scope"] == "lane", "the prompt and the gates see a lane"
    from arbor import component

    assert component.map_counts(root) == {
        "open": 1,
        "pending": 0,
        "closed": 1,
        "exhausted": False,
        "round": 1,
        "phase": "active",
    }, "an exit record's map is the campaign's"


def test_a_stretch_runs_its_iterations_through_the_stage_gates_and_hands_the_map_back(tmp_path):
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=2)
    d.advance(c, s, root)
    s.null_streak, s.barren_streak, s.tier_iters, s.tier = 3, 5, 7, "config"
    lane = _map(root)
    lane["parked"]["counters"].update(null_streak=3, barren_streak=5, tier_iters=7)
    lane["parked"]["tier"] = "config"
    d.save(root, lane)

    assert _pass(world, 2) is None
    assert stretch.running(_map(root)) and _map(root)["directions"][0]["status"] == "done"
    s.null_streak, s.barren_streak, s.tier_iters, s.tier, s.invalid_streak = 4, 6, 8, "kernel", 1
    # A pass the numbers do not clear is a fail, as in any lane; the stretch's second iteration is its last.
    assert _pass(world, 3, "m-x.c.s2", {"correct": True, "snr_db": 12.0}) is None

    doc = _map(root)
    assert (
        not stretch.running(doc)
        and doc["scope"] == "campaign"
        and [x["id"] for x in doc["directions"]] == ["m-a", "m-x"]
    )
    rw = _rewrite(root)
    assert rw["status"] == "plan" and rw["lane_state"]["directions"]["m-x.s1"]["status"] == "done"
    assert rw["lane_state"]["directions"]["m-x.c.s2"]["status"] == "open" and rw["lane_state"]["stretches"] == 1
    assert [a["harness"] for a in rw["lane_state"]["stages"]["m-x.c.s2"]["attempts"]] == ["fail"]
    assert doc[stretch.RECORD] == {"last_end": 3, "count": 1}
    found = json.loads(stretch.found_path(root, "m-x").read_text())
    assert (found["status"], found["stretches"], found["last_stretch"]) == ("plan", 1, {"from": 2, "to": 3})
    assert [(i["id"], i["status"], len(i["attempts"])) for i in found["items"]][:2] == [
        ("m-x.s1", "done", 1),
        ("m-x.c.s2", "open", 1),
    ], "what the lane found stays, for the map's update to read"
    # Between two stretches the lane's map and its stage records are gone: `stages show` reads what it found.
    shown = stages.show(root)
    assert "between its stretches" in shown and "rewrite m-x (plan): 1 stretch(es)" in shown
    assert "it 3: pass -> fail" in shown and "no lane here" not in shown
    # A kept file a person has edited is read as far as it reads: what is not an object is passed over.
    odd = stretch.found_path(root, "m-odd")
    odd.write_text(
        json.dumps(
            {
                "rewrite": "m-odd",
                "status": "plan",
                "last_stretch": 3,
                "items": ["a note", {"id": "m-odd.s1", "attempts": ["x", {"iteration": 9}]}],
            }
        )
    )
    again = stages.show(root)
    assert "rewrite m-odd (plan)" in again and "it 9: verdict -> None" in again and "rewrite m-x (plan)" in again
    odd.unlink()
    assert not (root / stages.FILE).exists() and not (root / stages.PLAN_COPY).exists()
    assert not (root / d.LANE_FILE).exists() and not (root / "STOP").exists(), "it hands back; it does not close"
    assert (s.null_streak, s.barren_streak, s.tier_iters, s.tier) == (3, 5, 7, "config"), "the campaign's pace"
    assert s.invalid_streak == 1, "the unmeasured streak is the harness's, stretch or not"


def test_the_next_stretch_comes_after_the_campaign_s_turn_and_goes_on_from_the_first(tmp_path):
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=1, kernel_lane_every=2)
    d.advance(c, s, root)
    _pass(world, 2)  # one iteration: s1 done, and the stretch ends
    assert not stretch.running(_map(root))
    assert _increment(world, 3) is None and not stretch.running(_map(root)), "one iteration on increments: not yet"
    assert _increment(world, 4) is None

    lane = _map(root)
    assert stretch.running(lane) and lane["parked"]["started"] == 5
    assert [(x["id"], x["status"]) for x in lane["directions"]][:2] == [("m-x.s1", "done"), ("m-x.c.s2", "open")]
    assert [a["harness"] for a in stages.load(root)["items"]["m-x.s1"]["attempts"]] == ["pass"]
    assert stages.next_item(lane)["id"] == "m-x.c.s2"
    assert lane["directions"][0]["first_added_at"] == 2, "an item keeps where it was first seen"


def test_a_judged_item_whose_plan_entry_changed_keeps_its_verdict_as_the_others_do(tmp_path):
    # It started again once: the plan's text decided. An update only adds, so what the lane judged stands.
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=1, kernel_lane_every=1)
    d.advance(c, s, root)
    _pass(world, 2)
    (tmp_path / "dossier" / "11.u1-plan-x.md").write_text(PLAN.replace('"min": 30.0', '"min": 40.0'))
    _increment(world, 3)
    lane = _map(root)
    assert stretch.running(lane) and lane["directions"][0]["status"] == "done"
    (tmp_path / "dossier" / "11.u1-plan-x.md").write_text(
        PLAN.replace('"min": 30.0', '"min": 40.0').replace('"tolerance_pct": 10', '"tolerance_pct": 5')
    )
    _pass(world, 4, "m-x.c.s2", {"correct": True, "negative_control_fired": True, "snr_db": 45.0})
    _increment(world, 5)
    lane = _map(root)
    assert [(x["id"], x["status"]) for x in lane["directions"]][:2] == [("m-x.s1", "done"), ("m-x.c.s2", "done")]


def test_a_stage_that_kills_the_plan_ends_the_stretch_and_the_rewrite_is_killed_on_the_campaign_s_map(tmp_path):
    world = root, c, s = _world(tmp_path)
    d.advance(c, s, root)
    out = _stage("m-x.s1", "stop", {"region_us": 100.0, "gap_x_gate": 1.2}, [_artifact(root, 2)])
    d.apply_output(d.Run(c, s, root), out, 2)
    s.lessons.append(_row(2, "PROBE", "LEARN", "m-x.s1 — the gap is under the gate"))
    s.iteration = 2

    assert d.advance(c, s, root) is None
    doc = _map(root)
    rw = _rewrite(root)
    assert not stretch.running(doc) and rw["status"] == "killed" and rw["closed_at"] == 2
    assert "m-x.s1 (S1) was below_floor" in rw["why"]
    assert stretch.ready(c, root, doc) is None, "nothing is left for the lane"


def test_a_new_map_with_no_increment_gives_the_lane_the_rewrite_before_any_fresh_start(tmp_path):
    world = root, c, s = _world(tmp_path, increments=())
    doc = _map(root)
    assert d._no_increment(d.Run(c, s, root), doc, "updating", 2) == "" and doc[stretch.RECORD]["owed"] == "updating"
    d.save(root, doc)

    assert d.advance(c, s, root) is None
    lane = _map(root)
    assert stretch.running(lane) and lane["parked"]["limit"] is None, "no iteration limit"
    for it in (2, 3, 4, 5, 6):  # more than a turn's four: it goes on while items are open
        assert _pass(world, it, "m-x.s1", {"region_us": 150.0, "gap_x_gate": 4.0}) is None
        assert stretch.running(_map(root))
    out = _stage("m-x.s1", "stop", {"region_us": 100.0, "gap_x_gate": 1.2}, [_artifact(root, 7)])
    d.apply_output(d.Run(c, s, root), out, 7)
    s.lessons.append(_row(7, "PROBE", "LEARN", "m-x.s1 — stop"))
    s.iteration = 7
    d.advance(c, s, root)

    doc = _map(root)
    assert not stretch.running(doc) and doc["phase"] == "fresh", "the fresh start it owed, now that no plan is ready"
    assert "owed" not in doc[stretch.RECORD] and [x["id"] for x in doc["history"]] == ["m-x"]


def test_without_the_lane_a_new_map_with_no_increment_starts_fresh_as_before(tmp_path):
    root, c, s = _world(tmp_path, mode="off", increments=())
    doc = _map(root)
    assert d._no_increment(d.Run(c, s, root), doc, "updating", 2) == "fresh" and stretch.RECORD not in doc


def test_a_revisit_armed_for_the_next_iteration_runs_on_the_campaign_s_map(tmp_path, monkeypatch):
    from arbor.directions import revisit

    world = root, c, s = _world(tmp_path)
    armed = {"at": 2}
    monkeypatch.setattr(
        revisit, "armed", lambda session, iteration=None: {"iteration": iteration} if iteration == armed["at"] else None
    )
    assert d.advance(c, s, root) is None and not stretch.running(_map(root)), "no stretch starts over a revisit"
    armed["at"] = None
    _increment(world, 2)
    assert stretch.running(_map(root))
    armed["at"] = 4
    _pass(world, 3)
    assert not stretch.running(_map(root)), "the stretch ends first"


def test_a_kill_before_the_swap_leaves_the_campaign_s_map_and_one_after_it_is_a_stretch_in_progress(tmp_path):
    root, c, s = _world(tmp_path)
    # Killed after the plan's copy and the stage records, before the map: the campaign's map is the session's.
    (root / stages.PLAN_COPY).write_text(PLAN)
    stages.save(root, {"version": stages.VERSION, "plan": {}, "items": {}, "pending": []})
    assert not stretch.running(_map(root))
    assert d.advance(c, s, root) is None and stretch.running(_map(root)), "the start is simply made again"
    # A start finds a stretch in progress by the parked map alone, and goes on with it.
    again = CampaignState(iteration=1)
    assert d.advance(c, again, root) is None and stretch.running(_map(root))
    assert _map(root)["parked"]["started"] == 2 and stretch.summary(_map(root)).startswith("a kernel stretch on m-x")


def test_the_lane_s_ready_work_is_counted_in_open_items_across_ready_plans(tmp_path):
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=1)
    assert stretch.ready_items(c, root, _map(root)) == {"plans": 1, "items": 5, "wanted": 2}
    d.advance(c, s, root)
    _pass(world, 2)  # s1 judged in a stretch that has ended
    assert stretch.ready_items(c, root, _map(root)) == {"plans": 1, "items": 4, "wanted": 2}
    (tmp_path / "dossier" / "11.u1-plan-x.md").unlink()
    assert stretch.ready_items(c, root, _map(root)) == {"plans": 0, "items": 0, "wanted": 2}


def test_a_map_s_update_keeps_what_the_lane_judged_and_an_item_stated_as_it_was_is_not_judged_again(tmp_path):
    # Each round's update writes the kernel plans anew. The map that replaced the old one dropped what the lane had
    # judged, so a started rewrite went back to its first stage after every update and never got past its third.
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=1)
    d.advance(c, s, root)
    _pass(world, 2)  # m-x's s1 judged in a stretch that has ended
    judged = _rewrite(root)["lane_state"]
    assert stretch.ready_items(c, root, _map(root))["items"] == 4

    # The update: a new plan file for the same rewrite, its items stated as they were, and a new map.
    (tmp_path / "dossier" / "11.u2-plan-x.md").write_text("Rewritten by the round's update.\n\n" + PLAN)
    doc = _map(root)
    doc["pending"] = {
        "iteration": 3,
        "from": "updating",
        "source": "11.u2",
        "directions": [
            _entry("m-b"),
            _entry("m-x", "rewrite", "plan", why="s1 done (kept verbatim)", plan="11.u2-plan-x.md", lane="kernel-plan"),
            _entry("m-new", "rewrite", "plan", why="planned in 11.u2", plan="11.u2-plan-x.md", lane="kernel-plan"),
        ],
    }
    assert d._start_set(c, s, root, doc, 4) == ""
    d.save(root, doc)

    kept = _rewrite(root)
    assert kept["plan"] == "11.u2-plan-x.md" and kept["lane_state"] == judged, "the new entry, the lane's record"
    assert "lane_state" not in next(x for x in _map(root)["directions"] if x["id"] == "m-new")
    assert stretch.ready(c, root, _map(root))["id"] == "m-x", "started: it goes first"
    assert stretch.ready_items(c, root, _map(root))["items"] == 4 + 5, "m-x's s1 is not open again"
    stretch._start(stretch.Run(c, s, root), _map(root), stretch._Asked(_rewrite(root), 4, 1))
    lane = {x["id"]: x["status"] for x in _map(root)["directions"]}
    assert lane["m-x.s1"] == "done" and sum(1 for v in lane.values() if v == "open") == 4


def test_an_update_only_adds_a_judged_item_keeps_its_verdict_whatever_its_entry_says_now(tmp_path, capsys):
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=1)
    d.advance(c, s, root)
    _pass(world, 2)  # m-x's s1 judged in a stretch that has ended
    # The update rewrites s1's entry (a new title and gate) and leaves the rest.
    changed = PLAN.replace('"title": "Reference"', '"title": "the census, again"', 1)
    assert changed != PLAN
    (tmp_path / "dossier" / "11.u1-plan-x.md").write_text(changed)
    assert stretch.ready_items(c, root, _map(root))["items"] == 4, "s1 is judged: it is not open again"
    stretch._start(stretch.Run(c, s, root), _map(root), stretch._Asked(_rewrite(root), 3, 1))
    lane = {x["id"]: x for x in _map(root)["directions"]}
    assert lane["m-x.s1"]["status"] == "done" and lane["m-x.s1"]["title"] == "Reference", "as it was judged"
    assert (
        "the plan's entry for m-x.s1 has changed since it was judged (done); it stands as it was judged"
        in capsys.readouterr().err
    )


def test_a_stretch_s_lane_owes_knowledge_lookups_where_the_campaign_has_the_search(tmp_path, monkeypatch):
    from arbor import lifecycle, stages

    root, c, s = _world(tmp_path)
    assert not stretch.owes_lookups(c, s), "no search loaded: nothing owed"
    monkeypatch.setattr(
        lifecycle, "turn_skills", lambda campaign, state=None: ("iterate", ["kernels", "knowledge:search"])
    )
    assert stretch.owes_lookups(c, s)
    c.config["knowledge"] = {"lookups": "off"}
    assert not stretch.owes_lookups(c, s), "the config says off"
    c.config["knowledge"] = {}
    c.config["skills_owed"] = False
    assert not stretch.owes_lookups(c, s), "owed skills are off for this run"
    del c.config["skills_owed"]
    d.advance(c, s, root)
    assert stretch.running(_map(root)) and stages.load(root)["lookups"] == "owed"


def test_a_rewrite_past_s3_keeps_its_stretch_until_its_items_are_judged(tmp_path, capsys):
    # Four iterations at a time, with eight on increments between, no rewrite of a long run reached its verdict;
    # each one that ran until its items were judged did, in one stretch.
    done_s3 = [{"id": "m-x.c.s3", "stage": "S3", "status": "done"}]
    assert stretch.past_s3(done_s3) and stretch.past_s3({"a": done_s3[0]}.values())
    stated = stretch.plan(SimpleNamespace(pack=None, config={"policy": {"kernel_lane": "turns"}}))
    assert (stated["iterations"], stated["past_s3"]) == (4, "until_judged"), "the plan says both in data"
    assert not stretch.past_s3([{"stage": "S3", "status": "open"}, {"stage": "S2", "status": "done"}, "x"])
    assert not stretch.past_s3(None)

    root, c, s = _world(tmp_path, kernel_lane_iterations=2)
    doc = _map(root)
    rewrite = _rewrite(root)
    assert stretch._due(c, s, doc, rewrite) == (True, 2), "before S3: the limit"
    rewrite["lane_state"] = {"directions": {"m-x.c.s3": done_s3[0]}, "specs": {}, "stages": {}}
    doc[stretch.RECORD] = {"last_end": 0}
    s.iteration = 20
    assert stretch._due(c, s, doc, rewrite) == (True, None), "past S3: until its items are judged"

    # A stretch that passes S3 on the way goes on past its limit, and says so once.
    lane = {
        "parked": {"started": 1, "limit": 2},
        "directions": [
            {"id": "m-x.s1", "stage": "S1", "status": "done"},
            {"id": "m-x.c.s5", "stage": "S5", "status": "open"},
        ],
    }
    s.iteration = 2
    assert stretch._why_over(s, root, lane, None) == "its 2 iterations are run"
    lane["directions"].append(done_s3[0])
    assert stretch._why_over(s, root, lane, None) is None
    assert "the rewrite is past S3, so the stretch goes on past its 2 iterations" in capsys.readouterr().err
    s.iteration = 5
    assert stretch._why_over(s, root, lane, None) is None and capsys.readouterr().err == ""
    for entry in lane["directions"]:
        entry["status"] = "done"
    assert stretch._why_over(s, root, lane, None) == "every item has its verdict"


def test_a_stretch_never_starts_on_a_map_that_is_itself_a_lane(tmp_path):
    # A dealt worker is a process of its own with a session of its own: the master's word that it deals never
    # reaches it, and with a pack whose lane is on, its mode read `turns`. Its map is its order's lane.
    root, c, s = _world(tmp_path)
    doc = _map(root)
    doc["scope"], doc["lane"] = "lane", {"lane": "order-1", "kind": "order"}
    d.save(root, doc)
    assert stretch.mode(c, s) == "turns" and stretch.ready(c, root, doc) is not None, "all a stretch needs is there"
    assert stretch.begin(c, s, root, _map(root), 2) is False
    assert not stretch.running(_map(root)) and _map(root)["scope"] == "lane", "the worker's map is as it was"
    assert stretch.takes_over(c, s, root, _map(root)) is False
    doc = _map(root)
    doc.pop("scope"), doc.pop("lane")
    d.save(root, doc)
    assert stretch.begin(c, s, root, _map(root), 2) is True, "a campaign's own map: the stretch starts"


def test_a_rewrite_the_lane_has_started_goes_before_one_ranked_above_it(tmp_path):
    # A map's update ranks the rewrites again. One stage from its verdict, a started rewrite would wait behind every
    # plan ranked above it, its kernel in the tree behind a switch that is off.
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=1)
    (tmp_path / "dossier" / "11.u1-plan-y.md").write_text(PLAN)

    def with_a_plan_ranked_above():
        doc = _map(root)
        own = stretch.campaign_map(doc)
        next(x for x in own["directions"] if x["id"] == "m-x")["rank"] = 2
        own["directions"].append(
            dict(
                _entry("m-y", "rewrite", "plan", why="planned in 11.u1", plan="11.u1-plan-y.md", lane="kernel-plan"),
                rank=1,
            )
        )
        d.save(root, doc)
        return stretch.campaign_map(_map(root))

    assert stretch.ready(c, root, with_a_plan_ranked_above())["id"] == "m-y", "nothing started: by rank"
    own = stretch.campaign_map(_map(root))
    own["directions"] = [x for x in own["directions"] if x["id"] != "m-y"]
    d.save(root, own)

    d.advance(c, s, root)
    _pass(world, 2)  # m-x's s1 judged in a stretch that has ended
    assert not stretch.running(_map(root)) and _rewrite(root).get("lane_state")
    own = with_a_plan_ranked_above()
    assert [r["id"] for r, _ in stretch._ready(c, root, own)] == ["m-x", "m-y"], "the started one first"
    assert stretch.ready(c, root, own)["id"] == "m-x"
    assert stretch.ready_items(c, root, own) == {"plans": 2, "items": 9, "wanted": 2}


def _ended_notes(state):
    return [r for r in state.lessons if r.get("decision") == "MAP_ROUND" and "stretch on m-x ended" in r["change"]]


def test_a_kill_between_the_writes_of_a_stretch_s_end_leaves_the_campaign_s_pace_and_one_map(tmp_path, monkeypatch):
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=1)
    s.null_streak = 3
    d.advance(c, s, root)
    out = _stage("m-x.s1", "pass", {"region_us": 104.0, "gap_x_gate": 4.0}, [_artifact(root, 2)])
    d.apply_output(d.Run(c, s, root), out, 2)
    s.lessons.append(_row(2, "PROBE", "LEARN", "m-x.s1 — measured"))
    s.iteration, s.null_streak = 2, 9  # what the stretch's own iteration did to the pace
    s.save(root / "session.json")

    # Killed after the pace was saved and before the map: the map is still the stretch's.
    real = d.save
    lane_saves = []

    def killed(root_, doc):
        if doc.get("scope") != "lane":
            raise RuntimeError("killed before the swap back")
        lane_saves.append(1)
        return real(root_, doc)

    monkeypatch.setattr(d, "save", killed)
    assert d.advance(c, s, root) is None
    assert stretch.running(_map(root)) and CampaignState.load(root / "session.json").null_streak == 3
    assert not _ended_notes(CampaignState.load(root / "session.json"))

    # The next start ends the stretch again, to the same state. Then killed after the swap, before the note.
    monkeypatch.setattr(d, "save", real)
    again = CampaignState.load(root / "session.json")
    notes = []
    monkeypatch.setattr(
        CampaignState,
        "apply_map_round",
        lambda self, *a, **k: (
            (_ for _ in ()).throw(RuntimeError("killed before the note")) if "ended" in a[2] else notes.append(a)
        ),
    )
    assert d.advance(c, again, root) is None
    doc = _map(root)
    assert not stretch.running(doc) and doc[stretch.RECORD] == {"last_end": 2, "count": 1}
    assert _rewrite(root)["lane_state"]["stretches"] == 1, "counted once"
    on_disk = CampaignState.load(root / "session.json")
    assert on_disk.null_streak == 3 and not _ended_notes(on_disk), "only the note is missing"

    # And the start after that finds the campaign's map and goes on with its increments.
    monkeypatch.undo()
    assert d.advance(c, on_disk, root) is None and not stretch.running(_map(root))


def test_a_session_put_back_inside_a_stretch_pins_its_plan_again_or_ends_the_stretch(tmp_path):
    # A checkpoint keeps the map and the stage records; the plan's copy went when that stretch ended.
    world = root, c, s = _world(tmp_path)
    d.advance(c, s, root)
    (root / stages.PLAN_COPY).unlink()
    assert _pass(world, 2) is None
    assert stretch.running(_map(root)) and (root / stages.PLAN_COPY).read_text() == PLAN, "pinned again"
    assert _map(root)["directions"][0]["status"] == "done"

    (root / stages.PLAN_COPY).unlink()
    (tmp_path / "dossier" / "11.u1-plan-x.md").write_text(PLAN.replace('"min": 30.0', '"min": 40.0'))
    s.iteration = 3
    assert d.advance(c, s, root) is None
    assert not stretch.running(_map(root)), "the plan it pinned is nowhere: the stretch ends, its verdicts kept"
    assert _rewrite(root)["lane_state"]["directions"]["m-x.s1"]["status"] == "done"


def _pack_default(tmp_path, monkeypatch, **config):
    """A campaign on a pack whose policy turns the lane on, with a config that says nothing of it."""
    root, c, s = _world(tmp_path)
    monkeypatch.setattr(stretch.modes, "_DEALS", [False])
    c.pack.policy = {"kernel_lane": "turns"}
    c.config["policy"] = {}
    c.config.update(config)
    return root, c, s


def test_a_pack_s_default_lane_runs_in_a_standalone_campaign_that_says_nothing_of_it(tmp_path, monkeypatch):
    root, c, s = _pack_default(tmp_path, monkeypatch)
    assert stretch.mode(c) == "turns" and stretch.pack_off(c) is None
    assert d.advance(c, s, root) is None and stretch.running(_map(root))


def test_a_pack_s_default_lane_runs_under_a_host_that_only_drives_the_campaign(tmp_path, monkeypatch):
    # Arbor's default launcher: a host's run in which the campaign owns its KEEPs, as a standalone one does.
    root, c, s = _pack_default(tmp_path, monkeypatch, mode="component", component={"keeps": "campaign"})
    assert stretch.mode(c) == "turns" and stretch.pack_off(c) is None
    assert d.advance(c, s, root) is None and stretch.running(_map(root))
    stretch.dealing(True)
    assert stretch.mode(c) == "off", "and not where its master deals"


def test_a_pack_s_default_lane_is_off_under_a_host_and_the_config_s_own_is_not(tmp_path, monkeypatch):
    root, c, s = _pack_default(tmp_path, monkeypatch, mode="component")
    assert stretch.mode(c) == "off" and "host gates every KEEP" in stretch.pack_off(c)
    assert d.advance(c, s, root) is None and not stretch.running(_map(root)), "nobody asked for a lane here"
    c.config["policy"] = {"kernel_lane": "turns"}
    assert stretch.mode(c) == "turns" and stretch.pack_off(c) is None, "the config asks: it is the run's own"


def test_a_pack_s_default_lane_is_off_with_a_dealing_master_and_only_the_config_s_own_is_refused(tmp_path, monkeypatch):
    root, c, s = _pack_default(tmp_path, monkeypatch)
    stretch.dealing(True)
    assert stretch.mode(c) == "off" and stretch.refusal(c, deals=True) is None
    assert stretch.pack_off(c) == "the pack's kernel lane is off: this master deals its map to workers of their own"
    assert stretch.lane_text(c) == "", "the map's chapters are not told of a lane that does not run"
    c.config["policy"] = {"kernel_lane": "turns"}
    assert "--deal" in stretch.refusal(c, deals=True), "asked for by the run itself: refused, as before"


def test_a_config_that_says_off_turns_a_pack_s_default_off(tmp_path, monkeypatch):
    root, c, s = _pack_default(tmp_path, monkeypatch)
    c.config["policy"] = {"kernel_lane": "off"}
    assert stretch.mode(c) == "off" and stretch.pack_off(c) is None
    assert d.advance(c, s, root) is None and not stretch.running(_map(root))
    c.config["policy"] = {"kernel_lane": "always"}
    assert stretch.mode(c) == "off", "a value that is neither is off, and it is the config's word"


def test_the_lane_is_refused_where_the_master_deals_its_map_to_workers_of_their_own(tmp_path):
    _root, c, _s = _world(tmp_path)
    assert stretch.refusal(c) is None and stretch.refusal(c, deals=False) is None
    said = stretch.refusal(c, deals=True)
    assert "kernel_lane: turns" in said and "--deal" in said and "kernel_lane: off" in said
    c.config["policy"]["kernel_lane"] = "off"
    assert stretch.refusal(c, deals=True) is None


def test_a_plan_that_does_not_parse_or_is_not_there_is_not_ready(tmp_path):
    root, c, s = _world(tmp_path)
    (tmp_path / "dossier" / "11.u1-plan-x.md").write_text("# a plan with no items\n")
    assert stretch.ready(c, root, _map(root)) is None
    assert d.advance(c, s, root) is None and not stretch.running(_map(root))
    (tmp_path / "dossier" / "11.u1-plan-x.md").unlink()
    assert stretch.ready(c, root, _map(root)) is None


def test_stages_show_says_the_lane_s_group_between_stretches_and_in_a_turn(tmp_path):
    """With a forge the lane takes a group of rewrites through their first stages in turns. Between stretches the
    campaign's map is the session's and records the group; in a turn the map is parked in the stretch's lane."""
    from arbor import directions, stages

    doc = directions.new_doc()
    doc.update(phase="active", directions=[{"id": "m-a", "status": "open"}, {"id": "m-b", "status": "open"}])
    doc[stretch.RECORD] = {stretch.GROUP: {"rewrites": ["m-a", "m-b", "m-c"], "formed": 12, "turned": ["m-a"]}}
    directions.save(tmp_path, doc)
    shown = stages.show(tmp_path)
    assert "between its stretches" in shown and "It has found nothing yet" in shown
    assert "the lane's group, formed at iteration 12: m-a, m-b, m-c" in shown
    assert "m-a had their turn; still to come: m-b, m-c" in shown
    # With what the lane found for a rewrite, the group is said first.
    (tmp_path / stretch.FOUND_DIR).mkdir()
    (tmp_path / stretch.FOUND_DIR / "m-a.json").write_text(
        json.dumps(
            {
                "rewrite": "m-a",
                "status": "plan",
                "stretches": 1,
                "last_stretch": {"from": 13, "to": 13},
                "why": "S1 done",
                "items": [{"id": "m-a.s1", "stage": "S1", "status": "done"}],
            }
        )
    )
    shown = stages.show(tmp_path).splitlines()
    assert "the lane's group" in shown[1] and shown[2].startswith("rewrite m-a (plan): 1 stretch(es)")
    # A new round: none has had its turn.
    doc[stretch.RECORD][stretch.GROUP]["turned"] = []
    directions.save(tmp_path, doc)
    assert "none has had its turn yet" in stages.show(tmp_path)
    # No group, nothing found: no lane to show, as before. A record that is not a group gives nothing.
    doc[stretch.RECORD] = {stretch.GROUP: "edited by hand"}
    directions.save(tmp_path, doc)
    (tmp_path / stretch.FOUND_DIR / "m-a.json").unlink()
    assert "no lane here" in stages.show(tmp_path)
    # In a turn: the stretch's lane map holds the campaign's map, and says whose turn it is.
    assert (
        stages._group({stretch.RECORD: {stretch.GROUP: {"rewrites": ["m-a"], "formed": 3, "turned": ["m-a"]}}})
        == "the lane's group, formed at iteration 3: m-a. In the round that runs, m-a had their turn"
    )


def test_a_start_says_the_lane_s_verdict_and_warns_of_plans_no_lane_will_start(tmp_path, monkeypatch):
    """Campaigns ran with the lane off while their dossiers wrote kernel plans, and nothing in the log said those
    plans would never start; a lane that was on said nothing either until its first stretch. Every start now says
    which it is, and a map that holds planned rewrites with no lane to start them is warned of."""
    monkeypatch.setattr(stretch.modes, "_DEALS", [False])
    root, c, _s = _world(tmp_path)  # the config asks for the lane
    line, warning = stretch.says(c, root)
    assert line.startswith("kernel lane: on, asked for by the config (`kernel_lane: turns`)") and warning is None
    assert "after every 8 iterations on increments, up to 4 go to a ready rewrite" in line
    assert "past S3 a stretch runs until its items are judged" in line

    (tmp_path / "off").mkdir()
    root, c, _s = _world(tmp_path / "off", mode="off")  # the config turns it off
    line, warning = stretch.says(c, root)
    assert line == "kernel lane: off, as the config's policy says (`kernel_lane: off`)"
    assert warning.startswith("the map holds 1 planned rewrite(s) with 5 staged item(s), and no kernel lane runs")
    assert '"policy": {"kernel_lane": "turns"}' in warning, "what turns it on"
    c.config["policy"] = {}  # nobody asks
    line, warning = stretch.says(c, root)
    assert "neither the config's policy nor the pack asks for one" in line and "1 planned rewrite(s)" in warning
    assert stretch.says(c)[1] is None, "no session: no map to count"

    (tmp_path / "pack").mkdir()
    root, c, _s = _pack_default(tmp_path / "pack", monkeypatch, mode="component")  # a host that gates every KEEP
    line, warning = stretch.says(c, root)
    assert line.startswith("the pack's kernel lane is off: this run's host gates every KEEP")
    assert "1 planned rewrite(s)" in warning
    (tmp_path / "pack2").mkdir()
    root, c, _s = _pack_default(tmp_path / "pack2", monkeypatch)  # the pack's default, in a campaign of its own
    line, warning = stretch.says(c, root)
    assert "asked for by the pack" in line and warning is None
    assert "the master deals" not in line and stretch.says(c, root, deals=True)[0].startswith(
        "the pack's kernel lane is off: this master deals its map"
    )


def test_no_stretch_starts_while_the_session_has_no_bar(tmp_path, capsys):
    """The gate keeps a session's first measurement as its baseline, with nothing to compare it to. A stretch that
    reached its tree stage in a session whose root was never measured had its kernel kept that way, and its A/B
    item passed on that KEEP. The lane waits for the campaign's first measured iteration."""
    root, c, s = _world(tmp_path)
    s.baseline = s.best_metric = None  # one process with no map set before the run
    assert not stretch.has_bar(s)
    assert d.advance(c, s, root) is None and not stretch.running(_map(root)), "no stretch"
    assert "the session has no bar yet" in capsys.readouterr().err
    assert stretch.takes_over(c, s, root, _map(root)) is False, "nor does the lane hold a map's own step up"
    assert stretch.next_forge(c, s, root, _map(root), 2) is None
    s.baseline = s.best_metric = 101.0  # an increment was measured: the bar
    assert stretch.has_bar(s) and stretch.takes_over(c, s, root, _map(root)) is True
    assert d.advance(c, s, root) is None and stretch.running(_map(root)), "the lane starts"


# ── a rewrite whose served kernel is faster, and under the bar ───────────────────────────────────────────────────────


def _to_two_reverts_under_the_bar(world, readings=(0.9, 1.3)):
    """A stretch through S1 to S4, then S5 served twice above the kept tree's reading and under the bar."""
    from arbor.tests.test_stages import SERVED_ON

    root, c, s = world
    d.advance(c, s, root)
    _pass(world, 2, "m-x.s1")
    _pass(world, 3, "m-x.c.s2", {"snr_db": 31, "correct": True, "negative_control_fired": True})
    _pass(world, 4, "m-x.c.s3", {"gap_share": 0.6})
    d.apply_output(d.Run(c, s, root), _stage("m-x.c.s4", "pass", {"switch_default_off": True}, [_artifact(root, 5)]), 5)
    s.lessons.append(_row(5, "KEEP", "FIX", "m-x.c.s4", switches=SERVED_ON))
    s.iteration = 5
    d.advance(c, s, root)
    assert stretch.running(_map(root)), "past S3 the stretch goes on to its A/B"
    for it, pct in zip((6, 7), readings):
        s.lessons.append(
            _row(
                it,
                "REVERT",
                "WIN",
                "m-x.c.s5 — the switch on",
                under_bar={"delta_pct": pct, "bar_pct": 2.0, "band_pct": 1.0},
            )
        )
        s.iteration = it
        d.advance(c, s, root)
    assert not stretch.running(_map(root))
    return _rewrite(root)


def test_a_rewrite_whose_served_kernel_is_faster_and_under_the_bar_joins_the_sub_floor_bundle(tmp_path):
    """It closed `killed` with the rewrites that lost, and its kernel, correct and in the tree behind its switch, was
    never served again. The only forged gain a long campaign kept came from a bundle of such changes."""
    from arbor.directions import subfloor

    world = root, c, s = _world(tmp_path, subfloor_bundle_pct=2.0)
    rw = _to_two_reverts_under_the_bar(world)
    assert rw["status"] == "below_floor" and rw["closed_at"] == 7
    assert "m-x.c.s5 (S5) read under the bar" in rw["why"]
    assert "m-x joined the sub-floor bundle at +1.10 %" in rw["why"]
    (entry,) = subfloor.open_entries(root)
    assert (entry["id"], entry["speed_pct"], entry["estimate_pct"], entry["measured"]) == ("m-x", 1.1, 1.1, True)
    assert entry["iteration"] == rw["closed_at"], "filed at the iteration the stretch ended"
    assert "in the tree behind its switch `VLLM_X` since iteration 5: serve it with the switch on" in entry["ships"]
    assert (entry["iterations"], entry["readings"], entry["band_pct"]) == ([6, 7], [0.9, 1.3], 1.0)
    assert "(measured)" in subfloor.block(root, c, s) and "counted twice" in subfloor.block(root, c, s)
    assert entry["basis"] == "served 2 time(s) by the kernel lane (m-x.c.s5): +0.90 %, +1.30 %"
    assert subfloor.total(root) == 1.1 and not subfloor.due(root, c, s), "under the 2 % the bundle waits for"
    found = __import__("json").loads(stretch.found_path(root, "m-x").read_text())
    assert found["status"] == "below_floor", "what the lane found says it, for the map's next update"
    assert stretch.ready(c, root, _map(root)) is None, "nothing is left for the lane"


def test_a_mean_reading_inside_the_noise_band_stays_out_of_the_bundle(tmp_path):
    """Two readings above the kept tree's that average inside the band are not a gain the campaign measured: a
    bundle that added them up would be due on noise."""
    from arbor.directions import subfloor

    world = root, c, s = _world(tmp_path, subfloor_bundle_pct=2.0)
    rw = _to_two_reverts_under_the_bar(world, readings=(0.4, 0.6))
    assert rw["status"] == "below_floor", "it did not lose: it is not killed"
    assert (
        "its mean reading, +0.50 %, is inside the 1 % noise band, so it stays out of the sub-floor bundle" in rw["why"]
    )
    assert subfloor.open_entries(root) == [] and subfloor.total(root) == 0
    # At the band's edge it is still inside; just over it, it joins.
    # Could not compare is not compared and passed: a stage whose rows named no band stays out too.
    lane = {
        "directions": [
            {
                "id": "m-x.c.s5",
                "stage": "S5",
                "status": "below_floor",
                "evidence": {"iterations": [6, 7], "under_bar": [0.9, 1.3]},
            }
        ]
    }
    said = stretch._join_bundle(stretch.Run(c, s, root), lane, "m-x", 7)
    assert "its readings named no noise band" in said and "stays out of the sub-floor bundle" in said
    assert subfloor.open_entries(root) == []
    for name, readings, said in (
        ("edge", (0.9, 1.1), "stays out of the sub-floor bundle"),
        ("over", (0.9, 1.2), "joined the sub-floor bundle at +1.05 %"),
    ):
        (tmp_path / name).mkdir()
        world = _world(tmp_path / name, subfloor_bundle_pct=2.0)
        assert said in _to_two_reverts_under_the_bar(world, readings=readings)["why"], name


def test_without_a_bundle_such_a_rewrite_closes_below_floor_and_says_it_ends_there(tmp_path):
    from arbor.directions import subfloor

    world = root, c, s = _world(tmp_path)
    rw = _to_two_reverts_under_the_bar(world)
    assert rw["status"] == "below_floor" and "the campaign keeps no sub-floor bundle, so it ends here" in rw["why"]
    assert subfloor.open_entries(root) == []
    # And a stop rule's below_floor, with no served reading, is a rewrite that was killed, as it always was.
    lane = {
        "directions": [
            {
                "id": "m-x.s1",
                "stage": "S1",
                "status": "below_floor",
                "why": "the gap is under the gate",
                "evidence": {"iterations": [2]},
            }
        ]
    }
    assert stretch._settled(lane)[0] == "killed"


# ── an entry filed on a first sample, and the second ─────────────────────────────────────────────────────────────────


def _second(world, of, at, decision, mean):
    """Iteration ``at``, the revisit of iteration ``of``: its row as the loop books a second sample, saved."""
    root, _c, s = world
    s.lessons.append(
        _row(
            at,
            decision,
            "WIN",
            "m-x.c.s5 — the switch on",
            samples={
                "first_delta_pct": 1.6,
                "second_delta_pct": 2 * mean - 1.6,
                "mean_delta_pct": mean,
                "bar_pct": 2.0,
            },
            **({"booked": True} if decision == "KEEP" else {}),
        )
    )
    s.iteration = at
    s.save(root / "session.json")
    return stretch.second_sample(root, of, {"iteration": at, "decision": decision})


def _joined(tmp_path, readings=(1.6, 1.8)):
    from arbor.directions import subfloor

    world = _world(tmp_path, subfloor_bundle_pct=4.0)
    assert _to_two_reverts_under_the_bar(world, readings=readings)["status"] == "below_floor"
    [entry] = subfloor.open_entries(world[0])
    return world, entry


def test_an_entry_follows_its_second_sample(tmp_path):
    """A reading close under the bar is queued for a second sample, and the lane's stage counts its REVERT at
    once: the rewrite joined on a sample the gate says settles nothing, and nothing touched the entry after."""
    from arbor.directions import subfloor

    # Kept: the change is in the kept tree. Left open, the entry counted toward a bundle of what is already served.
    (tmp_path / "kept").mkdir()
    world, entry = _joined(tmp_path / "kept")
    root = world[0]
    assert entry["speed_pct"] == 1.7 and "its second sample" not in entry["basis"]
    said = _second(world, 6, 9, "KEEP", 2.1)
    assert "m-x in the sub-floor bundle is kept" in said and subfloor.open_entries(root) == []
    [closed] = subfloor.load(root)["entries"]
    assert (closed["status"], closed["kept_at"]) == ("kept", 9) and subfloor.total(root) == 0
    rewrite = _rewrite(root)
    assert rewrite["status"] == "done" and "kept at its second sample (iteration 9" in rewrite["why"]
    # Reverted, and the two samples' mean is inside the band: +1.6 then -1.2 is +0.2, and with +1.8 the mean is +1.0.
    (tmp_path / "out").mkdir()
    world, _ = _joined(tmp_path / "out")
    said = _second(world, 6, 9, "REVERT", 0.2)
    [closed] = subfloor.load(world[0])["entries"]
    assert closed["status"] == "out" and closed["readings"] == [0.2, 1.8] and "inside the noise band" in closed["why"]
    assert _rewrite(world[0])["status"] == "below_floor", "the rewrite did not lose"
    # Reverted, and the mean still holds: the entry's figure is corrected, and it stays.
    (tmp_path / "stays").mkdir()
    world, _ = _joined(tmp_path / "stays")
    _second(world, 7, 9, "REVERT", 1.4)
    [still] = subfloor.open_entries(world[0])
    assert still["readings"] == [1.6, 1.4] and still["speed_pct"] == 1.5 and "second sample: +1.40 %" in still["basis"]
    # Reverted below the kept tree's: not a faster kernel after all.
    (tmp_path / "below").mkdir()
    world, _ = _joined(tmp_path / "below")
    _second(world, 6, 9, "REVERT", -0.3)
    assert subfloor.load(world[0])["entries"][0]["status"] == "out"
    # An iteration no entry was filed on, and a second sample that was not measured, touch nothing.
    assert _second(world, 3, 10, "REVERT", 0.5) is None
    assert stretch.second_sample(world[0], 7, {"iteration": 99, "decision": "INVALID"}) is None


def test_a_revisit_s_close_carries_the_second_sample_to_the_bundle(tmp_path):
    from arbor.directions import revisit, subfloor

    world, _ = _joined(tmp_path)
    root, _c, s = world
    s.lessons.append(
        _row(
            9,
            "KEEP",
            "WIN",
            "m-x.c.s5 — the switch on",
            booked=True,
            samples={"first_delta_pct": 1.6, "second_delta_pct": 2.6, "mean_delta_pct": 2.1, "bar_pct": 2.0},
        )
    )
    s.iteration = 9
    s.save(root / "session.json")
    (root / revisit.FILE).write_text(json.dumps({"iteration": 9, "of": 6, "accepted": True}))
    assert revisit.close(root, 9, {"decision": "KEEP", "metric": 102.1})["decision"] == "KEEP"
    assert subfloor.open_entries(root) == [] and subfloor.load(root)["entries"][0]["status"] == "kept"


def test_two_designs_in_one_plan_settle_the_same_in_either_order():
    """A plan may hold two designs. The first item that was not done decided, so one design killed at its gap
    stage before the other's booked stage read under the bar gave `killed`, and the other order `below_floor`."""
    a = {"id": "m-x.a.s3", "stage": "S3", "status": "killed", "why": "the gap is under the gate"}
    b = {
        "id": "m-x.b.s5",
        "stage": "S5",
        "status": "below_floor",
        "why": "read above the kept tree twice",
        "evidence": {"iterations": [8, 9], "under_bar": [1.6, 1.8], "band_pct": 1.0},
    }
    for items in ([a, b], [b, a]):
        status, why = stretch._settled({"directions": items})
        assert status == "below_floor" and why.startswith("m-x.b.s5 (S5) read under the bar")


def test_a_plan_with_no_tree_stage_ships_its_change_and_one_sample_is_said(tmp_path):
    lane = {
        "directions": [
            {
                "id": "m-x.c.s5",
                "stage": "S5",
                "status": "below_floor",
                "evidence": {"iterations": [6], "under_bar": [1.6], "band_pct": 1.0},
            }
        ]
    }
    root, c, s = _world(tmp_path, subfloor_bundle_pct=4.0)
    from arbor.directions import subfloor

    said = stretch._join_bundle(stretch.Run(c, s, root), lane, "m-x", 6)
    [entry] = subfloor.open_entries(root)
    assert "the change of m-x.c.s5, reverted at iteration 6" in entry["ships"] and "behind its switch" not in said
    assert entry["basis"].endswith("+1.60 %; one sample")


def test_a_rewrite_whose_booked_stage_is_stopped_after_one_reading_under_the_bar_joins_the_bundle(tmp_path):
    """S5 reads +12.34 % against a 25 % bar, the turn spends no second attempt and declares the stage stopped, and
    the item would close `killed` and the rewrite with it. The kernel is in the tree behind its switch, and the
    turn's own text calls it a sub-floor bundle member. A stop after such a reading files it."""
    from arbor.directions import subfloor
    from arbor.tests.test_stages import SERVED_ON

    world = root, c, s = _world(tmp_path, subfloor_bundle_pct=25.0)
    d.advance(c, s, root)
    _pass(world, 2, "m-x.s1")
    _pass(world, 3, "m-x.c.s2", {"snr_db": 31, "correct": True, "negative_control_fired": True})
    _pass(world, 4, "m-x.c.s3", {"gap_share": 0.6})
    d.apply_output(d.Run(c, s, root), _stage("m-x.c.s4", "pass", {"switch_default_off": True}, [_artifact(root, 5)]), 5)
    s.lessons.append(_row(5, "KEEP", "FIX", "m-x.c.s4", switches=SERVED_ON))
    s.iteration = 5
    d.advance(c, s, root)
    s.lessons.append(
        _row(
            6,
            "REVERT",
            "WIN",
            "m-x.c.s5 — the switch on",
            under_bar={"delta_pct": 12.34, "bar_pct": 25.0, "band_pct": 1.0},
        )
    )
    s.iteration = 6
    d.advance(c, s, root)
    assert stretch.running(_map(root)), "one attempt of two: the stretch goes on"
    d.apply_output(d.Run(c, s, root), _stage("m-x.c.s5", "stop", {}), 7)
    s.lessons.append(_row(7, "PROBE", "LEARN", "m-x.c.s5 — stopped below the floor"))
    s.iteration = 7
    d.advance(c, s, root)
    assert not stretch.running(_map(root))
    rw = _rewrite(root)
    assert rw["status"] == "below_floor" and rw["closed_at"] == 7, rw["why"]
    assert "m-x joined the sub-floor bundle at +12.34 %" in rw["why"]
    (entry,) = subfloor.open_entries(root)
    assert (entry["id"], entry["speed_pct"], entry["measured"], entry["readings"]) == ("m-x", 12.34, True, [12.34])
    assert entry["basis"].endswith("+12.34 %; one sample")
    assert "in the tree behind its switch `VLLM_X` since iteration 5" in entry["ships"]
    assert not subfloor.due(root, c, s), "under the 25 % the bundle waits for"


def test_a_plan_named_by_a_relative_path_is_read_from_the_dossier_under_the_tree_the_engine_runs_from(tmp_path):
    """A dossier the config names by a relative name lies under the tree the engine runs from, which the lane
    finds from where its own code is: beside the package, not inside it and not in the session."""
    from pathlib import Path

    import arbor
    from arbor import chapters

    tree = Path(arbor.__file__).resolve().parent.parent
    campaign = SimpleNamespace(
        config={"dossier": "a-model-on-a-card"}, pack=SimpleNamespace(name="a-pack"), identity=""
    )
    got = stretch.plan_file(campaign, tmp_path, {"plan": "kernel-plans/11.u1-plan-x.md"})
    assert got == tree / chapters.DOSSIER_ROOT / "a-model-on-a-card" / "kernel-plans" / "11.u1-plan-x.md"
    assert (tree / "arbor" / "tests").is_dir() and not got.is_relative_to(tree / "arbor")
    assert stretch.plan_file(campaign, tmp_path, {"plan": str(tmp_path / "p.md")}) == tmp_path / "p.md"
    assert stretch.plan_file(campaign, tmp_path, {}) is None
