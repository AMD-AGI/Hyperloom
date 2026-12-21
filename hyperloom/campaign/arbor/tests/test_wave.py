# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A group of rewrites in a kernel lane with a forge (arbor/stretch/ ``_next``, ``wave_peers``): the stages before
the tree are taken together, a turn each a round, so one wave forges every member."""

from __future__ import annotations

import sys

import pytest

from arbor import directions as d
from arbor import outcome as oc
from arbor import stages, stretch
from arbor.policy import claude_loop
from arbor.state import CampaignState
from arbor.tests.test_forge_lane import GOOD, Forge
from arbor.tests.test_stages import PLAN
from arbor.tests.test_stretch import _entry, _increment, _map, _pass, _row, _world

CONFIG = {"gpu_ids": "0,1,2,3"}


class WaveForge(Forge):
    """The stand-in with a wave: every item it is given is forged and pinned in that iteration."""

    def __init__(self, session):
        super().__init__(session)
        self.waves: list[list[str]] = []
        self.wave_status: dict[str, str] = {}

    def run(self, at, item, *, card, bound_s):
        self.pinned_at = at.iteration
        self.pin(item["id"], GOOD)
        return super().run(at, item, card=card, bound_s=bound_s)

    def mode(self, campaign):
        return "auto" if self.on else "off"

    def run_wave(self, at, items, *, cards, bound_s):
        self.waves.append([item["id"] for item in items])
        out = {}
        for item in items:
            status = self.wave_status.get(item["id"], "done")
            if status == "done":
                self.pinned_at = at.iteration
                self.pin(item["id"], GOOD)
            out[item["id"]] = {
                "status": status,
                "seconds": 3600.0,
                "cost": {"usd": 5.0, "calls": 20},
                "task": item.get("forge_task"),
                "gate": item.get("gate"),
            }
        return out


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A campaign with a forge and three planned rewrites, four cards."""
    root, c, s = _world(tmp_path, kernel_forge="auto")
    c.config.update(CONFIG)
    doc = d.load(root)[0]
    for n, name in enumerate(("y", "z"), start=2):
        (tmp_path / "dossier" / f"11.u1-plan-{name}.md").write_text(PLAN)
        doc["directions"].append(
            _entry(
                f"m-{name}", "rewrite", "plan", why="planned", plan=f"11.u1-plan-{name}.md", lane="kernel-plan", rank=n
            )
        )
    d.save(root, doc)
    fake = WaveForge(root)
    monkeypatch.setitem(sys.modules, "arbor.forge", fake)
    import arbor

    monkeypatch.setattr(arbor, "forge", fake, raising=False)
    return root, c, s, fake


def _increments(s) -> list[dict]:
    """The increments tried since the lane began (the world's own first row is one)."""
    return [row for row in s.lessons if row.get("decision") == "REVERT" and (row.get("iteration") or 0) > 1]


def _on(root) -> str | None:
    """The rewrite the lane is on now; None on the campaign's map."""
    doc = _map(root)
    return doc["parked"]["rewrite"] if stretch.running(doc) else None


def _record(root) -> dict:
    return stretch.campaign_map(_map(root)).get("kernel_lane") or {}


def test_a_group_takes_its_reference_stages_in_one_round_and_the_wave_s_round_follows_at_once(world):
    """The next round waited `kernel_lane_every` iterations of increments, with the reference stages long passed."""
    root, c, s, _forge = world
    w = (root, c, s)
    assert d.advance(c, s, root) is None and _on(root) == "m-x", "the first member's turn"
    assert _record(root)["group"]["rewrites"] == ["m-x", "m-y", "m-z"] and _map(root)["parked"]["turn"] is True
    _pass(w, 2, "m-x.s1")
    assert _on(root) == "m-y", "its one iteration is run, and the next member's turn is due at once"
    _pass(w, 3, "m-y.s1")
    assert _on(root) == "m-z"
    _pass(w, 4, "m-z.s1")
    assert _on(root) == "m-x", "the round is run, and the next opens at once, each member at its S2"
    assert stages.next_item(_map(root))["id"] == "m-x.c.s2"
    assert _record(root)["group"]["turned"] == ["m-x"], "a new round: only its first turn is taken"
    assert not _increments(s), "no increment ran between the two"


def _to_round_two(world):
    root, c, s, forge = world
    w = (root, c, s)
    d.advance(c, s, root)
    for it, name in ((2, "x"), (3, "y"), (4, "z")):
        _pass(w, it, f"m-{name}.s1")
    assert _on(root) == "m-x", "the wave's round follows the reference stages at once"
    return w, forge


def test_the_round_s_first_forged_turn_forges_every_member_in_one_wave_and_the_others_read(world):
    w, forge = _to_round_two(world)
    root, c, s = w
    state = CampaignState(iteration=13)
    got = claude_loop._forge_step(c, state, dict(CONFIG), root, 13, _map(root))
    assert forge.waves == [["m-x.c.s2", "m-y.c.s2", "m-z.c.s2"]] and not forge.calls, "one wave, a card each"
    assert got["forged"] and state.iteration_notes["forge"]["wave"] == {"m-y.c.s2": "done", "m-z.c.s2": "done"}
    note = state.iteration_notes["forge"]
    assert note["cost"] == {"usd": 5.0, "calls": 20} and set(note["wave_cost"]) == {"m-y.c.s2", "m-z.c.s2"}
    from arbor.records import usage

    assert usage._forged({"forge": note})["usd"] == 15.0, "the wave's whole cost is the iteration's that spent it"
    s.lessons.append({"iteration": 13, "forge": state.iteration_notes["forge"]})
    _pass(w, 13, "m-x.c.s2", GOOD)
    assert _on(root) == "m-y" and stages.next_item(_map(root))["id"] == "m-y.c.s2"
    state = CampaignState(iteration=14)
    got = claude_loop._forge_step(c, state, dict(CONFIG), root, 14, _map(root))
    assert got["forged"] and state.iteration_notes["forge"]["pinned"] == 13, "the wave's result is read"
    assert forge.waves == [["m-x.c.s2", "m-y.c.s2", "m-z.c.s2"]] and not forge.calls, "nothing is forged again"
    _pass(w, 14, "m-y.c.s2", GOOD)
    assert _on(root) == "m-z"
    _pass(w, 15, "m-z.c.s2", GOOD)
    assert _on(root) == "m-x" and stages.next_item(_map(root))["id"] == "m-x.c.s3", "the read's round, at once"
    found = {x["id"]: x for x in stretch.campaign_map(_map(root))["directions"]}
    assert all(found[r]["lane_state"]["directions"][f"{r}.c.s2"]["status"] == "done" for r in ("m-x", "m-y", "m-z"))


def test_a_peer_s_item_is_given_as_a_forge_takes_it(world):
    w, forge = _to_round_two(world)
    root, c, s = w
    peers = stretch.wave_peers(c, s, root, _map(root))
    assert [p["id"] for p in peers] == ["m-y.c.s2", "m-z.c.s2"]
    assert peers[0]["gate"] == {"require": ["correct"], "measure": "snr_db", "min": 30.0}
    assert peers[0]["forge_task"]["reference"] == "m-y.s1" and peers[0]["forge_task"]["artifacts"]
    assert [p["rewrite_snr_db"] for p in peers] == [30.0, 30.0], "each with its own rewrite's first SNR bar"
    # One the forge gave up on is the agent's: it leaves the wave, and the group.
    s.lessons += [
        {"iteration": 13, "forge": {"item": "m-x.c.s2", "status": "failed", "wave": {"m-y.c.s2": "failed"}}},
        {"iteration": 14, "forge": {"item": "m-y.c.s2", "status": "timeout"}},
    ]
    assert [p["id"] for p in stretch.wave_peers(c, s, root, _map(root))] == ["m-z.c.s2"]
    assert stages.forge_gave_up(s, "m-y.c.s2") == "2 forges of it left nothing to judge"


def test_a_wave_s_forge_that_keeps_its_card_ends_the_run(world):
    w, forge = _to_round_two(world)
    root, c, s = w
    forge.wave_status = {"m-z.c.s2": "stuck"}
    state = CampaignState(iteration=13)
    got = claude_loop._forge_step(c, state, dict(CONFIG), root, 13, _map(root))
    assert got["symptom"] == oc.FORGE_STUCK and "m-z.c.s2" in got["why"]
    assert state.iteration_notes["forge"]["wave"]["m-z.c.s2"] == "stuck"


def test_with_a_forge_the_lookup_before_a_design_is_the_reference_stage_s(world):
    root, c, s, _forge = world
    c.config["knowledge"] = {"lookups": "owed"}
    d.advance(c, s, root)
    st = stages.load(root)
    assert st["forge"] == "auto" and st["lookups"] == "owed"
    assert stages.builds(st, "S1") and not stages.builds(st, "S2") and not stages.builds(st, "S3")
    assert not stages.builds({"lookups": "owed"}, "S1") and stages.builds({"lookups": "owed"}, "S2"), "without one"
    _pass((root, c, s), 2, "m-x.s1")  # declared with no lookup cited
    attempt = stages.load(root)["items"].get("m-x.s1", {}).get("attempts") or []
    found = next(x for x in stretch.campaign_map(_map(root))["directions"] if x["id"] == "m-x")
    tried = attempt or found["lane_state"]["stages"]["m-x.s1"]["attempts"]
    assert tried[-1]["harness"] == "refused" and "knowledge" in " ".join(tried[-1]["why"])


def test_a_forge_that_does_not_fit_before_the_hand_off_waits_while_the_increments_run(world, monkeypatch):
    import time
    from arbor import component

    w, forge = _to_round_two(world)
    root, c, s = w
    assert (
        _on(root) == "m-x"
        and stretch.forge_waits(stretch.Run(c, s, root), _map(root)["parked"]["map"], lane=_map(root)) is None
    )
    # Eighty minutes are left: an ordinary iteration fits, and a forge does not (its bound of thirty minutes and
    # one ordinary iteration, an hour with none measured).
    monkeypatch.setattr(component, "bound_of", lambda session: (time.time() + 4800, component.HANDOFF))
    said = stretch.forge_waits(stretch.Run(c, s, root), _map(root)["parked"]["map"], lane=_map(root))
    assert "m-x.c.s2 is a forge of about 90 min" in said and "hand-off time" in said
    # With two hours left it fits by its own bound: a fixed three hours held it back for a whole job.
    monkeypatch.setattr(component, "bound_of", lambda session: (time.time() + 7200, component.HANDOFF))
    assert stretch.forge_waits(stretch.Run(c, s, root), _map(root)["parked"]["map"], lane=_map(root)) is None
    monkeypatch.setattr(component, "bound_of", lambda session: (time.time() + 4800, component.HANDOFF))
    d.advance(c, s, root)  # the stretch ends with its turn not run, and none starts
    assert _on(root) is None and not forge.waves
    assert _record(root)["group"]["turned"] == [], "the member has its turn still to come"
    _increment(w, 13)
    assert _on(root) is None, "the increments run"
    monkeypatch.setattr(component, "bound_of", lambda session: (None, None))  # the next job
    _increment(w, 14)
    assert _on(root) == "m-x", "the forge's turn is due again, as it was"
    # A result pinned to read is a turn long: it never waits.
    forge.pinned_at = 14
    forge.pin("m-x.c.s2", GOOD)
    monkeypatch.setattr(component, "bound_of", lambda session: (time.time() + 7200, component.HANDOFF))
    assert stretch.forge_waits(stretch.Run(c, s, root), _map(root)["parked"]["map"], lane=_map(root)) is None


def test_a_call_that_only_reads_takes_no_wave_and_is_no_sample_of_a_forge(world):
    from arbor import component

    w, forge = _to_round_two(world)
    root, c, s = w
    forge.reads = lambda config, session_dir, item: item["id"] == "m-y.c.s2"
    assert [p["id"] for p in stretch.wave_peers(c, s, root, _map(root))] == ["m-z.c.s2"], (
        "a peer whose call would only read needs no card ahead of its turn"
    )
    forge.reads = lambda config, session_dir, item: item["id"] == "m-x.c.s2"  # this turn's own call reads
    forge.result = {"status": "done", "seconds": 10.1, "read": True}
    state = CampaignState(iteration=13)
    got = claude_loop._forge_step(c, state, dict(CONFIG), root, 13, _map(root))
    assert got["forged"] and not forge.waves and len(forge.calls) == 1, "a read takes no wave along"
    note = state.iteration_notes["forge"]
    assert note["read"] is True and "wave" not in note
    assert not component.forge_row({"forge": {**note, "seconds": 5000.0}}), "no sample of a forge, whatever its length"
    del forge.reads


def test_the_plan_and_the_map_s_brief_say_the_group(world):
    root, c, s, forge = world
    stated = stretch.plan(c, root)
    assert (stated["forge"], stated["group"], stated["wave_minutes"]) == ("auto", 4, 30)
    assert stated["started"] == stretch.AT_ONCE == "at_once", "a started rewrite is not paced"
    assert (
        "pace a rewrite whose stage went back to the agent, and one whose last 2 turns closed no item"
        in stretch.lane_text(c, s)
    )
    assert "its rounds follow at once" in stretch.says(c)[0]
    assert stated["forge_iteration_minutes"] == 90.0, "the forge's bound and one ordinary iteration, none measured"
    assert "up to 4 ready rewrites together" in stretch.lane_text(c, s)
    forge.on = False
    assert "A forge writes the kernels" not in stretch.lane_text(c, s)
    assert stretch.plan(c, root)["started"] == stretch.PACED == "paced", "always said, with or without a forge"
    assert "follow at once" not in stretch.says(c)[0]


def test_usage_shows_a_forged_iteration_and_sums_the_forges_that_ran(tmp_path):
    import json
    from arbor import interface
    from arbor.records import usage

    session = tmp_path / "s"
    session.mkdir()
    rows = [
        {"iteration": 1, "decision": "PROBE", "verdict": "LEARNED"},
        {
            "iteration": 2,
            "decision": "PROBE",
            "verdict": "LEARNED",
            "forge": {
                "item": "m-x.c.s2",
                "status": "done",
                "seconds": 5400.0,
                "cost": {"usd": 1.25, "calls": 5},
                "wave": {"m-y.c.s2": "done", "m-z.c.s2": "timeout", "m-w.c.s2": "deferred"},
                "wave_cost": {"m-y.c.s2": {"usd": 10.0}},
            },
        },
        {
            "iteration": 3,
            "decision": "PROBE",
            "verdict": "LEARNED",
            "forge": {"item": "m-y.c.s2", "status": "done", "pinned": 2},
        },
        {
            "iteration": 4,
            "decision": "INVALID",
            "verdict": "NO_CANDIDATE",
            "cause": "forge_timeout",
            "forge": {"item": "m-x.c.s3", "status": "timeout", "seconds": 7200.0},
        },
        {
            "iteration": 5,
            "decision": "PROBE",
            "verdict": "LEARNED",
            "forge": {"item": "m-z.c.s2", "status": "skipped", "why": "KernelForge is not installed"},
        },
        {
            "iteration": 6,
            "decision": "PROBE",
            "verdict": "LEARNED",
            "forge": {"item": "m-x.c.s3", "status": "done", "seconds": 10.1, "read": True},
        },
        {
            "iteration": 7,
            "decision": "INVALID",
            "verdict": "NO_CANDIDATE",
            "cause": "handoff",
            "forge": {
                "item": "m-z.c.s3",
                "status": "waits",
                "why": "the hand-off time leaves it 38 min",
                "minutes": {"asked": 120.0, "given": 38.0, "told": 28, "bound": "handoff", "least": 60.0},
            },
        },
    ]
    (session / "session.json").write_text(json.dumps({"lessons": rows}))
    doc = usage.report(session)
    by = {i["iteration"]: i.get("forge") for i in doc["iterations"]}
    assert by[1] is None and by[2] == {
        "item": "m-x.c.s2",
        "status": "done",
        "seconds": 5400.0,
        "usd": 11.25,
        "wave": {"m-y.c.s2": "done", "m-z.c.s2": "timeout", "m-w.c.s2": "deferred"},
    }
    assert by[3] == {"item": "m-y.c.s2", "status": "done", "pinned": 2} and by[5]["why"].startswith("KernelForge")
    assert doc["forges"] == {"ran": 4, "seconds": 12600.0, "usd": 11.25}, (
        "a wave of three forges is 3 and its wall time is counted once; one deferred was not started; a pinned "
        "result read, a skip, a call whose command only read (`read`) and a forge that waited for the next job "
        "ran no forge, and add no seconds"
    )
    assert by[6] == {"item": "m-x.c.s3", "status": "done", "seconds": 10.1, "read": True}
    assert by[7] == {"item": "m-z.c.s3", "status": "waits", "why": "the hand-off time leaves it 38 min"}
    assert not interface.validate(doc, json.loads((interface.SCHEMA_DIR / "usage.schema.json").read_text()))
    assert "Forges (a kernel lane's S2 and S3 done by a command): 4 ran, 3.5 h, 11.25 USD" in usage.text(doc)


def test_one_ready_rewrite_takes_the_lane_as_it_always_did(tmp_path, monkeypatch):
    root, c, s = _world(tmp_path, kernel_forge="auto")
    c.config.update(CONFIG)
    fake = WaveForge(root)
    monkeypatch.setitem(sys.modules, "arbor.forge", fake)
    import arbor

    monkeypatch.setattr(arbor, "forge", fake, raising=False)
    d.advance(c, s, root)
    lane = _map(root)
    assert lane["parked"]["turn"] is False and lane["parked"]["limit"] == 4 and "group" not in _record(root)
    assert stretch.wave_peers(c, s, root, lane) == []


def test_a_forge_s_cost_reaches_the_row_from_the_module_itself(tmp_path, monkeypatch):
    """arbor/forge.py as it is, a shell script as the forge: what its report says it cost is on the row's forge."""
    from arbor import forge as real
    from arbor.records import usage
    from arbor.tests.test_forge_lane import _lane_at_s2

    root, c, s = _lane_at_s2(tmp_path)
    c.config["policy"]["kernel_forge"] = "auto"
    script = tmp_path / "forge.sh"
    script.write_text(
        "#!/bin/bash" + chr(10) + "printf '%s' '" + '{"stage": "S2", "measured": {"correct": true}, '
        '"cost": {"usd": 1.25, "calls": 4, "source": "its own file"}}' + '\' > "$1"' + chr(10)
    )
    config = {
        "docker_container": "@host",
        "gpu_ids": "0",
        "forge": {"command": f"bash {script} {{report}}", "minutes": 1},
    }
    monkeypatch.setattr(real, "POLL_S", 0.05)
    state = CampaignState(iteration=3)
    got = claude_loop._forge_step(c, state, config, root, 3, _map(root))
    assert got["forged"] and state.iteration_notes["forge"]["status"] == "done"
    assert state.iteration_notes["forge"]["cost"] == {"usd": 1.25, "calls": 4, "source": "its own file"}
    assert usage._forged({"forge": state.iteration_notes["forge"]})["usd"] == 1.25


def test_a_pack_that_sets_the_forge_s_knob_checks_clean():
    """The pack check names every policy key Arbor reads: one it does not know is said to do nothing, and a person
    who follows that takes the forge out."""
    from arbor.pack import schema

    assert schema.keys()["policy.kernel_forge"].kind == "str"


def test_without_a_forge_no_group_is_formed(world):
    root, c, s, forge = world
    forge.on = False
    d.advance(c, s, root)
    assert _on(root) == "m-x" and _map(root)["parked"]["turn"] is False and "group" not in _record(root)
    _pass((root, c, s), 2, "m-x.s1")
    assert _on(root) == "m-x", "a started rewrite is finished before another is begun"


def _attempts(root, rewrite: str, item: str) -> list[dict]:
    """An item's attempts, from the stretch that is on its rewrite or from what the lane found for it."""
    here = (stages.load(root) or {}).get("items", {}).get(item, {}).get("attempts")
    if here:
        return here
    found = next(x for x in stretch.campaign_map(_map(root))["directions"] if x["id"] == rewrite)
    return found["lane_state"]["stages"][item]["attempts"]


def _declared(w, it, item, artifacts, started=None):
    """Iteration ``it``: ``item`` declared passed citing ``artifacts``, booked as a LEARN, then the next advance."""
    from arbor.tests.test_stages import _row, _stage

    root, c, s = w
    d.apply_output(d.Run(c, s, root), _stage(item, "pass", {"region_us": 104.0, "gap_x_gate": 4.0}, artifacts), it)
    s.lessons.append(_row(it, "PROBE", "LEARN", f"{item} — measured", started=started))
    s.iteration = it
    return d.advance(c, s, root)


def test_a_member_s_reference_stage_may_read_the_served_trace_an_earlier_member_took(world):
    """Nothing in the served tree changes between the members' reference turns, so one served trace is a true
    in-situ reference for each. The second member queried the first's trace, cited it, and was refused: the
    artifact was older than its iteration."""
    import os
    import time

    from arbor.tests.test_stages import _artifact

    root, c, s, _forge = world
    w = (root, c, s)
    d.advance(c, s, root)
    _pass(w, 2, "m-x.s1")
    took = d.verdict_row(s.lessons, 2)["started"]
    trace = _artifact(root, 2, "trace.db")
    os.utime(root / trace, (took + 5, took + 5))  # the first member's turn wrote it
    old = _artifact(root, 1, "before.db")
    os.utime(root / old, (took - 600, took - 600))  # and this is from before any reference stage
    assert _on(root) == "m-y"
    lane = _map(root)
    assert stages._reference_since(lane, stages.load(root), {"stage": "S1"}, s.lessons) == took
    assert stages._reference_since(lane, stages.load(root), {"stage": "S2"}, s.lessons) is None, "S1 only"
    kept = [*s.lessons, {"iteration": 3, "decision": "KEEP", "started": time.time()}]
    assert stages._reference_since(lane, stages.load(root), {"stage": "S1"}, kept) is None, "the tree has moved"

    _declared(w, 3, "m-y.s1", [trace, _artifact(root, 3, "query.txt")], started=time.time() - 10)

    tried = _attempts(root, "m-y", "m-y.s1")[-1]
    assert tried["harness"] == "pass" and tried["shared"] == [trace], tried
    # Citing only the earlier turn's trace is no reading of its own; an artifact from before it is stale as ever.
    assert _on(root) == "m-z"
    _declared(w, 4, "m-z.s1", [trace, old], started=time.time() - 10)
    tried = _attempts(root, "m-z", "m-z.s1")[-1]
    assert tried["harness"] == "refused" and tried["why"] == [
        f"artifact {old} was written before iteration 4 started",
        "every artifact it cites was written before iteration 4 started: a reference stage that reads an earlier "
        "one's trace cites its own reading of it too",
    ], tried["why"]


def test_a_member_late_with_its_reference_stage_goes_first_and_is_forged_in_the_same_wave(world):
    """Twice on a node the second member's reference stage did not pass in the first round, and the next round
    forged the first member alone: the late one's turn came after the wave. Its reference turn goes first now, and
    the wave takes it along."""
    root, c, s, forge = world
    w = (root, c, s)
    d.advance(c, s, root)
    _pass(w, 2, "m-x.s1")
    _declared(w, 3, "m-y.s1", [])  # refused: it cites nothing. Not an attempt.
    assert _attempts(root, "m-y", "m-y.s1")[-1]["harness"] == "refused"
    _pass(w, 4, "m-z.s1")

    assert _on(root) == "m-y", "the next round opens at once, and the turn that is not a forge's goes first"
    _pass(w, 13, "m-y.s1")
    assert _on(root) == "m-x" and stages.next_item(_map(root))["id"] == "m-x.c.s2"
    assert [p["id"] for p in stretch.wave_peers(c, s, root, _map(root))] == ["m-y.c.s2", "m-z.c.s2"], (
        "the member that passed its reference stage in this round is forged with the others"
    )
    state = CampaignState(iteration=14)
    assert claude_loop._forge_step(c, state, dict(CONFIG), root, 14, _map(root))["forged"]
    assert forge.waves == [["m-x.c.s2", "m-y.c.s2", "m-z.c.s2"]]
    s.lessons.append({"iteration": 14, "forge": state.iteration_notes["forge"]})
    _pass(w, 14, "m-x.c.s2", GOOD)
    assert _on(root) == "m-z"
    assert stretch.wave_peers(c, s, root, _map(root)) == [], "nobody is forged twice in a round"
    state = CampaignState(iteration=15)
    assert claude_loop._forge_step(c, state, dict(CONFIG), root, 15, _map(root))["forged"]
    assert state.iteration_notes["forge"]["pinned"] == 14 and len(forge.waves) == 1
    _pass(w, 15, "m-z.c.s2", GOOD)
    assert _on(root) == "m-x" and stages.next_item(_map(root))["id"] == "m-x.c.s3", (
        "the round is run (the late member had its turn, at its reference stage), and the next opens at once"
    )
    assert stages.forge_pinned(root, "m-y.c.s2", []), "and its forged result waits for its turn of this round"
    assert stages.forge_tried(s, "m-y.c.s2") == [("done", None, False)]


def test_the_fit_check_foresees_a_forge_that_starts_with_the_next_iteration(world, monkeypatch):
    """A stretch starts with its iteration, after the check that the iteration fits: the map still shows the
    campaign's increments when the check asks. It asked for an ordinary iteration, twenty minutes, and a wave
    started with 55 minutes left before the hand-off: two forges' cost and no kernel."""
    import time

    from arbor import component
    from arbor.tests.test_stages import _row

    root, c, s, forge = world
    w = (root, c, s)
    d.advance(c, s, root)
    for it, name in ((2, "x"), (3, "y")):
        _pass(w, it, f"m-{name}.s1")
    # The wave's round would follow the last reference stage at once. With eighty minutes before the hand-off the
    # forge does not fit, so no stretch starts and the map is the campaign's again.
    monkeypatch.setattr(component, "bound_of", lambda session: (time.time() + 4800, component.HANDOFF))
    _pass(w, 4, "m-z.s1")
    assert _on(root) is None and component.next_kind(c, s, root, root) == component.ITERATION_KIND, "it waits"
    monkeypatch.setattr(component, "bound_of", lambda session: (None, None))  # the next job: the round is due
    s.lessons.append(_row(12, "REVERT", "WIN", "m-a — another flag"))
    s.iteration = 12
    before = _map(root)
    assert stretch.next_forge(c, s, root, before, 13)["id"] == "m-x.c.s2"
    assert component.next_kind(c, s, root, root) == component.FORGE_KIND
    assert _map(root) == before and _on(root) is None, "asking changes nothing"
    # The estimate is the forge's bound and a turn, and it is no guess: with less left the iteration does not start.
    est, basis = component.estimate(s.lessons, component.FORGE_KIND, c.config)
    assert (est, basis) == ((30 + 60) * 60.0, component.FORGE_BASIS)
    ok, reason, line = component.gate(
        root,
        s.lessons,
        None,
        start=component.NextStart(
            handoff=time.time() + 55 * 60, kind=component.FORGE_KIND, guess_starts=True, config=c.config
        ),
    )
    assert not ok and reason == component.HANDED_OFF and "est 90 min" in line, line
    # A forge that waits for the next job while the increments run is an ordinary iteration, and so is a turn
    # that reads a pinned result.
    monkeypatch.setattr(component, "bound_of", lambda session: (time.time() + 4800, component.HANDOFF))
    assert component.next_kind(c, s, root, root) == component.ITERATION_KIND
    monkeypatch.setattr(component, "bound_of", lambda session: (None, None))
    forge.pinned_at = 12
    forge.pin("m-x.c.s2", GOOD)
    assert component.next_kind(c, s, root, root) == component.ITERATION_KIND


# ── in a fork, a stage the agent does is a turn to every rule of the lane ────────────────────────────────────────────
# A fork carries a rewrite's forge directory from its parent, no forge starts there, and the agent does the
# rewrite's forged stages (arbor/stages/ ``forge_carried``). The forge's own step knew; the lane's rules did not.
# In a real fork the stretch ended to wait for a job long enough for a forge, no stretch started, and the fit check
# gave the next iteration a forge's estimate: a job of two hours handed off after fifteen minutes, the stage not
# started.


def _carried(forge, reference: str) -> str:
    """The fork carried the forge directory of the rewrite whose reference stage is ``reference``."""
    why = f"the forge's directory forge/{reference} is another run's: this session is a fork"
    forge.carried = lambda session, task: why if (task or {}).get("reference") == reference else None
    return why


def test_in_a_fork_a_stage_the_agent_does_does_not_wait_for_a_job_long_enough_for_a_forge(world, monkeypatch):
    import time

    from arbor import component

    w, forge = _to_round_two(world)
    root, c, s = w
    # Eighty minutes before the hand-off: an ordinary iteration fits, and a forge does not.
    monkeypatch.setattr(component, "bound_of", lambda session: (time.time() + 4800, component.HANDOFF))
    lane = _map(root)
    assert "m-x.c.s2 is a forge" in stretch.forge_waits(stretch.Run(c, s, root), lane["parked"]["map"], lane=lane)
    _carried(forge, "m-x.s1")
    assert stretch.forge_waits(stretch.Run(c, s, root), lane["parked"]["map"], lane=lane) is None, "a turn, not a forge"
    assert component.next_kind(c, s, root, root) == component.ITERATION_KIND, "and a turn long, for the fit check"
    d.advance(c, s, root)
    assert _on(root) == "m-x" and stages.next_item(_map(root))["id"] == "m-x.c.s2", "the stretch goes on"


def test_in_a_fork_the_fit_check_and_the_stretch_s_start_take_the_agent_s_stage_for_a_turn(world, monkeypatch):
    import time

    from arbor import component
    from arbor.tests.test_stages import _row

    root, c, s, forge = world
    w = (root, c, s)
    d.advance(c, s, root)
    for it, name in ((2, "x"), (3, "y")):
        _pass(w, it, f"m-{name}.s1")
    monkeypatch.setattr(component, "bound_of", lambda session: (time.time() + 4800, component.HANDOFF))
    _pass(w, 4, "m-z.s1")
    assert _on(root) is None, "eighty minutes are left: the forge waits, and no stretch starts"
    doc = _map(root)
    rewrite = next(r for r, _items in stretch._ready(c, root, doc) if r["id"] == "m-x")
    assert "m-x.c.s2 is a forge" in stretch.forge_waits(stretch.Run(c, s, root), doc, rewrite=rewrite)
    monkeypatch.setattr(component, "bound_of", lambda session: (None, None))
    s.lessons.append(_row(12, "REVERT", "WIN", "m-a — another flag"))
    s.iteration = 12
    assert stretch.next_forge(c, s, root, doc, 13)["id"] == "m-x.c.s2", "with the time, a forge is ahead"
    by_id = {r["id"]: items for r, items in stretch._ready(c, root, doc)}
    assert stretch.keeps_lane(c, s, rewrite, by_id["m-x"]), "a forge's rewrite keeps the lane while it gets on"

    _carried(forge, "m-x.s1")
    monkeypatch.setattr(component, "bound_of", lambda session: (time.time() + 4800, component.HANDOFF))
    assert stretch.forge_waits(stretch.Run(c, s, root), doc, rewrite=rewrite) is None, "no forge to wait for"
    monkeypatch.setattr(component, "bound_of", lambda session: (None, None))
    ahead = stretch.next_forge(c, s, root, doc, 13)
    assert ahead is None or ahead["id"] != "m-x.c.s2", "the agent's stage is no forge ahead"
    # It takes no turn in the group either: a rewrite whose stage is the agent's has a stretch of its own.
    found = {r["id"]: items for r, items in stretch._ready(c, root, doc)}
    assert not stretch._grouped(s, rewrite, found["m-x"], root) and stretch._grouped(s, rewrite, found["m-x"])
    other = next(r for r, _items in stretch._ready(c, root, doc) if r["id"] == "m-y")
    assert stretch._grouped(s, other, found["m-y"], root), "the others are the forge's as before"
    # The lane's own walk hands the session to that rule: the group for the next round is the other two, and the
    # rewrite does not keep the lane as a forge's does.
    import copy

    trial = copy.deepcopy(doc)
    stretch._next(c, s, root, trial, 13)
    assert trial[stretch.RECORD][stretch.GROUP]["rewrites"] == ["m-y", "m-z"]
    assert not stretch.keeps_lane(c, s, rewrite, found["m-x"])


def test_a_wave_leaves_out_a_member_whose_forge_directory_a_fork_carried(world):
    w, forge = _to_round_two(world)
    root, c, s = w
    assert [p["id"] for p in stretch.wave_peers(c, s, root, _map(root), dict(CONFIG))] == ["m-y.c.s2", "m-z.c.s2"]
    _carried(forge, "m-y.s1")
    assert [p["id"] for p in stretch.wave_peers(c, s, root, _map(root), dict(CONFIG))] == ["m-z.c.s2"]


# ── with a forge, a rewrite the lane has started is not paced ─────────────────────────────────────────────────────────


def _forged_turn(w, forge, it, item, measured=GOOD):
    """Iteration ``it`` of a forged stage's turn: the harness's forge step, then the stage declared passed on what
    the forge's report measured."""
    root, c, s = w
    state = CampaignState(iteration=it)
    assert claude_loop._forge_step(c, state, dict(CONFIG), root, it, _map(root))["forged"]
    s.lessons.append({"iteration": it, "forge": state.iteration_notes["forge"]})
    forge.pin(item, measured)
    _pass(w, it, item, measured)


def test_a_forged_rewrite_goes_on_at_once_from_its_wave_to_its_read_to_the_tree(world):
    """Paced, a forged rewrite waited the cadence three times: before its wave, before the read of what the forge
    left, and before its tree stage. Its kernel sat finished and unread while the increments ran."""
    w, forge = _to_round_two(world)
    root, c, s = w
    it = 5
    for name in ("x", "y", "z"):  # the wave's round
        assert _on(root) == f"m-{name}"
        _forged_turn(w, forge, it, f"m-{name}.c.s2")
        it += 1
    assert forge.waves == [["m-x.c.s2", "m-y.c.s2", "m-z.c.s2"]]
    assert _on(root) == "m-x" and stages.next_item(_map(root))["id"] == "m-x.c.s3", "the read's round, at once"
    _forged_turn(w, forge, it, "m-x.c.s3", {"correct": True, "gap_share": 0.6})
    lane = _map(root)
    assert _on(root) == "m-x" and stages.next_item(lane)["id"] == "m-x.c.s4", "past S3 it goes to the tree at once"
    assert lane["parked"]["turn"] is False and lane["parked"]["limit"] is None, "alone, until its items are judged"
    assert not _increments(s), "no increment ran from S1 to the tree"


def test_the_cadence_paces_a_rewrite_whose_stage_went_back_to_the_agent(world):
    w, forge = _to_round_two(world)
    root, c, s = w
    found = {x["id"]: (x, items) for x, items in stretch._ready(c, root, stretch.campaign_map(_map(root)))}
    assert all(stretch.keeps_lane(c, s, *found[r]) for r in ("m-x", "m-y", "m-z")), "started, and the forge's"
    # A rewrite the lane has not started holds no lane, and is not paced either: its first turn is due in the
    # round its plan was written, with or without a forge.
    fresh = {k: v for k, v in found["m-y"][0].items() if k != "lane_state"}
    assert not stretch.keeps_lane(c, s, fresh, found["m-y"][1])
    assert stretch._due(c, s, stretch.campaign_map(_map(root)), fresh, found["m-y"][1])[0] is True
    # Two forges of a stage left nothing to judge: the agent does it, over many turns, and is paced as without one.
    s.lessons += [
        {"iteration": 13, "forge": {"item": "m-x.c.s2", "status": "failed"}},
        {"iteration": 14, "forge": {"item": "m-x.c.s2", "status": "timeout"}},
    ]
    assert stages.forge_gave_up(s, "m-x.c.s2") and not stretch.keeps_lane(c, s, *found["m-x"])
    assert stretch.keeps_lane(c, s, *found["m-y"])
    # Without a forge nothing changes: a started rewrite waits the cadence, as it always did.
    forge.on = False
    assert not stretch.keeps_lane(c, s, *found["m-y"])
    assert stretch._due(c, s, stretch.campaign_map(_map(root)), *found["m-y"])[0] is False


# ── a started rewrite that does not get on ───────────────────────────────────────────────────────────────────────────


def _idle(w, it, said="a turn that declared no stage"):
    """Iteration ``it`` of a stretch whose turn closes nothing: no stage declared, then the next advance."""
    root, c, s = w
    s.lessons.append(_row(it, "PROBE", "LEARN", said))
    s.iteration = it
    return d.advance(c, s, root)


def test_a_started_rewrite_that_closes_nothing_is_paced_again_and_an_increment_runs(world):
    """A turn that declares no stage, a pass that is refused, a forged kernel that fails its gate: each leaves the
    item open, and each can repeat. Due at once every time, such a group took every iteration of a run, and the
    increments, the round end and the map's update never ran."""
    root, c, s, _forge = world
    w = (root, c, s)
    d.advance(c, s, root)
    assert _on(root) == "m-x"
    for it in (2, 3, 4):
        _idle(w, it)
    assert _on(root) == "m-x", "one lost round is followed at once: a turn may fail once"
    for it in (5, 6, 7):
        _idle(w, it)
    assert _on(root) is None, "two rounds that closed nothing: the round waits the cadence, and the increments run"
    idle = {
        x["id"]: x["lane_state"]["idle"] for x in stretch.campaign_map(_map(root))["directions"] if x.get("lane_state")
    }
    assert idle == {"m-x": 2, "m-y": 2, "m-z": 2}
    for it in range(8, 8 + stretch.count(stretch.EVERY, c, s) - 1):
        _increment(w, it)
        assert _on(root) is None, f"iteration {it} is an increment's"
    assert len(_increments(s)) == stretch.count(stretch.EVERY, c, s) - 1
    last = 8 + stretch.count(stretch.EVERY, c, s) - 1
    _increment(w, last)
    assert _on(root) == "m-x", "the cadence's turn: paced, not dropped"
    _pass(w, last + 1, "m-x.s1")
    found = {x["id"]: x for x in stretch.campaign_map(_map(root))["directions"]}
    assert found["m-x"]["lane_state"]["idle"] == 0, "an item closed: it gets on again"


def test_a_member_that_gets_on_keeps_the_round_opening_at_once(world):
    """One member that closes nothing must not hold the others back."""
    root, c, s, _forge = world
    w = (root, c, s)
    d.advance(c, s, root)
    _idle(w, 2)  # round 1: m-x declares no stage
    _pass(w, 3, "m-y.s1")
    _pass(w, 4, "m-z.s1")
    assert _on(root) == "m-x", "round 2, the reference stage's turn first"
    _idle(w, 5)  # and again
    _idle(w, 6)  # m-y's and m-z's forged turns close nothing, once
    _idle(w, 7)
    by_id = {x["id"]: x for x in stretch.campaign_map(_map(root))["directions"] if x.get("lane_state")}
    assert {k: v["lane_state"]["idle"] for k, v in by_id.items()} == {"m-x": 2, "m-y": 1, "m-z": 1}
    assert not stretch.keeps_lane(c, s, by_id["m-x"], None)
    assert _on(root) == "m-x" and not _increments(s), "round 3 opened at once all the same: two members get on"
    for it in (8, 9, 10):
        _idle(w, it)
    assert _on(root) is None, "now none does: the cadence"


def test_a_single_rewrite_that_closes_nothing_in_its_stretch_waits_the_cadence(tmp_path, monkeypatch):
    """Alone, a stretch before S3 ended at its iterations and began again in the same pass."""
    root, c, s = _world(tmp_path, kernel_forge="auto")
    c.config.update(CONFIG)
    fake = WaveForge(root)
    monkeypatch.setitem(sys.modules, "arbor.forge", fake)
    import arbor

    monkeypatch.setattr(arbor, "forge", fake, raising=False)
    w = (root, c, s)
    d.advance(c, s, root)
    assert _on(root) == "m-x"
    limit = stretch.count(stretch.ITERATIONS, c, s)
    for it in range(2, 2 + limit):
        _idle(w, it)
    assert _on(root) is None, "its iterations are run and it closed nothing: the increments' turn"
    _increment(w, 2 + limit)
    assert _on(root) is None and len(_increments(s)) == 1


def test_a_plan_with_no_s3_goes_from_its_forged_stage_to_the_next_at_once(world):
    """`s1, f.s2, f.s5`: after the forged S2 the next item is the A/B. It is no group's stage and the rewrite is
    not past S3, so it waited the cadence with the forged kernel unserved."""
    w, _forge = _to_round_two(world)
    root, c, s = w
    found = {x["id"]: (x, items) for x, items in stretch._ready(c, root, stretch.campaign_map(_map(root)))}
    rewrite, items = found["m-y"]
    forged = {"id": "m-y.c.s2", "stage": "S2", "status": "done"}
    after = {
        **rewrite,
        "lane_state": {
            **rewrite["lane_state"],
            "directions": {**rewrite["lane_state"]["directions"], "m-y.c.s2": forged},
        },
    }
    short = [i for i in items if i["stage"] != "S3"]  # the plan's items without an S3
    nxt = stretch.turn_item(after, short)
    assert nxt is not None and nxt["stage"] not in stretch.GROUP_STAGES, "the item after the forged stage"
    assert stretch.keeps_lane(c, s, after, short)
    assert not stretch.keeps_lane(c, s, rewrite, [i for i in short if i["stage"] not in ("S1", "S2")]), (
        "nothing forged is behind it: not the forge's rule"
    )
