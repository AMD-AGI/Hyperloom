# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A kernel lane's forged stages, on the lane's side: the loop runs the forge before the turn at S2 and S3, and the
stage is judged by the forge's pinned report (arbor/policy/claude_loop.py ``_forge_step``, arbor/stages.py
``_forged``). The forge itself (arbor/forge.py) is stood in for by a fake here."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import directions as d
from arbor import outcome as oc
from arbor import stages, stretch
from arbor.forge import Pass as _Pass
from arbor.policy import claude_loop
from arbor.state import CampaignState
from arbor.tests.test_document import doc_campaign  # noqa: F401 - the fixture
from arbor.tests.test_stages import _artifact, _row, _stage
from arbor.tests.test_stretch import _map, _pass, _world


class Forge:
    """What arbor/forge.py exposes to the lane: ``wanted``, ``run``, ``record``, ``prompt_block``, and ``Pass``, the
    value a run is given its pass as (the real one)."""

    Pass = _Pass

    def __init__(self, session: Path, on: bool = True):
        self.session, self.on, self.calls, self.result = session, on, [], {"status": "done"}
        self.records: dict[str, dict] = {}
        self.script: list = []          # one callable per run, each returning that run's result; then ``result``
        self.unusable = None
        self.pinned_at = -1             # the iteration a pin is from; -1: never fresh, so each turn forges

    def wanted(self, campaign, state=None) -> bool:
        return self.on

    def settings(self, config) -> dict:
        return {"minutes": 30}

    def usable(self, config):
        return self.unusable

    def fresh(self, session_dir, item_id, since):
        rec = self.records.get(item_id)
        return rec if rec and int(rec.get("iteration") or -1) >= since else None

    def pin(self, item: str, measured: dict) -> dict:
        folder = self.session / "forge" / item
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"stage": item.rsplit(".", 1)[-1].upper(), "measured": measured, "summary": "forged"})
        (folder / "report.json").write_text(text)
        self.records[item] = {"report": str(folder / "report.json"), "sha256": hashlib.sha256(text.encode()).hexdigest(),
                              "iteration": self.pinned_at,
                              "measured": measured, "workspace": f"/w.kf/{item}", "item": item,
                              "artifacts": [f"/w.kf/{item}/kernel.py"]}       # a path this host does not hold
        return self.records[item]

    def run(self, at, item, *, card, bound_s) -> dict:
        self.calls.append({"item": item["id"], "task": item.get("forge_task"), "card": card, "bound_s": bound_s,
                           "gate": item.get("gate"), "snr": item.get("rewrite_snr_db")})
        return dict(self.script.pop(0)(item) if self.script else self.result)

    def record(self, session_dir, item_id):
        return self.records.get(item_id)

    def prompt_block(self, record) -> str:
        return f"The forge left its kernel at {record.get('workspace')} (item {record.get('item')})."


@pytest.fixture
def forge(tmp_path, monkeypatch):
    fake = Forge(tmp_path / "session")
    monkeypatch.setitem(sys.modules, "arbor.forge", fake)
    import arbor
    monkeypatch.setattr(arbor, "forge", fake, raising=False)
    return fake


# ── settle: the stage is judged by the forge's report ─────────────────────────────────────────────────────────────

GOOD = {"correct": True, "negative_control_fired": True, "snr_db": 45.0}
BAD = {"correct": False, "negative_control_fired": True, "snr_db": 12.0}


def _lane_at_s2(tmp_path):
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=4)
    d.advance(c, s, root)
    _pass(world, 2)                                    # m-x.s1 passed: the lane's next item is m-x.c.s2
    assert stages.next_item(_map(root))["id"] == "m-x.c.s2"
    return world


def _status(root, item: str) -> str:
    return next(x["status"] for x in _map(root)["directions"] if x["id"] == item)


def test_a_forged_item_is_judged_by_the_forge_s_report_and_never_by_what_its_turn_declared(tmp_path, forge):
    world = root, c, s = _lane_at_s2(tmp_path)
    forge.pin("m-x.c.s2", BAD)
    _pass(world, 3, "m-x.c.s2", GOOD)                  # the turn declares a pass with numbers that would clear it
    assert _status(root, "m-x.c.s2") == "open", "the forge's report does not clear the gate: no pass"
    attempt = stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]
    assert attempt["harness"] == "fail" and attempt["measured"] == BAD
    assert attempt["forge"]["declared"] == GOOD and attempt["forge"]["report"] == "forge/m-x.c.s2/report.json"
    assert attempt["forge"]["artifacts"] == ["/w.kf/m-x.c.s2/kernel.py"], "what the forge says it left: a note"

    forge.pin("m-x.c.s2", GOOD)
    _pass(world, 4, "m-x.c.s2", BAD)                   # and a turn that declares worse numbers changes nothing
    assert _status(root, "m-x.c.s2") == "done"
    last = stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]
    assert last["harness"] == "pass" and last["evidence"]["artifacts"][-1] == "forge/m-x.c.s2/report.json"


def test_a_report_that_is_not_the_one_pinned_judges_nothing(tmp_path, forge):
    world = root, c, s = _lane_at_s2(tmp_path)
    forge.pin("m-x.c.s2", GOOD)
    (root / "forge" / "m-x.c.s2" / "report.json").write_text(json.dumps({"measured": GOOD, "edited": True}))
    _pass(world, 3, "m-x.c.s2", GOOD)
    attempt = stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]
    assert attempt["harness"] == "refused" and "changed since it was pinned" in attempt["why"][0]
    assert _status(root, "m-x.c.s2") == "open"


def test_an_item_that_was_not_forged_is_judged_as_it_always_was(tmp_path, forge):
    world = root, c, s = _lane_at_s2(tmp_path)
    _pass(world, 3, "m-x.c.s2", GOOD)                  # no record for it: the declared numbers are the stage's
    assert _status(root, "m-x.c.s2") == "done"
    assert "forge" not in stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]


# ── the loop's step ───────────────────────────────────────────────────────────────────────────────────────────────

def _step(tmp_path, forge, monkeypatch, config=None, pin=None):
    world = root, c, s = _lane_at_s2(tmp_path)
    for item, measured in (pin or {}).items():
        forge.pin(item, measured)
    marks = []
    monkeypatch.setattr(claude_loop.component, "phase", lambda name, cap=None, **kw: marks.append((name, cap)))
    config = {"gpu_ids": "2,3", **(config or {})}
    state = CampaignState(iteration=3)
    got = claude_loop._forge_step(c, state, config, root, 3, _map(root))
    return got, state, marks, root, c


def test_at_a_forged_stage_the_forge_runs_before_the_turn_and_the_turn_is_told_what_it_left(tmp_path, forge,
                                                                                            monkeypatch):
    got, state, marks, root, c = _step(tmp_path, forge, monkeypatch, pin={"m-x.c.s2": GOOD})
    call = forge.calls[0]
    assert (call["item"], call["card"], call["bound_s"]) == ("m-x.c.s2", 2, 30 * 60.0), "its own bound, in minutes"
    assert call["task"]["reference"] == "m-x.s1" and call["task"]["artifacts"], "what the lane's S1 left"
    assert call["gate"] == {"require": ["correct"], "measure": "snr_db", "min": 30.0}, "the plan's gate for the item"
    assert marks == [("agent", 30 * 60.0)], "the heartbeat says the agent's phase, and when the forge would be stuck"
    assert got == {"block": "The forge left its kernel at /w.kf/m-x.c.s2 (item m-x.c.s2).", "forged": True}
    assert state.iteration_notes["forge"]["status"] == "done" and state.iteration_notes["forge"]["item"] == "m-x.c.s2"


@pytest.mark.parametrize("status,symptom,why,said,streak", [
    ("timeout", oc.FORGE_TIMEOUT, "stopped at 30 min", "m-x.c.s2: stopped at 30 min", oc.PLUS),
    ("failed", oc.FORGE_FAILED, "exit 1", "m-x.c.s2: exit 1", oc.PLUS),
    ("failed", oc.FORGE_FAILED, None, "m-x.c.s2: the forge left nothing to judge", oc.PLUS),
    ("stuck", oc.FORGE_STUCK, None, "m-x.c.s2: the forge did not stop and still holds its card", oc.HOLD),
])
def test_a_forge_that_left_nothing_to_judge_ends_the_iteration_with_no_turn(tmp_path, forge, monkeypatch, status,
                                                                             symptom, why, said, streak):
    forge.result = {"status": status, "why": why}
    got, state, _marks, _root, _c = _step(tmp_path, forge, monkeypatch)
    assert got == {"symptom": symptom, "why": said}
    out = oc.classify(oc.Obs("propose", symptom, candidate=False))
    assert out.verdict == oc.NO_CANDIDATE and out.stop == (symptom == oc.FORGE_STUCK)
    assert out.by == (oc.UNDETERMINED if symptom == oc.FORGE_STUCK else oc.HARNESS)
    assert out.streak == streak, "only a stop holds the streak; what bounds a forge is the lane's two tries"


def test_after_two_forges_that_left_nothing_the_agent_does_the_stage(tmp_path, forge, monkeypatch):
    world = root, c, s = _lane_at_s2(tmp_path)
    state = CampaignState(iteration=5)
    state.lessons = [{"iteration": 3, "forge": {"item": "m-x.c.s2", "status": "timeout"}},
                     {"iteration": 4, "forge": {"item": "m-x.c.s2", "status": "failed"}}]
    assert stages.forge_item(c, state, _map(root)) == (stages.next_item(_map(root)),
                                                       "2 forges of it left nothing to judge")
    got = claude_loop._forge_step(c, state, {}, root, 5, _map(root))
    assert not forge.calls and "forged" not in got, "the turn is the agent's, and it is told why no forge ran"
    assert "none ran for this stage: 2 forges of it left nothing to judge" in got["block"]
    assert state.iteration_notes["forge"] == {"item": "m-x.c.s2", "status": "skipped",
                                              "why": "2 forges of it left nothing to judge"}
    state.lessons.append({"iteration": 5, "forge": dict(state.iteration_notes["forge"])})
    assert stages.forge_item(c, state, _map(root))[1] == "2 forges of it left nothing to judge", "and it stays so"


def test_an_iteration_that_carries_a_forge_is_a_kind_of_its_own_for_the_estimate(tmp_path, forge):
    from arbor import component
    world = root, c, s = _lane_at_s2(tmp_path)
    state = CampaignState(iteration=3)
    assert component.next_kind(c, state, root, root) == component.FORGE_KIND
    rows = [{"ts": 1, "wall_s": 600.0},
            {"ts": 2, "wall_s": 7000.0, "forge": {"item": "m-x.c.s2", "status": "done", "seconds": 6400.0}},
            {"ts": 3, "wall_s": 500.0, "forge": {"item": "m-x.c.s2", "status": "skipped"}},
            {"ts": 4, "wall_s": 400.0, "forge": {"item": "m-x.c.s3", "status": "done", "seconds": 4.0}}]
    assert component.iteration_walls(rows, component.ITERATION_KIND) == [600.0, 500.0, 400.0], (
        "a skipped forge ran none, and one that read its S2's result in seconds is a turn long")
    assert component.iteration_walls(rows, component.FORGE_KIND) == [7000.0]
    assert component.estimate([], component.FORGE_KIND) == ((30 + 60) * 60.0, component.FORGE_BASIS), (
        "the stand-in's bound of 30 minutes and the default hour")
    forge.settings = lambda config: {"minutes": float(((config or {}).get("forge") or {}).get("minutes") or 30)}
    # With no forged iteration measured, a forge is its own bound and one ordinary iteration: the bound the config
    # states, and the turns this session measured. A fixed three hours held a forge of two back with 176 minutes
    # left, in a session whose turns took twenty.
    turns = [{"wall_s": 1000.0, "ts": float(n), "change": "m-a: a flag"} for n in (1, 2)]
    a_turn = component.estimate(turns, component.ITERATION_KIND)[0]
    assert a_turn == 1150.0
    assert component.estimate(turns, component.FORGE_KIND) == (forge.settings({})["minutes"] * 60 + a_turn, component.FORGE_BASIS)
    assert component.estimate(turns, component.FORGE_KIND, {"forge": {"minutes": 90}}) == (90 * 60 + a_turn, component.FORGE_BASIS)
    assert component.estimate([], component.FORGE_KIND, {"forge": {"minutes": 90}})[0] == (90 + 60) * 60.0
    assert component.estimate([*turns, *rows], component.FORGE_KIND, {"forge": {"minutes": 90}})[0] == 7000.0 * 1.15, (
        "a measured forge is the estimate, whatever the bound says")
    del forge.settings
    forge.reads = lambda config, session_dir, item: True
    assert component.next_kind(c, state, root, root) == component.ITERATION_KIND, "the forge will only read"
    del forge.reads
    forge.on = False
    assert component.next_kind(c, state, root, root) == component.ITERATION_KIND


def test_a_forge_s_estimate_is_never_under_the_least_a_forge_starts_with(forge):
    """A forge that ended early makes the sample short, and the next would be taken for as short. The fit checks
    (the stretch's and the driver's) read this estimate: held to the least, they hold a forge they see coming."""
    from arbor import component
    turns = [{"wall_s": 1000.0, "ts": float(n), "change": "m-a: a flag"} for n in (1, 2)]
    short = {"ts": 3.0, "wall_s": 2274.0, "forge": {"item": "m-x.c.s2", "status": "failed", "seconds": 2200.0}}
    long = {"ts": 4.0, "wall_s": 7000.0, "forge": {"item": "m-x.c.s2", "status": "done", "seconds": 6400.0}}
    config = {"forge": {"minutes": 120}}
    sampled = component.estimate([*turns, short], component.FORGE_KIND, config)
    assert sampled[0] == 2274.0 * 1.15 and "least" not in sampled[1], "a forge with no least: the sample, as before"
    forge.least_seconds = lambda config: 70 * 60.0
    a_turn = component.estimate([*turns, short], component.ITERATION_KIND)[0]
    assert component.forge_least_s([*turns, short], config) == 70 * 60.0 + a_turn
    assert component.estimate([*turns, short], component.FORGE_KIND, config) == (
        70 * 60.0 + a_turn, f"{sampled[1]}, held to the forge's least")
    assert component.estimate([*turns, long], component.FORGE_KIND, config)[0] == 7000.0 * 1.15, "a longer sample stands"
    assert component.estimate([*turns, short], component.FORGE_KIND) == sampled, "no campaign named: no least known"
    forge.least_seconds = lambda config: 0.0
    assert component.forge_least_s([*turns, short], config) == 0.0
    assert component.estimate([*turns, short], component.FORGE_KIND, config) == sampled


def test_the_forge_is_not_run_where_it_has_no_place(tmp_path, forge, monkeypatch):
    world = root, c, s = _lane_at_s2(tmp_path)
    state = CampaignState(iteration=3)
    lane = _map(root)
    forge.on = False
    assert claude_loop._forge_step(c, state, {}, root, 3, lane) is None, "the knob is off"
    forge.on = True
    assert claude_loop._forge_step(c, state, {}, root, 3, stretch.campaign_map(lane)) is None, "no lane"
    for entry in lane["directions"]:
        if entry["stage"] == "S1":
            entry["evidence"] = {"iterations": [2], "artifacts": []}
    got = claude_loop._forge_step(c, state, {}, root, 3, lane)
    assert not forge.calls and "forged" not in got and "S1 left no artifact" in got["block"]
    assert state.iteration_notes["forge"]["status"] == "skipped", "S1 left nothing for the forge to start from"


def test_a_pinned_result_no_attempt_has_judged_is_read_and_not_forged_again(tmp_path, forge, monkeypatch):
    world = root, c, s = _lane_at_s2(tmp_path)
    forge.pinned_at = 3                                # iteration 3's forge ended well; its turn then failed
    forge.pin("m-x.c.s2", GOOD)
    state = CampaignState(iteration=4)
    got = claude_loop._forge_step(c, state, {}, root, 4, _map(root))
    assert got == {"block": "The forge left its kernel at /w.kf/m-x.c.s2 (item m-x.c.s2).", "forged": True}
    assert not forge.calls, "the result of iteration 3 is read"
    assert state.iteration_notes["forge"]["pinned"] == 3 and state.iteration_notes["forge"]["status"] == "done"
    from arbor import component
    assert component.next_kind(c, state, root, root) == component.ITERATION_KIND, "a reading turn is a turn long"
    assert not component.forge_row({"forge": state.iteration_notes["forge"]})
    # Its report is older than the iteration that cites it, and judges the stage all the same: its sha256 holds.
    import os
    old = time.time() - 86400
    os.utime(root / "forge" / "m-x.c.s2" / "report.json", (old, old))
    _pass(world, 4, "m-x.c.s2", BAD)
    assert _status(root, "m-x.c.s2") == "done"
    # Judged at iteration 4, it is no longer fresh: a next attempt would forge anew.
    assert stages.forge_pinned(root, "m-x.c.s2") is None


def test_where_the_forge_cannot_run_the_agent_does_the_stage_and_the_row_says_why(tmp_path, forge, monkeypatch):
    forge.unusable = "KernelForge is not installed where the campaign's work runs"
    got, state, marks, _root, _c = _step(tmp_path, forge, monkeypatch)
    assert not forge.calls and not marks and "forged" not in got
    assert got["block"].startswith("## No forge for m-x.c.s2 (S2)") and forge.unusable in got["block"]
    assert state.iteration_notes["forge"] == {"item": "m-x.c.s2", "status": "skipped", "why": forge.unusable}


# ── the forge's least time ────────────────────────────────────────────────────────────────────────────────────────

def _bounded(forge, monkeypatch, left_min, bound="handoff", asks=120.0, least=60.0):
    """A forge that asks ``asks`` minutes and starts with ``least`` or more, where a host's time bound leaves the
    agent's phase ``left_min`` (None: no bound)."""
    forge.settings = lambda config: {"minutes": asks}
    forge.least_minutes = lambda config: least
    forge.command_minutes = lambda bound_s: max(1, int(max(bound_s - 600, bound_s / 2) // 60))
    left = None if left_min is None else left_min * 60.0
    monkeypatch.setattr(claude_loop.component, "phase_seconds", lambda config, name, *a, **kw: left)
    monkeypatch.setattr(claude_loop.component, "bound_name", lambda config, name, *a, **kw: bound)


def test_a_forge_a_host_s_bound_leaves_under_its_least_is_not_started_and_spends_no_attempt(tmp_path, forge,
                                                                                            monkeypatch, capsys):
    """A forge given 38 minutes of its 120 told its command 28: the campaign kept them all to finalize, ran no
    iteration, and the stage lost an attempt. It waits for the next job."""
    from arbor import component
    _bounded(forge, monkeypatch, 38)
    got, state, marks, root, c = _step(tmp_path, forge, monkeypatch)
    assert not forge.calls and not marks, "no forge ran, and the heartbeat was told of none"
    assert (got["bound"], got["seconds"]) == (component.HANDOFF, 38 * 60.0), "booked as the bound's cut"
    assert got["why"] == ("m-x.c.s2: the forge is not started: the hand-off time leaves it 38 min, so its command "
                          "would be told 28 min, and a forge starts with 60 or more (`forge.least_minutes`). It "
                          "waits for the next job, and its stage spends no attempt")
    note = state.iteration_notes["forge"]
    assert note == {"item": "m-x.c.s2", "status": "waits", "why": got["why"],
                    "minutes": {"asked": 120.0, "given": 38.0, "told": 28, "bound": "handoff", "least": 60.0}}
    assert got["why"] in capsys.readouterr().err
    # Its row is no try of the item's two, no forged iteration for the estimate, and the item is still the forge's.
    state.lessons += [{"iteration": n, "wall_s": 20.0, "forge": dict(note)} for n in (3, 4, 5)]
    assert stages.forge_gave_up(state, "m-x.c.s2") is None
    assert stages.forge_item(c, state, _map(root)) == (stages.next_item(_map(root)), None)
    assert not component.forge_row(state.lessons[-1])
    assert not stages.load(root)["items"].get("m-x.c.s2", {}).get("attempts"), "the stage spent no attempt"


def test_at_the_deadline_a_forge_under_its_least_is_not_started_either(tmp_path, forge, monkeypatch):
    from arbor import component
    _bounded(forge, monkeypatch, 38, bound=component.DEADLINE)
    got, state, _marks, _root, _c = _step(tmp_path, forge, monkeypatch)
    assert not forge.calls and got["bound"] == component.DEADLINE
    assert "the deadline leaves it 38 min" in got["why"] and "Nothing starts it before then" in got["why"]
    assert "next job" not in got["why"], "a deadline has none"


@pytest.mark.parametrize("left,given,told,says", [
    (70, 70.0, 60, "70 min of the 120 that `forge.minutes` asks (the hand-off time takes the rest); its command is "
                   "told 60 min"),
    (None, 120.0, 110, "120 min of the 120 that `forge.minutes` asks; its command is told 110 min"),
])
def test_a_forge_that_starts_says_what_it_got_of_what_it_asked_and_the_row_keeps_it(tmp_path, forge, monkeypatch,
                                                                                    capsys, left, given, told, says):
    """The log said "up to N min": a forge started with a third of its time read like any other."""
    _bounded(forge, monkeypatch, left)
    got, state, marks, _root, _c = _step(tmp_path, forge, monkeypatch, pin={"m-x.c.s2": GOOD})
    assert got["forged"] and forge.calls[0]["bound_s"] == given * 60.0 and marks == [("agent", given * 60.0)]
    assert f"[arbor] forge: m-x.c.s2 (S2) on card 2: {says}" in capsys.readouterr().err
    note = state.iteration_notes["forge"]
    assert note["status"] == "done" and note["minutes"] == {
        "asked": 120.0, "given": given, "told": told, **({"bound": "handoff"} if left else {}), "least": 60.0}


def test_a_call_that_only_reads_an_earlier_result_is_never_held_for_time(tmp_path, forge, monkeypatch):
    _bounded(forge, monkeypatch, 5)
    forge.reads = lambda config, session_dir, item: True
    got, state, _marks, _root, _c = _step(tmp_path, forge, monkeypatch, pin={"m-x.c.s2": GOOD})
    assert got["forged"] and len(forge.calls) == 1, "a read takes seconds"
    assert state.iteration_notes["forge"]["minutes"] == {"asked": 120.0, "given": 5.0, "told": 2, "bound": "handoff"}


def test_a_forge_with_no_least_starts_with_whatever_is_left_as_it_always_did(tmp_path, forge, monkeypatch):
    _bounded(forge, monkeypatch, 12, least=0.0)                 # a command of the config's own, with no key
    got, state, _marks, _root, _c = _step(tmp_path, forge, monkeypatch, pin={"m-x.c.s2": GOOD})
    assert got["forged"] and forge.calls[0]["bound_s"] == 12 * 60.0
    assert "least" not in state.iteration_notes["forge"]["minutes"]


def test_the_forge_is_given_the_rewrite_s_first_snr_bar_from_the_pinned_plan(tmp_path, forge, monkeypatch):
    """A later forged stage's gate is on speed: the SNR its kernel is held to is the plan's for the first one. It
    was read from a memo in the forge's workspace, which a turn or the forge's own agent can alter."""
    _got, _state, _marks, root, _c = _step(tmp_path, forge, monkeypatch, pin={"m-x.c.s2": GOOD})
    assert forge.calls[0]["snr"] == 30.0 == stages.rewrite_snr_db(stages.plan_items(root, _map(root)))
    speed = {"measure": "speedup", "min": 1.5}
    plan = [{"id": "s1", "gate": {"measure": "region_us"}}, {"id": "c.s2", "gate": {"measure": "snr_db", "min": 45}},
            {"id": "c.s3", "gate": speed}, {"id": "d.s2", "gate": {"measure": "snr_db", "min": 60}}]
    assert stages.rewrite_snr_db(plan) == 45.0, "the first, in plan order"
    by_id = {s["id"]: {**s, "index": 3 - k} for k, s in enumerate(plan)}
    assert stages.rewrite_snr_db(by_id) == 60.0, "a dict of the plan's items is read by each item's place"
    assert stages.rewrite_snr_db([{"gate": speed}]) is None and stages.rewrite_snr_db([]) is None
    for bad in ("45", True, float("nan"), -3, 0, None):
        assert stages.rewrite_snr_db([{"gate": {"measure": "snr_db", "min": bad}}]) is None, bad


def test_in_a_fork_the_agent_does_the_forged_stages_of_a_rewrite_whose_forge_directory_was_carried(tmp_path, forge,
                                                                                                     monkeypatch):
    """The fork's copy of the forge's directory is another run's workspace. No forge starts from it, the fit check
    takes the iteration for an ordinary one, and the row says why."""
    from arbor import component
    why = "the forge's directory forge/m-x.s1 is another run's: this session is a fork"
    asked = []
    forge.carried = lambda root, task: asked.append((str(root), (task or {}).get("reference"))) or why
    got, state, marks, root, c = _step(tmp_path, forge, monkeypatch)
    assert not forge.calls and not marks and "forged" not in got and why in got["block"]
    assert state.iteration_notes["forge"] == {"item": "m-x.c.s2", "status": "skipped", "why": why}
    assert asked[-1] == (str(root), "m-x.s1"), "asked by the rewrite's reference stage, in this session"
    assert stages.forge_item(c, state, _map(root)) == (stages.next_item(_map(root)), why)
    assert component.next_kind(c, state, root, root) == component.ITERATION_KIND, "no forge: a turn long"
    forge.carried = lambda root, task: None
    assert stages.forge_item(c, state, _map(root))[1] is None, "with the directory removed, the forge's again"


def test_a_turn_whose_forge_was_skipped_is_judged_by_its_own_numbers_whatever_an_earlier_forge_pinned(tmp_path,
                                                                                                         forge):
    """A fork holds what a forge of the item pinned before its checkpoint, beside a forge directory no forge starts
    from. The turn did the stage itself, and its row says the forge was skipped: the old report is not its
    evidence. Without the row's word the pin judges, as it always did."""
    world = root, c, s = _lane_at_s2(tmp_path)
    forge.pin("m-x.c.s2", BAD)                         # an earlier forge of the item, as the fork carried it

    def turn(it: int, skipped_for: str) -> dict:
        """The turn declares a pass with numbers that clear the gate; its row says which item's forge was skipped."""
        d.apply_output(d.Run(c, s, root), _stage("m-x.c.s2", "pass", GOOD, [_artifact(root, it)]), it)
        s.lessons.append({**_row(it, "PROBE", "LEARN", "m-x.c.s2 — measured"),
                          "forge": {"item": skipped_for, "status": "skipped", "why": "another run's directory"}})
        s.iteration = it
        d.advance(c, s, root)
        return stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]

    # A skip of ANOTHER item's forge frees nothing: this item's pinned report still judges.
    other = turn(3, "m-x.c.s3")
    assert other["harness"] == "fail" and other["measured"] == BAD and other["forge"]["declared"] == GOOD
    assert _status(root, "m-x.c.s2") == "open"
    attempt = turn(4, "m-x.c.s2")
    assert attempt["harness"] == "pass" and attempt["measured"] == GOOD and "forge" not in attempt
    assert _status(root, "m-x.c.s2") == "done"
    # The turn that wires the kernel is not told that "the forge left" one for a stage the agent did itself, though
    # the older forge's record of it is still there. A stage that passed on the forge's report is named as before.
    lane = _map(root)
    for entry in lane["directions"]:
        if entry["stage"] == "S3":
            entry["status"] = "done"
    forge.pin("m-x.c.s3", {"gap_share": 0.6})
    assert stages.next_item(lane)["stage"] == "S4" and forge.record(root, "m-x.c.s2")
    got = claude_loop._forge_step(c, CampaignState(iteration=6), {}, root, 6, lane)
    assert got == {"block": "The forge left its kernel at /w.kf/m-x.c.s3 (item m-x.c.s3)."}


def test_s4_s_turn_is_told_where_the_forge_left_the_kernel(tmp_path, forge, monkeypatch):
    world = root, c, s = _lane_at_s2(tmp_path)
    lane = _map(root)
    for entry in lane["directions"]:
        if entry["stage"] in ("S2", "S3"):
            entry["status"] = "done"
    forge.pin("m-x.c.s3", {"gap_share": 0.6})
    assert stages.next_item(lane)["stage"] == "S4"
    got = claude_loop._forge_step(c, CampaignState(iteration=5), {}, root, 5, lane)
    assert got == {"block": "The forge left its kernel at /w.kf/m-x.c.s3 (item m-x.c.s3)."}
    assert not forge.calls, "nothing is forged at S4"


def test_a_stuck_forge_s_stop_is_cleared_as_a_stuck_server_s_is(tmp_path, monkeypatch):
    """No ``clear`` message takes it; a start sets it aside once the forge is gone and the cards are free."""
    import os
    from arbor import component, master
    session = tmp_path / "s"
    (session / "forge" / "m-x.s1").mkdir(parents=True)
    aborted = session / "ABORTED.md"
    aborted.write_text("# Harness failure\n\nCause: forge_stuck (undetermined)\n")
    ok, why = component.clearable(session)
    assert not ok and "forge did not stop" in why
    campaign = SimpleNamespace(config={"docker_container": "@host", "gpu_ids": "0"})
    held = []
    monkeypatch.setattr(claude_loop, "_lease_held", lambda *a: held[0] if held else "")
    pid = session / "forge" / "m-x.s1" / "forge.pid"
    import subprocess
    forge_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)",
                                   str(session / "forge" / "m-x.s1" / "workspace")])
    try:
        pid.write_text(str(forge_proc.pid))                # the forge still runs: its command names its directory
        assert master.clear_stuck_forge(campaign, session) is None and aborted.exists()
    finally:
        forge_proc.kill()
        forge_proc.wait()
    held.append("card 0 is held by another process")       # it is gone, and a card is still held
    assert master.clear_stuck_forge(campaign, session) is None and aborted.exists()
    held.clear()
    pid.write_text(str(os.getpid()))                       # a pid file from another node: alive here, no forge
    moved = master.clear_stuck_forge(campaign, session)
    assert moved.startswith("ABORTED-forge-") and not aborted.exists() and (session / moved).exists()
    (session / "ABORTED.md").write_text("# Harness failure\n\nCause: harness_error (harness)\n")
    assert master.clear_stuck_forge(campaign, session) is None, "another stop is not this rule's"


# ── the reference stage, with a forge on ──────────────────────────────────────────────────────────────────────────

def test_the_reference_stage_s_turn_is_told_a_forge_is_on(tmp_path, forge):
    """The turn cannot see the policy: with a forge its prompt says what the reference stage must leave."""
    root, c, s = _world(tmp_path, kernel_lane_iterations=4)
    d.advance(c, s, root)
    lane = _map(root)
    assert stages.next_item(lane)["stage"] == "S1"
    told = stages.render(lane, s, c)
    assert "**A forge does this rewrite's S2 and S3**" in told and "`driver.py`" in told and "`forge.md`" in told
    assert "`check: " not in told, "the plan's gates require no flag of the driver's"
    forge.unusable = "KernelForge is not installed where the campaign's work runs"
    assert "A forge does this rewrite" not in stages.render(lane, s, c), "no forge will run: the stages are the agent's"
    forge.unusable, forge.on = None, False
    assert "A forge does this rewrite" not in stages.render(lane, s, c)


def test_the_reference_stage_s_turn_is_told_the_checks_its_driver_prints(tmp_path, forge):
    """A flag the plan's S2 requires beyond the adapter's own is the driver's to print, which S1 writes."""
    root, c, s = _world(tmp_path, kernel_lane_iterations=4)
    plan = tmp_path / "dossier" / "11.u1-plan-x.md"
    plan.write_text(plan.read_text().replace('"require": ["correct"]', '"require": ["correct", "topk_identical"]'))
    d.advance(c, s, root)
    assert "it prints `check: topk_identical True|False`" in stages.render(_map(root), s, c)
    c.config["forge"] = {"command": "my-forge --item {item} --report {report}"}
    told = stages.render(_map(root), s, c)
    assert "**A forge does this rewrite's S2 and S3**" in told and "`check: " not in told, \
        "a forge command of its own reads no driver's checks"


def _reference_world(tmp_path, monkeypatch):
    """A campaign's stretch at its reference stage, with arbor/forge.py as it is, its default command, and
    KernelForge taken to be in the container. ``declare(it, measured, bench)`` is iteration ``it``'s S1 turn: it
    leaves the forge's task (and the driver's bench output, when given) and declares a pass."""
    from arbor import forge as real
    from arbor.tests.test_stages import _row
    monkeypatch.setattr(real, "usable", lambda config: None)
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=9)
    c.config["policy"]["kernel_forge"] = "auto"
    d.advance(c, s, root)

    def declare(it, measured, bench=None, files=("attn_kernel.py", "driver.py", "graph_harness.py", "program.md")):
        task = root / f"iter_{it}"
        task.mkdir(parents=True, exist_ok=True)
        for name in files:
            (task / name).write_text("# the forge's task" + chr(10))
        cited = [f"iter_{it}/{name}" for name in files]
        if bench is not None:
            (task / "driver_bench.txt").write_text("".join(f"case_ms: {name} 1.0" + chr(10) for name in bench))
            cited.append(f"iter_{it}/driver_bench.txt")
        d.apply_output(d.Run(c, s, root), _stage("m-x.s1", "pass", measured, cited), it)
        s.lessons.append(_row(it, "PROBE", "LEARN", "m-x.s1 — measured"))
        s.iteration = it
        d.advance(c, s, root)
        return stages.load(root)["items"]["m-x.s1"]["attempts"][-1]

    return world, declare


HELD = {"region_us": 104.0, "gap_x_gate": 4.0, "region_us_in_situ": 100.0}


def test_a_reference_stage_that_leaves_no_task_for_the_forge_does_not_pass(tmp_path, monkeypatch):
    """arbor/forge.py as it is, the default command: an S1 pass whose artifacts no forge can start from is
    refused with the reason, and one that leaves the task passes."""
    (root, c, s), declare = _reference_world(tmp_path, monkeypatch)
    tried = declare(2, HELD, files=("ref.json",))          # the reference reproduces, and its artifact is a .json
    assert tried["harness"] == "refused" and "cannot start from what this stage cites" in tried["why"][0]
    assert "driver.py" in tried["why"][0] and _status(root, "m-x.s1") == "open"

    assert declare(3, HELD)["harness"] == "pass" and _status(root, "m-x.s1") == "done"
    # A task that cannot start is a forge skipped, with the reason, never a forge that failed.
    (root / "iter_3" / "driver.py").unlink()
    state = CampaignState(iteration=4)
    got = claude_loop._forge_step(c, state, {"docker_container": "@host"}, root, 4, _map(root))
    assert state.iteration_notes["forge"]["status"] == "skipped" and "driver.py" in state.iteration_notes["forge"]["why"]
    assert "forged" not in got and "none ran for this stage" in got["block"]


def test_with_a_forge_the_reference_is_held_to_the_server_of_this_session(tmp_path, monkeypatch):
    """A driver can reproduce the plan's figure and time twice what the server spends: the forge would then beat a
    reference nobody serves. The reference stage declares the in-situ reading, and the harness holds it to that."""
    (root, c, s), declare = _reference_world(tmp_path, monkeypatch)
    told = stages.render(_map(root), s, c)
    assert "declare the same quantity from it as `region_us_in_situ`" in told and "at least 2 cases" in told

    tried = declare(2, {"region_us": 104.0, "gap_x_gate": 4.0})      # within the plan's reference: 100, 10 %
    assert tried["harness"] == "refused" and "declare `region_us_in_situ` in `measured`" in tried["why"][0]

    tried = declare(3, {"region_us": 104.0, "gap_x_gate": 4.0, "region_us_in_situ": 50.0})
    assert tried["harness"] == "fail", "an attempt, with why: the gate's own figure held, the server's did not"
    assert tried["why"] == ["region_us 104.0 is 108.0 % from its in-situ reading 50.0 (`region_us_in_situ`, "
                            "tolerance 10 %): the driver does not time what the server runs, and a forge would "
                            "optimise against it"]
    assert _status(root, "m-x.s1") == "open"

    assert declare(4, HELD)["harness"] == "pass" and _status(root, "m-x.s1") == "done"


def test_with_a_forge_a_stale_plan_figure_fails_nothing_and_is_noted(tmp_path, monkeypatch):
    """The driver and the server of this session agree; the plan's reference is from an earlier campaign and is
    off by more than the tolerance. The stage is held to the server, and passes."""
    (root, c, s), declare = _reference_world(tmp_path, monkeypatch)
    tried = declare(2, {"region_us": 150.0, "gap_x_gate": 4.0, "region_us_in_situ": 148.0})    # the plan says 100
    assert tried["harness"] == "pass" and tried["why"] == [] and _status(root, "m-x.s1") == "done"
    assert tried["plan_reference"] == {"reference": 100.0, "off_pct": 50.0}
    # Without the measure itself the in-situ reading holds nothing: the stage fails, as a gate without its number.
    (tmp_path / "again").mkdir()
    (root2, c2, s2), declare2 = _reference_world(tmp_path / "again", monkeypatch)
    tried = declare2(2, {"gap_x_gate": 4.0, "region_us_in_situ": 148.0})
    assert tried["harness"] == "fail" and tried["why"] == ["measured has no number for region_us"]


def test_without_a_forge_the_plan_s_figure_is_the_gate(tmp_path):
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=4)
    d.advance(c, s, root)
    _pass(world, 2, measured={"region_us": 150.0, "gap_x_gate": 4.0, "region_us_in_situ": 148.0})
    tried = stages.load(root)["items"]["m-x.s1"]["attempts"][-1]
    assert tried["harness"] == "fail" and "from the reference 100.0" in tried["why"][0] and "plan_reference" not in tried


def test_with_a_forge_a_driver_that_times_one_case_does_not_pass(tmp_path, monkeypatch):
    (root, c, s), declare = _reference_world(tmp_path, monkeypatch)
    tried = declare(2, HELD, bench=("rows64_ctx2k", "rows64_ctx2k"))
    assert tried["harness"] == "refused" and "its task times 1 case" in tried["why"][0]
    assert "at least 2" in tried["why"][0] and _status(root, "m-x.s1") == "open"
    assert declare(3, HELD, bench=("rows30_ctx1k", "rows64_ctx2k", "rows80_ctx4k"))["harness"] == "pass"


def test_without_a_forge_the_reference_stage_is_judged_as_it_always_was(tmp_path):
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=4)
    d.advance(c, s, root)
    assert "in_situ" not in stages.render(_map(root), s, c)
    _pass(world, 2)                                        # no in-situ reading, a .json for its artifact
    assert _status(root, "m-x.s1") == "done"


# ── a whole lane, as the driver runs it ───────────────────────────────────────────────────────────────────────────

FORGED_PLAN = """# Kernel plan: the draft's switch

## Items

ITEMS: [
 {"id": "s1", "stage": "S1", "title": "Reference", "gate": {"require": ["reference"]}},
 {"id": "c.s2", "stage": "S2", "title": "Correct", "after": ["s1"],
  "gate": {"require": ["correct"], "measure": "snr_db", "min": 30.0}},
 {"id": "c.s4", "stage": "S4", "title": "In tree, off", "after": ["c.s2"], "gate": {"require": ["switch_default_off"]}},
 {"id": "c.s5", "stage": "S5", "title": "The A/B", "after": ["c.s4"]}]
"""


def test_a_seeded_lane_runs_its_forged_stage_through_the_driver(doc_campaign, forge, tmp_path, monkeypatch):
    """run_iteration with a scripted agent and a stand-in forge: S1 by the agent, S2 by the forge (stopped at its
    bound once, then done), S4 told where the kernel is, S5, and the lane closes."""
    cfg, root, session, ws, edits = doc_campaign
    forge.session = session
    prompts = []
    real = claude_loop._run_claude

    async def seen(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "agent":
            prompts.append(prompt)
        return await real(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.propose, "_run_claude", seen)
    monkeypatch.setattr(claude_loop.ruling, "_run_claude", seen)
    plan = tmp_path / "11.u1-plan-doc.md"
    plan.write_text(FORGED_PLAN)
    stages.seed(cfg, "m-doc", plan)

    def artifact(it, name):
        p = session / f"iter_{it}" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
        return f"iter_{it}/{name}"

    def s1(draft):
        return ('LEDGER: {"id": "f-ref", "type": "FACT", "claim": "the reference reproduces"}\n'
                + _stage("m-doc.s1", "pass", {"reference": True}, [artifact(1, "ref.json")], ["f-ref"])
                + "\nDONE: m-doc.s1 — measured the reference\nINTENT: LEARN")

    def s2(draft):                    # the turn after the forge: it declares the stage, with numbers of its own
        return (_stage("m-doc.c.s2", "pass", {"correct": True, "snr_db": 99.0})
                + "\nDONE: m-doc.c.s2 — the forge's kernel\nINTENT: LEARN")

    def s4(draft):
        draft.write_text(draft.read_text() + "\n## 1. Switch\n\nOff.\n")
        return (_stage("m-doc.c.s4", "pass", {"switch_default_off": True}, [artifact(4, "switch.json")])
                + "\nDONE: m-doc.c.s4 — the switch, off by default\nINTENT: FIX")

    def s5(draft):
        draft.write_text(draft.read_text() + "\n## 2. On\n\nOn.\n")
        return "DONE: m-doc.c.s5 — turn it on\nINTENT: WIN"

    edits += [s1, s2, s4, s5]
    forge.script = [lambda item: {"status": "timeout", "why": "1800 s"},
                    lambda item: forge.pin(item["id"], GOOD) and {"status": "done", "seconds": 12.0}]
    results = [claude_loop.run_iteration(str(cfg), str(root), str(session), n) for n in range(1, 7)]
    assert [r["decision"] for r in results] == ["PROBE", "INVALID", "PROBE", "KEEP", "KEEP", "STOPPED"], "a forged turn is a finding"
    assert not edits and len(prompts) == 4, "the iteration whose forge was stopped ran no agent"
    assert [c["item"] for c in forge.calls] == ["m-doc.c.s2", "m-doc.c.s2"], "S1, S4 and S5 are not forged"
    assert forge.calls[0]["task"]["artifacts"] == ["iter_1/ref.json"] and forge.calls[0]["task"]["iteration"] == 1
    told = "The forge left its kernel at /w.kf/m-doc.c.s2 (item m-doc.c.s2)."
    assert told not in prompts[0] and told in prompts[1] and told in prompts[2] and told not in prompts[3]

    rows = {r["iteration"]: r for r in CampaignState.load(session / "session.json").lessons if r.get("iteration")}
    assert rows[2]["cause"] == oc.FORGE_TIMEOUT and rows[2]["by"] == oc.HARNESS
    assert rows[2]["forge"] == {"item": "m-doc.c.s2", "status": "timeout",
                                "minutes": {"asked": 30.0, "given": 30.0, "told": 30}}
    assert "m-doc.c.s2: 1800 s" in rows[2]["reason"]
    assert rows[3]["forge"]["status"] == "done" and rows[3]["forge"]["seconds"] == 12.0
    st = stages.load(session)
    attempts = st["items"]["m-doc.c.s2"]["attempts"]
    assert [a["harness"] for a in attempts] == ["pass"], "a forge that left nothing to judge is no attempt"
    assert attempts[0]["measured"] == GOOD and attempts[0]["forge"]["declared"] == {"correct": True, "snr_db": 99.0}
    assert (session / "STOP").read_text().startswith("lane-closed:")


def test_through_the_driver_a_forge_under_its_least_waits_and_the_next_job_s_forge_runs(doc_campaign, forge, tmp_path,
                                                                                        monkeypatch):
    """The hand-off time leaves the forge 38 minutes of its 120: the iteration is the bound's cut, with no forge, no
    turn and no attempt of the stage. In the next job the forge has its time and runs."""
    from arbor import component
    cfg, root, session, ws, edits = doc_campaign
    forge.session = session
    prompts, left = [], {}
    real = claude_loop._run_claude

    async def seen(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        if label == "agent":
            prompts.append(prompt)
        return await real(prompt, cwd, allowed_tools, label=label, asks=asks)

    monkeypatch.setattr(claude_loop.propose, "_run_claude", seen)
    real_left, real_name = component.phase_seconds, component.bound_name
    monkeypatch.setattr(component, "phase_seconds",
                        lambda config, name, *a, **kw: left[name] if name in left else real_left(config, name, *a, **kw))
    monkeypatch.setattr(component, "bound_name", lambda config, name, *a, **kw: (
        component.HANDOFF if name in left else real_name(config, name, *a, **kw)))
    forge.settings = lambda config: {"minutes": 120.0}
    forge.least_minutes = lambda config: 60.0
    forge.command_minutes = lambda bound_s: max(1, int(max(bound_s - 600, bound_s / 2) // 60))
    plan = tmp_path / "11.u1-plan-doc.md"
    plan.write_text(FORGED_PLAN)
    stages.seed(cfg, "m-doc", plan)

    def s1(draft):
        p = session / "iter_1" / "ref.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
        return ('LEDGER: {"id": "f-ref", "type": "FACT", "claim": "the reference reproduces"}\n'
                + _stage("m-doc.s1", "pass", {"reference": True}, ["iter_1/ref.json"], ["f-ref"])
                + "\nDONE: m-doc.s1 — measured the reference\nINTENT: LEARN")

    def s2(draft):
        return (_stage("m-doc.c.s2", "pass", {"correct": True, "snr_db": 99.0})
                + "\nDONE: m-doc.c.s2 — the forge's kernel\nINTENT: LEARN")

    edits += [s1, s2]
    forge.script = [lambda item: forge.pin(item["id"], GOOD) and {"status": "done", "seconds": 12.0}]
    claude_loop.run_iteration(str(cfg), str(root), str(session), 1)
    left["agent"] = 38 * 60.0
    waited = claude_loop.run_iteration(str(cfg), str(root), str(session), 2)
    assert waited["decision"] == "INVALID" and not forge.calls and len(prompts) == 1, "no forge and no turn"
    assert not (stages.load(session)["items"].get("m-doc.c.s2") or {}).get("attempts"), "the wait spent no attempt"
    left.clear()                                             # the next job
    claude_loop.run_iteration(str(cfg), str(root), str(session), 3)

    state = CampaignState.load(session / "session.json")
    rows = {r["iteration"]: r for r in state.lessons if r.get("iteration")}
    assert rows[2]["cause"] == oc.HANDOFF and rows[2]["verdict"] == oc.NO_CANDIDATE
    assert rows[2]["forge"]["status"] == "waits" and rows[2]["forge"]["minutes"] == {
        "asked": 120.0, "given": 38.0, "told": 28, "bound": "handoff", "least": 60.0}
    assert "the forge is not started: the hand-off time leaves it 38 min" in rows[2]["reason"]
    assert [c["item"] for c in forge.calls] == ["m-doc.c.s2"] and forge.calls[0]["snr"] == 30.0
    assert rows[3]["forge"]["status"] == "done" and rows[3]["forge"]["minutes"]["given"] == 120.0
    assert len(prompts) == 2 and stages.forge_gave_up(state, "m-doc.c.s2") is None, "the wait was no try of its two"


# ── the module itself, with a shell script as the forge ───────────────────────────────────────────────────────────

SCRIPT = r"""#!/bin/bash
# forge.sh MODEFILE WORKSPACE REPORT ITEM: what the forge does this time is the mode file's word
mode=$(cat "$1"); work=$2; report=$3
echo "$mode" >> "$work/runs.log"
cp "$4" "$work/item.seen"
case "$mode" in
  low)  printf '{"stage": "S2", "measured": {"correct": true, "snr_db": 12.0}, "summary": "noisy"}' > "$report" ;;
  slow) exec sleep 600 ;;
  good) echo KERNEL > "$work/kernel.py"
        printf '{"stage": "S2", "measured": {"correct": true, "negative_control_fired": true, "snr_db": 45.0}, "artifacts": ["%s/kernel.py"], "summary": "matched"}' "$work" > "$report" ;;
esac
"""


def test_a_shell_script_as_the_forge_through_the_driver(doc_campaign, tmp_path, monkeypatch):
    """arbor/forge.py as it is, on this host: a report that does not clear the gate is a failed attempt with the
    gate's reason, a forge past its bound is stopped and the iteration is NOT MEASURED, and a report that clears
    the gate passes the stage, whatever the turns declared."""
    from arbor import forge as real
    cfg, root, session, ws, edits = doc_campaign
    script, mode = tmp_path / "forge.sh", tmp_path / "mode"
    script.write_text(SCRIPT)
    config = json.loads(cfg.read_text())
    config.update(policy={"kernel_forge": "auto"},
                  forge={"command": f"bash {script} {mode} {{workspace}} {{report}} {{item}}", "minutes": 0.05})
    cfg.write_text(json.dumps(config))
    monkeypatch.setattr(real, "POLL_S", 0.05)
    plan = tmp_path / "11.u1-plan-doc.md"
    plan.write_text(FORGED_PLAN)
    stages.seed(cfg, "m-doc", plan)

    def artifact(it, name):
        path = session / f"iter_{it}" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        return f"iter_{it}/{name}"

    def s1(draft):
        return ('LEDGER: {"id": "f-ref", "type": "FACT", "claim": "the reference reproduces"}\n'
                + _stage("m-doc.s1", "pass", {"reference": True}, [artifact(1, "ref.json")], ["f-ref"])
                + "\nDONE: m-doc.s1 — measured the reference\nINTENT: LEARN")

    def s2(draft):
        return (_stage("m-doc.c.s2", "pass", {"correct": True, "snr_db": 99.0})
                + "\nDONE: m-doc.c.s2 — the forge's kernel\nINTENT: LEARN")

    def run(n, how=None):
        if how:
            mode.write_text(how)
        return claude_loop.run_iteration(str(cfg), str(root), str(session), n)["decision"]

    def s4(draft):
        draft.write_text(draft.read_text() + "\n## 1. Switch\n\nOff.\n")
        return (_stage("m-doc.c.s4", "pass", {"switch_default_off": True}, [artifact(5, "switch.json")])
                + "\nDONE: m-doc.c.s4 — the switch, off by default\nINTENT: FIX")

    edits += [s1, s2, s2, s4]
    assert [run(1), run(2, "low"), run(3, "slow"), run(4, "good"), run(5)] == ["PROBE", "PROBE", "INVALID", "PROBE",
                                                                              "KEEP"]
    assert not edits, "the stopped forge's iteration ran no agent"
    home = session / "forge" / "m-doc.s1"
    assert (home / "workspace" / "runs.log").read_text().split() == ["low", "slow", "good"]
    assert (home / "task" / "ref.json").exists(), "the forge started from what the lane's S1 left"
    seen = json.loads((home / "workspace" / "item.seen").read_text())
    assert seen["id"] == "m-doc.c.s2" and seen["gate"]["measure"] == "snr_db" and "forge_task" not in seen
    attempts = stages.load(session)["items"]["m-doc.c.s2"]["attempts"]
    assert [a["harness"] for a in attempts] == ["fail", "pass"]
    assert attempts[0]["measured"]["snr_db"] == 12.0 and "snr_db" in " ".join(attempts[0]["why"])
    assert attempts[1]["measured"]["snr_db"] == 45.0 and attempts[1]["forge"]["report"] == "forge/m-doc.c.s2/report.json"
    assert attempts[1]["forge"]["artifacts"] == [str(home / "workspace" / "kernel.py")]
    lessons = CampaignState.load(session / "session.json").lessons
    assert {r["iteration"]: r["forge"]["status"] for r in lessons if r.get("forge")} == {2: "done", 3: "timeout",
                                                                                        4: "done"}
    assert next(r["cause"] for r in lessons if r.get("iteration") == 3 and r.get("forge")) == oc.FORGE_TIMEOUT
    assert next(x["status"] for x in _map(session)["directions"] if x["id"] == "m-doc.c.s2") == "done"


def test_a_start_is_refused_for_a_forge_the_config_states_wrongly(doc_campaign):
    from arbor.pack import loader
    cfg, root, _session, _ws, _edits = doc_campaign
    config = json.loads(cfg.read_text())
    config.update(policy={"kernel_forge": "always"}, forge={"command": "kernelforge run", "hours": 2})
    cfg.write_text(json.dumps(config))
    said = " | ".join(loader.config_problems(loader.load_campaign(str(cfg), str(root))))
    assert "`kernel_forge` is 'always'" in said and "`forge.hours` is not a key" in said and "{report}" in said


def test_a_forged_design_under_the_plan_s_bar_goes_on_when_it_is_faster_in_every_case(tmp_path, forge):
    """The plan's bar at S3 is its estimate of the saving that pays served. A forged kernel that is correct and
    faster in every case and misses it was failed, and forged again for hours on the same task. It goes on, and
    the A/B at S5 decides."""
    world = root, c, s = _lane_at_s2(tmp_path)
    forge.pin("m-x.c.s2", GOOD)
    _pass(world, 3, "m-x.c.s2", GOOD)
    assert stages.next_item(_map(root))["id"] == "m-x.c.s3"
    under = {"correct": True, "improved": True, "gap_share": 0.3, "speedup": 1.2,
             "case_speedup.r16": 1.3, "case_speedup.r64": 1.1}

    forge.pin("m-x.c.s3", {**under, "case_speedup.r64": 0.97})          # one case is slower
    _pass(world, 4, "m-x.c.s3", under)
    tried = stages.load(root)["items"]["m-x.c.s3"]["attempts"][-1]
    assert tried["harness"] == "fail" and "gap_share 0.3 < 0.5" in tried["why"][0] and "plan_bar" not in tried
    assert _status(root, "m-x.c.s3") == "open"

    # A later attempt's own speedups are against the kernel it started from; its totals are against the
    # reference stage's kernel, and they are the ones read.
    forge.pin("m-x.c.s3", {**under, "case_speedup.r64": 0.99, "case_speedup_total.r16": 1.4,
                           "case_speedup_total.r64": 1.2})
    _pass(world, 5, "m-x.c.s3", under)
    tried = stages.load(root)["items"]["m-x.c.s3"]["attempts"][-1]
    assert tried["harness"] == "pass" and tried["why"] == [] and _status(root, "m-x.c.s3") == "done"
    assert tried["plan_bar"] == {"measure": "gap_share", "min": 0.5, "value": 0.3, "cases": 2, "slowest": 1.2,
                                 "against": "reference"}
    assert stages._attempt_notes(tried) == (" [passed under the plan's bar: gap_share 0.3 < 0.5, correct and "
                                            "faster in each of 2 cases (the least 1.2x); the A/B decides]")
    assert stages._attempt_notes({"harness": "pass"}) == ""
    assert "held to its in-situ reading: the plan's reference 100.0 is 50.0 % off" in stages._attempt_notes(
        {"plan_reference": {"reference": 100.0, "off_pct": 50.0}, "shared": ["iter_2/trace.db"]})

    spec, kind = {"stage": "S3", "gate": {"measure": "gap_share", "min": 0.5}}, stages.KINDS["S3"]
    row = {"decision": "PROBE"}

    def goes_on(measured, spec=spec):
        return bool(stages._faster_in_every_case(spec, kind, {"item": "m-x.c.s3", "measured": measured}, row, True))

    assert goes_on(under)
    assert not goes_on({**under, "improved": False}), "the forge kept no kernel"
    assert not goes_on({k: v for k, v in under.items() if k != "correct"})
    assert not goes_on({k: v for k, v in under.items() if not k.startswith("case_speedup.")}), "no case was timed"
    assert not goes_on({**under, "case_speedup.r64": 1.0}), "as fast is not faster"
    assert not goes_on({**under, "gap_share": 0.6}), "the bar is not what failed"
    assert not goes_on(under, {"stage": "S2", "gate": {"measure": "gap_share", "min": 0.5}}), "the design stage only"
    assert not goes_on(under, {"stage": "S3", "gate": {"require": ["negative_control_fired"], "measure": "gap_share",
                                                      "min": 0.5}}), "something else failed too"


def _lane_whose_s2_gate(tmp_path, forge_command=None,
                        gate='"require": ["correct", "topk_identical"], "measure": "snr_db", "min": 30.0'):
    world = root, c, s = _world(tmp_path, kernel_lane_iterations=4)
    plan = tmp_path / "dossier" / "11.u1-plan-x.md"
    plan.write_text(plan.read_text().replace('"require": ["correct"], "measure": "snr_db", "min": 30.0', gate))
    if forge_command:
        c.config["forge"] = {"command": forge_command}
    d.advance(c, s, root)
    _pass(world, 2)
    return world


def test_a_forged_gate_flag_the_driver_never_printed_says_so_and_one_it_printed_passes(tmp_path, forge):
    """The plan's S2 requires a flag beyond the adapter's own: the report holds it only when the task driver printed
    its named check for the kept kernel. The turn's own word is not read; the attempt says where the line belongs."""
    world = root, c, s = _lane_whose_s2_gate(tmp_path)
    forge.pin("m-x.c.s2", GOOD)
    _pass(world, 3, "m-x.c.s2", {**GOOD, "topk_identical": True})
    tried = stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]
    assert tried["harness"] == "fail" and _status(root, "m-x.c.s2") == "open"
    assert [w for w in tried["why"] if w.startswith("topk_identical is not true: the task driver printed no "
                                                    "`check: topk_identical True|False` line")]

    forge.pin("m-x.c.s2", {**GOOD, "topk_identical": True})
    _pass(world, 4, "m-x.c.s2", GOOD)
    assert stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]["harness"] == "pass"


def test_a_forged_gate_measure_no_report_holds_is_the_turn_s_own(tmp_path, forge):
    """``gap_share`` is measured on the served tree, which no forge's report times: the turn declares it, as it would
    unforged, and the attempt says the number is the turn's. Undeclared, the attempt says to declare it."""
    world = root, c, s = _lane_whose_s2_gate(tmp_path, gate='"require": ["correct"], "measure": "gap_share", '
                                                            '"min": 0.5')
    forge.pin("m-x.c.s2", GOOD)
    _pass(world, 3, "m-x.c.s2", GOOD)
    tried = stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]
    assert tried["harness"] == "fail" and _status(root, "m-x.c.s2") == "open"
    assert [w for w in tried["why"] if w.startswith("measured has no number for gap_share: no forge's report "
                                                    "holds it") and "declare it on the STAGE line" in w]

    forge.pin("m-x.c.s2", GOOD)
    _pass(world, 4, "m-x.c.s2", {**GOOD, "gap_share": 0.9})
    tried = stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]
    assert tried["harness"] == "pass" and tried["forge"]["from_turn"] == ["gap_share"]


def test_a_forge_command_of_its_own_keeps_the_plain_reason(tmp_path, forge):
    world = root, c, s = _lane_whose_s2_gate(tmp_path, "my-forge --item {item} --report {report}")
    forge.pin("m-x.c.s2", GOOD)
    _pass(world, 3, "m-x.c.s2", GOOD)
    tried = stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]
    assert tried["harness"] == "fail" and "topk_identical is not true" in tried["why"]


def test_a_forge_command_of_its_own_reads_no_measure_from_the_turn(tmp_path, forge):
    world = root, c, s = _lane_whose_s2_gate(tmp_path, "my-forge --item {item} --report {report}",
                                             gate='"require": ["correct"], "measure": "gap_share", "min": 0.5')
    forge.pin("m-x.c.s2", GOOD)
    _pass(world, 3, "m-x.c.s2", {**GOOD, "gap_share": 0.9})
    tried = stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]
    assert tried["harness"] == "fail" and "measured has no number for gap_share" in tried["why"]


def test_a_turn_that_fails_a_stage_whose_report_passes_is_a_fail_and_the_attempt_says_which(tmp_path, forge):
    """The report times the reference stage's kernel; the turn may have measured the served tree and found the
    kernel no faster there. Its word stands, and the attempt does not read as a fault of the report."""
    from arbor.tests.test_stages import _artifact, _row, _stage

    world = root, c, s = _lane_at_s2(tmp_path)
    forge.pin("m-x.c.s2", GOOD)
    served = {"correct": True, "negative_control_fired": True, "snr_db": 45.0, "saved_pct_served": 12.0}
    d.apply_output(d.Run(c, s, root), _stage("m-x.c.s2", "fail", served, [_artifact(root, 3)]), 3)
    s.lessons.append(_row(3, "PROBE", "LEARN", "m-x.c.s2 — measured against the served tree"))
    s.iteration = 3
    d.advance(c, s, root)
    tried = stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]
    assert tried["harness"] == "fail" and tried["report_passed"] is True and _status(root, "m-x.c.s2") == "open"
    assert tried["why"] == ["the turn declared fail; the forge's pinned report passes the gate (what the turn "
                            "measured is in forge.declared)"]
    assert tried["forge"]["declared"] == served and tried["measured"] == GOOD
    # A declared fail against a report that fails too is the report's fail, as before.
    forge.pin("m-x.c.s2", BAD)
    d.apply_output(d.Run(c, s, root), _stage("m-x.c.s2", "fail", BAD, [_artifact(root, 4)]), 4)
    s.lessons.append(_row(4, "PROBE", "LEARN", "m-x.c.s2 — measured"))
    s.iteration = 4
    d.advance(c, s, root)
    tried = stages.load(root)["items"]["m-x.c.s2"]["attempts"][-1]
    assert tried["harness"] == "fail" and "report_passed" not in tried and "correct is not true" in tried["why"]
