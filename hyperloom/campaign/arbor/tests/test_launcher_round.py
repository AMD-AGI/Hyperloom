# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A dealt round under the launcher (arbor/launcher/round.py): the slots, the base, a deal and a `prepare` for each
free slot, the workers at once, each one's delivery as it ends, and the deliveries file the master takes in. The
client is a fake here: what `arbor slots`, `arbor.roles deal` and a worker's command answer.

A fake client answers whatever it is asked, so these tests cannot show a command that was started without what it
needs: on a node the first round failed on a missing ARBOR_ROOT that every test here passed over. What a command is
given (its environment) is held by a test of its own; that it then works is the node check's to show."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import host
from arbor.launcher import DIR
from arbor.launcher import round as dealt


class FakeRun:
    """A worker's command: it runs for ``polls`` looks, then has ended with ``code`` and left its report."""

    def __init__(self, world, order: str, session: Path, polls: int, code: int, report: bool):
        self.world, self.order, self.session, self.polls, self.code, self.report = (
            world, order, session, polls, code, report)
        self.terminated = False

    def running(self) -> bool:
        if self.terminated:
            return False
        self.polls -= 1
        if self.polls >= 0:
            return True
        self._end()
        return False

    def _end(self) -> None:
        self.session.mkdir(parents=True, exist_ok=True)
        if self.report and not (self.session / "worker_report.json").exists():
            self.world.ended.append(self.order)
            (self.session / "worker_report.json").write_text(json.dumps({"order": self.order}))

    def wait(self, timeout=None):
        return self.code

    def terminate(self) -> bool:
        self.terminated = True
        self.world.terminated.append(self.order)
        return True


class World:
    """The client, faked: two slots, a master's order of ``directions``, one direction an order."""

    def __init__(self, monkeypatch, tmp_path: Path, directions=("d1", "d2"), worker_s: float | None = 7200.0,
                 slots=("w1", "w2"), floor_s: float | None = None):
        self.floor_s = floor_s                   # the round's floor, as a check since arbor.host 2.78 says it
        self.session = tmp_path / "session"
        (self.session / DIR).mkdir(parents=True)
        self.order = self.session / "work_order.json"
        self.order.write_text(json.dumps({"id": "master-1", "round": 1}))
        self.directions, self.worker_s, self.names = list(directions), worker_s, list(slots)
        self.prepared: list = []                 # (slot, order, deadline)
        self.launched: list = []                 # (config, args, command)
        self.ended: list = []
        self.terminated: list = []
        self.taken: list = []
        self.refuse_prepare: set = set()         # slots `prepare` refuses
        self.fail_start: set = set()             # orders whose command does not start
        self.polls: dict = {}                    # order -> how many looks its worker runs for
        self.silent: set = set()                 # orders whose worker leaves no report
        self.codes: dict = {}                    # order -> its command's exit code
        self.kept: set = set()                   # orders with an addition
        self.alive: dict = {}                    # order -> how many times `addition` finds its worker alive
        self.dealt: dict = {}                    # direction -> how many times it was dealt
        self.envs: list = []                     # (what was asked or started, the env it was given)
        self.reasons: dict = {}                  # order -> the reason its exit record gives (default: reported)
        self.now = [1_000_000.0]
        self.said: list = []
        for name in ("slots", "deal", "check", "launch", "end"):
            monkeypatch.setattr(host, name, getattr(self, name))

    # ── what the client answers ───────────────────────────────────────────────────────

    def check(self, config, flags=(), **kw):
        assert list(flags) == ["--split", "workers"]
        self.envs.append(("check", kw.get("env")))
        workers = {"worker_s": self.worker_s, **({} if self.floor_s is None else {"floor_s": self.floor_s})}
        return {"ok": True, "plan": {"bounds": {"workers": workers}}}

    def slots(self, verb, config, *, round=None, slot=None, order=None, order_id=None, deadline=None, **kw):
        self.envs.append((verb, kw.get("env")))
        if verb == "plan":
            return {"slots": [{"name": n} for n in self.names], "size": 1, "reserve_s": 600.0}
        if verb == "base":
            return {"round": round, "commit": "b" * 40}
        if verb == "prepare":
            oid = json.loads(Path(order).read_text())["id"]
            if slot in self.refuse_prepare:
                return {"error": f"slot {slot} cannot be reset", "key": "slot"}
            where = self.session / "workers" / oid
            where.mkdir(parents=True, exist_ok=True)
            self.prepared.append((slot, oid, deadline))
            return {"order": oid, "slot": slot, "config": str(where / "config.json"),
                    "order_file": str(where / "work_order.json"), "session": str(where / "session"),
                    "log": str(where / "worker.log")}
        assert verb == "addition"
        if self.alive.get(order_id, 0) > 0:
            self.alive[order_id] -= 1
            return {"error": "a worker is alive in the slot", "key": "slot"}
        self.taken.append(order_id)
        if order_id not in self.kept:
            return {"addition": None, "head": None, "left": None}
        record = self.session / "workers" / order_id / "addition.json"
        record.write_text("{}")
        return {"addition": str(record), "head": "k" * 40, "left": None}

    def deal(self, order, out, *, reports=(), held=(), size=None, **kw):
        self.envs.append(("deal", kw.get("env")))
        settled = {json.loads(Path(r).read_text())["order"].removeprefix("o-").split(".")[0] for r in reports}
        free = [d for d in self.directions if d not in held and d not in settled]
        if not free:
            return {"order": None, "directions": [], "free": 0, "held": list(held)}
        self.dealt[free[0]] = self.dealt.get(free[0], 0) + 1         # an order's id is its own, each time
        oid = f"o-{free[0]}" + (f".{self.dealt[free[0]]}" if self.dealt[free[0]] > 1 else "")
        Path(out).write_text(json.dumps({"id": oid, "map": {"open": [free[0]]}}))
        return {"order": str(out), "id": oid, "directions": [free[0]], "free": len(free) - 1}

    def launch(self, config, args=(), *, command="run", session=None, **kw):
        self.envs.append(("worker", kw.get("env")))
        oid = Path(session).parent.name
        self.launched.append((config, list(args), command))
        if oid in self.fail_start:
            raise host.HostError("the command did not start")
        return FakeRun(self, oid, Path(session), self.polls.get(oid, 1), self.codes.get(oid, 0),
                       oid not in self.silent)

    def end(self, session, code=None, **kw):
        if not (Path(session) / "worker_report.json").exists():
            return None
        return SimpleNamespace(end=self.reasons.get(Path(session).parent.name, "reported"))

    # ── the round ─────────────────────────────────────────────────────────────────────

    def round(self, **kw):
        launched = dealt.Launched(["--cooldown", "0"], say=self.said.append, env={"ARBOR_ROOT": "/the/checkout"}, **kw)
        return dealt.Round("config.json", self.session, self.order, launched, dealt.Means(
            clock=lambda: self.now[0], sleep=lambda s: self.now.__setitem__(0, self.now[0] + s)))

    def delivered(self) -> dict:
        return json.loads(dealt.where(self.session, 1).read_text())


def test_a_round_deals_each_slot_an_order_and_writes_what_each_worker_delivered(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path)
    world.polls, world.kept = {"o-d1": 3, "o-d2": 1}, {"o-d1"}

    out, how = world.round().run()

    assert how == dealt.DRAINED and out == str(dealt.where(world.session, 1))
    assert [(slot, order) for slot, order, _ in world.prepared] == [("w1", "o-d1"), ("w2", "o-d2")]
    assert world.launched[0] == (str(world.session / "workers" / "o-d1" / "config.json"),
                                 ["--order", str(world.session / "workers" / "o-d1" / "work_order.json"),
                                  "--cooldown", "0"], "worker")
    doc = world.delivered()
    assert (doc["schema"], doc["round"], doc["ended"]) == ("arbor.deliveries/3", 1, "drained")
    assert set(doc) == {"schema", "round", "ts", "ended", "orders"}
    from arbor import interface
    assert interface.check_record("deliveries", doc) == [], interface.check_record("deliveries", doc)
    assert dealt.SCHEMA == interface.ROLE_SCHEMAS["deliveries"]
    assert doc["orders"] == [
        {"order": "o-d2", "exit": {"reason": "reported", "code": 0},
         "report": "workers/o-d2/session/worker_report.json", "addition": None},
        {"order": "o-d1", "exit": {"reason": "reported", "code": 0},
         "report": "workers/o-d1/session/worker_report.json", "addition": "workers/o-d1/addition.json"},
    ], "in the order the workers ended, with paths relative to the session"
    assert world.taken == ["o-d2", "o-d1"], "each worker's addition is taken when it ends"
    record = json.loads((world.session / DIR / "round-1.json").read_text())
    assert record["delivered"] == out and [e["state"] for e in record["orders"]] == ["ended", "ended"]
    assert dealt.last_delivered(world.session) == out


def test_a_slot_is_dealt_again_when_its_worker_ends(monkeypatch, tmp_path):
    """Three directions, two slots: the third goes to the slot that frees first, and a deal that finds nothing
    free while workers run waits for one to end."""
    world = World(monkeypatch, tmp_path, directions=("d1", "d2", "d3"))
    world.polls = {"o-d1": 4, "o-d2": 1, "o-d3": 1}

    out, how = world.round().run()

    assert how == dealt.DRAINED
    assert [(slot, order) for slot, order, _ in world.prepared] == [("w1", "o-d1"), ("w2", "o-d2"), ("w2", "o-d3")]
    assert [o["order"] for o in world.delivered()["orders"]] == ["o-d2", "o-d3", "o-d1"]


@pytest.mark.parametrize("worker_s, until, bound, how", [
    (7200.0, None, 1_000_000.0 + 7200, None),
    (7200.0, 1_000_000.0 + 3600, 1_000_000.0 + 3000, None),         # the hand-off time less the reserve is sooner
    (None, None, None, None),                                        # no deadline: bounded by its order alone
    (0.0, None, 1_000_000.0, "deadline"),                           # nothing left but the reserve: no order is dealt
    (7200.0, 1_000_000.0 + 600, 1_000_000.0, "handoff"),
])
def test_the_workers_bound_is_the_campaign_s_time_or_the_hand_off_time_less_the_reserve(monkeypatch, tmp_path,
                                                                                       worker_s, until, bound, how):
    world = World(monkeypatch, tmp_path, worker_s=worker_s)
    out, ended = world.round(until=until).run()
    if how is None:
        assert ended == dealt.DRAINED and len(world.prepared) == 2
        assert {d for _, _, d in world.prepared} == {dealt._iso(bound) if bound is not None else "none"}
    else:
        assert ended == how and world.prepared == [] and world.delivered()["orders"] == []
        assert world.delivered()["ended"] == how, "the master leaves what is open open"
        from arbor import interface
        assert interface.check_record("deliveries", world.delivered()) == []


def test_a_round_whose_slots_cannot_start_a_worker_ends_no_slot(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path)
    world.refuse_prepare = {"w1", "w2"}
    out, how = world.round().run()
    assert how == dealt.NO_SLOT and world.delivered() == {**world.delivered(), "ended": "no_slot", "orders": []}
    assert world.launched == [] and any("w1 could not be made ready" in line for line in world.said)


def test_a_worker_that_did_not_start_is_delivered_with_no_code_and_its_slot_sits_out(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path)
    world.fail_start = {"o-d1"}
    out, how = world.round().run()
    orders = {o["order"]: o for o in world.delivered()["orders"]}
    assert orders["o-d1"] == {"order": "o-d1", "exit": {"reason": None, "code": None}, "report": None,
                              "addition": None}
    assert "o-d1" in world.taken, "taken (null), so the slot can be made ready again in a later round"
    # Nothing of d1 was tried: it goes to the other slot, which then works d2 too. w1 sits the round out.
    assert [(slot, order) for slot, order, _ in world.prepared] == [("w1", "o-d1"), ("w2", "o-d1.2"), ("w2", "o-d2")]
    assert orders["o-d1.2"]["exit"] == orders["o-d2"]["exit"] == {"reason": "reported", "code": 0}
    assert how == dealt.DRAINED


def test_a_worker_that_left_no_report_is_delivered_as_it_ended(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path, directions=("d1",), slots=("w1",))
    world.silent, world.codes = {"o-d1"}, {"o-d1": -9}
    out, how = world.round().run()
    assert world.delivered()["orders"] == [{"order": "o-d1", "exit": {"reason": None, "code": -9}, "report": None,
                                            "addition": None}], "the launcher interprets nothing"
    assert [order for _, order, _ in world.prepared] == ["o-d1"], "and its direction is not dealt again this round"
    assert how == dealt.DRAINED and world.now[0] < 1_000_000.0 + 600, "the round ends; it does not spin to its bound"


def test_a_killed_worker_that_still_reads_as_alive_is_waited_for(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path, directions=("d1",), slots=("w1",))
    world.alive, world.kept = {"o-d1": 3}, {"o-d1"}
    before = world.now[0]
    out, how = world.round().run()
    assert world.delivered()["orders"][0]["addition"] == "workers/o-d1/addition.json"
    assert world.now[0] - before >= 3 * dealt.ALIVE_POLL_S
    assert sum("still reads as alive" in line for line in world.said) == 3


def test_a_stop_reaches_every_worker_and_nothing_is_given_to_the_master(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path)
    world.polls = {"o-d1": 50, "o-d2": 50}
    stopping: list = []
    looked = {"n": 0}

    def tick() -> None:
        looked["n"] += 1
        if looked["n"] == 2:
            stopping.append(15)

    out, how = world.round(stopping=stopping, tick=tick).run()

    assert (out, how) == (None, dealt.STOPPED) and sorted(world.terminated) == ["o-d1", "o-d2"]
    assert not dealt.where(world.session, 1).exists() and dealt.last_delivered(world.session) is None
    assert any("stopped; nothing is given to the master" in line for line in world.said)


def test_a_launch_after_a_kill_takes_the_delivery_of_a_worker_an_earlier_launch_started(monkeypatch, tmp_path):
    """The launcher's own record of the round names the orders it started. A next launch takes their deliveries
    (their commands were not its own, so it has no exit code for them) and goes on dealing."""
    world = World(monkeypatch, tmp_path)
    world.polls = {"o-d1": 50, "o-d2": 50}
    stopping: list = []
    first = world.round(stopping=stopping, tick=lambda: stopping.append(9))
    assert first.run() == (None, dealt.STOPPED)                    # the first launch was killed mid-round
    for oid in ("o-d1",):                                          # one of its workers finished meanwhile
        mine = world.session / "workers" / oid / "session"
        mine.mkdir(parents=True, exist_ok=True)
        (mine / "worker_report.json").write_text(json.dumps({"order": oid}))
    world.terminated.clear()
    world.polls = {}

    out, how = world.round().run()

    orders = {o["order"]: o for o in world.delivered()["orders"]}
    assert orders["o-d1"] == {"order": "o-d1", "exit": {"reason": "reported", "code": None},
                              "report": "workers/o-d1/session/worker_report.json", "addition": None}
    assert orders["o-d2"]["exit"] == {"reason": None, "code": None} and orders["o-d2"]["report"] is None
    assert how == dealt.DRAINED and set(world.taken) >= {"o-d1", "o-d2"}
    assert sum("was started by an earlier launch" in line for line in world.said) == 2


def test_an_order_or_a_plan_that_does_not_read_runs_no_round(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path)
    world.order.write_text("{}")
    assert world.round().run() == (None, dealt.REFUSED)
    world.order.write_text(json.dumps({"id": "master-1", "round": 1}))
    monkeypatch.setattr(host, "slots", lambda verb, config, **kw: {"error": "no `workers` block", "key": "workers"})
    assert world.round().run() == (None, dealt.REFUSED)
    assert any("refused: no `workers` block" in line for line in world.said)


def test_a_dropped_round_is_dealt_again_and_its_old_orders_are_not_delivered(monkeypatch, tmp_path):
    """`arbor launch --drop-round N`: the master is started without the refused deliveries and its order still
    waits, so the launcher runs the round again. What the first try delivered is not delivered twice."""
    world = World(monkeypatch, tmp_path)
    first, _how = world.round().run()
    assert [o["order"] for o in world.delivered()["orders"]] == ["o-d1", "o-d2"]
    kept = dealt.drop(world.session, first, by="someone")
    assert json.loads(kept.read_text())["orders"] and dealt.last_delivered(world.session) is None

    again, how = world.round().run()

    assert how == dealt.DRAINED and again == first, "the round's file, written anew"
    assert [o["order"] for o in world.delivered()["orders"]] == ["o-d1.2", "o-d2.2"], "dealt again, new orders"
    record = json.loads((world.session / DIR / "round-1.json").read_text())
    assert [e.get("dropped", False) for e in record["orders"]] == [True, True, False, False]
    assert record["drops"][0]["by"] == "someone" and record["delivered"] == again
    marked = json.loads((world.session / "workers" / "o-d1" / "dropped.json").read_text())
    assert (marked["round"], marked["by"]) == (1, "someone"), "the order's own folder says a person dropped it"
    from arbor import interface
    from arbor.launcher import intake
    assert interface.check_record("dropped", marked) == [] and marked["order"] == "o-d1"
    assert intake.dropped(world.session, "o-d1", 1) == marked, "as the master reads it"
    assert not (world.session / "workers" / "o-d1.2" / "dropped.json").exists()
    assert dealt.last_delivered(world.session) == again, "the round's new deliveries are the ones to give"


def test_every_command_of_a_round_gets_the_launch_s_environment(monkeypatch, tmp_path):
    """The config the launcher runs is in the session, outside the checkout: a command that is not told where the
    campaign's packs are (ARBOR_ROOT) does not load it. On a node every `arbor slots` verb answered "the config
    does not load", while the workers, which were given the environment, would have started."""
    world = World(monkeypatch, tmp_path)
    world.kept = {"o-d1"}
    world.round().run()
    asked = {what for what, _ in world.envs}
    assert asked == {"check", "plan", "base", "deal", "prepare", "worker", "addition"}
    assert {str(env) for _, env in world.envs} == {str({"ARBOR_ROOT": "/the/checkout"})}, world.envs


def test_a_worker_that_ended_at_its_deadline_ends_the_dealing_of_the_round(monkeypatch, tmp_path):
    """A worker ends `deadline` as soon as its next iteration would not fit, before the bound itself. On a node the
    launcher dealt on: each next worker had the same deadline and ended at once, the deal counted the direction as
    handed back too often, the round read as drained, and the master closed two directions as tried and not
    settled, for lack of time."""
    world = World(monkeypatch, tmp_path, directions=("d1", "d2", "d3"))
    world.reasons = {"o-d1": "deadline"}
    world.polls = {"o-d1": 1, "o-d2": 3}

    out, how = world.round().run()

    assert how == dealt.DEADLINE, "the round ends by its bound, so the master leaves what is open open"
    assert [order for _, order, _ in world.prepared] == ["o-d1", "o-d2"], "d3 is not dealt, and d1 not dealt again"
    doc = world.delivered()
    assert doc["ended"] == "deadline" and [o["order"] for o in doc["orders"]] == ["o-d1", "o-d2"]
    assert doc["orders"][0]["exit"] == {"reason": "deadline", "code": 0}, "as it was: the launcher interprets nothing"
    assert any("ended at its deadline, which is the round's bound" in line for line in world.said)
    # A campaign with no deadline has no bound: a worker's `deadline` there is not the round's, and dealing goes on.
    other = World(monkeypatch, tmp_path / "b", worker_s=None)
    other.reasons = {"o-d1": "deadline"}
    assert other.round().run()[1] == dealt.DRAINED


def test_no_order_is_dealt_with_less_than_a_worker_iteration_before_the_bound(monkeypatch, tmp_path):
    """The round's floor (arbor.host 2.78) is the reserve and one iteration of this session's workers. The check
    says it (`bounds.workers.floor_s`), and the launcher deals no order in the last iteration's length before the
    bound: its worker would end at once, having tried nothing. The workers' deadline stays the bound."""
    directions = ("d1", "d2", "d3", "d4")
    polls = {"o-d1": 541, "o-d2": 1, "o-d3": 545, "o-d4": 1}        # a look is 10 s: d1 ends 5410 s into the round
    world = World(monkeypatch, tmp_path, directions=directions, floor_s=600.0 + 1800.0)   # the reserve is 600 s
    world.polls = dict(polls)

    out, how = world.round().run()

    assert how == dealt.DEADLINE, "d4 was still to deal when the dealing stopped, 1800 s before the bound"
    assert [order for _, order, _ in world.prepared] == ["o-d1", "o-d2", "o-d3"]
    assert {d for _, _, d in world.prepared} == {dealt._iso(1_000_000.0 + 7200)}, "a worker's deadline is the bound"
    assert any("no order is dealt in the last 30 min before it" in line for line in world.said)
    # A check that says no floor (an Arbor before 2.78, or no iteration measured yet): the bound alone.
    before = World(monkeypatch, tmp_path / "b", directions=directions)
    before.polls = dict(polls)
    assert before.round().run()[1] == dealt.DRAINED
    assert [order for _, order, _ in before.prepared] == ["o-d1", "o-d2", "o-d3", "o-d4"]
    # A floor that is the reserve alone (nothing measured) changes nothing.
    same = World(monkeypatch, tmp_path / "c", directions=directions, floor_s=600.0)
    same.polls = dict(polls)
    assert same.round().run()[1] == dealt.DRAINED and len(same.prepared) == 4
