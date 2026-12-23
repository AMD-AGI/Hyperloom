# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A dealt round given to the master by a launcher (arbor/launcher/intake.py ``refusals``, ``take``, ``pending``):
``python3 -m arbor master --delivered FILE``."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from arbor import directions, roles, slots
from arbor.launcher import intake, integrate
from arbor.state import CampaignState
from arbor.tests.test_intake import _dealt, _order, _session


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A master's session whose order for round 1 waits, three directions, and two dealt orders: o1 reported and kept
    something, o2 left no report."""
    session = _session(tmp_path, "m-a", "m-b", "m-c")
    order = (
        {**_order("m-a", "m-b", "m-c"), "schema": roles.ORDER_SCHEMA}
        if hasattr(roles, "ORDER_SCHEMA")
        else _order("m-a", "m-b", "m-c")
    )
    (session / roles.ORDER_FILE).write_text(json.dumps(order))
    for oid, ids in (("o1", ("m-a",)), ("o2", ("m-b",))):
        where = slots.order_dir(session, oid)
        (where / "session").mkdir(parents=True)
        (where / roles.ORDER_FILE).write_text(json.dumps(_dealt(order, *ids, oid=oid)))
    o1 = slots.order_dir(session, "o1")
    (o1 / "session" / roles.REPORT_FILE).write_text(
        json.dumps(
            {
                "order": "o1",
                "ended": "reported",
                "summary": "kept one",
                "keeps": [{"change": "a flag"}],
                "session": str(o1 / "session"),
                "iterations": [1, 3],
                "directions": {
                    "closed": [{"id": "m-a", "status": "done", "why": "kept"}],
                    "open": [],
                    "added": [],
                    "proposals": [],
                },
            }
        )
    )
    (o1 / "addition.patch").write_text("diff\n")
    (o1 / "addition.json").write_text(
        json.dumps(
            {
                "schema": "arbor.addition/3",
                "order": "o1",
                "round": 1,
                "slot": "s0",
                "base": "b" * 40,
                "head": "h" * 40,
                "patch": "workers/o1/addition.patch",
                "base_config": {},
                "config": {},
            }
        )
    )
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps({"docker_container": "@host", "workspace_root": str(tmp_path / "ws"), "session_root": str(session)})
    )
    ran = []

    def run(config_path, session_dir, round_no, additions, measuring):
        ran.append([a["order"] for a in additions])
        return {
            "round": round_no,
            "additions": [{"order": a["order"], "outcome": "kept"} for a in additions],
            "kept": [a["order"] for a in additions],
        }

    monkeypatch.setattr(integrate, "run", run)
    return session, cfg, ran


def _deliver(session: Path, ended: str = "drained", n: int = 1, **change) -> Path:
    doc = {
        "schema": intake.SCHEMA,
        "round": n,
        "ts": "2026-01-01T00:00:00Z",
        "ended": ended,
        "orders": [
            {
                "order": "o1",
                "exit": {"reason": "reported", "code": 0},
                "report": "workers/o1/session/worker_report.json",
                "addition": "workers/o1/addition.json",
            },
            {"order": "o2", "exit": {"reason": None, "code": -9}, "report": None, "addition": None},
        ],
        **change,
    }
    path = integrate.where(session, n) / intake.DELIVERED
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name("delivered.tmp")
    part.write_text(json.dumps(doc))
    part.replace(path)
    return path


def _by(session) -> dict:
    return {d["id"]: d for d in directions.load(session)[0]["directions"]}


def test_a_round_is_taken_in_as_the_dealer_takes_it(world):
    session, cfg, ran = world
    path = _deliver(session)
    assert intake.refusals(session, path) == []
    got = intake.take(cfg, session, path)
    assert got == {"round": 1, "ended": "drained", "reported": 1, "orders": 2, "state": "taken"}
    by = _by(session)
    assert by["m-a"]["status"] == "done" and by["m-a"]["closed_by"] == "o1", "the report is folded into the map"
    assert by["m-b"]["status"] == "open", "a worker that left no report says nothing of its directions"
    assert by["m-c"]["status"] == "killed" and by["m-c"]["why"] == "never dealt in round 1", "a drained round closes"
    assert ran == [["o1"]], "what the worker kept is integrated"
    rows = [r for r in CampaignState.load(session / "session.json").lessons if r.get("worker")]
    assert [r["worker"]["order"] for r in rows] == ["o1", "o2"], "booked in the order the workers ended"
    assert rows[0]["worker"]["dealt"] == {"round": 1, "order": "master-1"} and rows[0]["worker"]["addition"]
    assert rows[1]["worker"]["exit"] == {"reason": None, "code": -9}
    assert "no report: the worker exited -9" in rows[1]["change"]
    assert roles.open_order(session) is None, "the round's report answers the master's order"
    assert intake.load_record(session, 1)["state"] == "taken" and intake.pending(session) is None


def test_a_round_taken_in_writes_what_it_booked_to_the_session_s_metrics(world):
    """The master's intake (arbor/launcher/intake.py ``take``) writes the session's rows to its metrics once the round's
    integration has booked. Held by what the file holds after it: the session has a verdict row that nothing has
    written yet, and nothing but the intake's call writes it in this test."""
    from arbor import metrics
    from arbor.records import row_metrics

    session, cfg, ran = world
    state = json.loads((session / "session.json").read_text())
    state.setdefault("lessons", []).append(
        {"iteration": 1, "decision": "KEEP", "ts": 1.0, "metric": 104.0, "scale": 1.0}
    )
    (session / "session.json").write_text(json.dumps(state))
    assert metrics.read(session, "campaign.verdict") == []

    assert intake.take(cfg, session, _deliver(session))["state"] == "taken"

    booked = [
        r for r in CampaignState.load(session / "session.json").lessons if r.get("decision") in row_metrics.VERDICTS
    ]
    written = metrics.read(session, "campaign.verdict")
    assert len(written) == len(booked) >= 1, (len(written), len(booked))


def test_the_same_file_again_is_always_right_and_nothing_is_done_twice(world):
    session, cfg, ran = world
    path = _deliver(session)
    intake.take(cfg, session, path)
    before = (session / "session.json").read_text(), (session / "directions.json").read_text()
    assert intake.refusals(session, path) == []
    again = intake.take(cfg, session, path)
    assert again["state"] == "taken" and again["again"] is True and ran == [["o1"]]
    assert ((session / "session.json").read_text(), (session / "directions.json").read_text()) == before


def test_a_round_cut_part_way_is_taken_up_where_it_stopped(world, monkeypatch):
    session, cfg, ran = world
    path = _deliver(session)
    real = intake.round_report
    monkeypatch.setattr(intake, "round_report", lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        intake.take(cfg, session, path)
    assert intake.load_record(session, 1)["state"] == "taking" and intake.pending(session) == {
        "round": 1,
        "deliveries": "integrate/round-1/delivered.json",
    }
    monkeypatch.setattr(intake, "round_report", real)
    assert intake.refusals(session, path) == []
    assert intake.take(cfg, session, path)["state"] == "taken"
    rows = [r for r in CampaignState.load(session / "session.json").lessons if r.get("worker")]
    assert [r["worker"]["order"] for r in rows] == ["o1", "o2"], "each stretch is booked once"


def test_an_integration_that_does_not_fit_the_time_stays_pending(world):
    session, cfg, ran = world
    path = _deliver(session)
    got = intake.take(cfg, session, path, intake.Bounds(left=600.0, ab_s=1800.0, may_wait=True))
    assert got["state"] == "taking" and "1 additions to measure, about 30 min, and 10 min are left" in got["pending"]
    assert ran == [] and roles.open_order(session) is not None, "the order still waits: the round is not answered"
    assert _by(session)["m-a"]["status"] == "done", "the reports are folded: that costs no time"
    assert intake.pending(session) == {"round": 1, "deliveries": "integrate/round-1/delivered.json"}
    # The next start, with the time: the same file.
    assert intake.refusals(session, path) == []
    assert intake.take(cfg, session, path, intake.Bounds(left=7200.0, ab_s=1800.0, may_wait=True))["state"] == "taken"
    assert ran == [["o1"]] and intake.pending(session) is None


def test_the_integration_never_waits_for_more_than_the_reserve_or_at_the_campaign_s_own_end(world):
    session, cfg, ran = world
    path = _deliver(session)
    # A stated reserve of 10 minutes was kept and is there: the integration is begun, whatever an A/B is priced at.
    assert (
        intake.take(cfg, session, path, intake.Bounds(left=700.0, ab_s=9000.0, reserve_s=600.0, may_wait=True))["state"]
        == "taken"
    )
    assert ran == [["o1"]]


def test_at_the_campaign_s_deadline_the_integration_is_begun_with_what_is_left(world):
    session, cfg, ran = world
    got = intake.take(
        cfg, session, _deliver(session), intake.Bounds(left=60.0, ab_s=1800.0, reserve_s=3600.0, may_wait=False)
    )
    assert got["state"] == "taken" and ran == [["o1"]], "nothing comes after the deadline: waiting would lose it"


def test_the_integration_is_told_how_to_measure_by_what_the_intake_was_given(world, monkeypatch):
    """The deadline, the A/B to run and its rounds reach the integration as one value: the time the bounds leave
    from now, the caller's A/B, and the bounds' rounds."""
    session, cfg, _ran = world
    told: list = []

    def run(config_path, session_dir, round_no, additions, measuring):
        told.append(measuring)
        return {
            "round": round_no,
            "additions": [{"order": a["order"], "outcome": "kept"} for a in additions],
            "kept": [a["order"] for a in additions],
        }

    def an_ab(*_given):
        raise AssertionError("the stand-in for the integration runs no A/B")

    monkeypatch.setattr(integrate, "run", run)
    bounds = intake.Bounds(left=7200.0, ab_s=1800.0, rounds=3, may_wait=True)
    intake.take(cfg, session, _deliver(session), bounds, ab_run=an_ab)

    [measuring] = told
    assert isinstance(measuring, integrate.Measuring) and measuring.ab_run is an_ab and measuring.rounds == 3
    # within a minute of now plus what is left: the clock is read once inside, and may step between two readings
    assert abs(measuring.deadline - (time.time() + 7200.0)) < 60.0


@pytest.mark.parametrize("ended", ["deadline", "handoff", "no_slot", "stopped", "a word of a later launcher"])
def test_only_a_drained_round_closes_what_it_left_open(world, ended):
    session, cfg, ran = world
    intake.take(cfg, session, _deliver(session, ended=ended))
    by = _by(session)
    assert by["m-c"]["status"] == "open" and by["m-b"]["status"] == "open" and by["m-a"]["status"] == "done"


def _round(session, cfg, n, ended="drained", code=-9, reason=None):
    """Round ``n`` dealt as one order whose worker left no report, delivered and taken in."""
    order = {**_order("m-a", "m-b", "m-c"), "id": f"master-{n}", "round": n}
    (session / roles.ORDER_FILE).write_text(json.dumps(order))
    where = slots.order_dir(session, f"r{n}")
    where.mkdir(parents=True, exist_ok=True)
    (where / roles.ORDER_FILE).write_text(json.dumps(_dealt(order, "m-b", oid=f"r{n}")))
    path = _deliver(
        session,
        ended=ended,
        n=n,
        orders=[{"order": f"r{n}", "exit": {"reason": reason, "code": code}, "report": None, "addition": None}],
    )
    assert intake.refusals(session, path) == []
    return intake.take(cfg, session, path)


def test_three_rounds_in_a_row_with_no_report_end_the_run(world):
    session, cfg, ran = world
    assert "unreported" not in _round(session, cfg, 1) and "unreported" not in _round(session, cfg, 2)
    got = _round(session, cfg, 3)
    assert got["unreported"]["by"] == "harness" and got["unreported"]["rounds"] == [1, 2, 3]
    assert "3 rounds in a row (rounds 1, 2, 3) whose workers left no report" in got["unreported"]["why"]
    assert intake.load_record(session, 3)["unreported"] == "harness"


def test_a_round_with_a_report_starts_the_count_again(world):
    session, cfg, ran = world
    _round(session, cfg, 1)
    _round(session, cfg, 2)
    order = {**_order("m-a", "m-b", "m-c"), "id": "master-3", "round": 3}
    (session / roles.ORDER_FILE).write_text(json.dumps(order))
    o1 = slots.order_dir(session, "o1")
    (o1 / roles.ORDER_FILE).write_text(json.dumps(_dealt(order, "m-a", oid="o1")))
    path = _deliver(
        session,
        n=3,
        orders=[
            {
                "order": "o1",
                "exit": {"reason": "reported", "code": 0},
                "report": "workers/o1/session/worker_report.json",
                "addition": None,
            }
        ],
    )
    assert "unreported" not in intake.take(cfg, session, path)
    assert "unreported" not in _round(session, cfg, 4) and "unreported" not in _round(session, cfg, 5)
    assert _round(session, cfg, 6)["unreported"]["rounds"] == [4, 5, 6]


@pytest.mark.parametrize(
    "ended,code,reason,whose",
    [
        ("drained", None, None, "environment"),  # no worker ever started: the node's
        ("no_slot", None, None, "environment"),
        ("drained", 1, "aborted", "harness"),
        ("drained", 143, None, None),  # stopped from outside: nobody's fault, and no count
        ("drained", 0, "stopped", None),
        ("handoff", -9, None, None),  # the dealing was cut short: that bound's, not a fault
        ("deadline", None, None, None),
    ],
)
def test_whose_fault_a_round_with_no_report_is(world, ended, code, reason, whose):
    doc = {
        "ended": ended,
        "orders": [{"order": "x", "exit": {"reason": reason, "code": code}, "report": None, "addition": None}],
    }
    assert intake.unreported_round(doc) == whose
    # With no order at all: after `no_slot` no slot could be made ready, which is the node's and counts; a round
    # with nothing left to deal counts for nothing.
    assert intake.unreported_round({**doc, "orders": []}) == ("environment" if ended == "no_slot" else None)


def test_a_pending_round_is_on_the_exit_record_and_the_client_s_end(world):
    from arbor import component, host

    session, cfg, ran = world
    path = _deliver(session)
    intake.take(cfg, session, path, intake.Bounds(left=600.0, ab_s=1800.0, may_wait=True))
    rec = component.exit_record(
        session, "handed_off", component.Ended(detail="the round's integration waits", hosted=False)
    )
    assert rec["intake"] == {"round": 1, "deliveries": "integrate/round-1/delivered.json"}
    assert host.end(session).intake == rec["intake"], "the next start's launcher reads it through the client"
    intake.take(cfg, session, path, intake.Bounds(left=7200.0, ab_s=1800.0, may_wait=True))
    assert "intake" not in component.exit_record(session, "done", component.Ended(hosted=False))
    assert host.end(session).intake is None


def test_an_order_that_was_dealt_and_is_in_no_delivery_is_said_once(world):
    session, cfg, ran = world
    path = _deliver(session)
    doc = json.loads(path.read_text())
    doc["orders"] = doc["orders"][:1]  # o2 was dealt (its work order is there) and is left out
    path.write_text(json.dumps(doc))
    assert intake.refusals(session, path) == [], "leaving one out is no refusal"
    intake.take(cfg, session, path)
    rows = [r for r in CampaignState.load(session / "session.json").lessons if r.get("undelivered")]
    assert [r["undelivered"] for r in rows] == [{"round": 1, "orders": ["o2"], "dropped": []}]
    assert rows[0]["decision"] == "NOTE" and rows[0]["change"] == (
        "round 1: 1 dealt order is in no delivery (o2): nothing of it was folded or integrated. What it kept is in "
        "its slot's addition (workers/<order id>/) and in no tree of the master's"
    )
    assert "o2" in rows[0]["change"] and "integrated" in rows[0]["change"]
    assert _by(session)["m-b"]["status"] == "open", "nobody reported on its direction: it stays open"
    intake.take(cfg, session, path)
    assert len([r for r in CampaignState.load(session / "session.json").lessons if r.get("undelivered")]) == 1


def test_what_the_master_refuses(world):
    session, cfg, ran = world
    path = _deliver(session)
    outside = session.parent / "delivered.json"
    outside.write_text(path.read_text())
    assert "is not inside the session" in intake.refusals(session, outside)[0]
    assert "ended" in " ".join(intake.refusals(session, _deliver(session, ended=None)))
    assert intake.refusals(session, _deliver(session, n=2)) == [
        "the deliveries are round 2's, and the order that waits is round 1's"
    ]
    path = _deliver(session)
    doc = json.loads(path.read_text())

    def given(**change) -> list[str]:
        new = json.loads(json.dumps(doc))
        new["orders"][0].update(change)
        path.write_text(json.dumps(new))
        return intake.refusals(session, path)

    assert given(order="o9") == ["order o9: no work_order.json under workers/o9: it was not dealt in this session"]
    assert "is not a file inside the session" in given(report="../elsewhere.json")[0]
    assert "is order o1's" in given(order="o2", addition=None)[0], "a report must name the order it is delivered for"
    other = slots.order_dir(session, "o3")
    other.mkdir(parents=True)
    (other / roles.ORDER_FILE).write_text(
        json.dumps({**_dealt(_order("m-c"), "m-c", oid="o3"), "deal": {"order": "master-0"}})
    )
    assert given(order="o3", report=None, addition=None) == [
        "order o3 was not dealt from the order that waits (master-1)"
    ]
    # A delivery is final: the round taken in with one file is refused with another.
    path.write_text(json.dumps(doc))
    intake.take(cfg, session, path)
    path.write_text(json.dumps({**doc, "ts": "2026-01-02T00:00:00Z"}))
    assert "a delivery is final" in intake.refusals(session, path)[0]
    # The launcher tells this refusal from any other by a phrase of it (it must not deal such a round again):
    # neither side rewords it alone.
    from arbor.launcher.round import FINAL, final

    assert FINAL in intake.refusals(session, path)[0] and final(intake.refusals(session, path))


# ── the commands, as a launcher runs them ─────────────────────────────────────────────────────────────────────────


def _dealt_by_a_launcher(tmp_path, monkeypatch, verdicts):
    """The dealer's world under a launcher: the master's first command ordered round 1, and the round is dealt with
    the verbs a launcher uses (``arbor slots base | prepare | addition``, ``arbor.roles deal``, ``arbor worker``).
    (config, session, master workspace, A/B calls, the deliveries)"""
    from arbor import driver, host
    from arbor.tests.test_dealer import RUN, _launched, _world

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, verdicts)
    _launched(cfg, monkeypatch, seconds=4 * 3600, reserve_minutes=60)
    assert driver.main_master(["--config", str(cfg), "--deal", *RUN]) == 0
    order = roles.read_order(roles.load(session, roles.EXIT_FILE)["path"])
    n, raw = order["round"], json.loads(cfg.read_text())
    slots.answer_base(str(cfg), n)
    deliveries, reports = [], []
    for slot in slots.plan(raw):
        dealt = roles.deal(order, reports, [], slots.size(raw))
        out = tmp_path / f"{slot.name}-order.json"
        out.write_text(json.dumps(dealt))
        ready = slots.answer_prepare(str(cfg), slots.Place(n, slot.name), str(out), "none")
        rc = driver.main_worker(
            ["--order", ready["order_file"], "--config", ready["config"], "--cooldown", "0", "--max-iters", "7"]
        )
        report = Path(ready["session"]) / roles.REPORT_FILE
        reports.append(json.loads(report.read_text()))
        took = slots.answer_addition(str(cfg), slots.Place(n, slot.name), ready["order"])
        record = Path(took["addition"]) if took.get("addition") else None
        if record is not None and record.is_absolute():
            record = record.relative_to(session)
        deliveries.append(
            {
                "order": ready["order"],
                "exit": {"reason": host.end(ready["session"]).end, "code": rc},
                "report": report.relative_to(session).as_posix(),
                "addition": record.as_posix() if record is not None else None,
            }
        )
    return cfg, session, ws, calls, n, deliveries


def _write(session, n, deliveries, ended="drained") -> Path:
    path = integrate.where(session, n) / intake.DELIVERED
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name("delivered.tmp")
    part.write_text(
        json.dumps(
            {"schema": intake.SCHEMA, "round": n, "ts": "2026-01-01T00:00:00Z", "ended": ended, "orders": deliveries}
        )
    )
    part.replace(path)
    return path


def test_a_launcher_deals_a_round_with_the_verbs_and_the_master_takes_it_in(tmp_path, monkeypatch):
    from arbor import driver, host
    from arbor.tests.test_dealer import RUN

    cfg, session, ws, calls, n, deliveries = _dealt_by_a_launcher(
        tmp_path, monkeypatch, {"m-attn": "confirmed", "m-moe": "confirmed"}
    )
    assert [d["exit"] for d in deliveries] == [{"reason": "reported", "code": 0}] * 2
    path = _write(session, n, deliveries)

    assert driver.main_master(["--config", str(cfg), "--deal", "--delivered", str(path), *RUN]) == 0

    assert calls == ["m-attn", "m-moe"], "what each worker kept is measured, by rank"
    assert (ws / "m-attn.py").exists() and (ws / "m-moe.py").exists(), "and is in the master's tree"
    assert [e["outcome"] for e in integrate.load(session, n)["additions"]] == ["kept", "kept"]
    rows = CampaignState.load(session / "session.json").lessons
    booked = [r["decision"] for r in rows if r.get("worker") or r.get("integration")]
    assert booked == ["NOTE", "NOTE", "KEEP", "KEEP"]
    assert all(r["worker"]["dealt"]["round"] == n for r in rows if r.get("worker"))
    assert intake.load_record(session, n)["state"] == "taken"
    end = host.end(session)
    assert end.intake is None, "nothing waits"
    # The master went on to its own passes: the update round wrote the next map, as after a round one process deals.
    assert directions.load(session)[0]["pending"]["directions"][0]["id"] == "m-kv"
    before = (session / "session.json").read_text()

    # The same file again, as a launcher gives it after a kill: nothing is measured or booked twice.
    assert driver.main_master(["--config", str(cfg), "--deal", "--delivered", str(path), *RUN]) == 0
    assert calls == ["m-attn", "m-moe"]
    again = CampaignState.load(session / "session.json").lessons
    assert [r for r in again if r.get("worker") or r.get("integration")] == [
        r for r in json.loads(before)["lessons"] if r.get("worker") or r.get("integration")
    ]


def test_a_map_round_that_is_dealt_again_is_a_new_round_with_a_base_of_its_own(tmp_path, monkeypatch):
    """A dealt round that left a direction open, an integration that kept something, and time for another deal: the
    master ordered the map's round again under the same number, and the round's second base was refused, since
    workers prepared from the first must not find another. A dealt round is kept under a number the session counts,
    so the second deal of map round 1 is round 2, with a base of its own."""
    from arbor import driver
    from arbor.tests.test_dealer import RUN

    cfg, session, ws, calls, n, deliveries = _dealt_by_a_launcher(
        tmp_path, monkeypatch, {"m-attn": "confirmed", "m-moe": "confirmed"}
    )
    first = roles.read_order(roles.load(session, roles.EXIT_FILE)["path"])
    assert (n, first["round"], first["map_round"]) == (1, 1, 1), "a first deal is numbered as the map's round is"
    assert driver.main_master(["--config", str(cfg), "--deal", *RUN]) == 0  # started again while the round is out
    waits = roles.read_order(roles.load(session, roles.EXIT_FILE)["path"])
    assert (waits["id"], waits["round"]) == (first["id"], 1), "an order that waits is not written again"
    assert intake.next_round(session) == 2, "round 1's base is out: its number is used, taken in or not"
    # One worker's delivery, and a round that ended at its bound: what the other was dealt stays open.
    path = _write(session, n, deliveries[:1], ended="deadline")

    assert driver.main_master(["--config", str(cfg), "--deal", "--delivered", str(path), *RUN]) == 0

    assert intake.load_record(session, 1)["state"] == "taken" and intake.next_round(session) == 2
    again = roles.read_order(roles.load(session, roles.EXIT_FILE)["path"])
    assert (again["round"], again["map_round"]) == (2, 1), "the same map round, dealt as a new round"
    assert again["id"] != first["id"] and again["map"]["open"], "what was left open is dealt again"
    assert set(again["map"]["open"]) < set(first["map"]["open"])
    assert len(calls) == 1 and (ws / f"{calls[0]}.py").exists(), "the first deal's addition is in the master's tree"
    with pytest.raises(slots.Refused, match="round 1's base was exported"):
        slots.answer_base(str(cfg), 1)
    base = slots.answer_base(str(cfg), 2)
    assert base["round"] == 2 and base["commit"] == again["base"]["commit"], "round 2's base is the tree as it stands"


def test_a_round_that_is_still_being_taken_in_keeps_its_number_to_itself(tmp_path):
    """Cut after a round's report and before its record's last write, the record says the round is being taken in
    while the master's order is answered, so the master may deal. The next round takes the next number: under the
    round's own, its deliveries would meet a record that holds another file's digest and be refused."""
    assert intake.next_round(tmp_path) == 1
    intake._save_record(tmp_path, {"schema": intake.RECORD_SCHEMA, "round": 1, "state": intake.TAKING})
    assert intake.next_round(tmp_path) == 2
    intake._save_record(tmp_path, {"schema": intake.RECORD_SCHEMA, "round": 1, "state": intake.TAKEN})
    assert intake.next_round(tmp_path) == 2
    # A number is used from the round's base on, by either route: the one process's dealer writes no such record.
    (tmp_path / "integrate" / "round-3" / "base").mkdir(parents=True)
    assert intake.next_round(tmp_path) == 4
    (tmp_path / "integrate" / "round-9").mkdir()  # a folder that holds nothing is no round
    (tmp_path / "integrate" / "round-None").mkdir()  # nor is a campaign's with no map rounds
    assert intake.next_round(tmp_path) == 4


def test_a_master_that_does_not_deal_writes_its_order_as_before(tmp_path, monkeypatch):
    """An order's ``round`` is the map's round, and it has no ``map_round``, unless its master deals."""
    from arbor import driver
    from arbor.tests.test_dealer import RUN, _launched, _world

    cfg, session, ws, calls = _world(tmp_path, monkeypatch, {})
    _launched(cfg, monkeypatch, seconds=4 * 3600, reserve_minutes=60)
    assert driver.main_master(["--config", str(cfg), *RUN]) == 0
    order = roles.read_order(roles.load(session, roles.EXIT_FILE)["path"])
    assert order["round"] == 1 and "map_round" not in order


def test_a_file_the_master_refuses_is_a_start_refused(tmp_path, monkeypatch, capsys):
    from arbor import component, driver, host
    from arbor.tests.test_dealer import RUN

    cfg, session, ws, calls, n, deliveries = _dealt_by_a_launcher(tmp_path, monkeypatch, {})
    deliveries[0]["order"] = "an-order-nobody-dealt"
    path = _write(session, n, deliveries)
    assert driver.main_master(["--config", str(cfg), "--deal", "--delivered", str(path), *RUN]) == 2
    refused = json.loads((session / component.REFUSED_RECORD).read_text())
    assert "it was not dealt in this session" in refused["reasons"][0]
    assert host.end(session).end == "refused" and calls == [] and roles.open_order(session) is not None


def _mark(session, oid: str, **changes) -> Path:
    """The launcher's marker in a dealt order's folder: a person dropped its work with round 1."""
    doc = {
        "schema": "arbor.dropped/3",
        "order": oid,
        "round": 1,
        "by": "a.person",
        "at": "2026-01-02T03:04:05Z",
        **changes,
    }
    path = slots.order_dir(session, oid) / intake.DROPPED
    path.write_text(json.dumps({k: v for k, v in doc.items() if v != "<absent>"}))
    return path


def test_an_order_a_person_dropped_is_said_apart_from_one_that_was_never_handed_in(world):
    """A person dropped a round's dealt work and the round was dealt again: the first orders are in no delivery by
    a decision, and their work is not owed. An order that was dealt and never handed in is the one to look at."""
    from arbor import interface

    session, cfg, ran = world
    path = _deliver(session)
    doc = json.loads(path.read_text())
    doc["orders"] = doc["orders"][:1]  # o2 is left out
    path.write_text(json.dumps(doc))
    mark = _mark(session, "o2")
    assert interface.check_record("dropped", json.loads(mark.read_text())) == []
    assert intake.dropped(session, "o2", 1) == json.loads(mark.read_text())
    # Passed over, never refused: a marker of another order (a folder restored wrong), of another round, one that
    # does not validate, one that does not read.
    for changes in ({"order": "o1"}, {"round": 2}, {"schema": "<absent>"}, {"at": None}, {"more": 1}):
        _mark(session, "o2", **changes)
        assert intake.dropped(session, "o2", 1) is None, changes
    mark.write_text("{")
    assert intake.dropped(session, "o2", 1) is None and intake.dropped(session, "o1", 1) is None
    _mark(session, "o2", by=None)  # the launcher was given no name

    intake.take(cfg, session, path)

    rows = [r for r in CampaignState.load(session / "session.json").lessons if r.get("undelivered")]
    assert [r["undelivered"] for r in rows] == [{"round": 1, "orders": ["o2"], "dropped": ["o2"]}]
    assert rows[0]["change"] == (
        "round 1: 1 dealt order is in no delivery (o2): nothing of it was folded or integrated. A person dropped it "
        "with the round's work (`arbor launch --drop-round`: o2 by a person, 2026-01-02T03:04:05Z): that work was "
        "set aside and is not owed."
    )
    assert "never handed in" not in rows[0]["change"] and "slot's addition" not in rows[0]["change"]


def test_a_note_names_the_dropped_orders_and_the_ones_never_handed_in(world):
    session, cfg, ran = world
    marks = {"o2": {"by": "a.person", "at": "2026-01-02T03:04:05Z"}}
    assert intake.book_undelivered(session, 1, {"id": "master-1"}, ["o2", "o3"], marks)
    row = CampaignState.load(session / "session.json").lessons[-1]
    assert row["undelivered"] == {"round": 1, "orders": ["o2", "o3"], "dropped": ["o2"]}
    assert row["change"] == (
        "round 1: 2 dealt orders are in no delivery (o2, o3): nothing of theirs was folded or integrated. A person "
        "dropped 1 of them with the round's work (`arbor launch --drop-round`: o2 by a.person, "
        "2026-01-02T03:04:05Z): that work was set aside and is not owed. o3 was dealt and never handed in. What it "
        "kept is in its slot's addition (workers/<order id>/) and in no tree of the master's"
    )


def test_an_addition_that_is_not_its_schema_s_record_refuses_the_delivery_and_names_the_field(world):
    session, cfg, ran = world
    path = _deliver(session)
    record = session / "workers" / "o1" / "addition.json"
    add = json.loads(record.read_text())
    record.write_text(json.dumps({**add, "wheels": ["a field this master does not know"]}))
    said = intake.refusals(session, path)
    assert (
        len(said) == 1
        and said[0].startswith("order o1: its addition (workers/o1/addition.json) is not an arbor.addition/3 record: ")
        and "wheels" in said[0]
    )


def test_a_package_s_patch_is_named_relative_to_the_session_and_reaches_the_integration_resolved(world, monkeypatch):
    """An addition's record names every path relative to the session, a package's patch among them. The intake
    resolved the workspace's and handed the package's on as it was written, and the master died reading it."""
    session, cfg, ran = world
    path = _deliver(session)
    record = session / "workers" / "o1" / "addition.json"
    add = json.loads(record.read_text())
    add["packages"] = [
        {
            "name": "aiter",
            "path": "/slot/aiter",
            "tree": "t" * 40,
            "base": "b" * 40,
            "base_tree": "k" * 40,
            "head": "h" * 40,
            "patch": "workers/o1/addition-aiter.patch",
        }
    ]
    record.write_text(json.dumps(add))
    assert intake.refusals(session, path) == [
        "order o1: its addition's patch for the package aiter (workers/o1/addition-aiter.patch) is not in the session"
    ], "refused before anything is taken in, as a missing workspace patch is"
    (session / "workers" / "o1" / "addition-aiter.patch").write_text("diff\n")
    assert intake.refusals(session, path) == []
    given: list = []

    def run(config_path, session_dir, round_no, additions, measuring):
        given.extend(additions)
        return {
            "round": round_no,
            "additions": [{"order": a["order"], "outcome": "kept"} for a in additions],
            "kept": [a["order"] for a in additions],
        }

    monkeypatch.setattr(integrate, "run", run)
    intake.take(cfg, session, path)
    [entry] = given[0]["packages"]
    assert Path(entry["patch"]).is_absolute() and Path(entry["patch"]).read_text() == "diff\n"
    assert Path(given[0]["patch"]).is_absolute(), "as the workspace's patch always was"
