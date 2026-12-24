# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``python3 -m arbor slots carry`` (arbor/slots/): the ledger records earlier workers wrote on a dealt order's
directions, laid into the order's own session before its worker starts. A dealt worker runs in a session of its
own, so without this a direction that is dealt again starts from an empty ledger. Git is real (``@host``
workspaces); the iterations are the dealer tests' fakes."""

from __future__ import annotations

import json
import subprocess

import pytest

from arbor import host, interface, roles, slots
from arbor.knowledge import ledger
from arbor.tests.test_slots_command import _ask, _mapped, _ran


def _learned(session, order_id: str) -> list[str]:
    """What the first order's worker left in its ledger: a fact, a dead end that retracts a KEEP of that session,
    an assumption (not carried), and a record that was itself carried from elsewhere. The file's lines."""
    path = ledger.ledger_path(slots.order_dir(session, order_id) / "session")
    path.unlink(missing_ok=True)
    ledger.append(path, ledger.Finding("f-shape", "FACT", "the kernel is bound by its reads", iteration=2, ts=11.0))
    ledger.append(
        path,
        ledger.Finding(
            "d-async",
            "DEAD_END",
            "async copy loses 3 %",
            iteration=3,
            ts=12.0,
            retracts=1,
            scope={"image": "img:1", "concurrency": 64},
        ),
    )
    ledger.append(path, ledger.Finding("a-guess", "ASSUMPTION", "the batch is 64", iteration=3, ts=13.0))
    with path.open("a") as fh:
        fh.write(
            json.dumps(
                {
                    "id": "f-older",
                    "type": "FACT",
                    "claim": "from a round before",
                    "iteration": 0,
                    "ts": 5.0,
                    slots.CARRIED_FROM: {"order": "x", "session": "workers/x/session", "iteration": 4},
                }
            )
            + "\n"
        )
    return path.read_text().splitlines()


def _dealt_again(tmp_path, monkeypatch, capsys):
    """A direction that ran in slot w1 in round 1 and is dealt again in round 2, the slot prepared for it and its
    worker not started: (config, session, the first order's id, the second prepare's answer)."""
    cfg, session, first, _ready = _ran(tmp_path, monkeypatch, capsys)
    assert _ask(capsys, "addition", "--config", str(cfg), "--round", "1", "--slot", "w1", "--order-id", first)[0] == 0
    master = roles.read_order(session / roles.ORDER_FILE)
    held = {
        d["id"]
        for d in json.loads((slots.order_dir(session, first) / roles.ORDER_FILE).read_text())["map"]["directions"]
    }
    again = roles.deal({**master, "id": "the-next-round", "round": 2}, [], [], 1)
    assert {d["id"] for d in again["map"]["directions"]} == held, "the same direction, dealt again"
    dealt = tmp_path / "dealt-2.json"
    dealt.write_text(json.dumps(again))
    assert _ask(capsys, "base", "--config", str(cfg), "--round", "2")[0] == 0
    code, ready = _ask(
        capsys,
        "prepare",
        "--config",
        str(cfg),
        "--round",
        "2",
        "--slot",
        "w1",
        "--order",
        str(dealt),
        "--deadline",
        "none",
    )
    assert code == 0 and ready["order"] != first, ready
    return cfg, session, first, ready


def _carry(capsys, cfg, order_id: str, round_no: int = 2):
    return _ask(capsys, "carry", "--config", str(cfg), "--round", str(round_no), "--slot", "w1", "--order-id", order_id)


def test_carry_lays_the_earlier_order_s_facts_and_dead_ends_into_the_new_order_s_ledger(tmp_path, monkeypatch, capsys):
    cfg, session, first, ready = _dealt_again(tmp_path, monkeypatch, capsys)
    before = _learned(session, first)

    code, doc = _carry(capsys, cfg, ready["order"])

    assert code == 0 and interface.check_record("slots_carried", doc) == [], interface.check_record(
        "slots_carried", doc
    )
    mine = ledger.ledger_path(slots.order_dir(session, ready["order"]) / "session")
    assert doc == {
        "schema": "arbor.slots_carried/3",
        "round": 2,
        "slot": "w1",
        "order": ready["order"],
        "records": 2,
        "from": [{"order": first, "round": 1, "records": 2}],
        "ledger": str(mine),
    }
    assert slots.SCHEMAS["carry"] == interface.ROLE_SCHEMAS["slots_carried"]
    rows = [json.loads(line) for line in mine.read_text().splitlines()]
    assert [(r["id"], r["type"], r["iteration"]) for r in rows] == [("f-shape", "FACT", 0), ("d-async", "DEAD_END", 0)]
    assert [r[slots.CARRIED_FROM] for r in rows] == [
        {"order": first, "session": f"workers/{first}/session", "iteration": 2},
        {"order": first, "session": f"workers/{first}/session", "iteration": 3},
    ]
    assert all("retracts" not in r for r in rows), "a carried record names no KEEP of the session it is laid into"
    assert (rows[0]["claim"], rows[0]["ts"], rows[1]["scope"]) == (
        "the kernel is bound by its reads",
        11.0,
        {"image": "img:1", "concurrency": 64},
    ), "as it was written"
    # The loop reads the file as any ledger: two records, none of the current iteration, none that retracts.
    found = ledger.load(mine)
    assert [(f.id, f.iteration, f.retracts) for f in found] == [("f-shape", 0, None), ("d-async", 0, None)]
    assert json.loads((slots.order_dir(session, ready["order"]) / slots.CARRIED_FILE).read_text()) == doc
    earlier = ledger.ledger_path(slots.order_dir(session, first) / "session")
    assert earlier.read_text().splitlines() == before, "the earlier session is read, never written"
    assert not (slots.order_dir(session, ready["order"]) / "session" / "session.json").exists()


def test_carry_asked_again_answers_the_same_and_writes_nothing_twice(tmp_path, monkeypatch, capsys):
    cfg, session, first, ready = _dealt_again(tmp_path, monkeypatch, capsys)
    _learned(session, first)
    _code, doc = _carry(capsys, cfg, ready["order"])
    mine = ledger.ledger_path(slots.order_dir(session, ready["order"]) / "session")
    ledger.append(mine, ledger.Finding("f-new", "FACT", "written since", iteration=1))

    code, again = _carry(capsys, cfg, ready["order"])

    assert code == 0 and again == doc
    assert [f.id for f in ledger.load(mine)] == ["f-shape", "d-async", "f-new"], "nothing laid a second time"


def test_carry_is_refused_once_the_worker_has_started_and_for_another_order(tmp_path, monkeypatch, capsys):
    cfg, session, first, ready = _dealt_again(tmp_path, monkeypatch, capsys)
    _learned(session, first)

    code, doc = _carry(capsys, cfg, "not-the-order")
    assert code == 2 and doc["key"] == "order-id" and "was last prepared for" in doc["error"]

    started = slots.order_dir(session, ready["order"]) / "session"
    started.mkdir(parents=True)
    (started / "session.json").write_text("{}")
    code, doc = _carry(capsys, cfg, ready["order"])
    assert code == 2 and doc["key"] == "order-id" and "has started" in doc["error"]
    assert not ledger.ledger_path(started).exists(), "records are laid before the worker starts, or not at all"

    code, doc = _ask(capsys, "carry", "--config", str(cfg), "--round", "2", "--slot", "w1", "--order", "a-file")
    assert code == 2 and "`carry` takes the dealt order's id" in doc["error"]


def test_carry_with_no_earlier_order_for_the_directions_lays_nothing(tmp_path, monkeypatch, capsys):
    cfg, session, _ws, _order, dealt = _mapped(tmp_path, monkeypatch)
    assert _ask(capsys, "base", "--config", str(cfg), "--round", "1")[0] == 0
    code, ready = _ask(
        capsys,
        "prepare",
        "--config",
        str(cfg),
        "--round",
        "1",
        "--slot",
        "w1",
        "--order",
        str(dealt),
        "--deadline",
        "none",
    )
    assert code == 0

    code, doc = _carry(capsys, cfg, ready["order"], round_no=1)

    assert code == 0 and (doc["records"], doc["from"], doc["ledger"]) == (0, [], None)
    assert interface.check_record("slots_carried", doc) == []
    assert not ledger.ledger_path(slots.order_dir(session, ready["order"]) / "session").exists()


def test_the_client_asks_carry_by_the_order_s_id(tmp_path, monkeypatch, capsys):
    cfg, session, first, ready = _dealt_again(tmp_path, monkeypatch, capsys)
    _learned(session, first)

    def run(args, arbor=None, python=None, env=None, timeout=300, sub=""):
        capsys.readouterr()
        code = slots.main(args[1:])
        return subprocess.CompletedProcess(args, code, capsys.readouterr().out, "")

    monkeypatch.setattr(host, "_run", run)
    doc = host.slots("carry", cfg, round=2, slot="w1", order_id=ready["order"])
    assert (doc["order"], doc["records"]) == (ready["order"], 2)
    assert "carry" in host.SLOTS_VERBS and tuple(slots.VERBS) == host.SLOTS_VERBS


def test_a_record_that_was_carried_is_not_counted_by_the_session_it_was_laid_into(tmp_path):
    """The KB collector gives each ledger record an owner by its iteration or its time; a carried record is exported
    by the session that wrote it, and counted in the one it was laid into it would be exported twice."""
    from arbor.collect.kb import session as kb

    seen = []
    owners = type("Owners", (), {"by_iteration": lambda self, iteration, ts: (seen.append(iteration), "owner")[1]})()
    (tmp_path / "ledger.jsonl").write_text(
        json.dumps({"id": "f-own", "type": "FACT", "claim": "its own", "iteration": 1, "ts": 2.0})
        + "\n"
        + json.dumps(
            {
                "id": "f-shape",
                "type": "FACT",
                "claim": "carried",
                "iteration": 0,
                "ts": 1.0,
                slots.CARRIED_FROM: {"order": "o", "session": "workers/o/session", "iteration": 2},
            }
        )
        + "\n"
    )
    s = type("S", (), {})()
    s.session, s.owners, s.dir = {"lessons": []}, owners, tmp_path
    s.own_lessons, s.own_ledger = {"owner": []}, {"owner": []}

    kb._own_rows(s)

    assert [e["row"]["id"] for e in s.own_ledger["owner"]] == ["f-own"] and seen == [1]


@pytest.mark.parametrize("carry", [True, False])
def test_a_launch_with_continue_asks_for_the_earlier_ledger_before_each_worker_starts(monkeypatch, tmp_path, carry):
    from arbor.launcher import round as dealt
    from arbor.tests.test_launcher_round import World

    world = World(monkeypatch, tmp_path)
    asked, slots_of = [], world.slots

    def with_carry(verb, config, **kw):
        if verb != "carry":
            return slots_of(verb, config, **kw)
        asked.append((kw["slot"], kw["order_id"], len(world.launched)))
        if kw["order_id"] == "o-d2":
            return {"error": "its worker has started", "key": "order-id"}
        return {"records": 3, "from": [{"order": "o-old", "round": 1, "records": 3}], "ledger": "somewhere"}

    monkeypatch.setattr(host, "slots", with_carry)

    out, how = world.round(carry=carry).run()

    assert how == dealt.DRAINED
    if not carry:
        assert asked == [] and not any("ledger record" in line for line in world.said)
        return
    assert asked == [("w1", "o-d1", 0), ("w2", "o-d2", 1)], "after the prepare, before that order's worker starts"
    assert "round 1: w1 starts with 3 ledger record(s) of order o-old" in world.said
    assert "round 1: w2 starts without earlier ledger records (its worker has started)" in world.said
    assert [order for _slot, order, _ in world.prepared] == ["o-d1", "o-d2"] and len(world.launched) == 2, (
        "a refusal costs the worker nothing: it starts"
    )


def test_a_record_superseded_under_its_id_by_another_type_is_not_laid(tmp_path, monkeypatch, capsys):
    """The harness itself supersedes a dead end: after a REVERT close under the bar ``_open_leads`` files it again
    as an UNKNOWN under the same id, so that the idea stays open. Laid as it was first written, the next worker's
    program would list it under the dead ends. The same for a fact its worker later wrote as an assumption. A
    dead end that became a fact stands, with both of its records."""
    from types import SimpleNamespace

    from arbor.policy import claude_loop

    cfg, session, first, ready = _dealt_again(tmp_path, monkeypatch, capsys)
    theirs = slots.order_dir(session, first) / "session"
    path = ledger.ledger_path(theirs)
    path.unlink(missing_ok=True)
    ledger.append(
        path,
        ledger.Finding(
            "d-async", "DEAD_END", "async copy loses 0.8 %", iteration=3, ts=11.0, revisit_if="the copy is batched"
        ),
    )
    ledger.append(path, ledger.Finding("f-bound", "FACT", "the kernel is bound by its reads", iteration=3, ts=12.0))
    ledger.append(path, ledger.Finding("d-turned", "DEAD_END", "a wider tile loses", iteration=4, ts=13.0))
    ledger.append(path, ledger.Finding("f-stays", "FACT", "the batch is 64", iteration=4, ts=14.0))
    filed = claude_loop._open_leads(
        SimpleNamespace(session_root=theirs), ["d-async"], {"delta_pct": -0.8, "band_pct": 1.5, "bar_pct": 1.0}
    )
    ledger.append(
        path, ledger.Finding("f-bound", "ASSUMPTION", "bound by its reads, not measured", iteration=5, ts=15.0)
    )
    ledger.append(
        path, ledger.Finding("d-turned", "FACT", "a wider tile wins once the copy is async", iteration=6, ts=16.0)
    )
    assert filed == ["d-async"]
    assert {f.id: f.type for f in ledger.current(ledger.load(path))} == {
        "d-async": "UNKNOWN",
        "f-bound": "ASSUMPTION",
        "d-turned": "FACT",
        "f-stays": "FACT",
    }

    code, doc = _carry(capsys, cfg, ready["order"])

    assert code == 0 and doc["records"] == 3, doc
    mine = ledger.ledger_path(slots.order_dir(session, ready["order"]) / "session")
    rows = [json.loads(line) for line in mine.read_text().splitlines()]
    assert [(r["id"], r["type"]) for r in rows] == [("d-turned", "DEAD_END"), ("f-stays", "FACT"), ("d-turned", "FACT")]
    assert {f.id: f.type for f in ledger.current(ledger.load(mine))} == {"d-turned": "FACT", "f-stays": "FACT"}, (
        "what the earlier session held open, or only assumed, is not closed for the next worker"
    )


def test_a_later_order_s_record_supersedes_an_earlier_order_s_under_the_same_id(tmp_path, monkeypatch, capsys):
    """Two earlier orders held the direction. The first wrote a dead end; the second, later, wrote the same id as
    an open question and a fact of its own. Only what still stands is laid: the second's fact."""
    cfg, session, first, ready = _dealt_again(tmp_path, monkeypatch, capsys)
    one = ledger.ledger_path(slots.order_dir(session, first) / "session")
    one.unlink(missing_ok=True)
    ledger.append(one, ledger.Finding("d-x", "DEAD_END", "async copy loses", iteration=2, ts=11.0))
    between = slots.order_dir(session, "o-between")
    between.mkdir(parents=True)
    order = json.loads((slots.order_dir(session, first) / roles.ORDER_FILE).read_text())
    (between / roles.ORDER_FILE).write_text(json.dumps({**order, "id": "o-between", "round": 2}))
    two = ledger.ledger_path(between / "session")
    ledger.append(two, ledger.Finding("d-x", "UNKNOWN", "tried once, close under the bar", iteration=1, ts=21.0))
    ledger.append(two, ledger.Finding("f-new", "FACT", "the copy is the bound", iteration=2, ts=22.0))

    code, doc = _carry(capsys, cfg, ready["order"])

    assert code == 0 and doc["records"] == 1 and doc["from"] == [{"order": "o-between", "round": 2, "records": 1}], doc
    mine = ledger.ledger_path(slots.order_dir(session, ready["order"]) / "session")
    assert [(f.id, f.type) for f in ledger.load(mine)] == [("f-new", "FACT")]


def test_a_carry_that_could_not_be_run_is_said_and_the_worker_starts(monkeypatch, tmp_path):
    """The verb ending in an error of its own, or running out of its time, raises in the client. What the worker
    would have read is knowledge, not a condition: the round says so and starts the worker."""
    from arbor.launcher import round as dealt
    from arbor.tests.test_launcher_round import World

    world = World(monkeypatch, tmp_path)
    slots_of = world.slots

    def broken(verb, config, **kw):
        if verb == "carry" and kw["slot"] == "w1":
            raise host.HostError("arbor slots carry: no answer within 300 s")
        if verb == "carry":
            return {"records": 0, "from": [], "ledger": None}
        return slots_of(verb, config, **kw)

    monkeypatch.setattr(host, "slots", broken)

    out, how = world.round(carry=True).run()

    assert how == dealt.DRAINED and len(world.launched) == 2, "both workers start"
    assert "round 1: w1 starts without earlier ledger records (arbor slots carry: no answer within 300 s)" in world.said


def test_a_record_whose_id_cannot_be_a_key_is_passed_over_and_the_others_are_laid(tmp_path, monkeypatch, capsys):
    """An agent writes its ledger by hand. A record with a list or a mapping for an id is valid to the ledger's
    reading, and an id is what one record supersedes another by: such a record made the verb fail, and a worker
    whose round asks with ``--continue`` then started with none of the records the earlier worker did write well.
    The loop's own reading of a session breaks on such a record too. A number for an id it reads and shows, so
    that one is laid."""
    cfg, session, first, ready = _dealt_again(tmp_path, monkeypatch, capsys)
    path = ledger.ledger_path(slots.order_dir(session, first) / "session")
    path.unlink(missing_ok=True)
    ledger.append(path, ledger.Finding("f-bound", "FACT", "the kernel is bound by its reads", iteration=2, ts=11.0))
    with path.open("a") as fh:
        fh.write(
            json.dumps(
                {"id": ["f-a", "f-b"], "type": "FACT", "claim": "two ids in one record", "iteration": 2, "ts": 12.0}
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "id": {"name": "d-x"},
                    "type": "DEAD_END",
                    "claim": "an id that is a mapping",
                    "iteration": 3,
                    "ts": 13.0,
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps({"id": 7, "type": "FACT", "claim": "a number for an id", "iteration": 3, "ts": 13.5}) + "\n"
        )
    ledger.append(path, ledger.Finding("d-async", "DEAD_END", "async copy loses 3 %", iteration=3, ts=14.0))
    assert len(ledger.load(path)) == 5, "the ledger's own reading takes all five"
    with pytest.raises(TypeError):
        ledger.current(ledger.load(path))  # what the writing session's own loop meets

    code, doc = _carry(capsys, cfg, ready["order"])

    assert code == 0 and doc["records"] == 3 and doc["from"] == [{"order": first, "round": 1, "records": 3}], doc
    mine = ledger.ledger_path(slots.order_dir(session, ready["order"]) / "session")
    laid = ledger.load(mine)
    assert [(f.id, f.type) for f in laid] == [("f-bound", "FACT"), (7, "FACT"), ("d-async", "DEAD_END")]
    assert len(ledger.current(laid)) == 3, "and the next worker's loop reads what was laid"
