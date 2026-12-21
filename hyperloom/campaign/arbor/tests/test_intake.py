# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The steps of a dealt round taken into the master's session (arbor/launcher/intake.py): each safe to give twice."""

from __future__ import annotations

import json
from pathlib import Path

from arbor import directions, roles
from arbor.launcher import intake
from arbor.state import CampaignState


def _entry(did: str, **more) -> dict:
    return {
        "id": did,
        "kind": "increment",
        "title": did,
        "rank": 1,
        "status": "open",
        "why": "",
        "worked": [],
        "keeps": [],
        "flagged": False,
        **more,
    }


def _session(tmp_path: Path, *ids: str) -> Path:
    session = tmp_path / "session"
    session.mkdir(parents=True)
    CampaignState(iteration=4).save(session / "session.json")
    doc = directions.new_doc()
    doc.update(phase="active", map_round=1, directions=[_entry(i) for i in ids])
    directions.save(session, doc)
    return session


def _order(*ids: str) -> dict:
    return {
        "id": "master-1",
        "round": 1,
        "start_iteration": 5,
        "map": {"directions": [_entry(i) for i in ids], "open": list(ids)},
    }


def _dealt(order: dict, *ids: str, oid: str = "o1") -> dict:
    return {
        "id": oid,
        "deal": {"order": order["id"]},
        "map": {"directions": [d for d in order["map"]["directions"] if d["id"] in ids], "open": list(ids)},
    }


def test_a_stretch_is_booked_once(tmp_path: Path) -> None:
    session = _session(tmp_path, "m-a", "m-b")
    order = _order("m-a", "m-b")
    dealt = _dealt(order, "m-a")
    report = {
        "order": "o1",
        "ended": "reported",
        "summary": "kept one",
        "keeps": [{"change": "x"}],
        "session": "/w/o1/session",
    }
    assert intake.book_stretch(session, report, dealt, added=True) is True
    assert intake.book_stretch(session, report, dealt, added=True) is False, "the row is there: not written again"
    state = CampaignState.load(session / "session.json")
    rows = [r for r in state.lessons if r.get("worker")]
    assert len(rows) == 1 and state.iteration == 5
    assert rows[0]["worker"] == {
        "order": "o1",
        "ended": "reported",
        "session": "/w/o1/session",
        "keeps": 1,
        "addition": True,
    }
    assert rows[0]["change"] == "worker order o1 (m-a): kept one" and rows[0]["decision"] == "NOTE"


def test_a_worker_that_left_no_report_hands_its_directions_back_open() -> None:
    order = _order("m-a", "m-b")
    report = intake.unreported(_dealt(order, "m-a", "m-b"), "the worker exited -9")
    assert report["order"] == "o1" and report["directions"]["open"] == ["m-a", "m-b"]
    assert report["directions"]["closed"] == [] and report["summary"] == "no report: the worker exited -9"


def test_what_a_round_left_open_is_closed_once_and_a_dead_worker_s_directions_stay_open(tmp_path: Path, capsys) -> None:
    session = _session(tmp_path, "m-a", "m-b", "m-c", "m-d")
    order = _order("m-a", "m-b", "m-c", "m-d")
    reports = [
        {"order": "o1", "directions": {"closed": [{"id": "m-a", "status": "done", "why": "kept"}], "open": ["m-b"]}},
        intake.unreported(_dealt(order, "m-c", oid="o2"), "the worker exited -9"),
    ]
    roles.fold(session, reports[0], at=5)

    closed = intake.close_left(session, intake.Reported(order, reports, 1), {"m-c"}, timed_out=False)

    assert closed == ["m-b", "m-d"]
    by = {d["id"]: d for d in directions.load(session)[0]["directions"]}
    assert by["m-a"]["status"] == "done" and by["m-c"]["status"] == "open", "a dead worker says nothing of its own"
    assert by["m-b"]["why"] == "handed back open by 1 workers: not settled in round 1" and by["m-b"]["unsettled"]
    assert by["m-d"]["why"] == "never dealt in round 1" and by["m-d"]["status"] == "killed"
    once = json.loads((session / "directions.json").read_text())
    assert intake.close_left(session, intake.Reported(order, reports, 1), {"m-c"}, timed_out=False) == [], (
        "nothing, the second time"
    )
    assert json.loads((session / "directions.json").read_text()) == once
    assert "left open, its worker exited without a report: m-c" in capsys.readouterr().out
    # When the time is out the master ends the campaign: nothing is closed.
    again = _session(tmp_path / "t", "m-a")
    assert intake.close_left(again, intake.Reported(_order("m-a"), [], 1), set(), timed_out=True) == []
    assert directions.load(again)[0]["directions"][0]["status"] == "open"
