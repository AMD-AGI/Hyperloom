# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The exit record's map counts a map that is written and waits to start (arbor.host 2.62): a run that ended
between its dossier and its first iteration read as finished with nothing open."""

from __future__ import annotations

import json

from arbor import component


def _session(tmp_path, doc: dict):
    session = tmp_path / "s"
    session.mkdir(parents=True)
    (session / "session.json").write_text(json.dumps({"iteration": 1, "lessons": []}))
    (session / "directions.json").write_text(json.dumps({"version": 1, "map_round": 0, "phase": "bootstrap",
                                                         "directions": [], **doc}))
    return session


def test_a_map_that_waits_to_start_is_counted(tmp_path):
    waiting = [{"id": f"d{i}", "title": "t", "status": "open"} for i in range(43)]
    session = _session(tmp_path, {"pending": {"directions": waiting, "from": "bootstrap", "iteration": 1,
                                              "source": ""}})
    got = component.map_counts(session)
    assert (got["open"], got["pending"], got["closed"], got["phase"]) == (0, 43, 0, "bootstrap")
    spent = component.Ended(detail="the time budget is spent (150 of 211 min)", hosted=False)
    record = component.exit_record(session, "done", spent)
    assert record["map"]["pending"] == 43 and record["outcome"] == "finished"
    assert record["detail"].startswith("the time budget is spent")


def test_no_map_waiting_reads_zero(tmp_path):
    session = _session(tmp_path, {"pending": None})
    assert component.map_counts(session)["pending"] == 0
    session = _session(tmp_path / "b", {})
    assert component.map_counts(session)["pending"] == 0
    assert component.map_counts(tmp_path / "none") is None
