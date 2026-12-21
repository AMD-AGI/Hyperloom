# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The map's length: a dossier's map aims at the open directions the config's
``directions_length`` asks, long by default; part 11 reads it from its brief or the program."""

from __future__ import annotations

import json
from types import SimpleNamespace

from arbor import chapters, directions


def _campaign(**config):
    return SimpleNamespace(config=config, pack=SimpleNamespace(name="p", policy=None), session_root="/s", identity="c")


def _map(n_open: int, n_closed: int = 0) -> list[dict]:
    dirs = [
        {
            "id": f"m-open{i}",
            "kind": "increment",
            "title": f"open {i}",
            "rank": i + 1,
            "ceiling": "1 %",
            "status": "open",
        }
        for i in range(n_open)
    ]
    dirs += [
        {
            "id": f"m-shut{i}",
            "kind": "increment",
            "title": f"shut {i}",
            "rank": n_open + i + 1,
            "ceiling": "0.1 %",
            "status": "below_floor",
            "why": "under the gate",
        }
        for i in range(n_closed)
    ]
    return dirs


def test_long_is_the_default_and_the_config_chooses():
    assert directions.length(_campaign()) == "long"
    assert directions.length(None) == "long"
    assert directions.length(_campaign(directions_length="short")) == "short"
    assert directions.length(_campaign(directions_length=" Medium ")) == "medium"
    assert "15 to 25 open directions" in directions.length_text(_campaign())


def test_a_value_that_is_no_length_reads_as_the_default_and_says_so():
    assert directions.length(_campaign(directions_length="huge")) == "long"
    assert "`huge` is not one of them, so long applies" in directions.length_text(_campaign(directions_length="huge"))


def test_only_open_directions_count_against_the_length():
    assert directions.length_note(_map(15, n_closed=10), "long") == ""
    assert directions.length_note(_map(6), "short") == ""
    few = directions.length_note(_map(7, n_closed=10), "long")
    assert few.startswith("NOTE: 7 open directions, fewer than long asks (15 to 25)") and "say so in part 11" in few
    many = directions.length_note(_map(9), "short")
    assert many.startswith("NOTE: 9 open directions, more than short asks (4 to 6)")


def test_check_prints_the_note_and_keeps_its_exit_code(tmp_path, capsys):
    path = tmp_path / "map.json"
    path.write_text(json.dumps(_map(5)))
    assert directions.main(["check", str(path), "--length", "long"]) == 0
    out = capsys.readouterr().out
    assert "OK: a map of 5 directions" in out and "NOTE: 5 open directions, fewer than long asks" in out
    assert directions.main(["check", str(path), "--length", "short"]) == 0
    assert "NOTE" not in capsys.readouterr().out
    assert directions.main(["check", str(path), "--length", "huge"]) == 2


def test_the_rounds_that_write_part_11_name_the_length():
    campaign = _campaign(directions_length="medium")
    updating = {
        "phase": "updating",
        "map_round": 2,
        "rounds": [{"closed": {"done": 3}, "keeps": 1, "started": 1, "ended": 9}],
    }
    fresh = {"phase": "fresh", "map_round": 2, "history": []}
    bootstrap = {"phase": "bootstrap"}
    for doc in (updating, fresh, bootstrap):
        assert "**Map length: medium, 8 to 12 open directions**" in directions.render(doc, None, campaign), doc
    active = {"phase": "active", "map_round": 1, "directions": _map(3)}
    assert "Map length" not in directions.render(active, None, campaign)


def test_the_directions_brief_carries_the_length_and_its_reuse_key_resolves(tmp_path):
    campaign = _campaign()
    run = chapters.Run(
        "map.directions", "dossier:directions", ("{dossier}/11-directions.md",), ("identity", "directions_length")
    )
    parts = chapters.Parts(
        [tmp_path / "11-directions.md"], {"dossier": str(tmp_path)}, "program", chapters.settings(campaign, run)
    )
    path = chapters.brief(tmp_path, run, 3, parts)
    text = path.read_text()
    assert "## Settings\n- **Map length: long, 15 to 25 open directions**" in text
    assert text.index("## Settings") < text.index("## The campaign")
    assert chapters._reuse(campaign, run) == {"identity": "", "directions_length": "long"}
    assert chapters._reuse(_campaign(directions_length="short"), run)["directions_length"] == "short"
    discover = chapters.Run("map.discover", "dossier:discover", (), ())
    assert chapters.settings(campaign, discover) == []
    assert "## Settings" not in chapters.brief(tmp_path, discover, 3, chapters.Parts([], {}, "program", [])).read_text()
