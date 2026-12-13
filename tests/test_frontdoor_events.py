# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom session events``: Hyperloom 1.x's command, flags and form of output, over the engine's journal.

The journals here are made by hand in the shape the engine writes one. The names in them are invented.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom import cli
from hyperloom.frontdoor import deliver, events, state


def _entry(seq: int, kind: str, name: str, **more) -> dict:
    return {"schema": "arbor.event/1", "seq": seq, "at": "2027-01-15T00:10:00Z", "kind": kind, "name": name, **more}


def _session(tmp_path: Path, entries: list[dict] | None) -> Path:
    """A session directory whose engine wrote ``entries`` in its journal; no journal at all for ``None``."""
    session_dir = tmp_path / "workspace" / "my-model" / "20270115T000000Z-abcd1234"
    (session_dir / "engine").mkdir(parents=True)
    (session_dir / "manifest.json").write_text(json.dumps({"session_id": session_dir.name}))
    if entries is not None:
        (session_dir / "engine" / state.JOURNAL).write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    return session_dir


def _a_campaign() -> list[dict]:
    return [
        _entry(1, "event", "session_start", iteration=None),
        _entry(2, "chapter", "measure", iteration=None),
        _entry(3, "event", "iteration_start", iteration=1),
        _entry(4, "trigger", "a-skill", event="iteration_start", status="started"),
        _entry(5, "event", "keep", iteration=1, metric=1100.0),
        _entry(6, "trigger", "a-skill", event="iteration_start", status="done"),
        _entry(7, "event", "iteration_start", iteration=2),
        _entry(8, "trigger", "a-skill", event="iteration_start", status="started"),
        _entry(9, "conflict", "c1", skills=["a-skill", "b-skill"], decision="merge"),
        _entry(10, "event", "revert", iteration=2, metric=1090.0),
        _entry(11, "event", "iteration_start", iteration=3),
        _entry(12, "event", "end", iteration=3, reason="deadline", code=0, outcome="finished"),
    ]


def test_the_journal_is_counted_by_what_each_entry_is_in_1x_s_form(tmp_path, capsys):
    session_dir = _session(tmp_path, _a_campaign())
    assert cli.main(["session", "events", str(session_dir)]) == 0
    out = capsys.readouterr()
    counted = {
        "chapter:measure": 1,
        "conflict:c1:merge": 1,
        "event:end:finished": 1,
        "event:iteration_start": 3,
        "event:keep": 1,
        "event:revert": 1,
        "event:session_start": 1,
        "trigger:a-skill:done": 1,
        "trigger:a-skill:started": 2,
    }
    assert out.err == "" and json.loads(out.out) == counted
    assert out.out == json.dumps(counted, indent=2, sort_keys=True) + "\n", "1.x's form: sorted keys, two spaces"


def test_a_start_with_no_end_beside_it_is_what_a_run_that_stands_still_shows(tmp_path, capsys):
    session_dir = _session(tmp_path, _a_campaign())
    assert events.main([str(session_dir)]) == 0
    counted = json.loads(capsys.readouterr().out)
    assert counted["trigger:a-skill:started"] - counted["trigger:a-skill:done"] == 1


def test_the_last_500_entries_are_counted_unless_all_or_a_limit_is_asked(tmp_path, capsys):
    early = [_entry(n, "event", "early") for n in range(1, 11)]
    late = [_entry(n, "event", "late") for n in range(11, 511)]
    session_dir = _session(tmp_path, early + late)
    for flags, counted in (
        ([], {"event:late": 500}),
        (["--all"], {"event:early": 10, "event:late": 500}),
        (["--limit", "3"], {"event:late": 3}),
        (["--limit", "505"], {"event:early": 5, "event:late": 500}),
        (["--limit", "0"], {}),
    ):
        assert events.main([str(session_dir), *flags]) == 0
        assert json.loads(capsys.readouterr().out) == counted, flags


@pytest.mark.parametrize("flags", [["--all", "--limit", "5"], ["--limit", "-1"], ["--limit", "many"]])
def test_all_with_a_limit_and_a_limit_that_is_no_count_are_refused(flags, tmp_path, capsys):
    session_dir = _session(tmp_path, _a_campaign())
    with pytest.raises(SystemExit) as exit_:
        events.main([str(session_dir), *flags])
    out = capsys.readouterr()
    assert exit_.value.code == 2 and out.out == "" and "usage: hyperloom session events" in out.err


def test_an_empty_journal_is_an_empty_object_and_exit_0(tmp_path, capsys):
    session_dir = _session(tmp_path, [])
    assert cli.main(["session", "events", str(session_dir)]) == 0
    assert capsys.readouterr().out == "{}\n"


def test_a_session_with_no_journal_is_said_in_one_line_and_exits_2(tmp_path, capsys):
    session_dir = _session(tmp_path, None)
    assert cli.main(["session", "events", str(session_dir)]) == 2
    out = capsys.readouterr()
    journal = session_dir / "engine" / "lifecycle.jsonl"
    assert out.out == "" and out.err == f"hyperloom session events: lifecycle.jsonl not found at {journal}\n"


def test_without_a_directory_1x_s_pin_names_the_session_and_else_it_is_asked_for(tmp_path, capsys, monkeypatch):
    session_dir = _session(tmp_path, _a_campaign())
    monkeypatch.delenv(deliver.ENV_SESSION, raising=False)
    assert events.main([]) == 2
    out = capsys.readouterr()
    assert out.out == "" and out.err.count("\n") == 1 and deliver.ENV_SESSION in out.err
    monkeypatch.setenv(deliver.ENV_SESSION, str(session_dir))
    assert events.main(["--limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == {"event:end:finished": 1}


def test_a_half_written_line_is_passed_over_and_nothing_is_written(tmp_path, capsys):
    session_dir = _session(tmp_path, _a_campaign())
    with (session_dir / "engine" / state.JOURNAL).open("a") as journal:
        journal.write('{"schema": "arbor.event/1", "seq": 13, "ki')

    def snapshot() -> dict:
        return {str(p.relative_to(session_dir)): p.read_bytes() for p in sorted(session_dir.rglob("*")) if p.is_file()}

    before = snapshot()
    assert events.main([str(session_dir), "--all"]) == 0
    assert sum(json.loads(capsys.readouterr().out).values()) == 12
    assert snapshot() == before


def test_session_state_prints_a_decision_where_an_entry_has_one(tmp_path):
    """The two commands read an entry's standing the same way."""
    entry = _entry(9, "conflict", "c1", decision="merge")
    assert state.event_line(entry, 9) == "#9 c1 [conflict] merge"
    assert events.category(entry) == "conflict:c1:merge"
    assert state.standing(_entry(3, "event", "iteration_start")) is None
