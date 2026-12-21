# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The iteration's prompt asks for the turn's pick only where the agent chose its item (the loop's side of the
``pick`` line, arbor/records/decisions.py): ``_work_named`` says when the harness named the work, and the template takes the
lines at its placeholder."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from arbor import interface
from arbor.directions import revisit, subfloor
from arbor.records import account, decisions, turn_metrics
from arbor.policy import claude_loop
from arbor.policy.claude_loop import (PICK_PLACEHOLDER, _build_agent_prompt, _not_asked, _pick_lines,
                                      _work_named)


def _map(*statuses: str, scope: str | None = None) -> dict:
    doc = {"phase": "active",
           "directions": [{"id": f"m-{i}", "status": s, "rank": i} for i, s in enumerate(statuses, 1)]}
    if scope:
        doc["scope"] = scope
    return doc


def _campaign(policy: dict | None = None):
    return SimpleNamespace(config={"policy": policy or {}}, pack=SimpleNamespace(policy={}, objective={}),
                           session_root=None)


def _named(tmp_path, monkeypatch, doc, chapter_runs=(), policy=None):
    monkeypatch.setattr(claude_loop.chapters, "turn_runs", lambda campaign, chapter, root: list(chapter_runs))
    campaign = _campaign(policy)
    at = claude_loop._Pass(None, campaign.config, "", tmp_path, 7)
    return _work_named(claude_loop._Turn(campaign, at, tmp_path, doc), "optimize")


def test_a_turn_that_chooses_among_open_directions_is_asked(tmp_path, monkeypatch):
    assert _named(tmp_path, monkeypatch, _map("open", "open", "killed")) is None


def test_no_map_and_a_single_open_direction_leave_nothing_to_choose(tmp_path, monkeypatch):
    assert _named(tmp_path, monkeypatch, None) == "no map"
    assert _named(tmp_path, monkeypatch, _map("open", "killed", "done")) == "no choice"
    assert _named(tmp_path, monkeypatch, _map()) == "no choice"


def test_the_harness_named_the_work_in_a_lane_a_revisit_a_due_bundle_and_a_chapter(tmp_path, monkeypatch):
    two = _map("open", "open")
    assert _named(tmp_path, monkeypatch, _map("open", "open", scope="lane")) == "lane"
    assert _named(tmp_path, monkeypatch, two, chapter_runs=["a run skill"]) == "chapter"
    # A revisit armed for this iteration names it; one armed for another does not.
    (tmp_path / revisit.FILE).write_text(json.dumps({"iteration": 9, "of": 3}))
    assert _named(tmp_path, monkeypatch, two) is None
    (tmp_path / revisit.FILE).write_text(json.dumps({"iteration": 7, "of": 3}))
    assert _named(tmp_path, monkeypatch, two) == "revisit"
    (tmp_path / revisit.FILE).unlink()
    monkeypatch.setattr(subfloor, "due", lambda root, campaign, state=None: True)
    assert _named(tmp_path, monkeypatch, two) == "bundle"


def test_what_could_not_be_told_is_not_asked(tmp_path, monkeypatch):
    def broken(root, campaign, state=None):
        raise OSError("the session is not readable")

    monkeypatch.setattr(subfloor, "due", broken)
    assert _named(tmp_path, monkeypatch, _map("open", "open")) == "not told (OSError)"


def test_the_lines_ask_for_a_pick_by_the_record_s_own_form():
    lines = _pick_lines()
    assert decisions.PICK_FORM in lines and "`INTENT:`" in lines
    assert decisions.asked_in(lines) == ["pick"], "the record owes what this prompt asks"
    assert lines.endswith("\n\n"), "the report's block follows on a line of its own"


def test_the_prompt_takes_the_lines_before_the_report_s_block_and_nothing_where_none_is_asked(tmp_path):
    from arbor.pack import load_campaign, render_program
    from arbor.state import CampaignState
    from arbor.tests.test_pack import _make_campaign

    campaign = load_campaign(_make_campaign(tmp_path), tmp_path)
    state = CampaignState()
    program = render_program(campaign, state, tmp_path)
    at = claude_loop._Pass(state, campaign.config, "", tmp_path, 1)
    plain = _build_agent_prompt(program, campaign, at)
    asked = _build_agent_prompt(program, campaign, at, pick=_pick_lines())
    assert PICK_PLACEHOLDER not in plain and PICK_PLACEHOLDER not in asked
    assert decisions.asked_in(plain) == [] and decisions.asked_in(asked) == ["pick"]
    # The lines stand in the report section, before its block, and the block is as it was.
    report = asked[asked.index("## Report"):]
    assert report.index(decisions.PICK_FORM) < report.index("INTENT: FIX")
    assert asked.replace(_pick_lines(), "") == plain, "nothing else of the prompt moves"


def test_the_form_shows_the_gain_outside_quotes_and_a_gain_written_as_text_is_kept_as_a_number():
    """A campaign's agents wrote "gain_pct": "20" in every pick: the form showed that place inside quotes."""
    form = decisions.PICK_FORM
    assert '"gain_pct": <' in form and '"gain_pct": "<' not in form
    assert decisions.asked_in(form) == ["pick"], "the form still asks: its `chose` has a place to fill"
    line = 'CHOICE: {"kind": "pick", "subject": "m-1", "chose": "x", "expects": {"metric": "tok_s", "gain_pct": %s}}'
    for said, kept in (('"20"', 20), ('"+3.5 %"', 3.5), ('"-2"', -2), ('" 0 "', 0), ("4", 4), ("0.5", 0.5),
                       ('"a few percent"', "a few percent")):
        got = decisions.parse(line % said)[0]["expects"]
        assert got == {"metric": "tok_s", "gain_pct": kept} and type(got["gain_pct"]) is type(kept), said
    probe = decisions.parse('CHOICE: {"kind": "pick", "chose": "x", "expects": {"shows": "the route"}}')[0]
    assert probe["expects"] == {"shows": "the route"}, "an expectation with no gain is kept as it is"


def test_an_agent_turn_asked_for_no_pick_says_why_on_its_account_line(tmp_path, monkeypatch):
    said = account.Said("agent")
    said.not_asked = "no choice"
    done = account.End("done")
    line = said.record(11, 1, done)
    assert line["not_asked"] == "no choice" and "asked" not in line
    assert interface.check_record("account", line) == [] and decisions.owes(line) == []
    said.asked = ["pick"]
    assert "not_asked" not in said.record(11, 1, done), "a turn that was asked says what, and no reason"
    assert "not_asked" not in account.Said("critic").record(11, 1, done), "no reason was given: no key"

    # Through the turn's own entry: the loop's reason reaches the line the turn writes, and only with no pick asked.
    monkeypatch.setattr(turn_metrics, "_TO", None)
    monkeypatch.setattr(turn_metrics, "_SAID", {})
    monkeypatch.setattr(account, "_FAILED", {"said": False})
    turn_metrics.into(tmp_path, 11)

    async def once(prompt, cwd, allowed_tools, label, asks):
        turn_metrics.current().start()
        return "done"

    monkeypatch.setattr(claude_loop.turn, "_run_claude_once", once)
    asyncio.run(claude_loop._run_claude("do the work", str(tmp_path), [], label="agent",
                                        asks=claude_loop._Asks(not_asked="lane")))
    asyncio.run(claude_loop._run_claude("do the work\n" + _pick_lines(), str(tmp_path), [], label="agent",
                                        asks=claude_loop._Asks(not_asked=None)))
    asyncio.run(claude_loop._run_claude("judge it", str(tmp_path), [], label="critic"))
    lines = account.read(tmp_path)
    assert [(r["turn"], r.get("asked"), r.get("not_asked")) for r in lines] == [
        ("agent", None, "lane"), ("agent", ["pick"], None), ("critic", None, None)]
    assert all(interface.check_record("account", r) == [] for r in lines)


def _what_each_turn_is_asked(monkeypatch) -> dict:
    """Every turn the loop starts from here on goes through a recorder: by the turn's label, the reason its first
    start carries for asking nothing and what its prompt asks."""
    inner, seen = claude_loop._run_claude, {}

    async def record(prompt, cwd, allowed_tools, label="agent", asks=claude_loop._ASKS_NOTHING):
        seen.setdefault(label, (asks.not_asked, decisions.asked_in(prompt)))
        return await inner(prompt, cwd, allowed_tools, label=label, asks=asks)
    monkeypatch.setattr(claude_loop.measure, "_run_claude", record)
    monkeypatch.setattr(claude_loop.propose, "_run_claude", record)
    monkeypatch.setattr(claude_loop.serve, "_run_claude", record)
    return seen


def test_the_loop_gives_the_agent_s_turn_its_reason_and_no_other_turn_one(tmp_path, monkeypatch):
    from arbor.tests.test_iteration_safety import Turn, run, stub, world

    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit="x = 2")])
    seen = _what_each_turn_is_asked(monkeypatch)
    assert run(cfg, 1) == 0
    assert seen["agent"] == ("no map", []), "the stubbed session has no map: nothing to choose among, and it says so"
    assert seen["server"][0] is None and seen["bench"][0] is None, "a reason is an iteration's agent turn's alone"


def test_the_reason_is_the_loop_s_or_the_template_s_and_none_where_the_prompt_asks():
    plain = "the campaign's own template, with no placeholder for the lines"
    assert _not_asked("lane", plain) == "lane" and _not_asked("no choice", plain + _pick_lines()) == "no choice"
    assert _not_asked(None, plain) == claude_loop.NO_PLACE == "template", "the loop would have asked"
    assert _not_asked(None, plain + "\n" + _pick_lines()) is None


def test_a_form_the_prompt_quotes_asks_for_no_pick_where_the_loop_named_the_work(tmp_path, monkeypatch):
    """The loop decides whether a pick is asked. Where it named the work it gave the prompt no lines, and a form
    that stands in the prompt all the same (a host's note quotes it, an earlier turn echoed it) asks for none: the
    line keeps the loop's reason, and the turn owes no pick."""
    monkeypatch.setattr(turn_metrics, "_TO", None)
    monkeypatch.setattr(turn_metrics, "_SAID", {})
    monkeypatch.setattr(account, "_FAILED", {"said": False})
    turn_metrics.into(tmp_path, 12)

    async def once(prompt, cwd, allowed_tools, label, asks):
        turn_metrics.current().start()
        return "done"

    monkeypatch.setattr(claude_loop.turn, "_run_claude_once", once)
    quoted = "a note from the host quotes the form:\n" + _pick_lines()
    assert decisions.asked_in(quoted) == ["pick"], "the form is in the prompt"
    asyncio.run(claude_loop._run_claude(quoted, str(tmp_path), [], label="agent",
                                        asks=claude_loop._Asks(not_asked="lane")))
    line = account.read(tmp_path)[-1]
    assert (line.get("asked"), line.get("not_asked")) == (None, "lane") and decisions.owes(line) == []
    long = account.Said("agent")
    long.not_asked = "not told (" + "x" * 200 + ")"
    cut = long.record(12, 1, account.End("done"))["not_asked"]
    assert len(cut) == 80, "a reason is a few words: it is cut, never a text"


def test_a_whole_iteration_with_open_directions_to_choose_among_asks_its_agent_turn(tmp_path, monkeypatch):
    """Through the loop: with two open directions on the map the iteration's agent turn is sent the pick's lines
    and no reason, and the measuring turns are asked for their own kind."""
    from arbor.tests.test_iteration_safety import Turn, run, stub, world

    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn(edit="x = 2")])
    from arbor import directions

    monkeypatch.setattr(directions, "current", lambda campaign, state: _map("open", "open"))
    seen = _what_each_turn_is_asked(monkeypatch)
    assert run(cfg, 1) == 0
    assert seen["agent"] == (None, ["pick"]), "the agent chooses among the open directions: asked, and no reason"
    assert seen["server"] == (None, ["workaround"]) and seen["bench"] == (None, ["workaround"])

