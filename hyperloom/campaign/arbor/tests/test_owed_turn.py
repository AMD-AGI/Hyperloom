# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""An agent turn that owes a skill (arbor/lifecycle/owed.py): its hooks, its hold, and what an unpaid turn books."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from arbor import outcome as oc
from arbor.lifecycle import owed
from arbor.policy import claude_loop
from arbor.tests.test_iteration_exits import (INVALID, NOTHING, REVERT, Booked, Turn, after_a_clean_serve, rows, run,
                                              state, stub, world)

TIPS = {"skill": "tips", "why": "first", "unpaid": "refuse", "folders": ["/repo/.claude/skills/tips"]}
USE = {"tool": "Skill", "input": {"skill": "tips"}}


def _owes(*entries, **given) -> claude_loop._Owes:
    return claude_loop._Owes([dict(e) for e in (entries or (TIPS,))], **given)


def _context(campaign, state, arbor_root, map_doc) -> claude_loop._Turn:
    """The proposing turn's context as ``_turn_owes`` takes it. Of the pass it reads the state alone: the config,
    the container, the session's folder and the iteration's number here are made up, and nothing reads them."""
    return claude_loop._Turn(campaign, claude_loop._Pass(state, {}, "", Path("/unread"), 0), arbor_root, map_doc)


def _call(hook, **input_data):
    return asyncio.run(hook({"hook_event_name": "x", **input_data}, None, {"signal": None}))


# ── the hooks ───────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_main_agent_s_skill_and_read_calls_pay_and_a_sub_agent_s_do_not():
    owes = _owes(checked=True)
    used, _stop = claude_loop._owed_callbacks(owes)
    _call(used, tool_name="Skill", tool_input={"skill": "tips"}, agent_id="a1", agent_type="general-purpose")
    assert owes.left() == [TIPS], "a call inside a sub-agent pays nothing"
    _call(used, tool_name="Read", tool_input={"file_path": "/repo/.claude/skills/tips/SKILL.md"})
    assert owes.left() == [] and owes.record() == [{"skill": "tips", "why": "first", "state": owed.USED}]


def test_a_turn_that_ends_with_an_owed_skill_unused_is_held_twice_then_let_go():
    owes = _owes(checked=True)
    _used, stop = claude_loop._owed_callbacks(owes)
    first, second = _call(stop, stop_hook_active=False), _call(stop, stop_hook_active=True)
    assert first["decision"] == second["decision"] == "block" and "`tips`" in first["reason"]
    assert "is not taken" in first["reason"] and "1 of 2" in first["reason"] and "2 of 2" in second["reason"]
    assert _call(stop, stop_hook_active=True) == {} and owes.holds == claude_loop.OWED_HOLDS
    assert owes.refused() == [TIPS] and owes.record()[0]["state"] == owed.UNPAID_STATE


def test_a_turn_that_used_it_ends_at_once_and_one_held_ends_once_it_has():
    owes = _owes(checked=True)
    used, stop = claude_loop._owed_callbacks(owes)
    assert _call(stop)["decision"] == "block"
    _call(used, tool_name="Skill", tool_input={"command": "/tips now"})
    assert _call(stop) == {} and owes.holds == 1 and owes.refused() == []


def test_a_skill_that_only_notes_is_held_for_and_refuses_nothing():
    owes = _owes(dict(TIPS, unpaid="note"), checked=True)
    _used, stop = claude_loop._owed_callbacks(owes)
    said = _call(stop)
    assert said["decision"] == "block" and "is not taken" not in said["reason"]
    assert owes.refused() == [] and owes.record()[0]["state"] == owed.UNPAID_STATE


def test_a_skill_the_turn_did_not_load_is_not_held_for_and_is_unchecked():
    owes = _owes(checked=True, missing={"tips"})
    _used, stop = claude_loop._owed_callbacks(owes)
    assert _call(stop) == {} and owes.refused() == [] and owes.record()[0]["state"] == owed.UNCHECKED


def test_without_hooks_nothing_is_checked_and_nothing_is_refused():
    no_hooks = SimpleNamespace(__dataclass_fields__={"env": None})
    owes = _owes()
    assert claude_loop._owed_hooks(owes, no_hooks) is None and "no hooks" in owes.unchecked_why
    assert not owes.checked and owes.refused() == [] and owes.record()[0]["state"] == owed.UNCHECKED
    assert claude_loop._owed_hooks(None, no_hooks) is None, "a turn that owes nothing has no hooks"


def test_a_family_s_skill_is_looked_for_where_the_turn_sees_it(monkeypatch, tmp_path):
    entry = {"skill": "kernel:census", "why": "first", "unpaid": "refuse", "folders": ["/repo/.claude/skills/kernel"]}
    monkeypatch.setattr(owed, "owes", lambda *a, **k: [dict(entry)])
    campaign, state = SimpleNamespace(config={}), SimpleNamespace(lessons=[])
    plugins = [str(tmp_path / "skills" / "plugins" / "kernel"), str(tmp_path / "skills" / "plugins" / "dossier")]
    owes = claude_loop._turn_owes(_context(campaign, state, tmp_path, {"round_started": 3}), ["kernel:census"], plugins)
    seen_by_the_turn = str(tmp_path / "skills" / "plugins" / "kernel" / "skills" / "census")
    assert owes.entries[0]["folders"] == ["/repo/.claude/skills/kernel", seen_by_the_turn]
    assert owed.pays(owes.entries[0], [{"tool": "Read", "input": {"file_path": seen_by_the_turn + "/SKILL.md"}}])
    assert claude_loop._turn_owes(_context(campaign, state, tmp_path, None), [], plugins) is None
    monkeypatch.setattr(owed, "owes", lambda *a, **k: [])
    assert claude_loop._turn_owes(_context(campaign, state, tmp_path, None), ["kernel:census"], plugins) is None


# ── a skill owed before the code is read ────────────────────────────────────────────────────────────────────────────

CODE = "/ws/vllm"
BEFORE = dict(TIPS, why="before_read", at="read", roots=[CODE])
READS = {"tool_name": "Read", "tool_input": {"file_path": f"{CODE}/vllm/attention.py"}}
INVOKES = {"tool_name": "Skill", "tool_input": {"skill": "tips"}}


def _refusal(said) -> str | None:
    out = said.get("hookSpecificOutput") or {}
    return out.get("permissionDecisionReason") if out.get("permissionDecision") == "deny" else None


def test_a_read_of_the_code_waits_for_the_skill_and_passes_once_it_is_invoked():
    owes = _owes(BEFORE, checked=True)
    before, (used, stop) = claude_loop._owed_gate(owes), claude_loop._owed_callbacks(owes)
    assert _call(before, tool_name="Read", tool_input={"file_path": "/repo/arbor/lifecycle/owed.py"}) == {}
    assert _call(before, tool_name="Bash", tool_input={"command": "ls /tmp"}) == {} and not owes.reads
    said = _refusal(_call(before, **READS))
    assert said == owed.denial(BEFORE) and "`/tips`" in said and owes.reads == {"tips"}
    assert _refusal(_call(before, tool_name="Bash", tool_input={"command": f"grep -rn fused {CODE}/vllm"}))
    assert _call(before, **INVOKES) == {}, "the Skill call itself is never refused"
    assert _call(before, **READS) == {}, "the skill's call was made: the read passes before its result is back"
    assert owes.record() == [{"skill": "tips", "why": "before_read", "state": owed.UNPAID_STATE}]
    _call(used, **INVOKES)
    assert _call(stop) == {} and owes.record()[0]["state"] == owed.USED and owes.refused() == []


def test_a_turn_that_used_the_skill_before_it_read_the_code_is_never_refused_and_its_row_says_used():
    owes = _owes(BEFORE, checked=True)
    before, (used, stop) = claude_loop._owed_gate(owes), claude_loop._owed_callbacks(owes)
    assert _call(before, **INVOKES) == {} and owes.record() == [], "used, and no code read yet: nothing to say"
    _call(used, **INVOKES)
    assert _call(before, **READS) == {} and owes.denials == {} and owes.reads == {"tips"}
    assert owes.record() == [{"skill": "tips", "why": "before_read", "state": owed.USED}]
    assert _call(stop) == {} and owes.holds == 0 and owes.refused() == []


def test_a_turn_that_reads_no_code_owes_the_skill_nothing_and_its_row_does_not_name_it():
    owes = _owes(BEFORE, checked=True)
    before, (_used, stop) = claude_loop._owed_gate(owes), claude_loop._owed_callbacks(owes)
    assert _call(before, tool_name="Read", tool_input={"file_path": f"{CODE}/arbor/config.json"}) == {}
    assert _call(stop) == {} and owes.holds == 0
    assert owes.left() == [] and owes.refused() == [] and owes.record() == []


def test_a_read_is_refused_three_times_then_passes_and_the_skill_stays_owed():
    owes = _owes(BEFORE, checked=True)
    before, (_used, stop) = claude_loop._owed_gate(owes), claude_loop._owed_callbacks(owes)
    refused = [bool(_refusal(_call(before, **READS))) for _ in range(claude_loop.OWED_DENIALS + 2)]
    assert refused == [True, True, True, False, False] and owes.denials == {"tips": claude_loop.OWED_DENIALS}
    assert _call(stop)["decision"] == "block", "once a read waited, the turn's end holds for the skill"
    assert owes.refused() == [BEFORE] and owes.record()[0]["state"] == owed.UNPAID_STATE


def test_a_read_inside_a_sub_agent_and_a_skill_the_turn_did_not_load_are_not_waited_for():
    owes = _owes(BEFORE, checked=True)
    before = claude_loop._owed_gate(owes)
    assert _call(before, agent_id="a1", **READS) == {} and not owes.reads
    owes.missing.add("tips")
    assert _call(before, **READS) == {} and owes.reads == {"tips"}, "the read is noted, not refused"
    assert owes.refused() == [] and owes.record() == [{"skill": "tips", "why": "before_read",
                                                       "state": owed.UNCHECKED}]


def test_a_turn_nothing_can_see_says_unchecked_for_a_skill_owed_before_a_read():
    assert _owes(BEFORE).record() == [{"skill": "tips", "why": "before_read", "state": owed.UNCHECKED}]


def test_the_gate_s_hook_is_there_only_for_a_skill_owed_before_a_read(monkeypatch):
    from arbor.tests.fake_agent import FakeSDK
    with_hooks = FakeSDK(monkeypatch).Options
    plain = claude_loop._owed_hooks(_owes(), with_hooks)
    assert sorted(plain) == ["PostToolUse", "Stop"]
    gated = claude_loop._owed_hooks(_owes(BEFORE), with_hooks)
    assert sorted(gated) == ["PostToolUse", "PreToolUse", "Stop"]
    assert gated["PreToolUse"][0].matcher == "Read|Grep|Glob|Bash|Skill"


def test_a_chapter_s_own_turn_owes_only_what_is_owed_before_a_read_and_refuses_nothing(monkeypatch, tmp_path):
    asked = {}

    def owes_(names, found, so_far, config=None):
        asked.update(outcomes=so_far.outcomes, turn=so_far.turn, debt=so_far.debt)
        lanes.append(so_far.lane)
        return [dict(BEFORE)]

    lanes = []

    monkeypatch.setattr(owed, "owes", owes_)
    campaign = SimpleNamespace(config={})
    state = SimpleNamespace(lessons=[{"iteration": 1, "decision": "REVERT", "verdict": "REVERT",
                                      "skills_owed": [{"skill": "tips", "why": "first", "state": "unpaid"}]}])
    owes = claude_loop._turn_owes(_context(campaign, state, tmp_path, None), ["tips"], [], proposing=False)
    assert asked == {"outcomes": [], "turn": 0, "debt": {}}, "no turn of the round's count, and no debt of it"
    assert not owes.refuses
    owes.checked = True
    before, (_used, stop) = claude_loop._owed_gate(owes), claude_loop._owed_callbacks(owes)
    assert _refusal(_call(before, **READS))
    said = _call(stop)
    assert said["decision"] == "block" and "is not taken" not in said["reason"]
    assert owes.refused() == [] and owes.record()[0]["state"] == owed.UNPAID_STATE
    claude_loop._turn_owes(_context(campaign, state, tmp_path, None), ["tips"], [])
    assert asked["turn"] == 2 and asked["debt"] == {"tips": "first"}, "the proposing turn owes by the round's rows"
    # A kernel lane's map (a stretch's, or a lane's own session) makes the `lane` condition due in a proposing turn.
    lane_map = {"scope": "lane", "round_started": 2, "directions": [], "lane": {"kind": "kernel-plan"}}
    claude_loop._turn_owes(_context(campaign, state, tmp_path, lane_map), ["tips"], [])
    claude_loop._turn_owes(_context(campaign, state, tmp_path, lane_map), ["tips"], [], proposing=False)
    # A dealt worker's order is a lane too, with no stages: not a kernel lane.
    order = {**lane_map, "lane": {"kind": "work-order"}}
    claude_loop._turn_owes(_context(campaign, state, tmp_path, order), ["tips"], [])
    assert lanes == [False, False, True, False, False], "only a proposing turn on a kernel plan's lane"


def test_an_iteration_s_turns_name_a_skill_once_by_its_last_turn():
    first = _owes(BEFORE, dict(BEFORE, skill="census"), checked=True, reads={"tips", "census"})
    second = _owes(BEFORE, checked=True, reads={"tips"}, calls=[USE])
    third = _owes(BEFORE, checked=True)
    assert claude_loop._owed_record([first, second, third]) == [
        {"skill": "census", "why": "before_read", "state": "unpaid"},
        {"skill": "tips", "why": "before_read", "state": "used"}]


# ── the outcome ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_an_unpaid_turn_is_the_agent_s_and_counts_as_its_faults_do():
    out = oc.classify(oc.Obs("propose", oc.SKILL_UNPAID, candidate=False))
    assert (out.verdict, out.cause, out.by, out.streak) == (oc.NO_CANDIDATE, "skill_unpaid", oc.AGENT, oc.PLUS)
    assert oc.WHERE[oc.SKILL_UNPAID] == ("propose",) and "skill_unpaid" in oc.causes()


# ── the iteration ───────────────────────────────────────────────────────────────────────────────────────────────────

def _second_turn_owes(monkeypatch, owes):
    """Iteration 1 owes nothing; iteration 2's proposing turn owes ``owes``, as the turn left it."""
    turns = [None, owes]
    monkeypatch.setattr(claude_loop.propose, "_turn_owes", lambda *a, **k: turns.pop(0))
    monkeypatch.setattr(claude_loop.owed, "_owed_unchecked_said", False)


def test_a_turn_that_left_an_owed_skill_unused_has_its_change_discarded_and_is_booked(tmp_path, monkeypatch):
    _second_turn_owes(monkeypatch, _owes(checked=True, holds=2))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**dict(INVALID, verdict=NOTHING), intent="LEARN"), "no candidate, the edit gone, the streak +1"
    assert (row["cause"], row["by"]) == ("skill_unpaid", "agent") and "told 2 time(s)" in row["reason"]
    assert row["skills_owed"] == [{"skill": "tips", "why": "first", "state": "unpaid"}]


def test_an_unpaid_turn_that_had_committed_by_itself_leaves_no_commit_of_its_own(tmp_path, monkeypatch):
    """Its change is not taken: what it committed by itself goes with what it left uncommitted."""
    from arbor.tests.test_iteration_exits import AGENTS_OWN, _git
    _second_turn_owes(monkeypatch, _owes(checked=True, holds=2))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn(commits=True))
    assert got == Booked(**dict(INVALID, verdict=NOTHING), intent="LEARN"), "the kept tree, x = 1"
    assert (row["cause"], row["by"]) == ("skill_unpaid", "agent")
    assert AGENTS_OWN not in _git(tmp_path / "workspace", "log", "--format=%s").splitlines()


def test_three_unpaid_turns_in_a_row_end_the_run_and_its_end_says_whose_they_were(tmp_path, monkeypatch):
    # A skill owed at the round's first turn that the agent will not use is owed again in every iteration: a turn
    # that proposed nothing is no turn of the round's count. Nothing serves or measures in between, so the run's
    # own limit on iterations that measured nothing is what ends it.
    monkeypatch.setattr(claude_loop.propose, "_turn_owes", lambda *a, **k: _owes(checked=True, holds=2))
    cfg, session, ws = world(tmp_path)
    stub(monkeypatch, ws, session, [Turn()] * 3)

    assert run(cfg, 9) == 0

    assert [Booked.of(session, ws, n).decision for n in (1, 2, 3, 4)] == ["INVALID"] * 3 + ["(no row)"]
    for n in (1, 2, 3):
        row = rows(session, n)[-1]
        assert (row["verdict"], row["cause"], row["by"]) == (NOTHING, "skill_unpaid", "agent")
        assert row["skills_owed"] == [{"skill": "tips", "why": "first", "state": "unpaid"}]
    aborted = (session / "ABORTED.md").read_text()
    assert aborted.startswith("# The agent's turns\n") and "the harness is broken" not in aborted
    assert "3 iterations in a row had no measurement, each on the agent's side" in aborted
    assert "the run stops until that is put right. Last: the turn owed tips and ended without using it" in aborted
    assert "\nCause: skill_unpaid (agent)\n" in aborted, "what ended the run, for its exit record"
    assert state(session)["invalid_streak"] == 3


def test_a_turn_that_used_it_is_judged_as_usual_and_its_row_says_used(tmp_path, monkeypatch):
    _second_turn_owes(monkeypatch, _owes(checked=True, calls=[USE]))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**REVERT, intent="WIN") and row["skills_owed"][0]["state"] == "used"


def test_a_turn_nothing_could_check_is_judged_as_usual_and_its_row_says_unchecked(tmp_path, monkeypatch, capsys):
    _second_turn_owes(monkeypatch, _owes(unchecked_why="this agent SDK has no hooks"))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**REVERT, intent="WIN") and row["skills_owed"][0]["state"] == "unchecked"
    assert "owed skills are not enforced in this run (this agent SDK has no hooks)" in capsys.readouterr().err


def test_a_turn_that_read_the_code_past_its_refusals_without_the_skill_is_booked_as_any_unpaid_turn(tmp_path,
                                                                                                    monkeypatch):
    _second_turn_owes(monkeypatch, _owes(BEFORE, checked=True, holds=2, reads={"tips"}, denials={"tips": 3}))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**dict(INVALID, verdict=NOTHING), intent="LEARN")
    assert (row["cause"], row["by"]) == ("skill_unpaid", "agent")
    assert row["skills_owed"] == [{"skill": "tips", "why": "before_read", "state": "unpaid"}]


def test_a_turn_that_used_the_skill_and_then_read_the_code_is_judged_as_usual_and_its_row_says_used(tmp_path,
                                                                                                    monkeypatch):
    _second_turn_owes(monkeypatch, _owes(BEFORE, checked=True, reads={"tips"}, calls=[USE]))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**REVERT, intent="WIN")
    assert row["skills_owed"] == [{"skill": "tips", "why": "before_read", "state": "used"}]


def test_a_turn_that_read_no_code_is_judged_as_usual_and_its_row_names_no_skill(tmp_path, monkeypatch):
    _second_turn_owes(monkeypatch, _owes(BEFORE, checked=True))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**REVERT, intent="WIN") and "skills_owed" not in row


def test_a_skill_that_only_notes_leaves_the_turn_judged_and_its_row_says_unpaid(tmp_path, monkeypatch):
    _second_turn_owes(monkeypatch, _owes(dict(TIPS, unpaid="note"), checked=True, holds=2))
    got, row, _ = after_a_clean_serve(tmp_path, monkeypatch, Turn())
    assert got == Booked(**REVERT, intent="WIN") and row["skills_owed"][0]["state"] == "unpaid"
