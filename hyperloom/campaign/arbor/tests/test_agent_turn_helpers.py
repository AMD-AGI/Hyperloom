# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The helpers around an iteration's agent turns (arbor/policy/claude_loop/ ``run_iteration``): the turn's bound
(``_run_phase``), the directories it writes in, the waits it adds to the row, what it owes and how the row names it,
its DONE line, and the commits an agent made itself (``_turn_start``, ``_fold_agent_commits``, on a real @host
repository). The loop's own tests reach these through whole iterations."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import component
from arbor import outcome as oc
from arbor.execute.workspace import HOST
from arbor.policy import claude_loop


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


# ── the turn's bound ─────────────────────────────────────────────────────────────────────────────────────────────

async def _sleeps(seconds: float, says: str = "done") -> str:
    await asyncio.sleep(seconds)
    return says


def test_a_turn_under_its_cap_gives_its_output():
    assert claude_loop._run_phase(_sleeps(0, "DONE: x"), "agent", {"phase_minutes": {"agent": 1}}) == "DONE: x"
    assert claude_loop._run_phase(_sleeps(0, "y"), "agent", {"phase_minutes": {"agent": 0}}) == "y", "0 is no cap"


def test_a_standalone_turn_past_its_cap_is_cut_and_says_which_cap():
    with pytest.raises(component.PhaseTimeout) as cut:
        claude_loop._run_phase(_sleeps(5), "agent", {"phase_minutes": {"agent": 0.002}})
    assert cut.value.bound is None
    assert str(cut.value).endswith("agent turn ran past its 0-min cap (standalone; the config's phase_minutes sets it)")


def test_a_timeout_the_agent_s_own_code_raised_is_not_the_phase_s(monkeypatch):
    async def own():
        raise asyncio.TimeoutError("the agent's own wait")

    with pytest.raises(asyncio.TimeoutError, match="the agent's own wait"):
        claude_loop._run_phase(own(), "agent", {"phase_minutes": {"agent": 1}})


def test_a_turn_with_no_time_left_before_a_host_s_bound_does_not_start(monkeypatch):
    monkeypatch.setattr(component, "turn_seconds", lambda *a, **k: 0)
    monkeypatch.setattr(component, "bound_name", lambda *a, **k: component.HANDOFF)
    started = []

    async def turn():
        started.append(1)

    with pytest.raises(component.PhaseTimeout) as cut:
        claude_loop._run_phase(turn(), "critic", {})
    assert started == [] and cut.value.bound == component.HANDOFF
    assert "critic phase not started: no time is left before the hand-off time (component mode)" in str(cut.value)


def test_a_host_s_bound_is_named_for_the_row_and_the_classifier():
    assert claude_loop._bound_says(component.HANDOFF) == "the hand-off time"
    assert claude_loop._bound_says(component.DEADLINE) == claude_loop._bound_says(None) == "the deadline"
    assert claude_loop._cut_by(component.HANDOFF) == oc.HANDOFF
    assert claude_loop._cut_by(component.DEADLINE) == claude_loop._cut_by(None) == oc.DEADLINE


# ── where it writes, what it waited ──────────────────────────────────────────────────────────────────────────────

def test_a_turn_writes_in_its_session_and_the_workspace_it_edits():
    assert claude_loop._turn_dirs(Path("/s/sess"), "/ws") == ["/s/sess", "/ws"]
    assert claude_loop._turn_dirs("/s/sess", "") == ["/s/sess"]


def test_the_waits_for_a_model_out_of_reach_add_up_on_the_iteration_s_row(monkeypatch):
    monkeypatch.setattr(claude_loop.turn, "_WAIT_NOTES", None)
    claude_loop._model_waited(30)                           # no iteration named: nowhere to add it
    notes: dict = {}
    claude_loop._waits_into(notes)
    claude_loop._model_waited(0)
    assert notes == {}, "a row with no wait has no such key"
    claude_loop._model_waited(30.04)
    claude_loop._model_waited(12.5)
    assert notes == {claude_loop.MODEL_WAIT: 42.5}
    claude_loop._waits_into(None)


def test_why_a_turn_raised_is_the_model_out_of_reach_only_after_a_failed_start(monkeypatch):
    monkeypatch.setattr(claude_loop.turn, "_unreachable", None)
    assert claude_loop._agent_symptom() == oc.AGENT_FAILED
    monkeypatch.setattr(claude_loop.turn, "_unreachable", "Couldn't connect")
    assert claude_loop._agent_symptom() == oc.AGENT_UNREACHABLE


# ── the DONE line ────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("output,change", [
    ("thinking...\nDONE: raise the batch to 64", "raise the batch to 64"),
    ("**DONE: raise the batch to 64**", "raise the batch to 64"),
    ("- **DONE:** raise the batch", "raise the batch"),
    ("DONE: first\nmore words\nDONE: last", "last"),
    ("done: lower case is a DONE line too", "lower case is a DONE line too"),
    ("DONE:", None),
    ("no done line here", None),
    ("", None),
])
def test_the_change_is_the_last_done_line_without_its_decoration(output, change):
    assert claude_loop._extract_change(output) == change


# ── what a turn owes ─────────────────────────────────────────────────────────────────────────────────────────────

def _context(campaign, state, arbor_root, map_doc) -> claude_loop._Turn:
    """The proposing turn's context as ``_turn_owes`` takes it. Of the pass it reads the state alone: the config,
    the container, the session's folder and the iteration's number here are made up, and nothing reads them."""
    return claude_loop._Turn(campaign, claude_loop._Pass(state, {}, "", Path("/unread"), 0), arbor_root, map_doc)


def test_a_turn_with_no_skills_owes_nothing():
    assert claude_loop._turn_owes(_context(None, None, "/arbor", {}), [], []) is None


def test_a_family_s_owed_skill_is_read_from_the_plugin_built_for_the_session(monkeypatch):
    from arbor import skillcheck
    from arbor.lifecycle import owed
    seen = {}

    def owes(names, found, so_far, config=None):
        seen.update(names=names, turn=so_far.turn, carried=so_far.debt, lane=so_far.lane)
        return [{"skill": "kernels:tile", "why": "w", "folders": ["/repo/kernels/tile"]},
                {"skill": "hardware", "why": "w"}]

    monkeypatch.setattr(skillcheck, "find", lambda root: {})
    monkeypatch.setattr(owed, "owes", owes)
    campaign = SimpleNamespace(config={})
    state = SimpleNamespace(lessons=[])
    got = claude_loop._turn_owes(_context(campaign, state, "/arbor", {"scope": "lane",
                                                                      "lane": {"kind": "kernel-plan"}}),
                                 ["kernels:tile", "hardware"], ["/build/kernels", "/build/other"])
    assert got.refuses is True and seen["lane"] is True
    assert got.entries[0]["folders"] == ["/repo/kernels/tile", str(Path("/build/kernels") / "skills" / "tile")]
    assert "folders" not in got.entries[1]
    chapter = claude_loop._turn_owes(_context(campaign, state, "/arbor", {}), ["hardware"], [], proposing=False)
    assert chapter.refuses is False and seen["turn"] == 0 and seen["carried"] == {}, "a chapter's own turn"
    forged = claude_loop._turn_owes(_context(campaign, state, "/arbor", {"scope": "lane",
                                                                         "lane": {"kind": "kernel-plan"}}),
                                    ["hardware"], [], forged=True)
    assert forged is not None and seen["lane"] is False, "a stage the forge did writes no kernel"


def test_a_turn_whose_skills_cannot_be_read_owes_nothing_and_says_so(monkeypatch, capsys):
    from arbor import skillcheck

    def broken(root):
        raise OSError("no skills directory")

    monkeypatch.setattr(skillcheck, "find", broken)
    context = _context(SimpleNamespace(config={}), SimpleNamespace(lessons=[]), "/a", {})
    assert claude_loop._turn_owes(context, ["x"], []) is None
    assert "what this turn owes could not be read (no skills directory): it owes nothing" in capsys.readouterr().err


def test_the_row_names_each_owed_skill_once_by_its_last_turn():
    first = claude_loop._Owes(entries=[{"skill": "a", "why": "1"}, {"skill": "b", "why": "1"}])
    second = claude_loop._Owes(entries=[{"skill": "a", "why": "2"}])
    row = claude_loop._owed_record([first, second])
    assert [(e["skill"], e["why"]) for e in row] == [("b", "1"), ("a", "2")]
    assert {e["state"] for e in row} == {"unchecked"}, "nothing could see the calls"


def test_skills_not_enforced_are_said_once_a_run(monkeypatch, capsys):
    monkeypatch.setattr(claude_loop.owed, "_owed_unchecked_said", False)
    claude_loop._say_owed_unchecked("this agent SDK has no hooks")
    claude_loop._say_owed_unchecked("this agent SDK has no hooks")
    err = capsys.readouterr().err
    assert err.count("owed skills are not enforced in this run (this agent SDK has no hooks)") == 1


# ── an agent that committed by itself ────────────────────────────────────────────────────────────────────────────

def _repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@t")
    _git(path, "config", "user.name", "t")
    (path / "serve.py").write_text("x = 1\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "template")
    return path


def test_an_agent_s_own_commits_are_folded_back_with_its_change_staged(tmp_path, capsys):
    ws = _repo(tmp_path / "ws")
    start = claude_loop._turn_start(HOST, str(ws), {})
    assert start == {str(ws): _git(ws, "rev-parse", "HEAD")}
    (ws / "serve.py").write_text("x = 2\n")
    _git(ws, "commit", "-qam", "the agent's own commit")
    (ws / "new.py").write_text("y = 1\n")
    _git(ws, "add", "new.py")
    _git(ws, "commit", "-qm", "and another")
    assert claude_loop._fold_agent_commits(HOST, start) == [str(ws)]
    assert _git(ws, "rev-parse", "HEAD") == start[str(ws)], "back where the turn started"
    assert sorted(_git(ws, "diff", "--cached", "--name-only").splitlines()) == ["new.py", "serve.py"]
    assert claude_loop._fold_agent_commits(HOST, start) == [], "nothing committed since: nothing folded"
    (tmp_path / "plain").mkdir()                    # a directory git cannot read: said, and nothing folded
    assert claude_loop._fold_agent_commits(HOST, {str(tmp_path / "plain"): "0" * 40}) == []
    assert "its commits could not be folded back" in capsys.readouterr().err


def test_a_turn_start_without_a_workspace_reads_nothing(tmp_path):
    assert claude_loop._turn_start(HOST, "", {}) == {} and claude_loop._turn_start("", str(tmp_path), {}) == {}
    (tmp_path / "plain").mkdir()
    assert claude_loop._turn_start(HOST, str(tmp_path / "plain"), {}) == {}, "a workspace git cannot read"
