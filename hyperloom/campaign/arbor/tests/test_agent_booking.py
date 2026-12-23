# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How an iteration that ended before the gate is booked (arbor/policy/claude_loop/): ``_not_measured``,
``_settle``, ``_control_says``, the critic's verdict line (``_parse_critic_decision``), a node that failed its control
(``_alarm``), and dead ends filed again as open (``_open_leads``). On a plain CampaignState and a session of files;
the loop's own tests reach these through whole iterations."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor.knowledge import ledger
from arbor import outcome as oc
from arbor.execute import kept
from arbor.policy import claude_loop
from arbor.state import CampaignState, Recorded


@pytest.fixture(autouse=True)
def _reachable(monkeypatch):
    monkeypatch.setattr(claude_loop.turn, "_unreachable", None)


def _state(**notes) -> CampaignState:
    state = CampaignState(iteration=4)
    state.iteration_notes.update(notes)
    return state


def _out(verdict, cause="start_failed", by=oc.CHANGE, streak=oc.PLUS, stop=False) -> oc.Outcome:
    return oc.Outcome(verdict=verdict, cause=cause, by=by, streak=streak, stop=stop)


# ── NOT MEASURED ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_not_measured_iteration_is_booked_saved_and_said_so(tmp_path, capsys):
    state = _state()
    got = claude_loop._not_measured(
        state,
        tmp_path,
        Recorded(
            iteration=5, change="flags", tier=state.tier, reason="the bench never ran", claim_class="A", findings=["f1"]
        ),
    )
    assert got == {
        "iteration": 5,
        "decision": "INVALID",
        "metric": None,
        "change": "flags",
        "claim_class": "A",
        "findings": ["f1"],
        "reason": "the bench never ran",
    }
    assert state.invalid_streak == 1 and state.lessons[-1]["decision"] == "INVALID"
    assert CampaignState.load(tmp_path / "session.json").invalid_streak == 1, "saved"
    assert "[arbor] NOT MEASURED — the bench never ran. Counters unchanged" in capsys.readouterr().err
    assert not (tmp_path / "ABORTED.md").exists()


def test_a_hold_leaves_the_unmeasured_streak_where_it_was(tmp_path):
    state = _state()
    state.invalid_streak = 2
    claude_loop._not_measured(
        state, tmp_path, Recorded(iteration=5, change="c", tier=state.tier, reason="the deadline"), hold=True
    )
    assert state.invalid_streak == 2 and not (tmp_path / "ABORTED.md").exists()


def test_no_candidate_is_said_on_the_row_and_the_line(tmp_path, capsys):
    state = _state()
    claude_loop._not_measured(
        state,
        tmp_path,
        Recorded(iteration=5, change="c", tier=state.tier, reason="the turn ended early", no_candidate=True),
    )
    assert "[arbor] NOT MEASURED (no candidate) — the turn ended early" in capsys.readouterr().err
    assert (state.lessons[-1]["decision"], state.lessons[-1]["verdict"]) == ("INVALID", oc.NO_CANDIDATE)


@pytest.mark.parametrize(
    "by,head,says",
    [
        (oc.AGENT, "# The agent's turns", "3 iterations in a row had no measurement, each on the agent's side"),
        (oc.ENVIRONMENT, "# The node", "3 iterations in a row had no measurement, each because of the node"),
        (oc.HARNESS, claude_loop.HARNESS_HEAD, "3 consecutive not-measured iterations — the harness is broken"),
    ],
)
def test_the_streak_s_last_unmeasured_iteration_ends_the_run_saying_whose_it_was(tmp_path, by, head, says):
    state = _state(cause="start_failed", by=by)
    state.node["container"] = "node-7"
    for n in (1, 2):
        state.lessons.append({"iteration": n, "decision": "INVALID", "by": by})
    state.invalid_streak = 2
    claude_loop._not_measured(
        state, tmp_path, Recorded(iteration=3, change="c", tier=state.tier, reason="it never served")
    )
    text = (tmp_path / "ABORTED.md").read_text()
    assert text.startswith(head + "\n\nCause: start_failed (" + by + ")\nNode: node-7\n\n")
    assert says in text and text.rstrip().endswith("Last: it never served")


def test_a_stop_ends_the_run_at_once_with_its_own_message(tmp_path):
    state = _state()
    claude_loop._not_measured(
        state,
        tmp_path,
        Recorded(iteration=1, change="c", tier=state.tier, reason="the validators moved"),
        stop="pinned validators moved",
    )
    assert state.invalid_streak == 1
    assert (tmp_path / "ABORTED.md").read_text() == f"{claude_loop.HARNESS_HEAD}\n\npinned validators moved\n"


def test_an_unreachable_model_writes_the_head_a_host_resumes_on(tmp_path, monkeypatch):
    monkeypatch.setattr(claude_loop.turn, "_unreachable", "Couldn't connect through your proxy")
    state = _state()
    claude_loop._not_measured(
        state,
        tmp_path,
        Recorded(iteration=1, change="c", tier=state.tier, reason="no turn"),
        stop="the agent could not start",
    )
    text = (tmp_path / "ABORTED.md").read_text()
    assert text.startswith(claude_loop.component.UNREACHABLE_HEAD + "\n\n")
    assert "The model could not be reached: Couldn't connect through your proxy\nthe agent could not start" in text
    monkeypatch.setattr(claude_loop.turn, "_unreachable", "API Error: 403 forbidden")
    state = _state()
    claude_loop._not_measured(
        state, tmp_path, Recorded(iteration=1, change="c", tier=state.tier, reason="no turn"), stop="refused"
    )
    assert "The model refused the agent: API Error: 403 forbidden" in (tmp_path / "ABORTED.md").read_text()


def test_a_row_with_no_reason_is_refused_before_anything_is_said_or_booked(tmp_path, capsys):
    # The reason was a required argument; as a field of the row it could be left out. It is refused as it was:
    # before the line the collector counts is printed, and before a row is booked or the session is saved.
    state = _state()
    with pytest.raises(TypeError, match="reason"):
        claude_loop._not_measured(state, tmp_path, Recorded(iteration=4, change="c", tier=state.tier))
    assert "NOT MEASURED" not in capsys.readouterr().err
    assert state.lessons == [] and state.invalid_streak == 0
    assert not (tmp_path / "session.json").exists()


# ── settling an iteration that ended before the gate ─────────────────────────────────────────────────────────────


def test_settle_books_a_not_measured_outcome_and_its_stop(tmp_path):
    state = _state()
    got = claude_loop._settle(
        _out(oc.NOT_MEASURED, stop=True),
        claude_loop._Pass(state, {}, "", tmp_path, 2),
        claude_loop._Said("c", "the node is gone", stop="the node is gone for good"),
    )
    assert got["decision"] == "INVALID" and "the node is gone for good" in (tmp_path / "ABORTED.md").read_text()
    held = _state()
    held.invalid_streak = 1
    claude_loop._settle(
        _out(oc.NOT_MEASURED, streak=oc.HOLD),
        claude_loop._Pass(held, {}, "", tmp_path, 3),
        claude_loop._Said("c", "the deadline"),
    )
    assert held.invalid_streak == 1, "a HOLD outcome holds the streak"


def test_settle_books_the_change_s_revert_and_undoes_its_commit(tmp_path, monkeypatch):
    undone = []
    monkeypatch.setattr(claude_loop.booking, "_safe_revert", lambda *a: undone.append(a))
    state = _state()
    got = claude_loop._settle(
        _out(oc.REVERT),
        claude_loop._Pass(state, {"k": 1}, "box", tmp_path, 2),
        claude_loop._Said("c", "it broke serving", tell={"lost": True}),
        undo="/ws",
    )
    assert got == {"iteration": 2, "decision": "REVERT", "metric": 0.0, "change": "c", "lost": True}
    assert state.lessons[-1]["decision"] == "REVERT" and undone == [("box", "/ws", {"k": 1})]
    # The control already put the kept tree back: nothing is left to undo.
    undone.clear()
    restored = _state(control={"result": "pass", "detail": "200 OK", "restored": True})
    got = claude_loop._settle(
        _out(oc.REVERT),
        claude_loop._Pass(restored, {}, "b", tmp_path, 3),
        claude_loop._Said("c", "it broke serving"),
        undo="/w",
    )
    assert undone == [] and "the kept tree served on this node when asked again" in restored.lessons[-1]["reason"]


def test_settle_books_the_agent_s_empty_turn_as_a_revert_and_any_other_no_candidate_as_not_measured(tmp_path):
    state = _state()
    got = claude_loop._settle(
        _out(oc.NO_CANDIDATE, cause=oc.NO_CHANGE),
        claude_loop._Pass(state, {}, "", tmp_path, 2),
        claude_loop._Said("", "no change"),
    )
    assert got["decision"] == "REVERT"
    got = claude_loop._settle(
        _out(oc.NO_CANDIDATE, cause=oc.HARNESS_ERROR),
        claude_loop._Pass(state, {}, "", tmp_path, 3),
        claude_loop._Said("", "raised"),
    )
    assert got["decision"] == "INVALID"


def test_settle_refuses_a_verdict_only_the_gate_gives(tmp_path):
    with pytest.raises(RuntimeError, match="an iteration that ended before the gate cannot be booked KEEP"):
        claude_loop._settle(
            _out(oc.KEEP, cause="judged"), claude_loop._Pass(_state(), {}, "", tmp_path, 2), claude_loop._Said("c", "r")
        )


@pytest.mark.parametrize(
    "notes,says",
    [
        ({}, "r"),
        (
            {"control": {"result": "fail", "detail": "no health in 600 s"}},
            "r [the kept tree did not serve on this node either (the control), so the node is what failed, not this "
            "change: no health in 600 s]",
        ),
        (
            {"control": {"result": "unavailable", "detail": "no card"}},
            "r [whether the change or the node failed is not known: no control could be run: no card]",
        ),
        (
            {"control": {"result": "unavailable", "detail": "the server would not stop", "stuck": True}},
            "the server would not stop",
        ),
        (
            {"base_unstable": "3 of its own serves", "control": {"result": "pass", "detail": "x"}},
            "r [the kept tree shows this failure too (3 of its own serves), so this change is not what failed: a "
            "FIX-STABILITY change is the way out]",
        ),
    ],
)
def test_the_row_s_reason_says_what_the_control_found(notes, says):
    assert claude_loop._control_says("r", _state(**notes)) == says


# ── the critic's verdict ─────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "output,decision,reason",
    [
        ("DECISION: REVERT\nREASON: the gain is noise", "REVERT", "the gain is noise"),
        ("**DECISION: REVERT**\n**REASON:** cherry-picked rounds", "REVERT", "cherry-picked rounds"),
        ("**DECISION:** recheck\n> REASON: the bench ran on 4 cards", "RECHECK", "the bench ran on 4 cards"),
        ("`DECISION: KEEP`", "UPHOLD", "critic gave no reason"),
        ("DECISION: UPHOLD\nREASON: fine\nDECISION: REVERT", "REVERT", "fine"),
        (
            "DECISION: REVERT\nREASON: noise\nDECISION: UPHOLD\nREASON: on reflection, fine",
            "UPHOLD",
            "on reflection, fine",
        ),
        ("I looked at it and it seems fine.", "UPHOLD", "critic gave no DECISION line — gate verdict stands"),
        ("REASON: odd\nno verdict", "UPHOLD", "odd"),
        ("DECISION: MAYBE\nREASON: unsure", "UPHOLD", "unsure"),
        ("The DECISION: REVERT is mine", "UPHOLD", "critic gave no DECISION line — gate verdict stands"),
    ],
)
def test_the_critic_s_last_verdict_line_wins_and_no_verdict_upholds_the_gate(output, decision, reason):
    assert claude_loop._parse_critic_decision(output) == (decision, reason)


# ── a node that failed its control ───────────────────────────────────────────────────────────────────────────────


def test_a_failed_control_sends_the_node_s_serving_reverts_back_to_the_revisit(monkeypatch, capsys):
    state = _state()
    state.node = {"container": "c1", "since": 2, "clean_at": 3, "iteration": 9}
    rows = [
        {"iteration": 3, "verdict": "REVERT", "cause": "broke"},  # before the last clean serve
        {"iteration": 5, "verdict": "REVERT", "cause": "broke"},
        {"iteration": 6, "verdict": "REVERT", "cause": "regressed"},  # judged: not the node's
        {"iteration": 7, "verdict": "REVERT", "cause": "broke"},
        {"iteration": 9, "verdict": "REVERT", "cause": "broke"},
    ]  # this iteration
    state.lessons.extend(rows)
    noted = []

    def note(container, config, session_dir, row, why):
        noted.append(why)
        if row["iteration"] == 7:
            raise OSError("disk full")
        return {"iteration": row["iteration"]}

    monkeypatch.setattr(kept, "note_reverted", note)
    assert claude_loop._alarm(state, {}, "c1", Path("/s"), 9) == [5]
    assert state.iteration_notes["alarm"] == [5] and len(noted) == 2
    assert "the kept tree then failed on the same node (iteration 9's control)" in noted[0]
    err = capsys.readouterr().err
    assert "iteration 7 was not noted for the revisit: disk full" in err
    assert "The node failed with the kept tree: iteration 5, reverted as serving failures" in err


# ── a dead end one sample close under the bar ────────────────────────────────────────────────────────────────────


def test_a_dead_end_close_under_the_bar_is_filed_again_as_open(tmp_path, capsys):
    path = ledger.ledger_path(tmp_path)
    ledger.append(path, ledger.Finding(id="f-dead", type="DEAD_END", claim="CUDA graphs do not help", iteration=4))
    ledger.append(path, ledger.Finding(id="f-fact", type="FACT", claim="the kernel is memory bound", iteration=4))
    campaign = SimpleNamespace(session_root=str(tmp_path))
    note = {"delta_pct": -0.4, "bar_pct": 1.0, "band_pct": 0.5}
    assert claude_loop._open_leads(campaign, ["f-dead", "f-fact", "f-gone"], note) == ["f-dead"]
    now = {f.id: f for f in ledger.current(ledger.load(path))}
    assert (now["f-dead"].type, now["f-dead"].status) == ("UNKNOWN", "open")
    assert now["f-dead"].claim == (
        "Tried once: -0.40% against a 1% bar and a 0.5% noise band. One sample this close "
        "under the bar settles nothing, and a second decides at the revisit. As recorded: "
        "CUDA graphs do not help"
    )
    assert now["f-fact"].type == "FACT"
    assert "Ledger: f-dead filed as open, not a dead end" in capsys.readouterr().err
    assert claude_loop._open_leads(campaign, [], note) == []
    assert claude_loop._open_leads(SimpleNamespace(session_root=""), ["f-dead"], note) == []


def test_without_a_bar_the_note_names_the_band_alone(tmp_path):
    path = ledger.ledger_path(tmp_path)
    ledger.append(path, ledger.Finding(id="d", type="DEAD_END", claim="x", iteration=1))
    claude_loop._open_leads(
        SimpleNamespace(session_root=str(tmp_path)), ["d"], {"delta_pct": -0.2, "bar_pct": None, "band_pct": 0.5}
    )
    claim = {f.id: f for f in ledger.current(ledger.load(path))}["d"].claim
    assert claim.startswith("Tried once: -0.20% against a 0.5% noise band.")
