# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The BARREN knob. See docs/barren-and-learn-design.md.

The case that motivates all of it is `test_the_revert_learn_oscillation`: a REVERT/LEARN
alternation in which every LEARN closes real findings. That pattern holds
`null_streak` at 0 forever, and the design doc's run A rode it for over half its iterations
without moving either bar while nothing was ever rendered into its prompt.
"""

from __future__ import annotations

import json

from arbor.state import (
    BARREN_ACT,
    BARREN_NOTICE,
    LEARN_BUDGET_BARREN,
    MAX_CONSECUTIVE_PROBES,
    CampaignState,
    Policy,
    Recorded,
)


def _fresh(**kw) -> CampaignState:
    s = CampaignState(metric_name="tput", secondary_name="p90", **kw)
    s.record_baseline(100.0)
    s.baseline_secondary = s.best_secondary = 10.0
    return s


# ── the counter ─────────────────────────────────────────────────────────────


def test_advance_resets_and_nothing_else_does():
    s = _fresh()
    s.record_revert(Recorded(iteration=1, metric=99.0, change="a", tier="kernel", reason="slow"))
    s.record_probe(Recorded(iteration=2, change="b", tier="kernel", findings=["f1", "f2"]))
    s.record_revert(Recorded(iteration=3, metric=99.0, change="c", tier="kernel", reason="slow"))
    assert s.barren_streak == 3
    assert s.null_streak == 1, "the LEARN reset null_streak — that is correct"

    s.record_keep(Recorded(iteration=4, metric=110.0, change="d", tier="kernel", secondary=11.0))
    assert s.barren_streak == 0


def test_the_revert_learn_oscillation():
    """REVERT/LEARN alternation, every LEARN closing findings.

    `null_streak` never reaches ESCALATE_NULL_STREAK, so no escalation, no
    LEARN mandate, nothing rendered. `barren_streak` must see straight
    through it.
    """
    s = _fresh()
    for i in range(1, 25, 2):
        s.record_revert(Recorded(iteration=i, metric=99.0, change=f"win {i}", tier="feature", reason="regressed"))
        s.record_probe(
            Recorded(iteration=i + 1, change=f"learn {i}", tier="feature", findings=[f"f{i}a", f"f{i}b", f"f{i}c"])
        )

    assert s.null_streak <= 1, "the oscillation pins null_streak low"
    assert s.barren_streak == 24
    assert s.barren_stage() == "act"


def test_learn_that_closes_findings_still_counts_as_drought():
    s = _fresh()
    for i in range(1, 9):
        s.record_probe(Recorded(iteration=i, change=f"p{i}", tier="kernel", findings=[f"f{i}"]))
    assert s.null_streak == 0
    assert s.barren_streak == 8


def test_keep_that_booked_nothing_counts():
    """A FIX shipping NEUTRAL on evidence is not progress against the bar."""
    s = _fresh()
    s.record_keep(
        Recorded(iteration=1, metric=99.5, change="neutral fix", tier="kernel", claim_class="A", advanced_metric=False)
    )
    assert s.barren_streak == 1


def test_neutral_keep_that_sets_a_new_high_water_still_clears():
    """A neutral KEEP: `booked=False` but both bars moved.

    _record_keep ratchets whatever it is handed, so the bar really did move.
    A drought counter that ignored that would contradict the monitor.
    """
    s = _fresh()
    s.record_revert(Recorded(iteration=1, metric=99.0, change="a", tier="kernel", reason="slow"))
    assert s.barren_streak == 1
    s.record_keep(
        Recorded(
            iteration=2,
            metric=100.4,
            change="neutral fix that happened to read high",
            tier="kernel",
            claim_class="A",
            advanced_metric=False,
            secondary=10.2,
        )
    )
    assert s.best_metric == 100.4
    assert s.barren_streak == 0


def test_frontier_resets():
    s = _fresh()
    s.record_revert(Recorded(iteration=1, metric=99.0, change="a", tier="kernel", reason="slow"))
    s.record_keep(Recorded(iteration=2, metric=105.0, change="trade", tier="kernel", secondary=9.0, frontier=True))
    assert s.barren_streak == 0
    assert s.best_metric == 100.0, "a frontier point still ratchets nothing"


def test_second_axis_alone_is_an_advance():
    """The axes peak at different iterations; either one clears the drought."""
    s = _fresh()
    s.record_revert(Recorded(iteration=1, metric=99.0, change="a", tier="kernel", reason="slow"))
    s.record_keep(Recorded(iteration=2, metric=100.0, change="b", tier="kernel", secondary=12.0))
    assert s.barren_streak == 0


def test_fix_correctness_is_exempt():
    s = _fresh()
    s.record_revert(Recorded(iteration=1, metric=99.0, change="a", tier="kernel", reason="slow"))
    s.record_keep(
        Recorded(
            iteration=2,
            metric=98.0,
            change="guard that guarded nothing",
            tier="kernel",
            claim_class="A-CORRECTNESS",
            advanced_metric=False,
        )
    )
    assert s.barren_streak == 1, "the correctness fix neither advanced nor cost"


def test_not_measured_freezes():
    s = _fresh()
    s.record_revert(Recorded(iteration=1, metric=99.0, change="a", tier="kernel", reason="slow"))
    s.record_invalid(Recorded(iteration=2, change="server never came up", tier="kernel", reason="no bench"))
    s.record_invalid(Recorded(iteration=3, change="server never came up", tier="kernel", reason="no bench"))
    assert s.barren_streak == 1


# ── the wire to the LEARN knob ──────────────────────────────────────────────


def test_drought_widens_the_learn_budget():
    s = _fresh()
    assert s.learn_budget() == MAX_CONSECUTIVE_PROBES

    for i in range(1, BARREN_NOTICE + 1):
        s.record_revert(Recorded(iteration=i, metric=99.0, change=f"c{i}", tier="kernel", reason="slow"))
    assert s.barren_stage() == "notice"
    assert s.learn_budget() == LEARN_BUDGET_BARREN

    # The inversion this exists to fix: run A sat at probe_streak 2, budget
    # exhausted, 29 iterations into its drought. Two LEARNs must not exhaust it.
    s.record_probe(Recorded(iteration=99, change="p1", tier="kernel", findings=["x"]))
    s.record_probe(Recorded(iteration=100, change="p2", tier="kernel", findings=["y"]))
    assert s.probe_streak == 2
    assert not s.probes_exhausted()


def test_learn_never_clears_the_drought_it_was_granted_by():
    """The non-circularity property. Spend every granted LEARN; still barren."""
    s = _fresh()
    for i in range(1, BARREN_NOTICE + 1):
        s.record_revert(Recorded(iteration=i, metric=99.0, change=f"c{i}", tier="kernel", reason="slow"))
    before = s.barren_streak
    for i in range(LEARN_BUDGET_BARREN):
        s.record_probe(Recorded(iteration=50 + i, change=f"p{i}", tier="kernel", findings=[f"f{i}"]))
    assert s.barren_streak == before + LEARN_BUDGET_BARREN
    assert s.barren_stage() != "clear"


# ── stages ──────────────────────────────────────────────────────────────────


def test_stages():
    s = _fresh()
    assert s.barren_stage() == "clear"
    for i in range(1, BARREN_ACT + 1):
        s.record_revert(Recorded(iteration=i, metric=99.0, change=f"c{i}", tier="kernel", reason="slow"))
        expect = "act" if i >= BARREN_ACT else "notice" if i >= BARREN_NOTICE else "clear"
        assert s.barren_stage() == expect, f"at {i}"


def test_zero_threshold_disables_a_stage():
    s = _fresh(policy=Policy(barren_notice=0, barren_act=0))
    for i in range(1, 30):
        s.record_revert(Recorded(iteration=i, metric=99.0, change=f"c{i}", tier="kernel", reason="slow"))
    assert s.barren_streak == 29
    assert s.barren_stage() == "clear"
    assert s.learn_budget() == MAX_CONSECUTIVE_PROBES


# ── policy plumbing ─────────────────────────────────────────────────────────


def test_policy_round_trips_through_session_json(tmp_path):
    p = tmp_path / "state.json"
    s = _fresh(policy=Policy(barren_notice=5, barren_act=9, learn_budget_barren=7))
    for i in range(1, 6):
        s.record_revert(Recorded(iteration=i, metric=99.0, change=f"c{i}", tier="kernel", reason="slow"))
    s.save(p)

    back = CampaignState.load(p)
    assert isinstance(back.policy, Policy)
    assert back.policy.barren_notice == 5
    assert back.barren_streak == 5
    assert back.barren_stage() == "notice"
    assert back.learn_budget() == 7


def test_old_session_json_loads_and_starts_counting(tmp_path):
    """No schema break: a pre-barren session resumes at 0 with defaults."""
    p = tmp_path / "state.json"
    p.write_text(
        json.dumps(
            {
                "identity": "x",
                "goal": "g",
                "baseline": 100.0,
                "best_metric": 120.0,
                "iteration": 40,
                "tier": "feature",
                "null_streak": 2,
                "branches": [],
                "lessons": [],
            }
        )
    )
    s = CampaignState.load(p)
    assert s.barren_streak == 0
    assert isinstance(s.policy, Policy)
    assert s.policy.barren_notice == BARREN_NOTICE
    assert s.iteration == 40


def test_lesson_rows_carry_the_regime():
    s = _fresh()
    s.record_revert(Recorded(iteration=1, metric=99.0, change="a", tier="kernel", reason="slow"))
    assert s.lessons[-1]["barren"] == 1


def test_diagnose_names_the_drought():
    s = _fresh()
    for i in range(1, BARREN_NOTICE + 1):
        s.record_revert(Recorded(iteration=i, metric=99.0, change=f"c{i}", tier="kernel", reason="slow"))
    line = s.diagnose()
    assert "notice" in line and f"barren {BARREN_NOTICE}" in line


def test_the_regime_line_names_no_second_iteration(tmp_path):
    """``state.iteration`` is the last iteration with a verdict: the prompt's heading carries the one being run."""
    import re

    from arbor.pack import load_campaign, render_program
    from arbor.policy.claude_loop import _build_agent_prompt, _Pass
    from arbor.tests.test_pack import _make_campaign

    s = _fresh()
    s.record_revert(Recorded(iteration=1, metric=99.0, change="a", tier="kernel", reason="slow"))
    assert s.diagnose().startswith("1 iteration booked | tier ")
    s.record_revert(Recorded(iteration=2, metric=99.0, change="b", tier="kernel", reason="slow"))
    assert s.diagnose().startswith("2 iterations booked | tier ")

    campaign = load_campaign(_make_campaign(tmp_path), tmp_path)
    program = render_program(campaign, s, tmp_path)
    regime = next(line for line in program.splitlines()[1:] if line.strip())
    assert regime == f"_{s.diagnose()}_", "the regime line is the first under the title"
    prompt = _build_agent_prompt(program, campaign, _Pass(s, campaign.config, "", tmp_path, s.iteration + 1))
    assert f"## Iteration {s.iteration + 1} " in prompt
    named = {int(n) for n in re.findall(r"\biteration (\d+)\b", regime, re.I)}
    assert named <= {s.iteration + 1}, f"the regime line names iteration {named}, the heading {s.iteration + 1}"
