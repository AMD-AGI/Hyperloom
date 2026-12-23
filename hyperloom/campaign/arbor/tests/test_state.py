# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.state — pure Python, no Docker."""

from __future__ import annotations

import json
from pathlib import Path

from arbor.state import CampaignState, Recorded


def test_roundtrip(tmp_path):
    p = tmp_path / "state.json"
    s = CampaignState(identity="test:pack", pack_name="test", goal="go fast")
    s.save(p)
    loaded = CampaignState.load(p)
    assert loaded.identity == "test:pack"
    assert loaded.goal == "go fast"
    assert loaded.iteration == 0


def test_load_missing_returns_default():
    s = CampaignState.load("/nonexistent/session.json")
    assert s.iteration == 0
    assert s.best_metric is None


def test_load_migrates_best_tput(tmp_path):
    p = tmp_path / "state.json"
    p.write_text(json.dumps({"identity": "old", "best_tput": 42.0}))
    s = CampaignState.load(p)
    assert s.best_metric == 42.0


def test_load_ignores_unknown_keys(tmp_path):
    p = tmp_path / "state.json"
    p.write_text(json.dumps({"identity": "x", "unknown_field": 42}))
    s = CampaignState.load(p)
    assert s.identity == "x"


def test_record_keep():
    s = CampaignState(best_metric=100.0, null_streak=3)
    s.record_keep(Recorded(iteration=5, metric=110.0, change="fused op", tier="kernel"))
    assert s.best_metric == 110.0
    assert s.null_streak == 0
    assert s.iteration == 5
    assert s.tier_iters == 1
    assert len(s.lessons) == 1
    assert s.lessons[0]["decision"] == "KEEP"


def test_record_revert():
    s = CampaignState(null_streak=1)
    s.record_revert(
        Recorded(
            iteration=3,
            metric=95.0,
            change="bad patch",
            tier="framework",
            reason="correctness fail",
        )
    )
    assert s.null_streak == 2
    assert s.tier_iters == 1
    assert len(s.lessons) == 1
    assert s.lessons[0]["decision"] == "REVERT"
    assert s.lessons[0]["reason"] == "correctness fail"


def test_evals_compat(tmp_path):
    """session.json must contain keys evals/collect.py reads."""
    p = tmp_path / "state.json"
    s = CampaignState(
        identity="inference:agentx",
        goal="maximize throughput",
        best_metric=104.0,
        iteration=3,
        tier="framework",
    )
    s.save(p)
    raw = json.loads(p.read_text())
    assert "goal" in raw
    assert "best_metric" in raw
    assert "iteration" in raw
    assert "tier" in raw
    assert "lessons" in raw
    # `branches` was removed. It was declared, serialized into every
    # session.json, and written by nothing — campaigns ran
    # to dozens of iterations with it at []. This assertion claimed evals/collect.py
    # read it; collect.py's "branches" is a TRACE MARK of kind "branch", an
    # unrelated thing. Assert the removal so it is not quietly reintroduced.
    assert "branches" not in raw
    # The regime travels with the session so a resume reproduces it.
    assert "policy" in raw and "barren_streak" in raw


# --- Escalation tests ---

LEVELS = ["config", "framework", "kernel", "feature"]


def test_escalate_from_config_after_max_iters():
    s = CampaignState(tier="config", tier_iters=3)
    result = s.check_escalation(LEVELS)
    assert result == "framework"


def test_no_escalation_before_max_iters():
    s = CampaignState(tier="config", tier_iters=2)
    result = s.check_escalation(LEVELS)
    assert result is None


def test_escalate_on_null_streak():
    s = CampaignState(tier="framework", null_streak=3)
    result = s.check_escalation(LEVELS)
    assert result == "kernel"


def test_no_escalation_below_null_threshold():
    s = CampaignState(tier="framework", null_streak=2)
    result = s.check_escalation(LEVELS)
    assert result is None


def test_escalate_from_kernel_to_feature():
    s = CampaignState(tier="kernel", null_streak=3)
    result = s.check_escalation(LEVELS)
    assert result == "feature"


def test_no_escalation_at_top_tier():
    s = CampaignState(tier="feature", null_streak=10)
    result = s.check_escalation(LEVELS)
    assert result is None


def test_apply_escalation_resets_counters():
    s = CampaignState(tier="config", null_streak=5, tier_iters=10, iteration=7)
    s.apply_escalation("framework")
    assert s.tier == "framework"
    assert s.null_streak == 0
    assert s.tier_iters == 0
    assert len(s.lessons) == 1
    assert s.lessons[0]["decision"] == "ESCALATE"


def test_escalation_roundtrip(tmp_path):
    """Escalation state survives save/load."""
    p = tmp_path / "state.json"
    s = CampaignState(tier="kernel", tier_iters=5, null_streak=2)
    s.save(p)
    loaded = CampaignState.load(p)
    assert loaded.tier_iters == 5
    assert loaded.null_streak == 2


def test_save_is_atomic_and_leaves_no_temp_file(tmp_path, monkeypatch):
    """save() writes beside the target and renames, so a reader never sees half a file."""
    import os

    p = tmp_path / "session.json"
    CampaignState(iteration=1).save(p)
    renames = []
    real_replace = os.replace

    def spy(src, dst):
        renames.append((Path(src).name, Path(dst).name))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    CampaignState(iteration=2).save(p)
    assert len(renames) == 1 and renames[0][1] == "session.json"
    assert renames[0][0] != "session.json"
    assert CampaignState.load(p).iteration == 2
    assert sorted(f.name for f in tmp_path.iterdir()) == ["session.json"]


def test_a_row_s_wall_time_survives_a_wall_clock_that_steps_back(monkeypatch):
    """A virtual machine's wall clock steps back most of a second every half minute. An iteration shorter than the
    step ended before it started, by that clock, and its row carried no wall time."""
    import arbor.state as state_module
    from arbor.state import CampaignState

    clock = {"wall": 1000.0, "mono": 50.0}
    monkeypatch.setattr(state_module.time, "time", lambda: clock["wall"])
    monkeypatch.setattr(state_module.time, "monotonic", lambda: clock["mono"])

    def row(wall_after: float, mono_after: float, mono_stamp=50.0) -> dict:
        state = CampaignState()
        state.iteration_started, state.iteration_started_mono = 1000.0, mono_stamp
        clock["wall"], clock["mono"] = wall_after, mono_after
        state._lesson(iteration=1, decision="REVERT")
        assert state.iteration_started == 0.0 and state.iteration_started_mono is None, "used once"
        return state.lessons[-1]

    stepped = row(wall_after=999.6, mono_after=50.4)  # 0.4 s long; the wall clock went back 0.8 s
    assert stepped["wall_s"] == 0.4 and stepped["started"] == 999.2, "by the monotonic clock, and consistent with ts"
    usual = row(wall_after=1012.5, mono_after=62.5)
    assert (usual["wall_s"], usual["started"]) == (12.5, 1000.0)
    other_boot = row(wall_after=1012.5, mono_after=9000.0)  # a stamp this clock cannot be measured against
    assert other_boot["wall_s"] == 12.5, "the two clocks disagree by more than a step: the wall clock's"
    no_stamp = row(wall_after=1012.5, mono_after=62.5, mono_stamp=None)
    assert no_stamp["wall_s"] == 12.5
    lost = row(wall_after=990.0, mono_after=9000.0, mono_stamp=None)
    assert "wall_s" not in lost and "started" not in lost, "nothing to measure by: no wall time, never a negative one"
