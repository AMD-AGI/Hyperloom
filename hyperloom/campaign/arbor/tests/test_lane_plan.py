# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The kernel lane in a campaign's plan before its first iteration (``bounds.kernel_lane``; arbor/stretch.py
``plan``), on the stretch tests' own world."""

from __future__ import annotations

from types import SimpleNamespace

from arbor import stretch
from arbor.tests.test_stretch import _world


def test_with_the_knob_off_the_plan_has_no_lane(tmp_path):
    root, campaign, _state = _world(tmp_path, mode="off")
    assert stretch.plan(campaign, root) is None


def test_the_plan_states_the_lanes_share_and_the_staged_work_ready(tmp_path):
    root, campaign, _state = _world(tmp_path)
    got = stretch.plan(campaign, root)
    assert got["mode"] == "turns" and (got["iterations"], got["every"]) == (4, 8)
    ready = got["ready"]
    assert ready["plans"] == 1 and ready["items"] >= 1 and ready["wanted"] == 8
    assert stretch.ready_items(campaign, root, stretch.directions.load(root)[0]) == ready


def test_before_the_session_has_a_map_what_is_ready_is_not_known(tmp_path):
    campaign = SimpleNamespace(config={"policy": {"kernel_lane": "turns", "kernel_lane_iterations": 2}},
                               pack=SimpleNamespace(policy={}, name="p"))
    assert stretch.plan(campaign, None) == {"mode": "turns", "asked_by": "config", "iterations": 2, "every": 8,
                                            "past_s3": "until_judged", "forge": "off", "ready": None,
                                            "started": "paced"}
    assert stretch.plan(campaign, tmp_path)["ready"] is None, "a session directory without a map"


def test_the_plan_says_who_asked_and_why_a_packs_lane_is_off_for_a_run(tmp_path, monkeypatch):
    """A pack's default reaches every run on the pack: the plan of a run it does not apply to says so."""
    pack = SimpleNamespace(policy={"kernel_lane": "turns"}, name="p")
    standalone = SimpleNamespace(config={}, pack=pack)
    assert stretch.plan(standalone, None)["asked_by"] == "pack"
    own = SimpleNamespace(config={"policy": {"kernel_lane": "turns"}}, pack=pack)
    assert stretch.plan(own, None)["asked_by"] == "config"
    assert stretch.plan(SimpleNamespace(config={"policy": {"kernel_lane": "off"}}, pack=pack), None) is None, \
        "the config's own off: nothing to say"
    monkeypatch.setattr(stretch.modes, "_DEALS", [True])
    got = stretch.plan(standalone, None)
    assert got["mode"] == "off" and got["asked_by"] == "pack" and "deals its map" in got["why"]
    assert stretch.plan(own, None)["mode"] == "turns", "the config's own word stands (and the start refuses it)"


def test_the_agentx_pack_asks_for_the_lane(tmp_path):
    from pathlib import Path

    from arbor.pack.loader import load_pack
    pack = load_pack(Path(__file__).resolve().parents[2] / "packs" / "agentx")
    assert (pack.policy or {}).get("kernel_lane") == "turns"
    assert stretch.mode(SimpleNamespace(config={}, pack=pack)) == "turns"
    assert stretch.mode(SimpleNamespace(config={"policy": {"kernel_lane": "off"}}, pack=pack)) == "off"


def test_a_pack_that_asks_for_the_lane_without_the_kernels_skill_is_found():
    """A pack that extends one with the lane and states its own load list gets the lane without the skill owed in
    it."""
    from pathlib import Path

    from arbor.pack import schema
    load = ["dossier:read", "profiler"]
    got = schema.lane_findings({"policy": {"kernel_lane": "turns"}, "lifecycle": {"load": load}})
    assert [f.kind for f in got] == ["skills.lane_without_kernels"] and got[0].key == "lifecycle.load"
    assert "skills.lane_without_kernels" in schema.KINDS
    assert schema.lane_findings({"policy": {"kernel_lane": "turns"}, "lifecycle": {"load": load + ["kernels"]}}) == []
    assert schema.lane_findings({"policy": {"kernel_lane": "off"}, "lifecycle": {"load": load}}) == []
    assert schema.lane_findings({"policy": {"kernel_lane": "turns"}, "skills": ["dossier"]}) == [], \
        "the older form: only a load list says what a chapter's agent is given"
    assert schema.lane_findings({"policy": {"kernel_lane": "turns"}}) == [], "no skills named: the default ones"
    report = schema.check(Path(__file__).resolve().parents[2] / "packs" / "agentx")
    assert not [f for f in report.findings if f.kind == "skills.lane_without_kernels"]
