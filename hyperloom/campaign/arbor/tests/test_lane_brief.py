# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the map's chapters are told when a kernel lane will run (arbor/stretch.py ``lane_text``)."""

from __future__ import annotations

from types import SimpleNamespace

from arbor import chapters, directions, stretch


def _campaign(**policy):
    return SimpleNamespace(config={"policy": dict(policy)}, pack=SimpleNamespace(policy={}, name="p"))


def test_with_the_knob_off_nothing_is_said():
    assert stretch.lane_text(_campaign()) == ""
    assert stretch.lane_text(_campaign(kernel_lane="off")) == ""
    assert directions._lane_text(_campaign()) == ""


def test_a_lane_tells_the_map_how_much_staged_work_to_keep_ready():
    said = stretch.lane_text(_campaign(kernel_lane="turns"))
    assert said.startswith("**A kernel lane runs in this campaign** (`kernel_lane: turns`)")
    assert "after every 8 iterations on increments, up to 4 go to a planned rewrite" in said
    assert "at least 8 items not yet judged, across at least two rewrites" in said, "two stretches of four"
    assert "python3 -m arbor.stages check <plan>" in said
    assert "A small lever inside a ready plan's region is an item of that plan" in said
    assert f"<session>/{stretch.FOUND_DIR}/<rewrite id>.json" in said, "the file that stays after a stretch"
    assert "stages.json" not in said, "a stretch's end removes it"
    said = stretch.lane_text(_campaign(kernel_lane="turns", kernel_lane_iterations=2, kernel_lane_every=5))
    assert "after every 5 iterations on increments, up to 2 go" in said and "at least 4 items not yet judged" in said


def test_it_is_said_wherever_the_maps_length_is():
    campaign = _campaign(kernel_lane="turns")
    assert directions._lane_text(campaign).startswith(" **A kernel lane runs")
    run = SimpleNamespace(chapter=next(iter(chapters.LENGTH_CHAPTERS)))
    lines = chapters.settings(campaign, run)
    assert len(lines) == 2 and lines[0].startswith("- **Map length") and lines[1].startswith("- **A kernel lane runs")
    assert len(chapters.settings(_campaign(), run)) == 1
    assert chapters.settings(campaign, SimpleNamespace(chapter="iterate")) == []
