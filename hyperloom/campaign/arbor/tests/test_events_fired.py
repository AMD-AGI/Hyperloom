# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every event fires (``arbor.host`` 2.11): ``review_decided`` when the review gate's decision is read,
``map_exhausted`` when a map round closes every direction, ``deadline_near`` before the last iteration that fits a
host's deadline; the three that never fired are retired, a warning for one release."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import component, host, interface, lifecycle, master, skillcheck, triggers
from arbor.cli import review
from arbor.state import CampaignState
from arbor.tests.test_component_mode import _fake_iterations, _world
from arbor.tests.test_component_mode import _run as _run_component
from arbor.tests.test_lifecycle import _flat
from arbor.tests.test_review_gate import _human, _run


@pytest.fixture
def gate_on(monkeypatch):
    """The review gate on, as test_review_gate.py's fixture turns it on (the suite starts its campaigns without it)."""
    monkeypatch.setenv(review.ENV, "1")


def _events(session: Path, name: str) -> list[dict]:
    return [e for e in host.events(session) if e.get("kind") == "event" and e["name"] == name]


def test_every_event_fires_and_says_what_it_carries():
    assert set(triggers.FIRED) == set(lifecycle.EVENT_NAMES) == set(lifecycle.EVENT_FIELDS)
    assert not set(lifecycle.RETIRED_EVENTS) & set(lifecycle.EVENT_NAMES)
    doc = interface.contract()
    assert all(e["fires"] for e in doc["events"]) and doc["retired_events"] == lifecycle.RETIRED_EVENTS


# ── review_decided ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_review_gate_s_decision_is_announced_once_before_the_run_starts(tmp_path, monkeypatch, gate_on):
    cfg, _, session, _ = _world(tmp_path)
    _human(monkeypatch, session, lambda s: review.approve(s, note="looks right", by="tester"))
    _fake_iterations(monkeypatch, [])

    assert _run(cfg) == 0
    assert _run(cfg) == 0                     # a later start of the session announces nothing again

    [decided] = _events(session, "review_decided")
    assert (decided["decision"], decided["by"], decided["note"]) == ("approved", "tester", "looks right")
    assert decided["decided_at"] == review.load(session)["decided_at_iso"]
    assert decided["seq"] < _events(session, "session_start")[0]["seq"], "before the run starts"


def test_a_rejection_is_announced_and_the_run_ends_before_it_starts(tmp_path, monkeypatch, gate_on):
    cfg, _, session, _ = _world(tmp_path)
    _human(monkeypatch, session, lambda s: review.reject(s, note="the wrong pack", by="tester"))
    _fake_iterations(monkeypatch, [])

    assert _run(cfg) == 0

    [decided] = _events(session, "review_decided")
    assert (decided["decision"], decided["note"]) == ("rejected", "the wrong pack")
    assert host.end(session, 0).end == "review_rejected" and _events(session, "session_start") == []


def test_a_decision_is_announced_once_whoever_reads_it_and_a_skipped_gate_decided_nothing(tmp_path):
    campaign = SimpleNamespace(config={}, pack=None)
    path = tmp_path / review.REVIEW_FILE

    def decide(status: str, at: str) -> None:
        path.write_text(json.dumps({"status": status, "by": "tester", "decided_at_iso": at}))
        for _ in range(2):
            master._review_decided(campaign, "/c", tmp_path, tmp_path)

    decide(review.APPROVED, "2026-01-01T00:00:00Z")
    decide(review.REJECTED, "2026-01-02T00:00:00Z")
    decide("host", "2026-01-03T00:00:00Z")
    assert [(e["decision"], e["decided_at"]) for e in _events(tmp_path, "review_decided")] == [
        ("approved", "2026-01-01T00:00:00Z"), ("rejected", "2026-01-02T00:00:00Z")]


# ── map_exhausted ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_map_round_that_closed_every_direction_is_announced_once(tmp_path):
    state_path = tmp_path / "session.json"
    state = CampaignState()
    state.apply_map_round(1, "start", "the map is set")
    state.apply_map_round(1, "exhausted", "map round 1 closed every direction")
    state.save(state_path)
    fired: list = []
    session = SimpleNamespace(state_path=state_path, session_dir=tmp_path, fired_map={"round": None, "exhausted": None},
                              fire=lambda event, at=None, **detail: fired.append((event, detail)))

    for _ in range(2):
        master.Session.map_exhausted(session, {"phase": "updating"})
    lifecycle.record(tmp_path, "event", "map_exhausted", map_round=1, phase="updating")    # what the fire journaled
    session.fired_map["exhausted"] = None                                                  # a split run's next command
    master.Session.map_exhausted(session, {"phase": "updating"})
    state.apply_map_round(2, "exhausted", "map round 2 closed every direction")
    state.save(state_path)
    master.Session.map_exhausted(session, {"phase": "verifying"})

    assert fired == [("map_exhausted", {"map_round": 1, "phase": "updating"}),
                     ("map_exhausted", {"map_round": 2, "phase": "verifying"})]


# ── deadline_near ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_last_iteration_that_fits_is_the_one_whose_successor_would_not():
    now, est = 1_000_000.0, 3600.0
    end_by = lambda left: now + left + component.DEADLINE_MARGIN_S     # noqa: E731 - a deadline `left` s of work away
    assert component.last_that_fits([], None, now) is None
    assert component.last_that_fits([], end_by(3 * est), now) is None, "two more fit"
    near = component.last_that_fits([], end_by(1.5 * est), now)
    assert near == {"deadline": component.iso(end_by(1.5 * est)), "estimate_s": 3600, "ends": component.iso(now + est)}
    assert component.last_that_fits([], end_by(0.5 * est), now) is None, "none fits: the gate ends the run instead"


def test_deadline_near_fires_before_the_last_iteration_that_fits_a_host_s_deadline(tmp_path, monkeypatch):
    deadline = int(time.time() + 3600 + component.DEADLINE_MARGIN_S + 900)
    cfg, _, session, _ = _world(tmp_path, component={"host": "probe", "deadline": deadline})
    far, _, far_session, _ = _world(tmp_path / "far")
    _fake_iterations(monkeypatch, [])

    assert _run_component(cfg, "--max-iters", "1") == 0
    assert _run_component(far, "--max-iters", "1") == 0

    [near] = _events(session, "deadline_near")
    assert (near["iteration"], near["estimate_s"], near["deadline"]) == (1, 3600, component.iso(deadline))
    assert _events(far_session, "deadline_near") == [], "ten hours away: more than one iteration fits"


# ── the retired events ──────────────────────────────────────────────────────────────────────────────────────────────

def test_a_trigger_skill_on_a_retired_event_is_a_warning_for_one_release(tmp_path):
    _flat(tmp_path, "old", {"description": "x", "metadata": {"arbor": {"modes": ["trigger"],
                                                                         "triggers": ["rebaseline", "keep"]}}})
    errors, warnings = skillcheck.check(tmp_path)

    assert errors == []
    assert warnings == [f"old: metadata.arbor.triggers: rebaseline is a retired event, "
                        f"{lifecycle.RETIRED_EVENTS['rebaseline']}: the skill never runs on it (refused as unknown "
                        f"after this release)"]
