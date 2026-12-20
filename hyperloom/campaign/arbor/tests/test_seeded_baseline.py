# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A standalone session whose map is set before the run, as `arbor.stages seed` leaves a kernel lane, measures the
root before iteration 1: no map pass will, and without it the lane's first served iteration was
booked "first measurement — accepted as baseline". A fresh standalone session maps first and is unchanged."""

from __future__ import annotations

from pathlib import Path

from arbor import directions, driver
from arbor.tests.test_component_mode import _fake_iterations, _world as campaign_world


def _run(cfg) -> int:
    return driver.main(["--config", str(cfg), "--cooldown", "0", "--max-iters", "1", "--no-review-gate"])


def _recorder(monkeypatch) -> list:
    calls: list = []
    monkeypatch.setattr("arbor.master._root_baseline",
                        lambda campaign, state_path, comp, session_dir: calls.append(Path(session_dir)))
    return calls


def test_a_seeded_standalone_session_measures_the_root_first(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    calls = _recorder(monkeypatch)
    cfg, _root, session, _ws = campaign_world(tmp_path, mode=None, component=None)
    session.mkdir(parents=True, exist_ok=True)
    directions.seed_lane(session, [{"id": "m-mlp-block", "kind": "rewrite", "title": "a fused MLP block"}],
                         {"run": "test", "kind": "kernel-plan"})
    assert _run(cfg) == 0
    assert calls == [session] and ran == [1]


def test_a_fresh_standalone_session_maps_first_and_measures_nothing_before(tmp_path, monkeypatch):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    calls = _recorder(monkeypatch)
    cfg, _root, session, _ws = campaign_world(tmp_path, mode=None, component=None)
    assert _run(cfg) == 0
    assert calls == [] and ran == [1], "its map pass measures the root"
