# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A round end's A/B switches the editable packages with the workspace (arbor/execute/arms.py), says what each arm
had, puts them back, and is booked as a reading when its base arm is not the campaign's base."""

from __future__ import annotations

import time
from types import SimpleNamespace

import json

from arbor import ab
from arbor.launcher import rounds
from arbor.execute import arms
from arbor.measure import armcheck
from arbor.state import CampaignState
from arbor.tests.test_ab import _ab_world

PKG = "/opt/pkg"


def _fake_arms(monkeypatch, base_extra: dict | None = None, left: list[str] | None = None) -> list[tuple]:
    calls: list[tuple] = []

    def enter(container, config, session_dir, label, commits):
        calls.append(("enter", label, commits))
        had = {
            "trees": {PKG: "b" * 40 if label == "base" else "c" * 40},
            "missing": [],
            "rebased": [],
            "built_anew": [PKG] if label == "base" else [],
            "placed": [],
        }
        return {**had, **(base_extra or {})} if label == "base" else had

    monkeypatch.setattr(arms, "base", lambda session_dir: {PKG: "b" * 40})
    monkeypatch.setattr(arms, "enter", enter)
    monkeypatch.setattr(arms, "leave", lambda container, config, session_dir, label: calls.append(("leave", label)))
    monkeypatch.setattr(
        arms, "restore", lambda container, config, session_dir: calls.append(("restore",)) or list(left or [])
    )
    return calls


def test_each_arm_has_its_packages_and_they_are_put_back(tmp_path, monkeypatch):
    cfg, ws, _base, _current, served = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})
    calls = _fake_arms(monkeypatch)
    summary, rc = ab.run(str(cfg), tmp_path / "ab", time.time() + 6 * 3600)
    assert (rc, summary["verdict"]) == (0, "confirmed")
    entered = [c for c in calls if c[0] == "enter"]
    assert [c[1] for c in entered] == served, "an arm's packages are set before each of its servers starts"
    assert all(c[2] == {PKG: "b" * 40} for c in entered if c[1] == "base"), "the base arm: the campaign's start"
    assert all(c[2] is None for c in entered if c[1] == "current"), "the current arm: where the A/B started"
    assert [c[1] for c in calls if c[0] == "leave"] == served, "and left after each server stopped"
    assert calls[-1] == ("restore",)
    assert summary["arms"]["base"] == {"trees": {PKG: "b" * 40}, "missing": [], "rebased": [], "built_anew": [PKG]}
    assert "untold" not in summary
    assert "Editable packages, base arm" in (tmp_path / "ab" / "summary.md").read_text()


def test_a_base_arm_that_is_not_the_campaigns_base_refutes_nothing(tmp_path, monkeypatch):
    """A resume in a new container takes new baselines, which hold what the campaign kept: against such a base
    the gain reads as nothing. Booked as one more reading, never as a gain that was not confirmed."""
    cfg, *_ = _ab_world(tmp_path, monkeypatch, {"base": 110.0, "current": 110.0})
    _fake_arms(monkeypatch, base_extra={"rebased": [PKG]})
    summary, rc = ab.run(str(cfg), tmp_path / "ab", time.time() + 6 * 3600)
    assert (rc, summary["verdict"], summary["judged"], summary["untold"]) == (0, "reading", "not_confirmed", ["pkg"])
    assert "nothing was compared with the base" in summary["reason"] and summary["current_mean"] == 110.0
    # A gain that shows even against such a base is confirmed, and said to be understated.
    cfg, *_ = _ab_world(tmp_path / "b", monkeypatch, {"base": 100.0, "current": 110.0})
    _fake_arms(monkeypatch, base_extra={"missing": [PKG]})
    summary, _ = ab.run(str(cfg), tmp_path / "b" / "ab", time.time() + 6 * 3600)
    assert summary["verdict"] == "confirmed" and "understated" in summary["reason"] and summary["untold"] == ["pkg"]


def test_packages_that_cannot_be_put_back_are_a_failed_restore(tmp_path, monkeypatch):
    cfg, *_ = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})
    _fake_arms(monkeypatch, left=["/opt/pkg: still on the base's commit"])
    summary, rc = ab.run(str(cfg), tmp_path / "ab", time.time() + 6 * 3600)
    assert rc == ab.EXIT_RESTORE and summary["restore_failed"] and summary["verdict"] == "incomplete"
    assert "the editable packages could not be put back" in summary["reason"]


def test_a_base_named_by_hand_and_a_reading_leave_the_packages_alone(tmp_path, monkeypatch):
    cfg, _ws, base, _current, _ = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})
    calls = _fake_arms(monkeypatch)
    summary, _ = ab.run(str(cfg), tmp_path / "ab", time.time() + 6 * 3600, ab.Asked(base=base))
    assert calls == [] and "arms" not in summary, "nobody gave the packages' commits for that base"
    summary, _ = ab.run(str(cfg), tmp_path / "r", time.time() + 6 * 3600, ab.Asked(reading=True))
    assert calls == [] and summary["verdict"] == "reading"


def _pending(tmp_path, trigger: str):
    tmp_path.mkdir(parents=True, exist_ok=True)
    state = CampaignState()
    state.best_metric, state.baseline = 100.0, 80.0
    rounds.request(tmp_path, state, trigger, "by hand")
    campaign = SimpleNamespace(config={}, pack=SimpleNamespace(policy={}))
    summary = {
        "verdict": "reading",
        "metric": "tput",
        "current_mean": 104.0,
        "node": "n",
        "out": "o",
        "untold": ["pkg"],
    }
    return state, campaign, summary


def test_a_reading_at_a_reached_target_sets_the_next_target_and_at_a_closed_map_leaves_it(tmp_path):
    state, campaign, summary = _pending(tmp_path / "t", "target")
    assert rounds.apply(campaign, state, tmp_path / "t", summary) == "next"
    doc = rounds.load(tmp_path / "t")
    assert state.best_metric == 102.0 and state.baseline == 80.0, "the bar is the readings' mean; the baseline stays"
    assert doc["target"] == {"tput": round(102.0 * 1.40, 5)}, "or the same target would ask for a round end again"
    row = state.lessons[-1]
    assert row["target_after"] == doc["target"] and "could not tell" in row["change"]
    assert doc["ends"][-1]["untold"] == ["pkg"]

    state, campaign, summary = _pending(tmp_path / "m", "map")
    summary.pop("untold")
    assert rounds.apply(campaign, state, tmp_path / "m", summary) == "next"
    assert rounds.load(tmp_path / "m").get("target") in (None, {}), "a closed map's reading leaves the target"
    assert "The target stays." in state.lessons[-1]["change"]


def test_the_ab_s_time_counts_one_build_where_the_campaign_has_editable_packages(monkeypatch):
    monkeypatch.setattr(rounds, "is_builtin", lambda campaign=None: True)
    monkeypatch.setattr(rounds, "_pair_minutes", lambda campaign: 40.0)
    monkeypatch.setattr(rounds, "form", lambda campaign=None, trigger=None: "ab")
    plain = SimpleNamespace(config={}, pack=SimpleNamespace(policy={}))
    with_pkg = SimpleNamespace(
        config={"editable_packages": [{"name": "p", "path": PKG}]}, pack=SimpleNamespace(policy={})
    )
    assert rounds.ab_minutes(plain, "target") == 120.0
    assert rounds.ab_minutes(with_pkg, "target") == 120.0 + rounds.BUILTIN_BUILD_MIN


def test_a_caller_that_names_both_arms_gives_each_its_packages(tmp_path, monkeypatch):
    """The integration of a worker's addition names both of the workspace's commits, and each arm's commit for
    every package the addition changed. The base arm is then the caller's, not the campaign's start, so a baseline
    taken in a later container says nothing against it."""
    cfg, ws, base, current, served = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})
    calls = _fake_arms(monkeypatch, base_extra={"rebased": [PKG]})
    named = {"base": {PKG: "k" * 40}, "current": {PKG: "n" * 40}}
    summary, rc = ab.run(
        str(cfg), tmp_path / "ab", time.time() + 6 * 3600, ab.Asked(base=base, current=current, arms=named)
    )
    assert (rc, summary["verdict"]) == (0, "confirmed") and "untold" not in summary
    entered = [c for c in calls if c[0] == "enter"]
    assert [c[1] for c in entered] == served and all(c[2] == named[c[1]] for c in entered)
    assert calls[-1] == ("restore",)
    # A base named by hand without the arms switches the workspace alone, as it always did.
    cfg, ws, base, current, served = _ab_world(tmp_path / "b", monkeypatch, {"base": 100.0, "current": 110.0})
    calls = _fake_arms(monkeypatch)
    ab.run(str(cfg), tmp_path / "b" / "ab", time.time() + 6 * 3600, ab.Asked(base=base, current=current))
    assert calls == []


def _fake_capture(monkeypatch) -> list[str]:
    """The arm check's capture of a live server, as it writes: the launch and the log, in the start's directory."""
    seen: list[str] = []

    def capture(config, iter_dir, runner=None, pid_file=None, server_log=None):
        iter_dir.mkdir(parents=True, exist_ok=True)
        eff = {"pid": 7, "argv": ["serve", "--fast"], "flags": {"--fast": True}, "env": {"VLLM_X": "1"}}
        (iter_dir / "effective_config.json").write_text(json.dumps(eff))
        (iter_dir / "server.log").write_text(f"started for {iter_dir.name}\n")
        seen.append(iter_dir.name)
        return eff

    monkeypatch.setattr(armcheck, "capture", capture)
    return seen


def test_every_start_leaves_its_launch_its_log_and_its_time_beside_its_bench(tmp_path, monkeypatch):
    """The container keeps one server log and each start overwrites it, and nothing else says what an arm's server
    was started with: a start that took twice as long as the others could be explained only by a new run."""
    cfg, _ws, _base, _current, served = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})
    _fake_arms(monkeypatch)
    seen = _fake_capture(monkeypatch)
    monkeypatch.setattr(ab, "_server_log", lambda config: "the log before the stop\n")
    out = tmp_path / "ab"

    summary, rc = ab.run(str(cfg), out, time.time() + 6 * 3600)

    assert (rc, summary["verdict"]) == (0, "confirmed")
    dirs = sorted(p.name for p in out.glob("r*_*") if (p / ab.START_FILE).is_file())
    assert len(dirs) == len(served) == summary["starts"] and sorted(seen) == dirs, "one record a start"
    first = json.loads((out / "r0_base" / ab.START_FILE).read_text())
    assert (first["round"], first["arm"], first["started"], first["healthy"]) == (0, "base", True, True)
    assert first["launch"] == ab.LAUNCH_FILE and first["log"] == ab.START_LOG
    assert first["poll_s"] == summary["poll_s"] > 0 and first["bound_s"] >= 900 and first["boot_s"] >= 0
    assert first["packages"] == {"trees": {PKG: "b" * 40}, "built_anew": [PKG]}, "what the arm had for this start"
    assert json.loads((out / "r0_base" / ab.LAUNCH_FILE).read_text())["argv"] == ["serve", "--fast"]
    assert (out / "r1_current" / ab.START_LOG).read_text() == "started for r1_current\n", "each start's own log"
    assert (out / "r1_current" / ab.END_LOG).read_text() == "the log before the stop\n"
    assert f"r<round>_<arm>/{ab.START_FILE}" in (out / "summary.md").read_text()


def test_a_server_that_never_came_up_still_leaves_its_log(tmp_path, monkeypatch):
    """There is no live server to read a launch from; its log is the one thing that says why."""
    cfg, *_ = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})
    _fake_arms(monkeypatch)
    monkeypatch.setattr("arbor.policy.claude_loop._wait_healthy", lambda config, timeout=600: False)
    monkeypatch.setattr(ab, "_server_log", lambda config: "Traceback: it died at import\n")
    out = tmp_path / "ab"

    summary, _rc = ab.run(str(cfg), out, time.time() + 6 * 3600)

    assert summary["verdict"] == "incomplete" and "did not become healthy" in summary["reason"]
    start = json.loads((out / "r0_base" / ab.START_FILE).read_text())
    assert (start["started"], start["healthy"], start["launch"]) == (True, False, None) and start["launch_error"]
    assert start["log"] == ab.START_LOG and "died at import" in (out / "r0_base" / ab.START_LOG).read_text()
    assert summary["starts"] == 1


def test_a_record_that_cannot_be_made_stops_nothing(tmp_path, monkeypatch):
    cfg, *_ = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})
    _fake_arms(monkeypatch)

    def broken(*_a, **_k):
        raise RuntimeError("the container is gone")

    monkeypatch.setattr(armcheck, "capture", broken)
    summary, rc = ab.run(str(cfg), tmp_path / "ab", time.time() + 6 * 3600)
    assert (rc, summary["verdict"]) == (0, "confirmed"), "the record is evidence about a measurement, not part of it"
    start = json.loads((tmp_path / "ab" / "r0_base" / ab.START_FILE).read_text())
    assert start["launch"] is None and "the container is gone" in start["launch_error"]
