# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The root's full GSM8K, measured once by a session that has no baseline record (component mode).

A host gives no baseline record, and its own eval of the root reads on another scale (a different
prompt and scoring), so the accuracy gate holds a numerics change to the
root's score on its own eval, less the policy tolerance; GSM8K_MIN stays the floor otherwise.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from arbor import driver, master
from arbor.measure import accuracy as acc
from arbor.measure.gate import Evidence, Kept, Reading, run_gate
from arbor.state import CampaignState, Policy

OBJ = {
    "kind": "maximize_perf",
    "metric": "tput",
    "direction": "max",
    "measurement": {"threshold_rel": 1.01, "noise_band_pct": 1.0},
}
ROOT = "a" * 40


def _config(tmp_path, **extra):
    session = tmp_path / "session"
    session.mkdir(parents=True, exist_ok=True)
    return {
        "mode": "component",
        "session_root": str(session),
        "server_env": {"GSM8K_MIN": "0.5"},
        "component": {"host": "test", "root": ROOT, **extra},
    }


class Server:
    """Stands in for the harness's own server helpers, and records what was asked of them."""

    def __init__(self, starts=True, healthy=True):
        self.starts, self.is_healthy, self.calls = starts, healthy, []

    def start(self, config):
        self.calls.append("start")
        return 4242 if self.starts else 0

    def healthy(self, config, timeout):
        self.calls.append("healthy")
        return self.is_healthy

    def stop(self, config):
        self.calls.append("stop")


def _scored(score, error=None):
    def run(config, out_dir, extra_env=None, cap=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "correctness_output.json").write_text(
            json.dumps({"score": score, "limit": extra_env["GSM8K_LIMIT"]})
        )
        return {"passed": True, "score": score, "error": error}

    return run


def test_the_root_is_served_once_for_the_full_set_and_its_score_recorded(tmp_path):
    config, server = _config(tmp_path), Server()

    rec = acc.measure_root(config, acc.Server(server.start, server.healthy, server.stop), run=_scored(0.87))

    assert server.calls == ["start", "healthy", "stop"]
    on_disk = json.loads((tmp_path / "session" / acc.ROOT_FILE).read_text())
    assert on_disk == rec and (rec["score"], rec["n"], rec["commit"], rec["source"]) == (
        0.87,
        1319,
        ROOT,
        acc.ROOT_SOURCE,
    )
    assert (
        json.loads((tmp_path / "session" / "root_accuracy" / "correctness_output.json").read_text())["limit"] == "1319"
    )


def test_a_root_that_could_not_be_measured_keeps_the_floor_and_is_not_tried_again(tmp_path):
    config, server = _config(tmp_path), Server(starts=False)

    rec = acc.measure_root(config, acc.Server(server.start, server.healthy, server.stop), run=_scored(0.87))

    assert (rec["score"], rec["error"]) == (None, "the server did not start") and server.calls == ["start", "stop"]
    assert acc.golden(config) == (0.5, acc.FLOOR_SOURCE)
    assert acc.root_skip(config, Policy(accuracy_gate=True), 0, None) == f"measured already ({acc.ROOT_FILE})"
    lost = _config(tmp_path / "unreachable")
    acc.measure_root(
        lost,
        acc.Server(Server().start, Server().healthy, Server().stop),
        run=_scored(0.0, error="server unreachable: /v1/models did not answer"),
    )
    assert acc.golden(lost)[1] == acc.FLOOR_SOURCE


def test_the_golden_score_is_the_baseline_record_s_then_the_root_s_then_the_floor(tmp_path):
    config = _config(tmp_path)
    assert acc.golden(config) == (0.5, acc.FLOOR_SOURCE)
    (tmp_path / "session" / acc.ROOT_FILE).write_text(json.dumps({"score": 0.87}))
    assert acc.golden(config) == (0.87, acc.ROOT_SOURCE)
    config["baseline_record"] = {"correctness_full": {"score": 0.95}}
    assert acc.golden(config) == (0.95, acc.BASELINE_SOURCE)


def test_a_numerics_change_is_held_to_the_root_s_score_less_the_tolerance(tmp_path, monkeypatch):
    config = _config(tmp_path, stop_at=None)
    (tmp_path / "session" / acc.ROOT_FILE).write_text(json.dumps({"score": 0.87}))
    import arbor.execute.bench as bench

    for score, decision in ((0.80, "REVERT"), (0.86, "KEEP")):
        monkeypatch.setattr(bench, "run_correctness", _scored(score))
        got = acc.measure(config, tmp_path / f"iter_{score}", ["NUMERICS"], 0.05)
        assert (got["golden"], got["tolerance"], got["source"]) == (0.87, 0.05, acc.ROOT_SOURCE)
        gate = run_gate(
            OBJ,
            Reading({"status": "ok", "tput": 110.0}, {"passed": True}, True),
            Kept(100.0),
            evidence=Evidence(accuracy=got),
        )
        assert gate.decision == decision


def test_the_root_is_measured_only_where_it_can_be_and_is_needed(tmp_path):
    on = Policy(accuracy_gate=True)
    config = _config(tmp_path)
    assert acc.root_skip(config, on, 0, 3600.0) == ""
    assert acc.root_skip(config, Policy(), 0, None).startswith("the accuracy gate is off")
    assert acc.root_skip(_config(tmp_path, stop_at="map"), on, 0, None) == "a dossier pass measures nothing"
    assert acc.root_skip(config, on, 3, None) == "an iteration has run, so the workspace is no longer the root"
    assert acc.root_skip(config, on, 0, 600.0).startswith("10 min left before the deadline")
    recorded = {**config, "baseline_record": {"correctness_full": {"score": 0.95}}}
    assert acc.root_skip(recorded, on, 0, None) == "the baseline record holds the full set's score"


@pytest.mark.parametrize(
    "left, minutes", [(-5.0, "0"), (0.0, "0"), (59.0, "1"), (600.0, "10"), (1499.0, "25"), (1979.0, "33")]
)
def test_the_minutes_left_are_said_from_the_seconds_to_the_deadline(tmp_path, left, minutes):
    # The function is handed the seconds left, where it was handed the clock and the deadline and took their
    # difference: the line it says of them is the same text.
    why = acc.root_skip(_config(tmp_path), Policy(accuracy_gate=True), 0, left)
    assert why == f"{minutes} min left before the deadline, under the 30 min it needs"


def test_a_deadline_with_room_or_no_deadline_is_no_reason_against_the_root(tmp_path):
    on = Policy(accuracy_gate=True)
    assert acc.root_skip(_config(tmp_path), on, 0, 1980.0) == "" and acc.root_skip(_config(tmp_path), on, 0, None) == ""


def test_the_driver_measures_the_root_once_and_a_resume_reuses_it(tmp_path, monkeypatch):
    config = _config(tmp_path)
    state_path = tmp_path / "session" / "session.json"
    CampaignState(policy=Policy(accuracy_gate=True)).save(state_path)
    calls = []

    def fake_measure(cfg, server, **helpers):
        # The three server helpers it was given, and every keyword beside them: a root is measured with none.
        given = sorted(name for name in ("healthy", "start", "stop") if callable(getattr(server, name)))
        calls.append((given, sorted(helpers)))
        rec = {"score": 0.87, "n": 1319, "seconds": 300.0}
        (tmp_path / "session" / acc.ROOT_FILE).write_text(json.dumps(rec))
        return rec

    monkeypatch.setattr(acc, "measure_root", fake_measure)
    campaign, comp = SimpleNamespace(config=config), SimpleNamespace(deadline=time.time() + 3 * 3600)

    driver._root_accuracy(campaign, state_path, comp)
    driver._root_accuracy(campaign, state_path, comp)

    assert calls == [(["healthy", "start", "stop"], [])], "once, with the three helpers and no keyword (no `kept`)"
    assert CampaignState.load(state_path).iteration_notes["root_accuracy"]["score"] == 0.87


# ── a session whose root was never measured, taken over where every KEEP is held to the full set ───────────────────


def _handed_over(tmp_path, monkeypatch, iteration=3, **block):
    """A session that ran ``iteration`` iterations standalone, now under a host that only drives it."""
    config = _config(tmp_path, keeps="campaign", **block)
    state_path = tmp_path / "session" / "session.json"
    CampaignState(policy=Policy(accuracy_gate=True), iteration=iteration).save(state_path)
    calls = []

    def fake_measure(cfg, server, **helpers):
        calls.append(helpers.get("kept"))
        rec = {"score": 0.86, "n": 1319, "seconds": 300.0, "source": acc.KEPT_SOURCE}
        (tmp_path / "session" / acc.ROOT_FILE).write_text(json.dumps(rec))
        return rec

    monkeypatch.setattr(acc, "measure_root", fake_measure)
    monkeypatch.setattr(master.accuracy, "_not_the_kept_tree", lambda config, session: None)
    campaign, comp = SimpleNamespace(config=config), SimpleNamespace(deadline=time.time() + 3 * 3600)
    return campaign, state_path, comp, calls


def test_a_session_taken_over_with_no_reference_has_the_tree_it_keeps_measured_once(tmp_path, monkeypatch, capsys):
    campaign, state_path, comp, calls = _handed_over(tmp_path, monkeypatch)
    assert acc.golden(campaign.config) == (0.5, acc.FLOOR_SOURCE), "until then, the pack's floor"

    driver._root_accuracy(campaign, state_path, comp, changed_from="standalone")
    driver._root_accuracy(campaign, state_path, comp)  # the next start: measured already

    assert calls == [{"commit": "", "iteration": 3}], "once, as the kept tree, at the iteration it stands at"
    assert acc.golden(campaign.config) == (0.86, acc.KEPT_SOURCE)
    out = capsys.readouterr().out
    assert "Accuracy reference: this session has run 3 iterations and has no full GSM8K score on record" in out
    assert "it was last run in standalone mode" in out and "It already holds what the session kept" in out


def test_only_a_session_with_no_reference_at_all_and_its_own_keeps_gets_one(tmp_path, monkeypatch):
    on = Policy(accuracy_gate=True)
    config = _config(tmp_path, keeps="campaign")
    assert acc.takes_kept_reference(config, on, 3)
    assert not acc.takes_kept_reference(config, on, 0), "no iteration run: the root itself is measured"
    assert not acc.takes_kept_reference(_config(tmp_path), on, 3), "a host that gates measured its root at the start"
    assert not acc.takes_kept_reference(config, Policy(), 3), "GSM8K does not judge this workload"
    assert not acc.takes_kept_reference({**config, "keep_checks": {"accuracy": False}}, on, 3)
    recorded = {**config, "baseline_record": {"correctness_full": {"score": 0.95}}}
    assert not acc.takes_kept_reference(recorded, on, 3), "a baseline record holds the full set's score"
    (tmp_path / "session" / acc.ROOT_FILE).write_text(json.dumps({"score": None, "error": "the server did not start"}))
    assert not acc.takes_kept_reference(config, on, 3), "tried and failed is on record too: not tried at every start"
    assert acc.root_skip(_config(tmp_path / "b", keeps="campaign"), on, 3, 3600.0, kept=True) == ""
    assert acc.root_skip(_config(tmp_path / "c", keeps="campaign"), on, 3, 600.0, kept=True).startswith(
        "10 min left before the deadline"
    )


def test_a_workspace_that_is_not_the_kept_tree_is_not_measured_as_it(tmp_path, monkeypatch, capsys):
    campaign, state_path, comp, calls = _handed_over(tmp_path, monkeypatch)
    monkeypatch.setattr(
        master.accuracy, "_not_the_kept_tree", lambda config, session: "/ws/vllm has uncommitted changes"
    )
    driver._root_accuracy(campaign, state_path, comp)
    assert calls == [] and acc.root_record(campaign.config) is None, "nothing on record: the next start tries"
    assert "not measured in this start: /ws/vllm has uncommitted changes" in capsys.readouterr().out


def test_the_record_of_a_kept_tree_says_what_it_is(tmp_path):
    config = _config(tmp_path, keeps="campaign")
    server = Server()
    rec = acc.measure_root(
        config,
        acc.Server(server.start, server.healthy, server.stop),
        run=_scored(0.86),
        kept={"commit": "c" * 40, "iteration": 7},
    )
    assert (rec["source"], rec["commit"], rec["iteration"]) == (acc.KEPT_SOURCE, "c" * 40, 7)
