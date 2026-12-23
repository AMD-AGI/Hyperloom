# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.measure.rebaseline: a rolling campaign's numbers on its first node's scale.

The lessons below have the shape of a rolling campaign's REBASELINE lessons as
rebase_bar.py wrote them before they carried `bar_before` (the step is in the
lesson's text); the readings are made up. The bar fell when a chunk landed on a
slower node; on the first node's scale it must not move.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor.measure import rebaseline
from arbor.driver import _best_text, _target_reached
from arbor.state import CampaignState

REPO = Path(__file__).resolve().parents[2]
#: The rolling chunks' rebase: an internal campaign script, not in the public tree.
REBASE_BAR = next(iter(sorted(REPO.glob("scripts/*/rebase_bar.py"))), None)


def _rebase(old, new, old_sec, new_sec, node="gpu-13", job="105"):
    rel = f" ({100 * (new / old - 1):+.2f}%)" if old else ""
    return {
        "iteration": 22,
        "decision": "REBASELINE",
        "metric": new,
        "secondary": new_sec,
        "change": (
            f"bar rebased on {node} (job {job}): {old} -> {new}{rel}, "
            f"p90_interactivity {old_sec} -> {new_sec}; 2 cold replays of the current tree"
        ),
    }


#: A KEEP, then the bar measured again on a slower node (the metric, the secondary), twice.
#: The secondary steps by a factor of its own at each rebase: with equal factors a test here
#: cannot tell the secondary scale from the primary one.
K1, K1_SEC, R1, R1_SEC = 160.0, 40.0, 152.0, 39.0
K2, K2_SEC, R2, R2_SEC = 180.0, 45.0, 162.0, 40.0
CHAIN = [
    {"iteration": 4, "decision": "KEEP", "metric": K1, "secondary": K1_SEC},
    _rebase(K1, R1, K1_SEC, R1_SEC),
    {"iteration": 22, "decision": "KEEP", "metric": K2, "secondary": K2_SEC},
    _rebase(K2, R2, K2_SEC, R2_SEC),
    {"iteration": 23, "decision": "PROBE", "metric": None, "secondary": None},
]


def test_a_slower_node_does_not_move_the_bar_on_the_first_scale():
    sc = rebaseline.scales(CHAIN)
    f_first = K1 / R1
    assert sc[0] == (1.0, 1.0)
    assert sc[1][0] == pytest.approx(f_first)
    # The KEEP after the first rebase is read on the first node's scale.
    assert K2 * sc[2][0] == pytest.approx(K2 * f_first)
    # K2 -> R2 on the node; on the first scale the bar stays where the KEEP put it.
    assert R2 * sc[3][0] == pytest.approx(K2 * f_first)
    assert rebaseline.current(CHAIN)[1] == pytest.approx((K1_SEC / R1_SEC) * (K2_SEC / R2_SEC))
    # The two scales differ at every step, so no test here passes on a swapped one.
    assert all(abs(p - s) > 0.01 for p, s in sc[1:])


def test_explicit_fields_win_and_a_missing_previous_bar_is_a_unit_step():
    lesson = {
        "decision": "REBASELINE",
        "metric": 80.0,
        "secondary": 40.0,
        "bar_before": 100.0,
        "secondary_before": None,
        "change": "bar rebased on x (job 1): 999 -> 1 , p90 7 -> 1;",
    }
    assert rebaseline.steps(lesson) == (pytest.approx(1.25), 1.0)
    assert rebaseline.steps(_rebase(None, 70.0, None, 60.0)) == (1.0, 1.0)
    assert rebaseline.current([]) == (1.0, 1.0)
    assert rebaseline.on_first_scale(None, 2.0) is None


def rebased_state() -> CampaignState:
    """A session's state after the chain's two rebases and one more row, which is stamped as it is booked."""
    state = CampaignState(baseline=150.0, best_metric=R2, lessons=[dict(lesson) for lesson in CHAIN])
    state._lesson(iteration=24, decision="REVERT", metric=150.0, secondary=39.5, change="x")
    return state


def test_every_lesson_carries_the_factors_in_force():
    # A reader of the rows (a dashboard's collector, which ships as one command and has no room to chain the
    # rebases itself) reads each on the first node's scale from these stamps. That the realtime collector's
    # snapshot passes them on is held with that collector (test_collect.py).
    row = rebased_state().lessons[-1]
    assert (row["scale"], row["secondary_scale"]) == pytest.approx(rebaseline.current(CHAIN))


def test_the_target_is_checked_on_the_first_scale():
    state = SimpleNamespace(best_metric=R2, lessons=CHAIN)
    scale = rebaseline.current(CHAIN)[0]
    assert not _target_reached(state, R2 * scale + 1, "max")
    assert _target_reached(state, R2 * scale - 1, "max")
    text = _best_text(state, "tok/s/GPU")
    assert text.startswith(f"best={R2 * scale:.5f} tok/s/GPU on the first node's scale")
    assert f"{R2} on this node" in text
    assert _best_text(SimpleNamespace(best_metric=12.0, lessons=[]), "u") == "best=12.0 u"


@pytest.mark.skipif(REBASE_BAR is None, reason="rebase_bar.py, the rolling chunks' rebase, is not in this checkout")
def test_rebase_bar_apply_records_the_step(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    (session / "session.json").write_text(
        json.dumps(
            {
                "iteration": 22,
                "tier": "code",
                "best_metric": K2,
                "best_secondary": K2_SEC,
                "secondary_name": "p90_interactivity",
                "lessons": CHAIN[:3],
            }
        )
    )
    record = tmp_path / "bar.json"
    record.write_text(
        json.dumps(
            {
                "mean": R2,
                "mean_secondary": R2_SEC,
                "node": "gpu-13",
                "job": "105",
                "runs": [161.5, 162.5],
                "relative_spread": 0.006,
                "env_from": "workspace_config.json",
                "landed": {},
            }
        )
    )
    p = subprocess.run(
        [sys.executable, str(REBASE_BAR), "apply", "--session", str(session), "--record", str(record)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    s = json.loads((session / "session.json").read_text())
    assert s["best_metric"] == R2  # the gate grades on this node
    lesson = s["lessons"][-1]
    assert lesson["decision"] == "REBASELINE" and lesson["bar_before"] == K2
    first_bar = K2 * rebaseline.scales(CHAIN[:3])[-1][0]
    assert lesson["scale"] * R2 == pytest.approx(first_bar)
    assert lesson["secondary_scale"] == pytest.approx(rebaseline.current(CHAIN[:4])[1])
    assert f"stays {first_bar:.5g}" in lesson["change"] and f"stays {first_bar:.5g}" in p.stdout
    # Read back through the chain, the fields and the old text agree.
    assert rebaseline.current(s["lessons"]) == pytest.approx(rebaseline.current(CHAIN[:4]))


@pytest.mark.skipif(REBASE_BAR is None, reason="rebase_bar.py, the rolling chunks' rebase, is not in this checkout")
@pytest.mark.parametrize("warmup, runs", [(1, [181.0, 182.0]), (0, [170.0, 181.0])])
def test_rebase_bar_measure_leaves_out_the_containers_first_replay(tmp_path, monkeypatch, warmup, runs):
    # A bar on a fresh node reads low on the container's first replay (here 170 against 181).
    spec = importlib.util.spec_from_file_location("rebase_bar", REBASE_BAR)
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    sessions = tmp_path / "sessions"
    (sessions / "s").mkdir(parents=True)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"concurrency": 32, "num_prompts": 320, "bench_script": "bench.sh"}))
    served = iter([170.0, 181.0, 182.0])

    def host(path):
        return sessions / path.removeprefix("/workspace/sessions/")

    def bench(container, cfg, script, env):
        host(env["BENCH_OUTPUT"]).write_text(
            json.dumps({"status": "ok", "output_throughput": next(served), "p90_interactivity": 46.0})
        )
        return 0

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(rb, "start_server", lambda *a: 160.0)
    monkeypatch.setattr(rb, "stop_server", lambda *a: None)
    monkeypatch.setattr(rb, "dexec", lambda c, cmd: host(cmd.split()[-1]).mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(rb, "run_script", bench)
    out = tmp_path / "bar.json"
    a = SimpleNamespace(
        container="arbor_c",
        config=str(config),
        session=str(sessions / "s"),
        sessions=str(sessions),
        tag="camp",
        replays=2,
        warmup=warmup,
        out=str(out),
    )
    assert rb.measure(a) == 0
    rec = json.loads(out.read_text())
    assert rec["runs"] == runs and rec["mean"] == pytest.approx(sum(runs) / 2)
    assert rec["warmup_runs"] == ([170.0] if warmup else [])
    assert f"after {warmup} discarded warm-up" in rec["_method"]


# ── whether a session rebases at all ──────────────────────────────────────────

DIRECTION = [{"id": "m-a", "kind": "increment", "title": "A", "status": "open"}]


def _map(root: Path, dirs, scope: str = "campaign") -> None:
    (root / "directions.json").write_text(json.dumps({"scope": scope, "directions": dirs}))


def test_rebasing_needs_a_dossier_and_its_directions(tmp_path):
    from arbor.tests.test_directions import _campaign

    c = _campaign(tmp_path)
    yes, why = rebaseline.applies(c)
    assert not yes and "no directions" in why  # no map yet
    _map(tmp_path, [])
    assert rebaseline.applies(c)[0] is False  # a map without directions
    _map(tmp_path, DIRECTION)
    assert rebaseline.applies(c) == (True, "1 direction(s) from the dossier")
    for no_dossier in (
        _campaign(tmp_path, skills=()),
        _campaign(tmp_path, kind="document"),
        _campaign(tmp_path, policy={"map_rounds": 0}),
    ):
        yes, why = rebaseline.applies(no_dossier)
        assert not yes and why.startswith("no dossier")


def test_a_lanes_seeded_map_rebases_whatever_its_pack(tmp_path):
    from arbor.tests.test_directions import _campaign

    _map(tmp_path, DIRECTION, scope="lane")
    assert rebaseline.applies(_campaign(tmp_path, skills=()))[0] is True
    _map(tmp_path, [], scope="lane")
    assert rebaseline.applies(_campaign(tmp_path))[0] is False


def test_an_unreadable_map_does_not_rebase_and_is_left_alone(tmp_path):
    from arbor.tests.test_directions import _campaign

    (tmp_path / "directions.json").write_text("{not json")
    yes, why = rebaseline.applies(_campaign(tmp_path))
    assert not yes and "cannot be read" in why
    assert (tmp_path / "directions.json").read_text() == "{not json"


def test_the_session_given_is_the_one_read(tmp_path):
    from arbor.tests.test_directions import _campaign

    other = tmp_path / "chunk-session"
    other.mkdir()
    _map(other, DIRECTION)
    assert rebaseline.applies(_campaign(tmp_path), other)[0] is True
    assert rebaseline.applies(_campaign(tmp_path))[0] is False
