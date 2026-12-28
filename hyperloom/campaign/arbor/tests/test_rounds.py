# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.launcher.rounds: a round end's same-node A/B, then the next round.

The target is not a STOP: it triggers the A/B and the next round of optimization, and the
"every plan item has its verdict" trigger does the same. A rolling campaign's target is
read on the chained first-node scale.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

from arbor import directions as d
from arbor import host
from arbor.launcher import rounds
from arbor.measure import rebaseline
from arbor.execute.workspace import landed_pathspec
from arbor.state import CampaignState
from arbor.tests.test_directions import MAP3, _campaign, _lesson, _state
from arbor.tests.test_integration import _build_test_env
from arbor.tests.test_rebaseline import CHAIN

REPO = Path(__file__).resolve().parents[2]

CONFIRMED = {
    "verdict": "confirmed",
    "metric": "output_throughput",
    "node": "n1",
    "rounds": 3,
    "base_mean": 146.0,
    "current_mean": 181.0,
    "gain": 181.0 / 146.0 - 1,
    "secondary_metric": "p90_interactivity",
    "base_secondary_mean": 38.0,
    "current_secondary_mean": 46.5,
    "gsm8k": {"passed": True, "score": 0.95},
}


@pytest.fixture(autouse=True)
def _no_hook_from_the_environment(monkeypatch):
    monkeypatch.delenv(rounds.ENV_HOOK, raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


def _with_hook(c, cmd="true"):
    c.config["round_ab"] = {"command": cmd}
    return c


# ── the state machine ─────────────────────────────────────────────────────────


def test_a_confirmed_ab_is_the_bar_the_baseline_and_the_next_target(tmp_path):
    c, s = _with_hook(_campaign(tmp_path)), _state(46, CHAIN)
    s.best_metric, s.best_secondary, s.baseline = 215.0, 52.0, 150.0
    assert rounds.request(tmp_path, s, "target", "target 210.0 reached") is True
    assert rounds.request(tmp_path, s, "map", "every direction closed") is False  # the first stands
    assert rounds.pending(tmp_path)["trigger"] == "target"
    assert s.lessons[-1]["decision"] == "ROUND_END" and s.lessons[-1]["phase"] == "requested"
    assert rebaseline.current(s.lessons)[0] != 1.0

    assert rounds.apply(c, s, tmp_path, CONFIRMED) == "next"
    assert (s.best_metric, s.best_secondary, s.baseline, s.baseline_secondary) == (181.0, 46.5, 146.0, 38.0)
    ab = s.lessons[-1]
    assert ab["decision"] == "ROUND_AB" and ab["bar_before"] == 215.0 and ab["baseline_before"] == 150.0
    assert ab["scale"] == 1.0 and rebaseline.current(s.lessons) == (1.0, 1.0)
    assert rounds.pending(tmp_path) is None
    assert rounds.target(tmp_path, "output_throughput") == pytest.approx(181.0 * 1.40)
    assert rounds.target(tmp_path, "p90_interactivity") == pytest.approx(46.5 * 1.40)
    doc = rounds.load(tmp_path)
    assert doc["ends"][0]["trigger"] == "target" and doc["ends"][0]["bar_after"] == 181.0

    # A later chunk on a slower node chains from the A/B node, not the first node.
    s.lessons.append(
        {
            "iteration": 50,
            "decision": "REBASELINE",
            "metric": 172.0,
            "secondary": 44.0,
            "bar_before": 181.0,
            "secondary_before": 46.5,
        }
    )
    assert rebaseline.current(s.lessons)[0] == pytest.approx(181.0 / 172.0)


def test_an_unconfirmed_ab_stops_for_the_operator_and_stays_pending(tmp_path):
    c, s = _with_hook(_campaign(tmp_path)), _state(46)
    s.best_metric = 215.0
    rounds.request(tmp_path, s, "map", "map round 2 closed every direction")
    out = rounds.apply(
        c,
        s,
        tmp_path,
        {
            **CONFIRMED,
            "verdict": "not_confirmed",
            "gain": 0.004,
            "reason": "the mean gain +0.40% is not above the floor 1.00%",
        },
    )
    assert out == "stop" and s.best_metric == 215.0
    assert (tmp_path / "STOP").read_text().startswith("round-stop:")
    text = (tmp_path / rounds.STOP_FILE).read_text()
    assert "did not confirm the gain" in text and "not above the floor" in text
    assert rounds.pending(tmp_path)["attempts"][0]["verdict"] == "not_confirmed"


@pytest.mark.parametrize("mean", ["missing", None, "181", 0])
def test_a_confirmed_summary_without_a_measured_mean_moves_no_bar(tmp_path, mean):
    """A launcher hook's summary.json that says confirmed and carries no usable ``current_mean``: nothing to set the
    bar to (a mean of 0 is no measurement either: arbor/ab.py measured). It is an A/B that did not complete, and
    the bar stays (the guard wants a number above 0)."""
    c, s = _with_hook(_campaign(tmp_path)), _state(46)
    s.best_metric = 215.0
    rounds.request(tmp_path, s, "target", "t")
    summary = {k: v for k, v in CONFIRMED.items() if k != "current_mean"}
    if mean != "missing":
        summary["current_mean"] = mean
    assert rounds.apply(c, s, tmp_path, summary) == "pending" and s.best_metric == 215.0


def test_incomplete_abs_stay_pending_then_stop(tmp_path):
    c, s = _with_hook(_campaign(tmp_path)), _state(10)
    rounds.request(tmp_path, s, "target", "t")
    inc = {"verdict": "incomplete", "reason": "1 measured pair(s) at C32, 2 needed"}
    assert rounds.apply(c, s, tmp_path, inc) == "pending"
    assert rounds.apply(c, s, tmp_path, inc) == "pending"
    assert rounds.apply(c, s, tmp_path, inc) == "stop"
    assert "did not complete in 3 attempts" in (tmp_path / rounds.STOP_FILE).read_text()


def test_an_ab_whose_bench_divides_by_another_count_is_not_tried_again(tmp_path):
    """The config says it, so each further attempt was a boot and a replay for each arm, to the same end."""
    c, s = _with_hook(_campaign(tmp_path)), _state(10)
    rounds.request(tmp_path, s, "target", "t")
    out = rounds.apply(
        c,
        s,
        tmp_path,
        {
            "verdict": "incomplete",
            "cause": "bench_divisor",
            "reason": "the bench divided by TP 4 and the server ran TP 8",
        },
    )
    assert out == "stop"
    text = (tmp_path / rounds.STOP_FILE).read_text()
    assert "cannot be measured, and another attempt would end the same" in text and "TP 4" in text
    assert rounds.pending(tmp_path)["attempts"][0]["cause"] == "bench_divisor"


def test_a_tree_that_was_not_put_back_stops_at_once(tmp_path):
    c, s = _with_hook(_campaign(tmp_path)), _state(10)
    rounds.request(tmp_path, s, "target", "t")
    out = rounds.apply(
        c,
        s,
        tmp_path,
        {"verdict": "incomplete", "restore_failed": True, "reason": "restore failed: the workspace is not back at abc"},
    )
    assert out == "stop" and "could not put the campaign's tree back" in (tmp_path / "STOP").read_text()


def test_run_ab_formats_the_hook_and_reads_its_summary(tmp_path):
    hook = tmp_path / "hook.py"
    hook.write_text(
        "import json, sys, pathlib\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "dl = float(sys.argv[sys.argv.index('--deadline') + 1])\n"
        "(out / 'summary.json').write_text(json.dumps({'verdict': 'confirmed', 'deadline': dl}))\n"
    )
    c, s = _with_hook(_campaign(tmp_path), f"{sys.executable} {hook} --out {{out}} --deadline {{deadline}}"), _state(5)
    rounds.request(tmp_path, s, "target", "t")
    got = rounds.run_ab(c, tmp_path, deadline=1234.9)
    assert got["verdict"] == "confirmed" and got["deadline"] == 1234 and got["rc"] == 0
    assert Path(got["out"]) == tmp_path / "rounds" / "end_1" / "ab" / "local.r0.a1"

    # The same attempt again (never booked): the first one's summary is set aside, not read.
    c.config["round_ab"]["command"] = f"{sys.executable} -c pass"  # writes no summary
    assert rounds.run_ab(c, tmp_path, deadline=time.time() + 60)["verdict"] == "incomplete"
    assert len(list((tmp_path / "rounds" / "end_1" / "ab").glob("local.r0.a1.stale-*"))) == 1
    c.config["round_ab"]["command"] = "echo {nope}"  # not a placeholder: kept as written, and said
    got = rounds.run_ab(c, tmp_path, deadline=time.time() + 60)
    assert got["verdict"] == "incomplete" and "no summary.json (rc 0)" in got["reason"]
    c.config["round_ab"]["command"] = "echo 'unclosed"  # not a command
    assert "is not a command" in rounds.run_ab(c, tmp_path, deadline=time.time() + 60)["reason"]
    runs = [e for e in host.events(tmp_path) if e.get("kind") == "command" and e["name"] == "round_ab"]
    assert [(e["form"], e["rc"], e["timed_out"]) for e in runs] == [("string", 0, False)] * 3, "each run journaled"
    assert all("argv" not in e and e["program"] for e in runs), "never its arguments"


# ── the map: an explored map ends the round the way a reached target does ────


def _mapped(tmp_path, c, s):
    d.advance(c, s, tmp_path)
    d.apply_output(d.Run(c, s, tmp_path), MAP3, 1)
    s.iteration = 1
    d.advance(c, s, tmp_path)
    s.lessons.append(_lesson(2, "KEEP", "m-a — fused x"))


def _close_all(tmp_path, c, s, it):
    d.apply_output(
        d.Run(c, s, tmp_path),
        'DIRECTION: {"id": "m-a", "status": "done", "why": "it 2 KEEP"}\n'
        'DIRECTION: {"id": "m-b", "status": "killed", "why": "it 3"}\n'
        'DIRECTION: {"id": "m-r", "status": "plan", "why": "plan-r.md"}',
        it,
    )
    s.iteration = it


def test_an_explored_map_runs_the_ab_before_its_update_round(tmp_path):
    c, s = _with_hook(_campaign(tmp_path)), _state(0)
    _mapped(tmp_path, c, s)
    _close_all(tmp_path, c, s, 3)
    assert d.advance(c, s, tmp_path) == "round_end"
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "verifying" and doc["rounds"][-1]["ended_by"] == "map"
    assert rounds.pending(tmp_path)["trigger"] == "map" and rounds.pending(tmp_path)["map_round"] == 1
    assert d.advance(c, s, tmp_path) == "round_end"  # still waiting on the A/B
    assert not d.waives_learn_cap(doc, c, s)

    assert rounds.apply(c, s, tmp_path, CONFIRMED) == "next"
    assert d.after_round_end(c, s, tmp_path, "map") is None
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "updating" and s.lessons[-1]["phase"] == "verified"
    assert d.advance(c, s, tmp_path) is None and d.load(tmp_path)[0]["phase_iters"] == 1


def test_without_a_hook_an_explored_map_updates_at_once(tmp_path):
    c, s = _campaign(tmp_path), _state(0)
    _mapped(tmp_path, c, s)
    _close_all(tmp_path, c, s, 3)
    assert d.advance(c, s, tmp_path) is None
    assert d.load(tmp_path)[0]["phase"] == "updating" and rounds.pending(tmp_path) is None


def test_a_reached_target_ends_the_round_with_directions_open(tmp_path):
    c, s = _with_hook(_campaign(tmp_path)), _state(0)
    _mapped(tmp_path, c, s)
    s.iteration = 2
    rounds.request(tmp_path, s, "target", "target reached")
    assert rounds.apply(c, s, tmp_path, CONFIRMED) == "next"
    assert d.after_round_end(c, s, tmp_path, "target") is None
    doc, _ = d.load(tmp_path)
    assert doc["phase"] == "updating" and doc["rounds"][-1]["ended_by"] == "target"
    assert s.lessons[-1]["phase"] == "target" and "3 direction(s) still open" in s.lessons[-1]["change"]


def test_a_cleared_round_end_lets_a_verifying_map_update(tmp_path):
    c, s = _with_hook(_campaign(tmp_path)), _state(0)
    _mapped(tmp_path, c, s)
    _close_all(tmp_path, c, s, 3)
    d.advance(c, s, tmp_path)
    doc = rounds.load(tmp_path)
    doc["pending"] = None  # the operator's call
    rounds.save(tmp_path, doc)
    assert d.advance(c, s, tmp_path) is None and d.load(tmp_path)[0]["phase"] == "updating"


# ── the driver ────────────────────────────────────────────────────────────────


def _fake_ab(tmp_path: Path, summary: dict) -> str:
    hook = tmp_path / "fake_ab.py"
    hook.write_text(
        "import json, sys, pathlib\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
        f"(out / 'summary.json').write_text(json.dumps({summary!r}))\n"
    )
    return f"{sys.executable} {hook} --out {{out}} --deadline {{deadline}}"


def _driver_env(tmp: Path, monkeypatch, iterations: list[int]) -> Path:
    """A config the driver can run with no container, and an iteration that only books its number. The cluster
    hand-over's tests (test_handoff.py) take it from here: this file comes with every copy of Arbor, that one
    only with the hand-over."""
    cfg_path = _build_test_env(tmp)
    cfg = json.loads(cfg_path.read_text())
    cfg["docker_container"] = ""
    cfg_path.write_text(json.dumps(cfg))
    CampaignState().save(Path(cfg["session_root"]) / "session.json")

    def fake_iteration(config_path, arbor_root, session_dir, iteration):
        p = Path(session_dir) / "session.json"
        s = CampaignState.load(p)
        s.iteration = iteration
        s.save(p)
        iterations.append(iteration)
        return {"decision": "REVERT", "change": "x", "metric": None}

    monkeypatch.setattr("arbor.driver.run_iteration", fake_iteration)
    return cfg_path


def _target_env(tmp_path, monkeypatch, its, summary: dict | None):
    cfg_path = _driver_env(tmp_path, monkeypatch, its)
    cfg = json.loads(cfg_path.read_text())
    cfg["target"] = 200.0
    # Without a summary: a campaign whose round ends are off (Arbor's own A/B is the default without a hook).
    cfg["round_ab"] = {"command": _fake_ab(tmp_path, summary)} if summary is not None else False
    cfg_path.write_text(json.dumps(cfg))
    session = Path(cfg["session_root"])
    s = CampaignState.load(session / "session.json")
    s.iteration, s.best_metric, s.baseline = 46, 215.0, 150.0
    s.save(session / "session.json")
    return cfg_path, session


def test_driver_without_a_hook_still_exits_at_the_target(tmp_path, monkeypatch):
    from arbor import driver

    its: list[int] = []
    cfg, session = _target_env(tmp_path, monkeypatch, its, None)
    assert driver.main(["--config", str(cfg), "--cooldown", "0"]) == 0
    assert its == [] and not (session / rounds.FILE).exists()


def test_driver_runs_the_ab_at_the_target_and_goes_on(tmp_path, monkeypatch):
    from arbor import driver

    its: list[int] = []
    cfg, session = _target_env(tmp_path, monkeypatch, its, CONFIRMED)
    assert driver.main(["--config", str(cfg), "--max-iters", "47", "--cooldown", "0"]) == 0
    assert its == [47]  # the next round's first iteration
    s = CampaignState.load(session / "session.json")
    assert (s.best_metric, s.baseline) == (181.0, 146.0)
    assert [l["decision"] for l in s.lessons][-2:] == ["ROUND_END", "ROUND_AB"]
    doc = rounds.load(session)
    assert doc["pending"] is None and doc["ends"][0]["trigger"] == "target"
    assert rounds.target(session, "output_throughput") == pytest.approx(181.0 * 1.40)


def test_driver_stops_when_the_ab_does_not_confirm(tmp_path, monkeypatch):
    from arbor import driver

    its: list[int] = []
    cfg, session = _target_env(tmp_path, monkeypatch, its, {**CONFIRMED, "verdict": "not_confirmed"})
    assert driver.main(["--config", str(cfg), "--cooldown", "0"]) == 0
    assert its == [] and (session / "STOP").read_text().startswith("round-stop:")


def test_driver_stops_a_pending_round_end_it_has_no_hook_for(tmp_path, monkeypatch):
    from arbor import driver

    its: list[int] = []
    cfg, session = _target_env(tmp_path, monkeypatch, its, None)
    s = CampaignState.load(session / "session.json")
    rounds.request(session, s, "map", "map round 1 closed every direction")
    s.save(session / "session.json")
    assert driver.main(["--config", str(cfg), "--cooldown", "0"]) == 0
    assert its == [] and "has no A/B hook" in (session / "STOP").read_text()


# ── the A/B's verdict (round_ab.py, an internal campaign script) ──────────────


def _round_ab():
    f = next(iter(sorted(REPO.glob("scripts/*/round_ab.py"))), None)
    if f is None:
        pytest.skip("round_ab.py, the campaigns' same-node A/B, is not in this checkout (internal: .gitattributes)")
    spec = importlib.util.spec_from_file_location("round_ab", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(base, cur, conc=32, metric="output_throughput"):
    out = [{"round": 0, "arm": a, "concurrency": conc, "status": "ok", metric: 1.0} for a in ("base", "current")]
    for i, (b, c) in enumerate(zip(base, cur), 1):
        out += [
            {"round": i, "arm": "base", "concurrency": conc, "status": "ok", metric: b, "p90_interactivity": 38.0},
            {"round": i, "arm": "current", "concurrency": conc, "status": "ok", metric: c, "p90_interactivity": 46.0},
        ]
    return out


FAKE_DOCKER = r"""#!/bin/bash
# `run` sees the image's tree (the package path under $FAKE_IMAGE_ROOT); `exec` runs here.
cmd=$1; shift
case "$cmd" in
  inspect) echo sha256:img ;;
  run)
    ep=
    while [ $# -gt 0 ]; do case "$1" in --rm) shift ;; --entrypoint) ep=$2; shift 2 ;; *) break ;; esac; done
    shift
    args=()
    for a in "$@"; do args+=("${a//$FAKE_PKG/$FAKE_IMAGE_ROOT$FAKE_PKG}"); done
    exec "$ep" "${args[@]}" ;;
  exec)
    while [ $# -gt 0 ]; do case "$1" in -i|-d) shift ;; -e) export "$2"; shift 2 ;; -w) cd "$2"; shift 2 ;; *) break ;; esac; done
    shift
    exec "$@" ;;
esac
"""


def _git(repo: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _ab_world(tmp_path: Path, monkeypatch):
    """A fake docker, an AITER the campaign patched, and a vLLM workspace with one KEEP."""
    import os

    ab = _round_ab()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(FAKE_DOCKER)
    (bin_dir / "docker").chmod(0o755)
    pkg, img = tmp_path / "site" / "aiter", tmp_path / "image"
    (pkg / "ops").mkdir(parents=True)
    (img / str(pkg).lstrip("/") / "ops").mkdir(parents=True)
    for root, text in ((img / str(pkg).lstrip("/"), "pristine"), (pkg, "patched")):
        (root / "fused_moe.py").write_text(f"MODE = '{text}'\n")
        (root / "ops" / "same.py").write_text("X = 1\n")
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "fused_moe.cpython-312.pyc").write_bytes(b"stale")
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_PKG", str(pkg))
    monkeypatch.setenv("FAKE_IMAGE_ROOT", str(img))
    monkeypatch.setattr(ab, "STAGE", str(tmp_path / "stage"))

    ws = tmp_path / "vllm"
    ws.mkdir()
    _git(ws, "init", "-q", "-b", "main")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "T")
    (ws / "layer.py").write_text("v0\n")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "baseline: vllm source before campaign")
    (ws / "layer.py").write_text("v1\n")
    (ws / "arbor").mkdir()
    (ws / "arbor" / "config.json").write_text('{"server_env": {"A": "1"}, "server_flags": "--ep"}')
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "restore: landed work")
    return ab, pkg, ws, _git(ws, "rev-parse", "HEAD")


def test_the_ab_switches_both_arms_and_puts_the_tree_back(tmp_path, monkeypatch):
    ab, pkg, ws, head = _ab_world(tmp_path, monkeypatch)
    p = ab.Package("c", "img", "aiter", str(pkg))
    p.prepare()
    assert p.changed == ["./fused_moe.py"] and p.staged
    p.switch("base")
    assert "pristine" in (pkg / "fused_moe.py").read_text() and not list((pkg / "__pycache__").iterdir())
    p.switch("current")
    assert "patched" in (pkg / "fused_moe.py").read_text()

    w = ab.Workspace("c", str(ws))
    w.prepare(tmp_path)
    w.switch("base")
    assert (ws / "layer.py").read_text() == "v0\n" and not (ws / "arbor").exists()
    w.switch("current")
    w.restore()
    assert _git(ws, "rev-parse", "HEAD") == head and _git(ws, "symbolic-ref", "HEAD") == "refs/heads/main"

    (ws / "layer.py").write_text("an agent's edit, never committed\n")
    with pytest.raises(ab.Fail, match="uncommitted changes"):
        ab.Workspace("c", str(ws)).prepare(tmp_path)
    assert "never committed" in (tmp_path / "dirty.patch").read_text()


def test_the_ab_end_to_end_with_fake_servers(tmp_path, monkeypatch):
    from arbor.tests.test_integration import _build_test_env

    ab, pkg, ws, head = _ab_world(tmp_path, monkeypatch)
    cfg_path = _build_test_env(tmp_path)
    cfg = json.loads(cfg_path.read_text())
    cfg.update(
        docker_container="c",
        workspace_root=str(ws),
        concurrency=32,
        num_prompts=320,
        port=8000,
        server_env={"A": "0"},
        server_flags="",
        editable_packages=[{"name": "vllm", "path": str(ws)}, {"name": "aiter", "path": str(pkg)}],
    )
    cfg_path.write_text(json.dumps(cfg))
    import yaml

    pack = tmp_path / "packs" / "test-serving" / "pack.yaml"
    y = yaml.safe_load(pack.read_text())
    y["objective"].setdefault("measurement", {})["secondary_metric"] = "p90_interactivity"
    pack.write_text(yaml.dump(y))
    session, sessions = Path(cfg["session_root"]), tmp_path / "sessions"
    # As the KEEP writes it: the served tree's pathspec (arbor/execute/workspace.py).
    (session / "landed.patch").write_text(
        _git(ws, "diff", "--binary", f"{head}~1", head, "--", *landed_pathspec()) + "\n"
    )
    monkeypatch.setenv("ARBOR_ROOT", str(tmp_path))

    served: list[tuple] = []
    monkeypatch.setattr(ab.bm, "stop_server", lambda c: None)

    def start(c, cfg_, log_path):
        served.append(
            (
                (ws / "layer.py").read_text().strip(),
                "patched" in (pkg / "fused_moe.py").read_text(),
                cfg_["server_flags"],
                cfg_["server_env"].get("A"),
            )
        )
        return 1.0

    monkeypatch.setattr(ab.bm, "start_server", start)

    def run_script(c, cfg_, script, extra):
        cur = (ws / "layer.py").read_text().strip() == "v1"
        if "BENCH_OUTPUT" in extra:
            v = (181.0 if cur else 146.0) * (1 + 0.001 * len(served)) * (0.5 if extra["CONCURRENCY"] == 8 else 1)
            Path(extra["BENCH_OUTPUT"]).write_text(
                json.dumps({"status": "ok", "output_throughput": v, "p90_interactivity": 46.0 if cur else 38.0})
            )
        else:
            Path(extra["CORRECTNESS_OUTPUT"]).write_text(json.dumps({"passed": cur, "score": 0.95}))
        return 0

    monkeypatch.setattr(ab.bm, "run_script", run_script)

    out = sessions / "test" / "rounds" / "end_1" / "ab" / "local.r0.a1"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "round_ab.py",
            "--container",
            "c",
            "--config",
            str(cfg_path),
            "--session",
            str(session),
            "--sessions",
            str(sessions),
            "--sessions-mount",
            str(sessions),
            "--out",
            str(out),
            "--deadline",
            str(time.time() + 3600),
            "--points",
            "8:80",
        ],
    )
    assert ab.main() == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["verdict"] == "confirmed", s["reason"]
    assert s["rounds"] == 3 and 0.2 < s["gain"] < 0.3 and s["gsm8k"]["passed"]
    assert (s["base_secondary_mean"], s["current_secondary_mean"]) == (38.0, 46.0)
    assert s["tree_vs_landed"] == "same" and s["packages"]["aiter"]["changed"] == ["./fused_moe.py"]
    assert s["current_config_from"] == "HEAD's arbor/config.json"
    assert [p["concurrency"] for p in s["points"]] == [32, 8]
    # Each arm served its own tree, AITER and flags; round 0 is base then current, then alternating.
    assert served[0] == ("v0", False, "", "0") and served[1] == ("v1", True, "--ep", "1")
    assert [x[0] for x in served[2:]] == ["v0", "v1", "v1", "v0", "v0", "v1"]
    # And the container is back on the current tree.
    assert _git(ws, "rev-parse", "HEAD") == head and _git(ws, "symbolic-ref", "HEAD") == "refs/heads/main"
    assert "patched" in (pkg / "fused_moe.py").read_text()
    assert "confirmed" in (out / "summary.md").read_text()


def test_the_ab_verdict():
    ab = _round_ab()
    floors = {"threshold_rel": 0.005, "noise_band_pct": 0.01}
    good = {"passed": True, "score": 0.95}
    v = ab.judge(
        _rows([146.0, 145.5, 146.2], [181.0, 180.4, 181.3]),
        32,
        "output_throughput",
        "max",
        "p90_interactivity",
        floors,
        good,
        2,
    )
    assert v["verdict"] == "confirmed" and v["rounds"] == 3 and v["gain"] > 0.2
    assert v["base_secondary_mean"] == 38.0 and v["current_secondary_mean"] == 46.0
    v = ab.judge(_rows([146.0, 145.5], [147.0, 145.0]), 32, "output_throughput", "max", None, floors, good, 2)
    assert v["verdict"] == "not_confirmed" and "not ahead in every pair" in v["reason"]
    assert "not above the floor" in v["reason"]
    v = ab.judge(_rows([146.0], [181.0]), 32, "output_throughput", "max", None, floors, good, 2)
    assert v["verdict"] == "incomplete"
    v = ab.judge(
        _rows([146.0, 146.0], [181.0, 181.0]),
        32,
        "output_throughput",
        "max",
        None,
        floors,
        {"passed": False, "score": 0.5},
        2,
    )
    assert v["verdict"] == "not_confirmed" and "GSM8K" in v["reason"]
    v = ab.judge(_rows([146.0, 146.0], [181.0, 181.0]), 32, "output_throughput", "max", None, floors, None, 2)
    assert v["verdict"] == "incomplete"
    v = ab.judge(_rows([20.0, 20.1], [15.0, 15.2], metric="ttft"), 32, "ttft", "min", None, floors, good, 2)
    assert v["verdict"] == "confirmed" and v["gain"] > 0.3
