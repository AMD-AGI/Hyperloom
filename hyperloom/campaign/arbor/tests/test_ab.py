# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The pack-generic same-node A/B (arbor/ab.py): two commits of a workspace served in alternating rounds, judged, and the
workspace put back however it ends. The servers, the bench and the GSM8K are fakes that answer by the commit checked
out; git is real (an ``@host`` workspace)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from arbor import ab, master
from arbor.launcher import integrate
from arbor.execute import workspace
from arbor.pack import load_campaign
from arbor.tests.test_component_mode import _git, _world


def _head(ws: Path) -> str:
    return subprocess.run(["git", "-C", str(ws), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _ab_world(tmp_path: Path, monkeypatch, tput: dict, gsm8k: dict | None = None):
    """A standalone campaign on an @host workspace with two commits: base (the template) and current (a change and its
    arbor/config.json). ``tput`` gives each arm's throughput, a number or a list by serving. (config, ws, base, current,
    served)"""
    cfg, _root, _session, ws = _world(tmp_path, mode=None, component=None, docker_container="@host")
    base = _head(ws)
    (ws / "serve.py").write_text("x = 2\n")
    (ws / "arbor").mkdir()
    (ws / "arbor" / "config.json").write_text(json.dumps({"server_flags": "--fast"}))
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "iter-1: fast")
    current = _head(ws)
    arms = {base: "base", current: "current"}
    served: list[str] = []
    counts = {"base": 0, "current": 0}

    def start(config, extra_env=None):
        served.append(arms.get(_head(ws), "?"))
        return 1

    def bench(config, out, extra_env=None):
        arm = arms[_head(ws)]
        value = tput[arm]
        if isinstance(value, list):
            value = value[counts[arm] % len(value)]
        counts[arm] += 1
        return {"status": "ok", "tput": value}

    monkeypatch.setattr("arbor.policy.claude_loop._start_server", start)
    monkeypatch.setattr("arbor.policy.claude_loop._wait_healthy", lambda config, timeout=600: True)
    monkeypatch.setattr("arbor.policy.claude_loop._stop_server", lambda *a, **k: None)
    monkeypatch.setattr("arbor.execute.bench.run_bench", bench)
    monkeypatch.setattr(
        "arbor.execute.bench.run_correctness",
        lambda config, out, extra_env=None, cap=None: gsm8k or {"passed": True, "score": 0.91},
    )
    return cfg, ws, base, current, served


def test_a_faster_current_tree_is_confirmed_and_the_workspace_put_back(tmp_path, monkeypatch):
    cfg, ws, base, current, served = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})

    summary, rc = ab.run(str(cfg), tmp_path / "ab", time.time() + 6 * 3600)

    assert (rc, summary["verdict"], summary["rounds"]) == (0, "confirmed", 3)
    assert served == ["base", "current", "base", "current", "current", "base", "base", "current"], (
        "a warm-up round, then pairs that alternate which arm goes first"
    )
    assert (summary["base_mean"], summary["current_mean"], summary["gain"]) == (100.0, 110.0, 0.1)
    assert summary["trees"] == {"base": base, "current": current, "start": current}
    assert summary["gsm8k"] == {"passed": True, "score": 0.91}
    branch = subprocess.run(
        ["git", "-C", str(ws), "symbolic-ref", "-q", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    assert branch, "back on its branch, not a detached HEAD: the next integration commit moves the branch"
    assert _head(ws) == current, "back on the commit it started on"
    assert json.loads((tmp_path / "ab" / "summary.json").read_text())["verdict"] == "confirmed"
    assert len((tmp_path / "ab" / "results.jsonl").read_text().splitlines()) == 8


def test_a_gain_within_the_floor_or_behind_in_a_pair_is_not_confirmed(tmp_path, monkeypatch):
    cfg, ws, *_ = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 101.0})
    summary, _ = ab.run(str(cfg), tmp_path / "small", time.time() + 6 * 3600)
    assert summary["verdict"] == "not_confirmed"
    assert "is not above the floor 1.00%" in summary["reason"], "the pack's threshold_rel and noise band"

    cfg, ws, *_ = _ab_world(tmp_path / "b", monkeypatch, {"base": 100.0, "current": [110.0, 99.0, 110.0, 110.0]})
    summary, _ = ab.run(str(cfg), tmp_path / "behind", time.time() + 6 * 3600)
    assert summary["verdict"] == "not_confirmed" and "not ahead in every pair" in summary["reason"]


def test_a_current_tree_that_fails_the_full_gsm8k_is_not_confirmed(tmp_path, monkeypatch):
    cfg, *_ = _ab_world(
        tmp_path, monkeypatch, {"base": 100.0, "current": 120.0}, gsm8k={"passed": False, "score": 0.42}
    )
    summary, _ = ab.run(str(cfg), tmp_path / "ab", time.time() + 6 * 3600)
    assert summary["verdict"] == "not_confirmed" and "fails the full GSM8K (0.42)" in summary["reason"]

    cfg, *_ = _ab_world(
        tmp_path / "q",
        monkeypatch,
        {"base": 100.0, "current": 120.0},
        gsm8k={"passed": False, "score": 0.0, "error": "lm_eval produced no GSM8K score"},
    )
    summary, _ = ab.run(str(cfg), tmp_path / "harness", time.time() + 6 * 3600)
    assert summary["verdict"] == "incomplete", "a check that never scored is not a failed tree"


def test_no_time_or_a_dirty_workspace_runs_nothing_and_says_why(tmp_path, monkeypatch):
    cfg, ws, _base, current, served = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})

    summary, _ = ab.run(str(cfg), tmp_path / "late", time.time() + 60)
    assert (summary["verdict"], served) == ("incomplete", [])
    assert "not enough time before the deadline" in summary["reason"]

    (ws / "serve.py").write_text("x = 3\n")
    summary, _ = ab.run(str(cfg), tmp_path / "dirty", time.time() + 6 * 3600)
    assert summary["verdict"] == "incomplete" and "uncommitted changes" in summary["reason"] and served == []
    assert (ws / "serve.py").read_text() == "x = 3\n", "nothing was checked out over the change"


def test_named_trees_are_compared_and_a_failed_restore_is_flagged(tmp_path, monkeypatch):
    cfg, ws, base, current, served = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})
    _git(ws, "checkout", "-q", base)  # the workspace starts elsewhere: an integration's A/B
    summary, rc = ab.run(
        str(cfg),
        tmp_path / "named",
        time.time() + 6 * 3600,
        ab.Asked(base=base, current=current, rounds=2, gsm8k=False),
    )
    assert (summary["verdict"], summary["rounds"], summary["trees"]["start"]) == ("confirmed", 2, base)
    assert _head(ws) == base and rc == 0

    def broken(self):
        raise RuntimeError("checkout failed")

    monkeypatch.setattr(ab.Workspace, "restore", broken)
    summary, rc = ab.run(str(cfg), tmp_path / "broken", time.time() + 6 * 3600)
    assert (rc, summary["verdict"], summary["restore_failed"]) == (ab.EXIT_RESTORE, "incomplete", True)
    assert summary["reason"].startswith("restore failed: checkout failed")


def test_a_reading_serves_the_current_tree_once_and_judges_nothing(tmp_path, monkeypatch):
    """A round end at a closed map (arbor/launcher/rounds.py): one more reading of the kept tree, no base arm, no warm-up
    round, no GSM8K, and the workspace where it was."""
    cfg, ws, _base, current, served = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 108.0})
    monkeypatch.setattr(
        "arbor.execute.bench.run_correctness",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("a reading runs no GSM8K")),
    )

    summary, rc = ab.run(str(cfg), tmp_path / "ab", time.time() + 3600, ab.Asked(reading=True))

    assert (rc, summary["verdict"], summary["rounds"]) == (0, "reading", 1)
    assert served == ["current"] and summary["current_mean"] == 108.0 and "base_mean" not in summary
    assert _head(ws) == current
    assert (
        ab.main(
            ["--config", str(cfg), "--out", str(tmp_path / "ab2"), "--deadline", str(time.time() + 3600), "--reading"]
        )
        == 0
    )
    assert json.loads((tmp_path / "ab2" / "summary.json").read_text())["verdict"] == "reading"


def test_the_summary_says_the_operating_point_the_current_tree_was_measured_at(tmp_path, monkeypatch):
    """What books the summary holds it to the campaign's own point before a mean of it becomes a bar
    (arbor/launcher/rounds.py ``aside``): the point is the bench's own word, from its output."""
    cfg, _ws, _base, _current, _served = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 108.0})
    assert "point" not in ab.run(str(cfg), tmp_path / "none", time.time() + 3600, ab.Asked(reading=True))[0], (
        "a bench that says no point is held to none"
    )
    said = {"status": "ok", "tput": 108.0, "isl": 32768, "osl": 1024, "conc": 32}
    monkeypatch.setattr("arbor.execute.bench.run_bench", lambda config, out, extra_env=None: dict(said))
    summary, rc = ab.run(str(cfg), tmp_path / "ab", time.time() + 3600, ab.Asked(reading=True))
    assert rc == 0 and summary["point"] == {"concurrency": 32, "isl": 32768, "osl": 1024}
    assert json.loads((tmp_path / "ab" / "summary.json").read_text())["point"]["isl"] == 32768
    full, _ = ab.run(str(cfg), tmp_path / "full", time.time() + 3600)
    assert full["point"] == {"concurrency": 32, "isl": 32768, "osl": 1024}, "a full A/B says its current arm's"


def test_a_reading_with_no_time_or_no_measurement_is_incomplete(tmp_path, monkeypatch):
    cfg, _ws, _base, _current, served = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 108.0})
    summary, _ = ab.run(str(cfg), tmp_path / "ab", time.time() + 60, ab.Asked(reading=True))
    assert summary["verdict"] == "incomplete" and served == [] and "one reading" in summary["reason"]
    monkeypatch.setattr("arbor.execute.bench.run_bench", lambda *a, **k: {"status": "failed", "error": "no client"})
    summary, _ = ab.run(str(cfg), tmp_path / "ab3", time.time() + 3600, ab.Asked(reading=True))
    assert summary["verdict"] == "incomplete" and "did not measure" in summary["reason"]


def test_a_reading_of_zero_is_not_a_measurement(tmp_path, monkeypatch):
    """R4: a bench that says ok with a metric of 0 served nothing. In a pair it refuted the gain (and so stopped the
    campaign) or, in the base arm, divided by zero inside the A/B; one more reading of 0 halved the bar. A row counts
    only when its metric is above 0, as the iteration gate reads it: its pair is left out, and too few pairs is an
    A/B that did not complete. This A/B needs 2 pairs; each arm serves a warm-up round first, so a list's second
    value is round 1's."""
    cfg, *_ = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": [110.0, 110.0, 0.0, 110.0]})
    summary, _ = ab.run(str(cfg), tmp_path / "one", time.time() + 6 * 3600)
    assert (summary["verdict"], summary["rounds"], summary["current"]) == ("confirmed", 2, [110.0, 110.0])

    cfg, *_ = _ab_world(tmp_path / "b", monkeypatch, {"base": [100.0, 100.0, 0.0, 100.0], "current": 110.0})
    summary, _ = ab.run(str(cfg), tmp_path / "base", time.time() + 6 * 3600)
    assert (summary["verdict"], summary["rounds"], summary["base"]) == ("confirmed", 2, [100.0, 100.0])

    cfg, *_ = _ab_world(tmp_path / "c", monkeypatch, {"base": 100.0, "current": [110.0, 110.0, 0.0, 0.0]})
    summary, _ = ab.run(str(cfg), tmp_path / "two", time.time() + 6 * 3600)
    assert (summary["verdict"], summary["rounds"]) == ("incomplete", 1)
    assert summary["reason"] == "1 measured pair(s), 2 needed; 2 reading(s) of tput at 0 or below are not measurements"

    cfg, _ws, _base, _current, served = _ab_world(tmp_path / "r", monkeypatch, {"base": 100.0, "current": 0.0})
    summary, _ = ab.run(str(cfg), tmp_path / "reading", time.time() + 3600, ab.Asked(reading=True))
    assert summary["verdict"] == "incomplete" and summary["reason"] == "the reading did not measure (tput 0.0)"
    assert "current_mean" not in summary


def test_a_reading_is_a_number_above_zero():
    assert [ab.measured(v) for v in (110.0, 1, 0.001)] == [True, True, True]
    assert [ab.measured(v) for v in (0, 0.0, -3.0, None, "110", True)] == [False] * 6


def test_an_arm_whose_bench_divided_by_another_gpu_count_ends_the_a_b_incomplete(tmp_path, monkeypatch):
    """The base serves TP4 and the current tree TP8; a bench that divides both by 4 reads the current arm at twice
    its throughput per GPU. The A/B does not judge on it."""
    cfg, ws, base, current, served = _ab_world(tmp_path, monkeypatch, {"base": 100.0, "current": 110.0})
    monkeypatch.setattr(
        "arbor.execute.bench._live_flags",
        lambda config: "--tensor-parallel-size 8" if _head(ws) == current else "--tensor-parallel-size 4",
    )
    monkeypatch.setattr(
        "arbor.execute.bench.run_bench", lambda config, out, extra_env=None: {"status": "ok", "tput": 100.0, "tp": 4}
    )

    summary, rc = ab.run(str(cfg), tmp_path / "ab", time.time() + 6 * 3600)

    assert summary["verdict"] == "incomplete"
    assert "the bench divided by TP 4 and the server ran TP 8" in summary["reason"]
    assert served == ["base", "current"], "the base arm's reading stands; the current arm's ends it"
    rows = [json.loads(line) for line in (tmp_path / "ab" / "results.jsonl").read_text().splitlines()]
    assert [(r["arm"], r["status"]) for r in rows] == [("base", "ok"), ("current", "failed")]
    assert rows[1]["divisor"] == {"served": 8, "bench": 4, "from": "launch"}
    assert summary["cause"] == rows[1]["cause"] == "bench_divisor", "countable apart from a server that did not start"
    assert _head(ws) == current, "the workspace is put back"

    # The same end when run_bench did not run the arm's bench: it would be told a layout the arm does not serve.
    cfg, ws, base, current, served = _ab_world(tmp_path / "told", monkeypatch, {"base": 100.0, "current": 110.0})
    not_run = {
        "status": "failed",
        "cause": "bench_divisor",
        "layout": {"GPU_COUNT": {"told": 4, "served": 8}},
        "error": "the bench would be told GPU_COUNT 4 where the server serves 8",
    }
    monkeypatch.setattr(
        "arbor.execute.bench.run_bench",
        lambda config, out, extra_env=None: not_run if _head(ws) == current else {"status": "ok", "tput": 100.0},
    )
    summary, rc = ab.run(str(cfg), tmp_path / "ab_told", time.time() + 6 * 3600)
    assert (summary["verdict"], summary["cause"]) == ("incomplete", "bench_divisor")
    assert "the bench would be told GPU_COUNT 4 where the server serves 8" in summary["reason"]
    assert served == ["base", "current"], "one serving of the arm: a layout it does not serve is not tried again"

    # A bench that follows each arm's launch is judged as before.
    monkeypatch.setattr(
        "arbor.execute.bench.run_bench",
        lambda config, out, extra_env=None: {
            "status": "ok",
            "tput": 110.0 if _head(ws) == current else 100.0,
            "tp": 8 if _head(ws) == current else 4,
        },
    )
    summary, rc = ab.run(str(cfg), tmp_path / "ab2", time.time() + 6 * 3600)
    assert (rc, summary["verdict"]) == (0, "confirmed") and "cause" not in summary


def test_a_round_end_s_base_is_the_campaign_s_start_not_the_history_s_first_commit(tmp_path, monkeypatch):
    """A round end's A/B took as its base the workspace's first commit, also where a host names the campaign's start
    (`component.root`) because the worktree has history behind it: a full A/B's base arm would serve another tree (a
    campaign on an image's own clone of its project: the project's "Initial commit", thousands of files from the
    start). The base is the commit every KEEP's diff is taken from (workspace.base_commit)."""
    cfg, _root, _session, ws = _world(tmp_path, docker_container="@host")  # a host's run
    upstream = _head(ws)
    (ws / "serve.py").write_text("x = 5\n")
    _git(ws, "commit", "-qam", "baseline: the tree as the image ships it")
    start = _head(ws)
    (ws / "serve.py").write_text("x = 6\n")
    _git(ws, "commit", "-qam", "iter-1: faster")
    current = _head(ws)
    doc = json.loads(cfg.read_text())
    doc["component"] = {**doc["component"], "root": start}
    cfg.write_text(json.dumps(doc))
    tput = {start: 100.0, current: 110.0}
    monkeypatch.setattr("arbor.policy.claude_loop._start_server", lambda config, extra_env=None: 1)
    monkeypatch.setattr("arbor.policy.claude_loop._wait_healthy", lambda config, timeout=600: True)
    monkeypatch.setattr("arbor.policy.claude_loop._stop_server", lambda *a, **k: None)
    monkeypatch.setattr(
        "arbor.execute.bench.run_bench",
        lambda config, out, extra_env=None: {"status": "ok", "tput": tput.get(_head(ws), 0.0)},
    )
    monkeypatch.setattr(
        "arbor.execute.bench.run_correctness",
        lambda config, out, extra_env=None, cap=None: {"passed": True, "score": 0.91},
    )

    summary, rc = ab.run(str(cfg), tmp_path / "ab", time.time() + 6 * 3600)

    assert summary["trees"]["base"] == start != upstream
    assert (rc, summary["verdict"], summary["base_mean"]) == (0, "confirmed", 100.0)
    assert _head(ws) == current


def test_a_fresh_session_on_a_project_s_own_clone_is_refused_at_its_start(tmp_path):
    """The same campaign started on the image's own clone of its project with a baseline committed on top: the first
    commit was the project's, so each KEEP's diff, the checkpoints (refused by the secret scan at every iteration) and
    landed.patch held the whole tree. A fresh session there is refused, and says what to do."""
    cfg, root, session, ws = _world(tmp_path, docker_container="@host")
    for k in range(workspace.HISTORY_COMMITS):
        _git(ws, "commit", "-q", "--allow-empty", "-m", f"upstream {k}")

    def history(config_file=cfg, session_dir=session):
        refused, _ = master.start_refusals(load_campaign(str(config_file), str(root)), session_dir, write=False)
        return [r for r in refused if "carries a project's history" in r]

    (said,) = history()
    assert f"{workspace.HISTORY_COMMITS + 1} commits" in said and "`git init`" in said
    doc = json.loads(cfg.read_text())
    named = cfg.with_name("named.json")  # a host that names the start
    named.write_text(json.dumps({**doc, "component": {**doc["component"], "root": _head(ws)}}))
    assert history(named) == []
    session.mkdir(parents=True, exist_ok=True)
    (session / "session.json").write_text("{}")  # a session that has started keeps going as it was
    assert history() == []

    few = tmp_path / "launched"  # a launcher's tree: the image's, then a few commits of its own
    cfg, root, session, ws = _world(few, docker_container="@host")
    for k in range(3):
        _git(ws, "commit", "-q", "--allow-empty", "-m", f"round base {k}")
    assert history(cfg, session) == []

    used = tmp_path / "used"  # a tree an earlier session used: a new session starts on it
    cfg, root, session, ws = _world(used, docker_container="@host")
    _git(ws, "commit", "-q", "--allow-empty", "-m", "chore: seed arbor/config.json baseline")
    for n in range(1, 41):  # 40 iterations reverted, then a restore and a checkpoint's
        _git(ws, "commit", "-q", "--allow-empty", "-m", f"iter-{n}: a change")
        _git(ws, "commit", "-q", "--allow-empty", "-m", f'Revert "iter-{n}: a change"')
    for subject in (
        "Restore the kept tree of the start after iteration 40 (a REVERT)",
        "arbor restore: checkpoint 0003 of serve",
        "arbor base: round 2",
        "restore: workspace config",
    ):
        for _ in range(workspace.HISTORY_COMMITS):  # each kind alone more than the bound: each must be Arbor's
            _git(ws, "commit", "-q", "--allow-empty", "-m", subject)
    assert history(cfg, session) == [], "Arbor's own commits, however many, are not a project's history"

    # Found in the review: the master's integration of an order was not in the list, so a second campaign on the tree
    # of a master that had integrated 20 orders was refused; and neither were the reverts of anything but an iteration.
    merged = tmp_path / "integrated"
    cfg, root, session, ws = _world(merged, docker_container="@host")
    for n in range(1, workspace.HISTORY_COMMITS + 1):
        _git(ws, "commit", "-q", "--allow-empty", "-m", f"{integrate.PREFIX} order {n} (w{n % 3}, iter-{n})")
        _git(ws, "commit", "-q", "--allow-empty", "-m", f'Revert "{integrate.PREFIX} order {n} (w{n % 3}, iter-{n})"')
    assert history(cfg, session) == []
    for k in range(workspace.HISTORY_COMMITS):  # a revert is own for what it reverts: a project's own is not
        _git(ws, "commit", "-q", "--allow-empty", "-m", f'Revert "upstream {k}"')
    assert len(history(cfg, session)) == 1


def test_every_subject_arbor_writes_in_a_workspace_is_its_own():
    """``workspace.OWN_COMMITS`` was a list kept by hand beside the code that writes the subjects, and it missed one
    each time one was added (a checkpoint's restore, a slot's base, then the master's integration). The subjects
    Arbor names after itself are now taken by their form, and this walks the code's own constants: one that is added
    in another form fails here, not in a campaign's second session."""
    from arbor import slots
    from arbor.execute import kept

    own = [
        kept.START,
        f"{slots.BASE_PREFIX} round 2",
        f"{integrate.PREFIX} order 3 (w1, iter-7)",
        f"{kept._RESTORE}iter-4 after iteration 6 (iteration 5 and 6 never kept)",
        "arbor: baseline of aiter",
        "arbor restore: checkpoint 0003 of serve",
        "arbor restore: the live config of checkpoint 0003",
        "chore: seed arbor/config.json baseline",
        "restore: workspace config",
        "iter-12: a change",
    ]
    for prefix in (kept.START, slots.BASE_PREFIX, integrate.PREFIX):
        assert prefix.startswith("arbor"), f"{prefix!r}: a subject Arbor names after itself"
    for subject in own:
        assert workspace.own_commit(subject), subject
        assert workspace.own_commit(f'Revert "{subject}"'), f"the revert of {subject!r}"
        assert workspace.own_commit(f'Revert "Revert "{subject}""'), f"the revert of the revert of {subject!r}"
    for subject in (
        "Initial commit",
        "arborist: prune",
        "Arbor: a project's own",
        "feat: arbor: support",
        'Revert "Initial commit"',
        "iter: 3",
        "restore: workspace config for v2",
        "arbor base camp",
        "chore: seed arbor/config.json baseline again",
    ):
        assert not workspace.own_commit(subject), subject
