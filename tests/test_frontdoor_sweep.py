# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The concurrency sweep: two arms of readings over a ladder, and what it leaves in the session's reports."""

from __future__ import annotations

import csv
import fcntl
import json
import os
import shutil
import signal
import subprocess
import time

import pytest

from frontdoor_run import argv as _argv
from hyperloom.frontdoor import api, bench, optimize, reading, sweep
from hyperloom.frontdoor.reading import Reading
from sweep_chart import fake_matplotlib


def _git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=True).stdout.strip()


def _no_repository(tree):
    """Take the tree's repository away, as another container of the same image has it. Git may still be tidying
    the repository in the background after a commit (a lock that comes and goes), so the removal is tried again."""
    for _ in range(40):
        try:
            shutil.rmtree(tree / ".git")
            return
        except OSError:  # a file git's housekeeping made or took away under the removal
            time.sleep(0.05)
    shutil.rmtree(tree / ".git")


def _stamp(epoch):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _launched(session_dir, *, ended=True):
    """What the engine's launcher left of the campaign's one launch, and a checkpoint."""
    engine_session, now = session_dir / "engine", time.time()
    (engine_session / "session.json").write_text('{"lessons": []}')
    launch = {"n": 1, "started": _stamp(now - 7200), "ended": _stamp(now - 60) if ended else None}
    (engine_session / "launcher").mkdir(parents=True, exist_ok=True)
    (engine_session / "launcher" / "launcher.json").write_text(json.dumps({"launches": [launch], "commands": []}))
    (engine_session / "heartbeat.json").write_text(json.dumps({"epoch": now - 30}))
    (engine_session / "checkpoints").mkdir(exist_ok=True)
    (engine_session / "checkpoints" / "LATEST").write_text("3\n")


def _elsewhere(session_dir, served):
    """The session as another container of the same image finds it: the campaign has run and kept a source
    change, and the served tree is as installed."""
    _no_repository(served)
    _launched(session_dir)
    (session_dir / "patches").mkdir(exist_ok=True)
    (session_dir / "patches" / "landed.patch").write_text("diff --git a/x b/x\n")


def _published(session_dir, at):
    """Give the session's base launch a source that publishes a launch at each of ``at``'s concurrencies: the base's
    own at the first, and at each other one a wider launch."""
    path = session_dir / "base_launch.json"
    base = json.loads(path.read_text())
    wide = [*base["args"], "--wide"]
    wide[wide.index("--base-flag") + 1] = "2"
    base["point"] = {
        **(base.get("point") or {"conc": at[0], "exact": True, "alternatives": []}),
        "source_concs": sorted(at),
        "source_launches": [
            {
                "conc": conc,
                "args": base["args"] if conc == at[0] else wide,
                "env": base["env"] if conc == at[0] else {**base["env"], "WIDE": "1"},
            }
            for conc in sorted(at)
        ],
    }
    path.write_text(json.dumps(base))


@pytest.fixture(autouse=True)
def chart(monkeypatch):
    """Every sweep here draws through a stand-in for pyplot; what the chart asked of it. And a step of the flow
    that follows a campaign runs in this process, where the stand-in for a round is."""
    from hyperloom.workflow import after, fixed

    monkeypatch.setattr(after, "SPAWN", fixed.inline)
    return fake_matplotlib(monkeypatch)


@pytest.fixture
def session_dir(tmp_path, served, environ):
    """The session of a campaign that kept one change: a server flag, an environment variable and a source commit."""
    run = api.campaign(_argv(served, "--conc", "8", "--extra-env", "A=1"))
    assert run.finished
    (run.session_dir / "engine" / "workspace_config.json").write_text(json.dumps({"workspace_config": {
        "server_flags": "--base-flag 1 --max-num-seqs 128 --kv-cache-dtype fp8",
        "server_env": {"BASE": "1", "A": "2", "NEW": "x", "ISL": "1024", "OSL": "1024", "NUM_GPUS": "1"},
    }}))  # fmt: skip
    (served / "__init__.py").write_text("# the framework, changed\n")
    _git(served, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "iter-1: a change")
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    return run.session_dir


@pytest.fixture
def rounds(monkeypatch):
    """Stands in for a round of the suite: the whole server's output throughput is 100 for each request in flight,
    doubled for the kept launch (the round's candidate adds words); a concurrency in ``fails`` leaves no report.
    ``MODES`` gets each round's lifecycle, and ``STOPS`` each stop of a held server."""
    seen, fails = [], set()
    del MODES[:], STOPS[:]
    monkeypatch.setattr(reading, "stop_held", lambda pid_dir, environ: STOPS.append(pid_dir.name.split("-")[1]))

    def run_round(config, run_dir, log, environ):
        document = json.loads(config.read_text())
        conc, kept = document["fixed"]["concurrency"], bool(document["server"]["candidate"]["args"]["add"])
        seen.append((conc, "optimized" if kept else "baseline"))
        MODES.append(document["lifecycle"]["mode"])
        if (conc, seen[-1][1]) in fails:
            return 1
        run_dir.mkdir()
        output = 100.0 * conc * (2 if kept else 1)
        report = {"run_status": "completed", "fixed": {
            "output_throughput": output, "total_token_throughput": 3 * output, "request_throughput": conc / 10.0,
            "tpot_p90_ms": 10.0, "ttft_mean_ms": 400.0, "e2el_mean_ms": 900.0, "duration_seconds": 12.5,
            "completed_requests": 10 * conc, "requested_requests": 10 * conc}}  # fmt: skip
        (run_dir / "report.json").write_text(json.dumps(report))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    return seen, fails


#: What the stand-in round saw of each round's lifecycle, and which launch's held server each stop was of.
MODES: list[str] = []
STOPS: list[str] = []


def _summary(session_dir):
    return json.loads((session_dir / "reports" / "conc_sweep_summary.json").read_text())


def test_the_ladder_is_the_campaign_s_concurrency_first_then_the_others_ascending():
    assert sweep.ladder(8, [32, 4, 8, 16, 4]) == [8, 4, 16, 32]
    assert sweep.ladder(8, []) == [8]


def test_a_sweep_reads_each_arm_s_points_on_one_server_and_leaves_the_summary_and_the_csv(session_dir, rounds):
    seen, _ = rounds
    got = api.sweep(session_dir, concs=[32, 4])
    assert (
        got.exit_code == 0
        and got.status == "succeeded"
        and got.report == session_dir / "reports" / "conc_sweep_summary.json"
    )
    # the baseline arm, then the optimized; in each the campaign's own concurrency first, then ascending
    assert seen == [
        (8, "baseline"),
        (4, "baseline"),
        (32, "baseline"),
        (8, "optimized"),
        (4, "optimized"),
        (32, "optimized"),
    ]
    # one boot an arm, and each arm's server stopped when its points are read
    assert MODES == ["boot", "reuse", "reuse", "boot", "reuse", "reuse"] and STOPS == ["start", "kept"]
    doc = _summary(session_dir)
    assert doc == got.document and doc["schema_version"] == "2.1" and doc["status"] == "succeeded"
    assert doc["concs"] == [8, 4, 32] and doc["concs_source"] == "operator" and doc["point_launches"] == "session"
    assert (doc["framework"], doc["tp"], doc["isl"], doc["osl"], doc["benchmark_mode"]) == (
        "vllm",
        1,
        1024,
        1024,
        "synthetic",
    )
    assert doc["baseline"]["extra_server_args"] == "" and doc["baseline"]["overlay"] == ""
    assert doc["optimized"]["extra_server_args"] == "--max-num-seqs 128 --kv-cache-dtype fp8"
    assert doc["optimized"]["extra_envs"] == {"A": "2", "NEW": "x"}
    assert doc["optimized"]["overlay"] == _git(session_dir.parents[2] / "site-packages" / "vllm", "rev-parse", "HEAD")
    point = doc["optimized"]["points"][0]
    assert (point["arm"], point["conc"], point["status"]) == ("optimized", 8, "succeeded")
    # the whole server's figures, under 1.x's names
    assert point["output_throughput"] == 1600.0 and point["total_token_throughput"] == 4800.0
    assert point["input_throughput"] == 3200.0 and point["tpot_p90_ms"] == 10.0 and point["completed_requests"] == 80
    assert point["error"] is None and point["report_path"].endswith("bench.json")
    assert [(row["conc"], row["speedup"], row["delta_pct"]) for row in doc["comparison"]] == [
        (8, 2.0, 100.0), (4, 2.0, 100.0), (32, 2.0, 100.0)]  # fmt: skip
    assert doc["summary"]["metric"] == "output_throughput" and doc["summary"]["successful_pairs"] == 3
    assert doc["summary"]["best_speedup"] == 2.0 and doc["summary"]["median_speedup"] == 2.0
    rows = list(csv.DictReader((session_dir / "reports" / "conc_sweep_raw.csv").open()))
    assert list(rows[0]) == list(sweep.CSV_COLUMNS) and len(rows) == 6
    assert (rows[0]["arm"], rows[0]["conc"], rows[0]["output_throughput"]) == ("baseline", "8", "800.0")
    assert not list((session_dir / "reports").glob("*.tmp"))


def test_without_concurrencies_of_the_caller_s_the_recipe_s_are_swept_and_without_either_the_sweep_is_skipped(
    session_dir, rounds
):
    got = api.sweep(session_dir)
    assert got.exit_code == 0 and got.status == "skipped" and got.document["skip_reason"] == "no_sweep_points"
    assert got.document["baseline"]["points"] == [] and got.document["summary"] == {} and "concs" not in got.document
    assert not (session_dir / "reports" / "conc_sweep_raw.csv").exists() and rounds[0] == []
    base = json.loads((session_dir / "base_launch.json").read_text())
    base["point"] = {**(base.get("point") or {}), "source_concs": [16, 8, 2]}
    (session_dir / "base_launch.json").write_text(json.dumps(base))
    got = api.sweep(session_dir)
    assert (
        got.status == "succeeded"
        and got.document["concs"] == [8, 2, 16]
        and got.document["concs_source"] == "inferencex"
    )


def test_a_campaign_that_kept_nothing_is_not_swept(tmp_path, served, environ, rounds):
    run = api.campaign(_argv(served, "--conc", "8"))
    got = api.sweep(run.session_dir, concs=[4])
    assert got.exit_code == 0 and got.status == "skipped" and got.document["skip_reason"] == "no_optimization"
    assert rounds[0] == []


def test_a_point_that_does_not_measure_is_a_failed_row_and_the_sweep_goes_on_as_partial(session_dir, rounds):
    seen, fails = rounds
    fails.add((4, "optimized"))
    got = api.sweep(session_dir, concs=[4, 16])
    assert got.exit_code == 0 and got.status == "partial" and len(seen) == 6
    failed = next(p for p in got.document["optimized"]["points"] if p["conc"] == 4)
    assert (
        failed["status"] == "failed" and failed["error_class"] == "not_measured" and failed["output_throughput"] is None
    )
    assert "left no report" in failed["error"]
    row = next(r for r in got.document["comparison"] if r["conc"] == 4)
    assert row["speedup"] is None and (row["baseline_status"], row["optimized_status"]) == ("succeeded", "failed")
    assert got.document["summary"]["successful_pairs"] == 2 and got.document["summary"]["failed_pairs"] == 1


def test_a_point_that_does_not_measure_ends_its_arm_s_server_and_the_next_point_boots_one(session_dir, rounds):
    _, fails = rounds
    fails.add((4, "baseline"))
    assert api.sweep(session_dir, concs=[4, 16]).status == "partial"
    assert MODES[:3] == ["boot", "reuse", "boot"] and STOPS == ["start", "start", "kept"]


def test_with_a_server_a_point_a_concurrency_s_two_arms_are_read_one_after_the_other(session_dir, rounds):
    seen, _ = rounds
    got = api.sweep(session_dir, concs=[4], held=False)
    assert seen == [(8, "baseline"), (8, "optimized"), (4, "baseline"), (4, "optimized")] and got.status == "succeeded"
    assert MODES == ["own"] * 4 and STOPS == []


def test_a_sweep_with_no_pair_at_all_is_failed_and_says_so_in_its_exit_code(session_dir, rounds):
    _, fails = rounds
    fails.update({(8, "optimized"), (4, "baseline")})
    got = api.sweep(session_dir, concs=[4])
    assert got.status == "failed" and got.exit_code == 1 and got.document["summary"]["successful_pairs"] == 0


def test_a_later_sweep_measures_only_what_is_missing_when_the_arms_are_what_they_were(session_dir, served, rounds):
    seen, fails = rounds
    fails.add((16, "baseline"))
    assert api.sweep(session_dir, concs=[4, 16]).status == "partial"
    del seen[:]
    fails.clear()
    got = api.sweep(session_dir, concs=[4, 16, 64])  # one failed point, and one new concurrency
    assert got.status == "succeeded" and seen == [(16, "baseline"), (64, "baseline"), (64, "optimized")]
    assert [p["conc"] for p in got.document["baseline"]["points"]] == [8, 4, 16, 64]
    # the kept tree moved: the optimized arm is another arm now, and all of its points are measured again
    (served / "__init__.py").write_text("# the framework, changed again\n")
    _git(served, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "iter-2: another change")
    del seen[:]
    got = api.sweep(session_dir, concs=[4, 16, 64])
    assert (
        seen == [(8, "optimized"), (4, "optimized"), (16, "optimized"), (64, "optimized")] and got.status == "succeeded"
    )


def test_a_summary_of_another_schema_is_set_aside_and_every_point_is_measured_again(session_dir, rounds):
    reports = session_dir / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "conc_sweep_summary.json").write_text(
        json.dumps({"schema_version": "1.0", "baseline": {"points": [{"conc": 8}]}})
    )
    got = api.sweep(session_dir, concs=[4])
    assert got.status == "succeeded" and len(rounds[0]) == 4
    assert json.loads((reports / "conc_sweep_summary.1.0.json").read_text())["schema_version"] == "1.0"


def test_a_signal_cancels_the_sweep_between_two_points_and_what_was_measured_stays(session_dir, rounds, monkeypatch):
    seen, _ = rounds
    real, sent = bench.run_round, []

    def run_round(config, run_dir, log, environ):
        code = real(config, run_dir, log, environ)
        if len(seen) == 3 and not sent:
            sent.append(os.kill(os.getpid(), signal.SIGTERM))  # once, while the third point is measured
        return code

    monkeypatch.setattr(bench, "run_round", run_round)
    before = signal.getsignal(signal.SIGTERM)
    got = api.sweep(session_dir, concs=[4, 16])
    assert got.status == "cancelled" and got.exit_code == 1 and got.document["cancel_reason"] == "SIGTERM"
    assert len(seen) == 3 and got.document["summary"]["successful_pairs"] == 0
    assert [p["conc"] for p in got.document["baseline"]["points"]] == [8, 4, 16]
    assert STOPS == ["start"]  # the arm's server does not outlive a cancelled sweep
    assert signal.getsignal(signal.SIGTERM) is before  # the caller's handler is back
    del seen[:]
    assert api.sweep(session_dir, concs=[4, 16]).status == "succeeded" and len(seen) == 3  # carried on


def test_a_point_that_cannot_end_before_the_job_s_hand_off_time_is_not_started_and_the_sweep_is_handed_over(
    session_dir, rounds, monkeypatch
):
    seen, _ = rounds
    clock = [1_000_000.0]
    monkeypatch.setattr(sweep.time, "time", lambda: clock[0])
    real = bench.run_round

    def run_round(config, run_dir, log, environ):
        clock[0] += 100.0  # every point takes 100 s
        return real(config, run_dir, log, environ)

    monkeypatch.setattr(bench, "run_round", run_round)
    monkeypatch.setenv("HYPERLOOM_JOB_UNTIL", str(int(clock[0] + 350)))  # room for three points, not for a fourth
    got = api.sweep(session_dir, concs=[4])
    assert (
        got.exit_code == 75 and got.status == "cancelled" and got.document["cancel_reason"] == "the job's hand-off time"
    )
    assert len(seen) == 3
    monkeypatch.delenv("HYPERLOOM_JOB_UNTIL")
    del seen[:]
    assert api.sweep(session_dir, concs=[4]).status == "succeeded" and seen == [(4, "optimized")]


def test_a_second_sweep_of_a_session_is_refused_while_the_first_holds_it(session_dir, rounds):
    reports = session_dir / "reports"
    reports.mkdir(exist_ok=True)
    with open(reports / "conc_sweep.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        got = api.sweep(session_dir, concs=[4])
    assert got.exit_code == 3 and "another sweep holds" in got.refused[0] and rounds[0] == []


def test_what_is_no_session_and_what_is_no_concurrency_are_refused_with_their_lines(tmp_path, session_dir, rounds):
    got = api.sweep(tmp_path / "nothing", concs=[4])
    assert got.exit_code == 2 and got.report is None and "no Hyperloom 2.0 session" in got.refused[0]
    got = api.sweep(session_dir, concs=[0])
    assert got.exit_code == 2 and "whole numbers of 1 or more" in got.refused[0]


def test_in_another_container_the_campaign_s_tree_is_laid_in_and_then_swept(session_dir, served, rounds):
    """Another container of the same image has the tree as installed: the sweep has the kept tree laid in first."""
    seen, _ = rounds
    _elsewhere(session_dir, served)
    got = api.sweep(session_dir, concs=[4])
    assert got.status == "succeeded" and len(seen) == 4 and "skip_reason" not in got.document
    assert (served / "laid_in.py").is_file() and (served / ".git").is_dir()
    assert "restore laid the checkpoint in" in (session_dir / "optimizer_runs" / "lay-in.log").read_text()


def test_a_kept_tree_that_cannot_be_laid_in_is_not_swept_and_the_summary_says_why(
    session_dir, served, rounds, monkeypatch
):
    _elsewhere(session_dir, served)
    monkeypatch.setenv("STAND_IN_RESTORE_CODE", "2")
    got = api.sweep(session_dir, concs=[4])
    assert got.status == "skipped" and got.exit_code == 0 and got.document["skip_reason"] == "kept_tree_not_here"
    assert "was not laid into" in got.document["skip_detail"] and rounds[0] == []
    assert not (served / ".git").exists()  # the tree is left as it was found


def test_a_session_is_not_swept_on_a_tree_another_campaign_has_changed(session_dir, served, rounds):
    (session_dir / "engine" / "kept.json").write_text(json.dumps({"workspace": _git(served, "rev-parse", "HEAD")}))
    (served / "__init__.py").write_text("# another campaign's change\n")
    _git(served, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "another campaign")
    got = api.sweep(session_dir, concs=[4])
    assert got.status == "skipped" and got.document["skip_reason"] == "kept_tree_not_here" and rounds[0] == []
    assert "another campaign has run on it since" in got.document["skip_detail"]
    _git(served, "reset", "-q", "--hard", "HEAD~1")
    assert api.sweep(session_dir, concs=[4]).status == "succeeded"


def test_a_session_whose_campaign_still_runs_is_not_swept(session_dir, rounds):
    _launched(session_dir, ended=False)
    got = api.sweep(session_dir, concs=[4])
    assert got.exit_code == 2 and "still runs" in got.refused[0] and rounds[0] == []
    _launched(session_dir)
    assert api.sweep(session_dir, concs=[4]).status == "succeeded"


def test_a_kept_source_change_with_no_checkpoint_to_lay_in_is_not_swept(session_dir, served, rounds):
    """The tree as installed, and a session that holds no checkpoint: the kept launch would be read on that tree."""
    _no_repository(served)
    (session_dir / "patches").mkdir(exist_ok=True)
    (session_dir / "patches" / "landed.patch").write_text("diff --git a/x b/x\n")
    got = api.sweep(session_dir, concs=[4])
    assert got.status == "skipped" and got.document["skip_reason"] == "kept_tree_not_here" and rounds[0] == []


def _agentx_session(tmp_path, served, monkeypatch):
    """The session of an AgentX campaign that kept one server flag, with the suite's tools staged."""
    pytest.importorskip("yaml", reason="a benchmark config is YAML")
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    monkeypatch.delenv(bench.ENV_BENCH)
    given = tmp_path / "benchmark.yaml"
    given.write_text(json.dumps({"benchmark": {  # JSON is YAML
        "framework": "vllm", "model": "org/my-model", "precision": "fp8", "docker_image": "registry/serving:1",
        "agentx": {"enabled": True, "mode": "canonical"},
        "envs": {"TP": 2, "CONC": 8, "MODEL_PATH": "/models/my-model"},
    }}))  # fmt: skip
    session_dir = tmp_path / "workspace" / "one"
    argv = ["--benchmark-config", str(given), "--framework-path", str(served), "--max-hours", "12", "--session-dir", str(session_dir),
            "--no-agentx-accuracy"]  # fmt: skip
    assert optimize.main(argv) == 0
    start = json.loads((session_dir / "engine_config.json").read_text())
    kept = {
        "server_flags": f"{start.get('server_flags') or ''} --kept-flag 1".strip(),
        "server_env": start.get("server_env") or {},
    }
    (session_dir / "engine" / "workspace_config.json").write_text(json.dumps({"workspace_config": kept}))
    return session_dir


@pytest.fixture
def replays(monkeypatch):
    """Stands in for a replay of the suite: the kept launch answers a quarter faster."""
    seen = []

    def run_round(config, run_dir, log, environ):
        document = json.loads(config.read_text())
        kept = bool(document["server"]["candidate"]["args"]["add"])
        seen.append(
            (document["agentx"]["concurrency"], "optimized" if kept else "baseline", document["lifecycle"]["mode"])
        )
        run_dir.mkdir()
        better = 1.25 if kept else 1.0
        report = {
            "run_status": "completed",
            "agentx": {
                "counts": {"successful": 90, "dropped_total": 2, "warmup_dropped": 2, "context_overflow": 0},
                "throughput": {
                    "total_tokens_per_second": 50000.0,
                    "output_tokens_per_second": 800.0,
                    "duration_seconds": 3600.0,
                },
                "latency_seconds": {"tpot_p50": 0.02, "tpot_p90": 0.04},
                "e2e_norm_intvty": {"p50": 40.0 * better, "p90": 20.0 * better},
            },
        }
        (run_dir / "report.json").write_text(json.dumps(report))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    return seen


def test_an_agentx_session_is_swept_by_replays_each_on_a_server_of_its_own(
    tmp_path, served, environ, suite, replays, monkeypatch
):
    session_dir = _agentx_session(tmp_path, served, monkeypatch)
    got = api.sweep(session_dir, concs=[4])
    assert got.status == "succeeded" and got.exit_code == 0
    # a concurrency's two arms one after the other, and no server is held from one replay to the next
    assert replays == [(8, "baseline", "own"), (8, "optimized", "own"), (4, "baseline", "own"), (4, "optimized", "own")]
    document = got.document
    assert document["benchmark_mode"] == "agentx" and document["isl"] is None and document["osl"] is None
    # compared on the figure the campaign is graded on
    assert document["summary"]["metric"] == "e2e_norm_intvty_p50" and document["summary"]["successful_pairs"] == 2
    assert [(row["baseline_value"], row["optimized_value"], row["speedup"]) for row in document["comparison"]] == [
        (40.0, 50.0, 1.25)
    ] * 2
    point = document["baseline"]["points"][0]
    assert point["output_throughput"] == 800.0 and point["total_token_throughput"] == 50000.0
    assert point["e2e_norm_intvty_p90"] == 20.0 and point["tpot_p90_ms"] == 40.0 and point["duration_seconds"] == 3600.0


def test_a_replay_that_has_less_than_its_window_before_the_hand_off_time_is_not_started(
    tmp_path, served, environ, suite, replays, monkeypatch
):
    session_dir = _agentx_session(tmp_path, served, monkeypatch)
    monkeypatch.setenv("HYPERLOOM_JOB_UNTIL", str(int(time.time() + 3000)))  # the window is an hour
    got = api.sweep(session_dir, concs=[4])
    assert got.exit_code == 75 and got.status == "cancelled" and replays == []
    monkeypatch.delenv("HYPERLOOM_JOB_UNTIL")
    assert api.sweep(session_dir, concs=[4]).status == "succeeded" and len(replays) == 4


def test_a_sweep_draws_its_curve_at_its_end_in_place_of_an_earlier_one(session_dir, rounds, chart, monkeypatch):
    calls = chart
    got = api.sweep(session_dir, concs=[4])
    assert got.curve == session_dir / "reports" / "conc_sweep_curve.png" and got.curve.read_bytes() == b"fake-png"
    lines = {
        kwargs["label"]: args for args, kwargs in calls["plots"] if kwargs.get("label") in ("baseline", "optimized")
    }
    # each user's output throughput against each GPU's (the campaign served on one), in the ladder's order
    assert lines["baseline"][:2] == ([100.0, 100.0], [400.0, 800.0])
    assert lines["optimized"][:2] == ([200.0, 200.0], [800.0, 1600.0])
    # the title names the model by its folder, not its path
    assert "ISL=1024 OSL=1024" in calls["titles"][0] and "\nmy-model | " in calls["titles"][0]

    # where nothing can be drawn, the earlier curve does not stay beside a summary it is not of
    monkeypatch.setattr(sweep.sweep_plot, "render", lambda *args, **named: None)
    again = api.sweep(session_dir, concs=[4, 16])
    assert again.status == "succeeded" and again.curve is None
    assert not (session_dir / "reports" / "conc_sweep_curve.png").exists()


def test_a_point_is_launched_as_the_base_s_source_launches_its_concurrency(session_dir, rounds, monkeypatch):
    seen, _ = rounds
    assert api.sweep(session_dir, concs=[4]).document["point_launches"] == "session"
    _published(session_dir, [8, 32])
    configs = []
    real = bench.run_round

    def run_round(config, run_dir, log, environ):
        configs.append(json.loads(config.read_text())["server"])
        return real(config, run_dir, log, environ)

    monkeypatch.setattr(bench, "run_round", run_round)
    del seen[:], MODES[:], STOPS[:]
    got = api.sweep(session_dir)  # the ladder is the source's: 8 first, then 32
    assert got.status == "succeeded" and got.document["point_launches"] == "source" and got.document["concs"] == [8, 32]
    # points measured with the session's own launch at every concurrency are not this sweep's: all are read again
    assert seen == [(8, "baseline"), (32, "baseline"), (8, "optimized"), (32, "optimized")]
    # the source launches 32 another way, so each arm boots a server for it
    assert MODES == ["boot", "boot", "boot", "boot"] and STOPS == ["start", "start", "kept", "kept"]
    at_8, at_32 = configs[0], configs[1]
    assert at_8["user"]["args"] == {"add": ["--max-num-seqs", "256"], "remove": []}
    # the source's launch at 32 stands where the base's own did, and the operator's flag stays on top
    assert at_32["user"]["args"] == {
        "add": ["--base-flag", "2", "--wide", "--max-num-seqs", "256"],
        "remove": ["--base-flag"],
    }
    assert at_32["user"]["env"] == {"set": {"WIDE": "1", "A": "1"}, "unset": []}
    # what the campaign kept is the same change at either concurrency
    assert configs[2]["candidate"] == configs[3]["candidate"] and configs[3]["user"] == at_32["user"]


def test_a_campaign_that_asks_for_it_is_swept_at_its_end_and_a_later_job_carries_the_sweep_on(
    tmp_path, served, environ, rounds, monkeypatch
):
    """``hyperloom optimize`` with the sweep's flag, and the real sweep under it: the campaign, its sweep cut at the
    job's hand-off time, and the next job's resume, which sweeps what is missing and starts no engine."""
    seen, _ = rounds
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    session_dir = tmp_path / "workspace" / "swept"
    monkeypatch.setenv("STAND_IN_KEPT", "--kv-cache-dtype fp8")  # the campaign keeps a flag
    now, ahead = time.time, [0.0]
    monkeypatch.setattr(time, "time", lambda: now() + ahead[0])
    one_round = bench.run_round

    def run_round(config, run_dir, log, environ_):
        code = one_round(config, run_dir, log, environ_)
        if len(seen) == 3:
            ahead[0] = 7200.0  # the job's hand-off time has come
        return code

    monkeypatch.setattr(bench, "run_round", run_round)
    monkeypatch.setenv("HYPERLOOM_JOB_UNTIL", str(int(now() + 3600)))
    argv = _argv(
        served, "--conc", "8", "--extra-env", "A=1", "--session-dir", str(session_dir), "--conc-sweep-concs", "4"
    )
    assert optimize.main(argv) == 75  # the campaign finished, and its sweep is handed over
    assert seen == [(8, "baseline"), (4, "baseline"), (8, "optimized")]
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["conc_sweep"] == {"asked": True, "concs": [4], "state": "handed over"}
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert (
        final["conc_sweep_summary"]["status"] == "cancelled"
        and final["conc_sweep_summary"]["summary"]["successful_pairs"] == 1
    )
    # the pair at the campaign's own concurrency is the campaign's gain, measured again: the kept launch doubles it
    assert final["cumulative_gain_validated"] == 100.0

    ahead[0] = 0.0
    monkeypatch.delenv("HYPERLOOM_JOB_UNTIL")
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert len(list((session_dir / "engine").glob("seen-*.json"))) == 1  # the engine was not started again
    assert seen[3:] == [(4, "optimized")]  # only the point that was missing
    assert json.loads((session_dir / "manifest.json").read_text())["conc_sweep"]["state"] == "ended"
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert final["conc_sweep_summary"] == {
        "report_path": "reports/conc_sweep_summary.json", "status": "succeeded",
        "summary": _summary(session_dir)["summary"],
    }  # fmt: skip
    assert final["conc_sweep_summary"]["summary"]["successful_pairs"] == 2
    assert (
        final["conc_sweep_curve_png"] == "reports/conc_sweep_curve.png" and final["cumulative_gain_validated"] == 100.0
    )
    report = (session_dir / "reports" / "final.md").read_text()
    assert "## Across concurrencies" in report
    breakdown = json.loads((session_dir / "session_breakdown.json").read_text())
    assert breakdown["conc_sweep_summary"]["status"] == "succeeded" and breakdown["conc_sweep_summary"]["concs"] == [
        8,
        4,
    ]


def test_the_reading_a_sweep_makes_can_be_another_s(session_dir):
    """For a caller that reads its points another way: the sweep asks for the start launch and the kept launch."""
    asked = []

    def read(session, *, launch, conc, environ, point_launch):
        asked.append((launch, conc))
        return Reading(exit_code=0, run_dir=session / "readings" / f"{launch}-{conc}",
                       figures={"status": "ok", "output_throughput_total": 10.0 * conc})  # fmt: skip

    got = sweep.sweep(session_dir, concs=[2], read=read)
    assert asked == [("start", 8), ("kept", 8), ("start", 2), ("kept", 2)] and got.status == "succeeded"
    assert got.document["comparison"][0]["speedup"] == 1.0


def test_the_command_takes_a_session_and_concurrencies_and_ends_with_the_sweep_s_code(session_dir, rounds, capsys):
    from hyperloom import cli

    assert cli.main(["conc-sweep", str(session_dir), "--conc-sweep-concs", "4, 16"]) == 0
    # the command ran the sweep as steps of the flow that follows a campaign: the session has the run's record,
    # and the last step's result is the sweep's
    steps = sorted(p.name for p in (session_dir / "flows" / "after-1" / "run").iterdir())
    assert len(steps) == 10 and "s0-sweep-begin" in steps and "s3-sweep-baseline-c16" in steps
    left = json.loads((session_dir / "flows" / "after-1" / "run" / "s9-sweep" / "result.json").read_text())
    assert left["status"] == "succeeded" and left["document"]["concs"] == [8, 4, 16]
    # the session's reports are written again, with the sweep in them
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert (
        final["conc_sweep_summary"]["status"] == "succeeded"
        and final["conc_sweep_curve_png"] == "reports/conc_sweep_curve.png"
    )
    assert "## Across concurrencies" in (session_dir / "reports" / "final.md").read_text()
    assert "[hyperloom] sweep: succeeded: 3 of 3 concurrencies have both arms" in capsys.readouterr().out
    assert sweep.main([str(session_dir), "--conc-sweep-concs", "four"]) == 2
    assert "whole numbers" in capsys.readouterr().err
