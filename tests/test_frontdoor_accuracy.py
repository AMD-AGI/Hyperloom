# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The accuracy check: an accuracy reading of each of a session's two launches, and the verdict it leaves."""

from __future__ import annotations

import fcntl
import json
import subprocess
import time

import pytest

from frontdoor_run import argv as _argv
from hyperloom.frontdoor import accuracy, api, bench, optimize, reading
from hyperloom.frontdoor.reading import Reading
from hyperloom.workflow import after, fixed

DIGEST = "sha256:" + "a" * 64


def _git(tree, *args):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True, check=True).stdout.strip()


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


def _report(score, digest=DIGEST, tripped=False):
    return {"run_status": "completed", "eval": {
        "task": "gsm8k", "scores": {"exact_match,flexible-extract": 0.5, "exact_match,strict-match": score},
        "task_version": "3", "definition_digest": digest, "results_file": None,
        "probe": {"tripped": tripped, "samples_seen": 128, "length_ratio_observed": 0.2},
    }}  # fmt: skip


@pytest.fixture
def evals(monkeypatch):
    """Stands in for an accuracy round of the suite: the start launch scores ``scores["baseline"]`` and the kept
    one (the round's candidate adds words) ``scores["optimized"]``; an arm in ``fails`` leaves no report."""
    seen, scores, fails = [], {"baseline": 0.88, "optimized": 0.87}, set()

    def run_round(config, run_dir, log, environ):
        document = json.loads(config.read_text())
        arm = "optimized" if document["server"]["candidate"]["args"]["add"] else "baseline"
        seen.append((arm, document))
        if arm in fails:
            return 1
        run_dir.mkdir()
        (run_dir / "report.json").write_text(json.dumps(_report(scores[arm])))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    return seen, scores, fails


def _held(session_dir):
    return json.loads((session_dir / "reports" / "accuracy.json").read_text())


# -- an accuracy reading -----------------------------------------------------------------------------------------------


def test_an_accuracy_reading_is_a_round_with_no_load_and_the_eval_alone(session_dir, served, evals):
    seen, _, _ = evals
    got = reading.accuracy_reading(session_dir, limit=200)
    assert (got.exit_code, got.measured, got.refused) == (0, True, ())
    ((arm, config),) = seen
    assert arm == "optimized" and config["workload"] == {"kind": "none"} and "fixed" not in config
    assert config["eval"] == {
        "enabled": True, "limit": 200, "num_fewshot": 5, "concurrency": 8,
        "probe": {"enabled": True, "min_samples": 128, "length_ratio": 0.75},
    }  # fmt: skip
    assert config["lifecycle"] == {"mode": "own", "pid_dir": None} and config["deadlines"]["eval_sec"] == 3600
    assert "golden" not in config["server"]  # this base has no golden layer to leave out
    assert (
        got.accuracy == 0.87 and got.output_throughput is None and got.figures["metric"] == "exact_match,strict-match"
    )
    assert got.of == {
        "launch": "kept",
        "tree": _git(served, "rev-parse", "HEAD"),
        "conc": 8,
        "workload": "accuracy",
        "limit": 200,
    }
    assert "-kept-accuracy-" in got.run_dir.name and got.run_dir.parent == session_dir / "readings"
    assert json.loads((got.run_dir / "bench.json").read_text())["accuracy"] == 0.87
    # the start launch is scored on the tree the session began on, and every question unless a limit is given
    first = reading.accuracy_reading(session_dir, launch="start")
    assert first.of["tree"] == _git(served, "rev-list", "--max-parents=0", "HEAD") and first.of["limit"] is None
    assert seen[-1][1]["eval"]["limit"] is None and first.accuracy == 0.88
    assert "whole number of 1 or more" in reading.accuracy_reading(session_dir, limit=0).refused[0]


def test_an_accuracy_round_serves_the_launch_with_its_real_acceptance(session_dir, evals):
    """A launch that simulates the acceptance of a draft, in the base's golden layer: the round leaves that layer
    out, keeps the draft, and takes the simulation out."""
    seen, _, _ = evals
    golden = ["--speculative-config.method", "ngram", "--speculative-config.rejection_sample_method", "synthetic",
              "--speculative-config.synthetic_acceptance_length", "3"]  # fmt: skip
    path = session_dir / "base_launch.json"
    base = json.loads(path.read_text())
    base["golden_al"] = {"args": golden, "env": {"SGLANG_SIMULATE_ACC_LEN": "3"}}
    path.write_text(json.dumps(base))
    started = json.loads((session_dir / "engine_config.json").read_text())
    started["server_flags"] = f"{started['server_flags']} {' '.join(golden)}"
    started["server_env"] = {**started["server_env"], "SGLANG_SIMULATE_ACC_LEN": "3"}
    (session_dir / "engine_config.json").write_text(json.dumps(started))
    kept = {"server_flags": f"{started['server_flags']} --kv-cache-dtype fp8", "server_env": started["server_env"]}
    (session_dir / "engine" / "workspace_config.json").write_text(json.dumps({"workspace_config": kept}))

    assert reading.accuracy_reading(session_dir).measured
    server = seen[-1][1]["server"]
    assert server["golden"] == "exclude"
    words = [*server["user"]["args"]["add"], *server["candidate"]["args"]["add"]]
    # the draft stays, as the launch names it; the simulation is in neither layer
    assert (
        "--speculative-config.method" in server["user"]["args"]["add"]
        and "--max-num-seqs" in server["user"]["args"]["add"]
    )
    assert "synthetic" not in words and "--speculative-config.synthetic_acceptance_length" not in words
    assert server["candidate"]["args"] == {"add": ["--kv-cache-dtype", "fp8"], "remove": []}
    envs = {**server["user"]["env"]["set"], **server["candidate"]["env"]["set"]}
    assert not any(name.startswith("SGLANG_SIMULATE_ACC_") for name in envs)
    # a measured reading of the same session is the launch as it is, simulation and all
    assert reading.layers(reading.records(session_dir), "kept", {})[0]["args"]["add"] == ["--max-num-seqs", "256"]


def test_the_suite_s_own_contract_takes_an_accuracy_round_s_config(session_dir, evals):
    pytest.importorskip("yaml", reason="inference_suite needs PyYAML")
    from inference_suite.contracts import SuiteConfig

    path = session_dir / "base_launch.json"
    base = json.loads(path.read_text())
    base["golden_al"] = {"args": ["--speculative-config.method", "ngram"], "env": {}}
    path.write_text(json.dumps(base))
    reading.accuracy_reading(session_dir, limit=100)
    parsed = SuiteConfig.from_document(evals[0][-1][1]).to_document()
    assert (
        parsed["workload"] == {"kind": "none"} and parsed["eval"]["enabled"] is True and parsed["eval"]["limit"] == 100
    )
    assert parsed["eval"]["task"] == "gsm8k" and parsed["server"]["golden"] == "exclude"


@pytest.mark.parametrize("report,code,words", [
    (None, 3, "the round left no report (inference_suite exited 3)"),
    ({"run_status": "failed", "failed_step": "eval_failed", "failure_detail": "lm_eval_http_400"}, 1, "eval_failed: lm_eval_http_400"),
    (_report(0.9, tripped=True), 0, "its truncation probe tripped"),
    ({"run_status": "completed", "eval": {"scores": {"bleu": 0.3}}}, 0, "holds no score of the eval"),
    ({"run_status": "completed"}, 0, "holds no score of the eval"),
])  # fmt: skip
def test_a_round_that_scored_nothing_says_why_and_gives_no_score(report, code, words):
    got = reading.accuracy_result(report, code)
    assert got["status"].startswith("failed: ") and words in got["status"] and "accuracy" not in got


def test_a_score_is_taken_under_the_first_of_the_names_1_x_reads():
    got = reading.accuracy_result(_report(0.91), 0)
    assert (got["status"], got["accuracy"], got["metric"], got["task"], got["definition_digest"]) == (
        "ok", 0.91, "exact_match,strict-match", "gsm8k", DIGEST,
    )  # fmt: skip
    only = {"run_status": "completed", "eval": {"scores": {"acc,none": 0.4, "exact_match,none": 0.6}}}
    assert reading.accuracy_result(only, 0)["metric"] == "exact_match,none"


# -- the check, and its verdict ----------------------------------------------------------------------------------------


def test_the_verdict_is_1_x_s_rule():
    assert accuracy.verdict(0.88, 0.87) is True and accuracy.verdict(0.88, 0.83) is True  # a drop of 0.05 passes
    assert accuracy.verdict(0.88, 0.82) is False and accuracy.verdict(0.80, 0.95) is True
    assert accuracy.verdict(0.0, 0.5) is True  # a baseline that scored nothing gates nothing
    assert accuracy.verdict(None, 0.9) is None and accuracy.verdict(0.9, None) is None


def test_a_check_scores_the_launch_the_campaign_began_with_then_the_one_it_kept_and_passes(session_dir, served, evals):
    seen, _, _ = evals
    head, first = _git(served, "rev-parse", "HEAD"), _git(served, "rev-list", "--max-parents=0", "HEAD")
    got = api.accuracy(session_dir, limit=200)
    assert (got.exit_code, got.status, got.passed) == (0, "passed", True)
    assert [arm for arm, _ in seen] == ["baseline", "optimized"]
    held = _held(session_dir)
    assert held == got.document and got.report == session_dir / "reports" / "accuracy.json"
    assert (held["schema"], held["task"], held["metric"], held["limit"], held["tolerance"]) == (
        "hyperloom.accuracy/1", "gsm8k", "exact_match,strict-match", 200, 0.05,
    )  # fmt: skip
    assert held["drop"] == pytest.approx(0.01) and held["reason"] == "" and held["skip_reason"] is None
    base, kept = held["baseline"], held["optimized"]
    assert (base["launch"], base["tree"], base["status"], base["accuracy"]) == ("start", first, "ok", 0.88)
    assert (kept["launch"], kept["tree"], kept["status"], kept["accuracy"]) == ("kept", head, "ok", 0.87)
    assert base["definition_digest"] == DIGEST and "-start-accuracy-" in base["run_dir"]
    assert _git(served, "rev-parse", "HEAD") == head  # the tree is put back


def test_a_score_that_dropped_past_the_tolerance_is_a_verdict_and_not_a_failure_of_the_check(session_dir, evals):
    _, scores, _ = evals
    scores["optimized"] = 0.70
    got = api.accuracy(session_dir)
    assert (got.exit_code, got.status, got.passed) == (0, "dropped", False) and got.document["drop"] == pytest.approx(
        0.18
    )


def test_a_round_that_did_not_score_leaves_no_verdict_and_the_next_check_runs_it_alone(session_dir, evals):
    seen, _, fails = evals
    fails.add("optimized")
    got = api.accuracy(session_dir)
    assert (got.exit_code, got.status, got.passed) == (1, "not_scored", None)
    assert "the optimized round: failed: the round left no report" in got.document["reason"]
    assert got.document["baseline"]["accuracy"] == 0.88 and got.document["optimized"]["accuracy"] is None

    fails.clear()
    again = api.accuracy(session_dir)
    assert again.status == "passed" and [arm for arm, _ in seen] == ["baseline", "optimized", "optimized"]
    # a check that is settled runs nothing again; another limit is another check
    assert api.accuracy(session_dir).status == "passed" and len(seen) == 3
    assert api.accuracy(session_dir, limit=50).status == "passed" and len(seen) == 5


def test_a_round_whose_server_died_is_one_line_in_the_report(session_dir):
    """A round that failed may carry a server's traceback after its cause: the report keeps the first line."""
    died = "failed: the round ended 'failed' (exit 1): server_died: EngineCore encountered a fatal error.\n^^^^\n  File x.py"

    def read(session, *, launch, limit, environ):
        if launch == "start":
            return Reading(
                exit_code=1, run_dir=session / "readings" / launch, of={"tree": "t"}, figures={"status": died}
            )
        figures = {"status": "ok", "accuracy": 0.94, "metric": "exact_match,strict-match", "definition_digest": DIGEST}
        return Reading(exit_code=0, run_dir=session / "readings" / launch, of={"tree": "t"}, figures=figures)

    got = accuracy.accuracy(session_dir, read=read)
    assert (got.exit_code, got.status) == (1, "not_scored") and got.document["optimized"]["accuracy"] == 0.94
    assert got.document["baseline"]["status"] == died.splitlines()[0]
    assert got.document["reason"] == f"the baseline round: {died.splitlines()[0]}"
    assert reading.brief("x" * 400) == "x" * 299 + "…" and reading.brief(None) == "" and reading.brief("  a\nb") == "a"


def test_scores_of_evals_that_were_not_defined_alike_do_not_compare(session_dir):
    def read(session, *, launch, limit, environ):
        digest = DIGEST if launch == "start" else "sha256:" + "b" * 64
        figures = {"status": "ok", "accuracy": 0.9, "metric": "exact_match,strict-match", "definition_digest": digest}
        return Reading(exit_code=0, run_dir=session / "readings" / launch, of={"tree": "t"}, figures=figures)

    got = accuracy.accuracy(session_dir, read=read)
    assert (got.exit_code, got.status, got.passed) == (1, "not_scored", None)
    assert "were not defined alike" in got.document["reason"]


def test_a_campaign_that_kept_nothing_has_the_launch_it_began_with_scored_and_no_verdict(session_dir, served, evals):
    seen, _, fails = evals
    (session_dir / "engine" / "workspace_config.json").unlink()
    _git(served, "reset", "-q", "--hard", "HEAD~1")
    got = api.accuracy(session_dir)
    assert (got.exit_code, got.status, got.passed) == (0, "skipped", None)
    assert got.document["skip_reason"] == "no_optimization" and [arm for arm, _ in seen] == ["baseline"]
    assert got.document["baseline"]["accuracy"] == 0.88 and got.document["optimized"]["status"] == "skipped"
    assert api.accuracy(session_dir).status == "skipped" and len(seen) == 1  # scored once
    # a baseline that does not score is no settled check
    fails.add("baseline")
    again = api.accuracy(session_dir, limit=10)
    assert (again.exit_code, again.status) == (1, "not_scored") and "the baseline round" in again.document["reason"]


def test_a_kept_tree_that_is_not_here_is_not_scored(session_dir, served, evals):
    (session_dir / "engine" / "kept.json").write_text(json.dumps({"workspace": _git(served, "rev-parse", "HEAD")}))
    (served / "__init__.py").write_text("# another campaign's change\n")
    _git(served, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "another campaign")
    got = api.accuracy(session_dir)
    assert (got.exit_code, got.status) == (0, "skipped") and got.document["skip_reason"] == "kept_tree_not_here"
    assert "another campaign has run on it since" in got.document["reason"] and evals[0] == []


def test_a_check_cut_at_the_job_s_hand_off_time_is_handed_over_and_carried_on(session_dir, evals, monkeypatch):
    seen, _, _ = evals
    clock = [1_000_000.0]
    monkeypatch.setattr(accuracy.time, "time", lambda: clock[0])
    real = bench.run_round

    def run_round(config, run_dir, log, environ):
        clock[0] += 600.0  # a round takes ten minutes
        return real(config, run_dir, log, environ)

    monkeypatch.setattr(bench, "run_round", run_round)
    monkeypatch.setenv("HYPERLOOM_JOB_UNTIL", str(int(clock[0] + 900)))  # room for one round, not for the second
    got = api.accuracy(session_dir)
    assert (got.exit_code, got.status) == (75, "cancelled") and got.document["reason"] == "the job's hand-off time"
    assert [arm for arm, _ in seen] == ["baseline"] and got.document["optimized"]["status"] == "pending"
    monkeypatch.delenv("HYPERLOOM_JOB_UNTIL")
    assert api.accuracy(session_dir).status == "passed" and [arm for arm, _ in seen] == ["baseline", "optimized"]


# -- the check's steps, each a call of its own ---------------------------------------------------------------------------


def _step(session_dir, step, **named):
    """One step, as a job of its own would run it."""
    return accuracy.step(session_dir, step, **named)


def test_a_check_s_steps_run_a_call_at_a_time_leave_what_one_call_of_the_check_leaves(session_dir, evals):
    seen, _, _ = evals
    assert accuracy.steps(session_dir, 200) == [("begin",), ("round", "baseline"), ("round", "optimized"), ("end",)]
    whole = api.accuracy(session_dir, limit=200)
    (session_dir / "reports" / "accuracy.json").unlink()
    del seen[:]
    for step in accuracy.steps(session_dir, 200):
        got = _step(session_dir, step, **({"limit": 200} if step == ("begin",) else {}))
        assert got.exit_code == 0, (step, got.refused)
        assert got.status == ("passed" if step == ("end",) else "in_progress")
    assert [arm for arm, _ in seen] == ["baseline", "optimized"] and got.passed is True

    def same(document):  # without each round's folder and how long it took
        sides = {arm: {**document[arm], "run_dir": None, "seconds": None} for arm in ("baseline", "optimized")}
        return {**document, **sides}

    assert same(got.document) == same(whole.document) and _held(session_dir) == got.document
    # each side says how long its round took
    assert isinstance(got.document["baseline"]["seconds"], float)


def test_a_step_before_the_first_one_and_a_round_of_no_arm_are_refused(session_dir, evals):
    got = _step(session_dir, ("round", "baseline"))
    assert got.exit_code == 2 and "is not begun" in got.refused[0]
    assert _step(session_dir, ("end",)).exit_code == 2
    assert _step(session_dir, ("begin",), limit=10).status == "in_progress"
    got = _step(session_dir, ("round", "best"))
    assert got.exit_code == 2 and "arms are baseline and optimized" in got.refused[0]
    assert _step(session_dir, ("middle",)).exit_code == 2 and evals[0] == []
    with pytest.raises(accuracy.Refused, match="whole number of 1 or more"):
        accuracy.steps(session_dir, 0)


def test_a_round_the_report_holds_is_not_run_again_and_a_round_told_to_stop_cuts_the_check(session_dir, evals):
    seen, _, _ = evals
    _step(session_dir, ("begin",))
    assert _step(session_dir, ("round", "baseline")).exit_code == 0 and len(seen) == 1
    assert _step(session_dir, ("round", "baseline")).exit_code == 0 and len(seen) == 1
    got = accuracy.arm_round(session_dir, "optimized", cancelled=lambda: "SIGTERM")
    assert (got.exit_code, got.status, got.document["reason"]) == (1, "cancelled", "SIGTERM") and len(seen) == 1
    assert got.unread  # the round is still to be run
    # carried on by the same step again, and settled by the last
    assert _step(session_dir, ("round", "optimized")).status == "in_progress" and len(seen) == 2
    assert _step(session_dir, ("end",)).status == "passed"


def test_a_round_that_a_stop_cut_leaves_its_arm_pending_for_the_same_step_again(session_dir, evals):
    """A signal goes to the step's whole process group and stops the round in flight: the arm is not scored, and
    it is no round that failed."""
    seen, _, fails = evals
    _step(session_dir, ("begin",))
    fails.add("baseline")  # the round leaves no report: it was stopped
    asked = []

    def cancelled():  # nothing before the round, the signal's name after it
        asked.append(len(asked))
        return "SIGTERM" if len(asked) > 1 else ""

    got = accuracy.arm_round(session_dir, "baseline", cancelled=cancelled)
    assert (got.exit_code, got.status, got.unread) == (1, "cancelled", True) and len(seen) == 1
    assert got.document["baseline"]["status"] == "pending" and got.document["baseline"]["seconds"] is None
    fails.clear()
    assert _step(session_dir, ("round", "baseline")).document["baseline"]["status"] == "ok"
    assert _step(session_dir, ("round", "optimized")).exit_code == 0 and _step(session_dir, ("end",)).passed is True


def test_a_second_round_is_taken_to_last_as_the_first_did_when_the_hand_off_time_is_near(
    session_dir, evals, monkeypatch
):
    """Each round is a job of its own: how long the first took is in the report, for the second to read."""
    seen, _, _ = evals
    clock = [1_000_000.0]
    monkeypatch.setattr(accuracy.time, "time", lambda: clock[0])
    real = bench.run_round

    def run_round(config, run_dir, log, environ):
        clock[0] += 600.0  # a round takes ten minutes
        return real(config, run_dir, log, environ)

    monkeypatch.setattr(bench, "run_round", run_round)
    monkeypatch.setenv("HYPERLOOM_JOB_UNTIL", str(int(clock[0] + 900)))  # room for one round, not for the second
    _step(session_dir, ("begin",))
    first = _step(session_dir, ("round", "baseline"))
    assert first.exit_code == 0 and first.document["baseline"]["seconds"] == 600.0
    got = _step(session_dir, ("round", "optimized"))
    assert (got.exit_code, got.status, got.document["reason"]) == (75, "cancelled", "the job's hand-off time")
    assert len(seen) == 1 and got.document["optimized"]["status"] == "pending"
    monkeypatch.delenv("HYPERLOOM_JOB_UNTIL")
    assert _step(session_dir, ("round", "optimized")).exit_code == 0 and _step(session_dir, ("end",)).passed is True


def test_the_steps_of_a_check_of_a_campaign_that_kept_nothing_score_its_baseline_alone(session_dir, served, evals):
    seen, _, _ = evals
    (session_dir / "engine" / "workspace_config.json").unlink()
    _git(served, "reset", "-q", "--hard", "HEAD~1")
    for step in accuracy.steps(session_dir):
        got = _step(session_dir, step)
        assert got.exit_code == 0, (step, got.refused)
    assert (got.status, got.passed, got.document["skip_reason"]) == ("skipped", None, "no_optimization")
    assert [arm for arm, _ in seen] == ["baseline"] and got.document["baseline"]["accuracy"] == 0.88


def test_a_check_and_a_sweep_do_not_read_one_session_at_once(session_dir, evals):
    reports = session_dir / "reports"
    reports.mkdir(exist_ok=True)
    with open(reports / "conc_sweep.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        got = api.accuracy(session_dir)
    assert got.exit_code == 3 and "a sweep or another check holds" in got.refused[0] and evals[0] == []


def test_what_cannot_be_checked_is_refused_with_its_line(tmp_path, session_dir, evals):
    got = api.accuracy(tmp_path / "nothing")
    assert got.exit_code == 2 and got.report is None and "no Hyperloom 2.0 session" in got.refused[0]
    assert "whole number of 1 or more" in api.accuracy(session_dir, limit=-3).refused[0]
    engine_session, now = session_dir / "engine", time.time()
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 600))
    (engine_session / "launcher").mkdir(parents=True, exist_ok=True)
    (engine_session / "launcher" / "launcher.json").write_text(
        json.dumps({"launches": [{"n": 1, "started": stamp, "ended": None}]})
    )
    (engine_session / "heartbeat.json").write_text(json.dumps({"epoch": now - 30}))
    got = api.accuracy(session_dir)
    assert got.exit_code == 2 and "still runs" in got.refused[0] and evals[0] == []


def test_the_command_takes_a_session_and_a_limit_and_ends_with_the_check_s_code(session_dir, evals, capsys):
    assert accuracy.main([str(session_dir), "--limit", "100"]) == 0
    out = capsys.readouterr().out
    assert (
        "[hyperloom] accuracy: passed: 0.88 to 0.87, a drop of 0.01" in out and evals[0][0][1]["eval"]["limit"] == 100
    )


def test_an_agentx_campaign_that_finished_is_scored_by_the_real_check_and_its_reports_say_so(
    tmp_path, served, environ, suite, evals, monkeypatch
):
    """``hyperloom optimize`` on an AgentX workload, and the real check under it: the campaign keeps a flag, the
    check scores the launch it began with and the one it kept, and the reports carry the scores and the verdict."""
    pytest.importorskip("yaml", reason="a benchmark config is YAML")
    seen, _, _ = evals
    monkeypatch.setattr(after, "SPAWN", fixed.inline)  # the check runs here, where the stand-in rounds are
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    monkeypatch.delenv(bench.ENV_BENCH)
    monkeypatch.setenv("STAND_IN_KEPT", "--kv-cache-dtype fp8")  # the campaign keeps a flag
    given = tmp_path / "benchmark.yaml"
    given.write_text(json.dumps({"benchmark": {  # JSON is YAML
        "framework": "vllm", "model": "org/my-model", "precision": "fp8", "docker_image": "registry/serving:1",
        "agentx": {"enabled": True, "mode": "canonical"},
        "envs": {"TP": 2, "CONC": 8, "MODEL_PATH": "/models/my-model"},
    }}))  # fmt: skip
    session_dir = tmp_path / "workspace" / "one"
    argv = [
        "--benchmark-config",
        str(given),
        "--framework-path",
        str(served),
        "--max-hours",
        "12",
        "--session-dir",
        str(session_dir),
    ]
    assert optimize.main(argv) == 0
    assert [arm for arm, _ in seen] == ["baseline", "optimized"]
    # each round is the eval alone, of the AgentX launch, with no replay
    assert all(config["workload"] == {"kind": "none"} and "agentx" not in config for _, config in seen)
    held = _held(session_dir)
    assert (held["status"], held["passed"], held["limit"]) == ("passed", True, None)
    assert json.loads((session_dir / "manifest.json").read_text())["agentx_accuracy"]["asked"] is True
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert final["accuracy_check"]["status"] == "passed" and final["accuracy_check"]["passed"] is True
    assert (
        final["accuracy_check"]["report_path"] == "reports/accuracy.json"
        and final["accuracy_check"]["tolerance"] == 0.05
    )
    # the stand-in engine keeps a launch and records no kept change, so the reports take the baseline for both
    # ends; the check's own two scores are in the report's words
    assert final["baseline_accuracy"] == 0.88
    report = (session_dir / "reports" / "final.md").read_text()
    assert "The accuracy check passed" in report and "0.88" in report and "0.87" in report
    # a resume starts the engine again and is followed by the check again, which runs no round it has a score of
    assert optimize.main(["--resume-from", str(session_dir)]) == 0 and len(seen) == 2
    assert _held(session_dir)["status"] == "passed"
