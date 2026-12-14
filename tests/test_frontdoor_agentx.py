# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An AgentX campaign: the benchmark config that asks for one, the round that measures it, what the engine is told
to grade by, and a run with a stand-in engine. No test here replays a trace: the figures are invented."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from frontdoor_run import the_engine
from hyperloom.frontdoor import (
    Refused,
    agentx,
    api,
    bench,
    config,
    deliver,
    engine,
    flags,
    launch,
    optimize,
    session,
    tree,
)
from hyperloom.frontdoor.card import Card

pytest.importorskip("yaml", reason="a benchmark config is YAML")

CARD = Card(label="testcard", gfx="gfx950", memory_mib=1000, count=8)


def _benchmark(**changes) -> dict:
    held = {
        "framework": "vllm", "model": "org/my-model", "precision": "fp8", "docker_image": "registry/serving:1",
        "agentx": {"enabled": True, "mode": "canonical"},
        "envs": {"TP": 2, "CONC": 8, "MODEL_PATH": "/models/my-model"},
    }  # fmt: skip
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(held.get(key), dict):
            held[key] = {**held[key], **value}
        elif value is None:
            held.pop(key, None)
        else:
            held[key] = value
    return held


def _file(tmp_path, **changes) -> str:
    path = tmp_path / "benchmark.yaml"
    path.write_text(json.dumps({"benchmark": _benchmark(**changes)}))  # JSON is YAML
    return str(path)


def _campaign(tmp_path, *argv, **changes):
    given = ["--benchmark-config", _file(tmp_path, **changes), "--gpu-type", "testcard", *argv]
    return flags.campaign(flags.parse(given, {}), {})


def _report(**changes) -> dict:
    held = {
        "counts": {"records_total": 110, "successful": 100, "error_dropped": 2, "warmup_dropped": 8, "dropped_total": 10,
                   "error_osl_exported": 0, "context_overflow": 0, "input_tokens": 9000000, "output_tokens": 400000},
        "stopped_by_threshold": False, "fast_mode": False,
        "throughput": {"request_throughput": 0.5, "output_tokens_per_second": 400.0, "input_tokens_per_second": 9000.0,
                       "total_tokens_per_second": 9400.0, "duration_seconds": 3600.0},
        "latency_seconds": {"ttft_mean": 2.0, "ttft_p50": 1.5, "ttft_p90": 4.0, "ttft_p99": 9.0, "tpot_mean": 0.025,
                            "tpot_p50": 0.02, "tpot_p90": 0.04, "tpot_p99": 0.08, "e2el_mean": 30.0, "e2el_p50": 20.0,
                            "e2el_p90": 70.0, "e2el_p99": 150.0},
        "e2e_norm_intvty": {"p50": 30.0, "p90": 12.0},
        "dataset_cache_hit": True,
    }  # fmt: skip
    for key, value in changes.items():
        held[key] = {**held[key], **value} if isinstance(value, dict) else value
    return {"schema": "inference-suite-report/4", "run_status": "completed", "failed_step": None, "agentx": held}


# -- the benchmark config ----------------------------------------------------------------------------------------------


def test_the_file_gives_the_campaign_its_framework_model_sizes_and_concurrency(tmp_path):
    campaign = _campaign(tmp_path, "--max-hours", "12")
    assert (campaign.workload, campaign.framework, campaign.tp, campaign.conc) == ("agentx", "vllm", 2, 8)
    assert (campaign.model, campaign.model_id, campaign.model_name) == ("/models/my-model", "org/my-model", "my-model")
    assert (campaign.duration_sec, campaign.dataset, campaign.max_hours) == (3600, "", 12.0)
    assert campaign.document(2)["workload"] == "agentx"
    # Without a path of its own the model is served by the name the file gives.
    assert _campaign(tmp_path, envs={"MODEL_PATH": ""}).model == "org/my-model"
    named = _campaign(tmp_path, envs={"DURATION": "600", "WEKA_LOADER_OVERRIDE": "my-corpus", "EP_SIZE": 2})
    assert (named.duration_sec, named.dataset) == (600, "my-corpus")
    assert agentx.recorded(agentx.bound(_benchmark(envs={"EP_SIZE": 2}))) == {
        "precision": "fp8", "ep": 2, "docker_image": "registry/serving:1",
    }  # fmt: skip


def test_the_command_line_may_say_the_same_as_the_file(tmp_path):
    same = _campaign(
        tmp_path, "--framework", "vllm", "--tp", "2", "--conc", "8", "-m", "org/my-model", "--precision", "FP8"
    )
    assert same == _campaign(tmp_path)


def test_a_file_that_cannot_be_read_is_refused(tmp_path):
    with pytest.raises(Refused, match="is not a file"):
        flags.campaign(flags.parse(["--benchmark-config", str(tmp_path / "none.yaml")], {}), {})
    for text, said in ((": : :\n\t- x", "is not YAML"), ("framework: vllm\n", "has no `benchmark:` mapping")):
        path = tmp_path / "bad.yaml"
        path.write_text(text)
        with pytest.raises(Refused, match=said):
            flags.campaign(flags.parse(["--benchmark-config", str(path)], {}), {})


def test_a_file_2_0_cannot_run_is_refused_with_every_reason(tmp_path):
    with pytest.raises(Refused) as refused:
        _campaign(
            tmp_path, framework="atom", precision=None, envs={"TP": 0, "CONC": None, "AIPERF_X": "1"},
            agentx={"mode": "quick", "launch_overrides": {"args": ["--x"]}, "failed_request_threshold": 0.5},
            speculative_draft_limits=[1, 2], profiler={"torch": {"enabled": True}},
        )  # fmt: skip
    said = "\n".join(refused.value.lines)
    for part in (
        "`precision` is required", "framework is atom", "envs.TP is 0", "envs.CONC is required", "envs.AIPERF_X is refused",
        "agentx.mode is 'quick'", "agentx.launch_overrides is refused", "failed_request_threshold is not 0.1",
        "`speculative_draft_limits` is refused", "`profiler` is refused",
    ):  # fmt: skip
        assert part in said, part
    assert len(refused.value.lines) == 10
    with pytest.raises(Refused, match="does not turn `agentx` on"):
        _campaign(tmp_path, agentx=False)
    # A profiler section that turns nothing on is what 1.x's own files carry, and is taken.
    assert _campaign(tmp_path, profiler={"torch": {"enabled": False}}).workload == "agentx"


def test_the_command_line_may_not_say_otherwise(tmp_path):
    with pytest.raises(Refused) as refused:
        _campaign(
            tmp_path, "--framework", "sglang", "--tp", "4", "--conc", "16", "-m", "/models/other", "--isl", "512",
            "--max-model-len", "9000", "--precision", "bf16", "--ep", "2", "--target-tput", "900",
            "--extra-env", "AIPERF_EXPERIMENTAL_FAST=1", "--extra-env", "ISL=1", "--extra-env", "MY_OWN=1",
            envs={"EP_SIZE": 1},
        )  # fmt: skip
    said = refused.value.lines
    assert [line.split(" ", 1)[0] for line in said] == [
        "--framework", "--tp", "--conc", "--model", "--isl", "--max-model-len", "--extra-env", "--extra-env",
        "--precision", "--ep", "--target-tput",
    ]  # fmt: skip
    assert "MY_OWN" not in "\n".join(said)


# -- the base launch ---------------------------------------------------------------------------------------------------


def test_the_base_launch_is_asked_for_an_agentx_workload(suite, tmp_path):
    campaign = _campaign(tmp_path)
    base = launch.resolve(campaign, {}, recorded={"ep": 2}, card=CARD)
    (asked,) = suite.queries
    assert (asked["workload"], asked["model_id"], asked["isl"], asked["osl"]) == ("agentx", "org/my-model", None, None)
    assert (asked["concurrencies"], asked["tp"], asked["ep"], asked["board"]) == ([8], 2, 2, "testcard")
    assert base.tp == 2 and base.document["client"]["env"] == {"WEKA_LOADER_OVERRIDE": "the-recipe-s-corpus"}


def test_a_base_launch_of_another_workload_is_refused(tmp_path):
    record = tmp_path / "frozen.json"
    frozen = {
        "schema": launch.SCHEMA,
        "framework": "vllm",
        "args": ["--max-num-seqs", "64"],
        "query": {"workload": "fixed"},
    }
    record.write_text(json.dumps(frozen))
    with pytest.raises(Refused, match="is for a fixed workload, and this run's is agentx"):
        launch.resolve(_campaign(tmp_path, "--reference-script", str(record)), {}, card=CARD)
    record.write_text(json.dumps({**frozen, "query": {"workload": "agentx"}}))
    assert launch.resolve(_campaign(tmp_path, "--reference-script", str(record)), {}, card=CARD).tp == 2
    with pytest.raises(Refused, match="is for a agentx workload, and this run's is fixed"):
        fixed = flags.campaign(
            flags.parse(["-m", "/m", "--gpu-type", "x", "--framework", "vllm", "--reference-script", str(record)], {}),
            {},
        )
        launch.resolve(fixed, {}, card=CARD)


# -- the round ---------------------------------------------------------------------------------------------------------


def _round(suite, tmp_path, **changes):
    campaign = _campaign(tmp_path, **changes)
    base = launch.resolve(campaign, {}, card=CARD)
    return campaign, base, bench.round_config(
        campaign, base, session_dir=tmp_path / "s", cache=tmp_path / "tools", manifest_sha256="ab" * 32,
        digest="sha256:" + "cd" * 32, port=8888,
    )  # fmt: skip


def test_the_round_is_a_replay_of_the_recipe_s_corpus_against_an_external_server(suite, tmp_path):
    suite.state["client_env"] = {"WEKA_LOADER_OVERRIDE": "the-recipe-s-corpus", "AIPERF_SERVICE_X": "9", "OTHER": "1"}
    _, _, made = _round(suite, tmp_path)
    assert made["workload"] == {"kind": "agentx"} and "fixed" not in made
    assert made["agentx"] == {
        "concurrency": 8, "dataset": "the-recipe-s-corpus", "duration_sec": 3600, "warmup_requests_per_lane": 11,
        "seed": 0, "warmup_seed": 0, "failed_request_threshold": 0.1,
        "client_env": {"AIPERF_SERVICE_X": "9", "AIPERF_EXPERIMENTAL_FAST": "0"},
    }  # fmt: skip
    assert made["lifecycle"] == {"mode": "external", "pid_dir": None} and made["server"]["gpus"] == [0, 1]
    assert made["server"]["model_path"] == "/models/my-model" and made["deadlines"]["round_sec"] == 7800
    assert made["eval"]["enabled"] is False


def test_the_file_s_corpus_and_window_win_and_no_corpus_is_refused(suite, tmp_path):
    _, _, made = _round(suite, tmp_path, envs={"WEKA_LOADER_OVERRIDE": "my-corpus", "DURATION": 600})
    assert (made["agentx"]["dataset"], made["agentx"]["duration_sec"]) == ("my-corpus", 600)
    assert made["deadlines"]["round_sec"] == 1800 + (11 * 8 + 1) * 20 + 600 + 340
    suite.state["client_env"] = {}
    with pytest.raises(Refused, match="no corpus is named for the AgentX replay"):
        _round(suite, tmp_path)


def test_a_round_may_take_as_long_as_1x_lets_one():
    assert agentx.round_seconds(8, 3600) == 7800 and agentx.bench_minutes(8, 3600) == 130
    assert agentx.round_seconds(64, 3600) == 1800 + (11 * 64 + 1) * 20 + 3600 + 340 == 19840
    assert agentx.bench_minutes(64, 3600) == 331


def test_the_suite_s_own_contract_takes_the_round_s_config(suite, tmp_path):
    from inference_suite.contracts import SuiteConfig

    _, _, made = _round(suite, tmp_path)
    parsed = SuiteConfig.from_document(made).to_document()
    assert parsed["workload"] == {"kind": "agentx"} and parsed["agentx"]["dataset"] == "the-recipe-s-corpus"
    assert parsed["agentx"]["client_env"] == {"AIPERF_EXPERIMENTAL_FAST": "0"}


def test_a_completed_replay_gives_the_figures_the_engine_grades_by():
    measured = agentx.result(_report(), 0, cards=2)
    assert measured["status"] == "ok" and measured["workload"] == "agentx"
    assert (measured["e2e_norm_intvty_p50"], measured["e2e_norm_intvty_p90"]) == (30.0, 12.0)
    assert (measured["total_token_throughput"], measured["decode_speed_p50"]) == (9400.0, 50.0)
    assert (measured["output_throughput"], measured["output_throughput_total"], measured["num_gpus"]) == (
        200.0,
        400.0,
        2,
    )
    assert measured["request_error_rate"] == pytest.approx(100 * 2 / 102)  # the warmup's drops are not errors
    assert (measured["completed_requests"], measured["failed_requests"]) == (100, 2)
    assert (measured["ttft_p50_ms"], measured["tpot_p50_ms"], measured["e2el_p99_ms"]) == (1500.0, 20.0, 150000.0)
    for key in agentx.READ_KEYS:
        assert isinstance(measured[key], float), key


@pytest.mark.parametrize(
    "report,exit_code,said",
    [
        (None, 1, "left no report (inference_suite exited 1)"),
        ({"run_status": "failed", "failed_step": "client", "failure_detail": "no corpus"}, 1, "client: no corpus"),
        (_report(), 1, "ended 'completed' (exit 1)"),
        (_report(stopped_by_threshold=True), 0, "the replay was cut"),
        (_report(fast_mode=True), 0, "fast mode"),
        (_report(counts={"context_overflow": 3}), 0, "3 requests were longer than the server's context"),
        (_report(counts={"successful": 0}), 0, "no request was answered"),
        (_report(counts={"dropped_total": 40}), 0, "24.2 % of the requests failed, over 10 %"),
        (_report(e2e_norm_intvty={"p50": None}), 0, "lacks a graded figure"),
        (_report(latency_seconds={"tpot_p50": None}), 0, "lacks a graded figure"),
    ],
)
def test_a_replay_that_is_no_measurement_gives_no_figure_and_says_why(report, exit_code, said):
    measured = agentx.result(report, exit_code, cards=1)
    assert measured["status"].startswith("failed: ") and said in measured["status"]
    assert not set(agentx.READ_KEYS) & set(measured)


def test_the_command_measures_an_agentx_round_and_gives_the_client_the_hub_s_token(tmp_path, monkeypatch):
    path = tmp_path / "suite_round.yaml"
    path.write_text(
        json.dumps({"server": {"port": 1, "gpus": [0, 1], "env": {"inherit": []}}, "workload": {"kind": "agentx"}})
    )
    seen = {}

    def run_round(round_config, run_dir, log, environ):
        seen["inherit"] = json.loads(round_config.read_text())["server"]["env"]["inherit"]
        run_dir.mkdir()
        (run_dir / "report.json").write_text(json.dumps(_report()))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    measured = bench.measure(path, 9001, tmp_path / "out", {"PATH": "x", "HF_TOKEN": "x", "MY_API_KEY": "x"})
    assert measured["status"] == "ok" and measured["e2e_norm_intvty_p50"] == 30.0
    assert seen["inherit"] == ["HF_TOKEN", "PATH"]
    assert json.loads((tmp_path / "out" / "bench.json").read_text()) == measured


# -- what the engine is told -------------------------------------------------------------------------------------------


def _engine_config(suite, tmp_path, engine_root=Path("/engine"), *argv):
    campaign = _campaign(tmp_path, *argv)
    base = launch.resolve(campaign, {}, card=CARD)
    session_dir = tmp_path / "workspace" / "s"
    given = bench.component(session_dir / "suite_round.yaml", campaign)
    return (
        campaign,
        base,
        session_dir,
        config.build(
            campaign,
            base,
            session_dir=session_dir,
            engine_root=engine_root,
            workspace=tmp_path / "tree",
            environ={},
            bench=given,
        ),
    )


def test_the_engine_grades_by_interactivity_and_is_told_how_long_a_bench_may_take(suite, tmp_path):
    _, _, session_dir, made = _engine_config(suite, tmp_path)
    assert made["opt_objective"] == agentx.OBJECTIVE and made["opt_objective"]["metric"] == "e2e_norm_intvty_p50"
    assert made["identity"] == "hyperloom:my-model:vllm:tp2:c8:agentx" and "AgentX trace replay at C8" in made["goal"]
    assert not {"isl", "osl", "num_prompts", "target"} & set(made)
    assert made["server_env"] == {"BASE": "1", "NUM_GPUS": "2"} and made["concurrency"] == 8
    assert made["correctness_script"] == str(Path("/engine") / "packs" / "agentx" / "validator" / "correctness.sh")
    assert made["directives"] == list(agentx.DIRECTIVES) and made["bench_timeout"] == 7800
    component = made["component"]
    assert component["phase_minutes"] == {"bench": 130}
    assert component["bench_read"] == {
        "file": "bench.json", "keys": {key: key for key in agentx.READ_KEYS}, "require": {"status": "ok"},
    }  # fmt: skip
    assert component["bench_command"].endswith(
        f"--config {session_dir / 'suite_round.yaml'} --port {{port}} --out {{out}}"
    )
    # A fixed campaign's config says none of it.
    assert "phase_minutes" not in bench.component(session_dir / "suite_round.yaml")


@pytest.mark.skipif(
    the_engine() is None, reason="no engine checkout here (HYPERLOOM_TEST_ENGINE_ROOT, or the submodule)"
)
def test_the_engine_s_own_check_accepts_an_agentx_config(tmp_path, served, environ, suite, monkeypatch):
    """The config of an AgentX campaign is one the engine's ``launch --check`` takes, which needs no GPU."""
    real = the_engine()
    assert real is not None
    monkeypatch.setenv(engine.ENV_ROOT, str(real))
    model = tmp_path / "models" / "my-model"
    model.mkdir(parents=True)
    campaign = _campaign(tmp_path, "--framework-path", str(served), envs={"MODEL_PATH": str(model)})
    base = launch.resolve(campaign, {}, card=CARD)
    tree.make_repository(served, dict(os.environ))
    session_dir = tmp_path / "workspace" / "s"
    session.create(session_dir, base)
    path = config.write(
        config.build(
            campaign,
            base,
            session_dir=session_dir,
            engine_root=real,
            workspace=served,
            environ={},
            bench=bench.component(session_dir / "suite_round.yaml", campaign),
        ),  # fmt: skip
        session_dir,
    )
    done = subprocess.run(
        engine.command(path, check=True),
        env=engine.environment(real, dict(os.environ)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


# -- a run -------------------------------------------------------------------------------------------------------------


def _staged(tmp_path, monkeypatch):
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    monkeypatch.delenv(bench.ENV_BENCH)


def test_a_run_on_a_benchmark_config_is_an_agentx_campaign(tmp_path, served, environ, suite, monkeypatch, capfd):
    _staged(tmp_path, monkeypatch)
    session_dir = tmp_path / "workspace" / "one"
    given = _file(tmp_path)
    argv = ["--benchmark-config", given, "--framework-path", str(served), "--max-hours", "12", "--session-dir", str(session_dir),
            "--no-agentx-accuracy"]  # fmt: skip
    assert optimize.main(argv) == 0
    out = capfd.readouterr().out
    assert "AgentX: one measurement may take up to 130 minutes; this campaign has 12 hours" in out
    assert "AgentX: --no-agentx-accuracy: nothing scores the launch the campaign keeps" in out
    assert json.loads((session_dir / "manifest.json").read_text())["agentx_accuracy"] == {"asked": False}

    assert (session_dir / "benchmark.yaml").read_bytes() == Path(given).read_bytes()
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["workload"] == "agentx" and manifest["campaign"]["workload"] == "agentx"
    assert manifest["campaign"]["benchmark_config"] == given and manifest["bench"]["by"] == "inference_suite"
    # What the file says of the launch's identity is recorded as a flag would have been.
    assert manifest["recorded"]["precision"] == "fp8" and manifest["recorded"]["docker_image"] == "registry/serving:1"
    assert suite.queries[0]["workload"] == "agentx"
    assert json.loads((session_dir / "suite_round.yaml").read_text())["agentx"]["dataset"] == "the-recipe-s-corpus"
    seen = json.loads((session_dir / "engine" / "seen-1.json").read_text())["config"]
    assert seen["opt_objective"]["metric"] == "e2e_norm_intvty_p50" and seen["component"]["phase_minutes"] == {
        "bench": 130
    }
    assert seen["time_budget_minutes"] == 720

    # The same file resumes it.
    assert optimize.main(["--resume-from", str(session_dir), "--benchmark-config", given]) == 0


def _run(tmp_path, served, *more) -> tuple[int, Path]:
    session_dir = tmp_path / "workspace" / "one"
    argv = [
        "--benchmark-config",
        _file(tmp_path),
        "--framework-path",
        str(served),
        "--max-hours",
        "12",
        "--session-dir",
        str(session_dir),
    ]
    return optimize.main([*argv, *more]), session_dir


def test_a_finished_agentx_campaign_is_scored_and_its_reports_say_so(
    tmp_path, served, environ, suite, scored, monkeypatch, capfd
):
    """The accuracy check follows an AgentX campaign that finished, as 1.x's round is part of one."""
    _staged(tmp_path, monkeypatch)
    monkeypatch.setenv("STAND_IN_KEPT", "--kept-flag 1")
    code, session_dir = _run(tmp_path, served)
    assert code == 0 and scored.calls == [session_dir]
    out = capfd.readouterr().out
    assert "when the campaign has finished, the launch it kept is scored against the one it began with" in out
    assert "the campaign has finished: scoring the launch it kept" in out and "the accuracy check ended: passed" in out
    assert json.loads((session_dir / "manifest.json").read_text())["agentx_accuracy"] == {
        "asked": True,
        "state": "ended",
    }
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert final["accuracy_check"] == {
        "report_path": "reports/accuracy.json", "status": "passed", "passed": True, "task": "gsm8k", "limit": None,
        "tolerance": 0.05, "drop": 0.01, "skip_reason": None,
    }  # fmt: skip
    # The campaign scored nothing of its own: the accuracy at both ends is the check's.
    assert final["baseline_accuracy"] == 0.91 and final["current_best"]["accuracy"] == 0.9
    report = (session_dir / "reports" / "final.md").read_text()
    assert "The accuracy check passed: the kept launch scores 0.9000 on gsm8k against 0.9100" in report
    breakdown = json.loads((session_dir / "session_breakdown.json").read_text())
    assert breakdown["outcome"]["baseline"]["accuracy"] == 0.91 and "accuracy_check" not in breakdown
    assert breakdown["outcome"]["validation"]["notes"][0].startswith("The accuracy check passed")


def test_a_kept_launch_that_fails_the_accuracy_check_fails_the_command_and_the_reports_say_failed(
    tmp_path, served, environ, suite, scored, monkeypatch, capfd
):
    """Hyperloom 1.x never delivers a launch that lost accuracy. 2.0 scores once, after the campaign, so a drop is
    found when the campaign is over: the command exits 1, and a reader of the reports sees ``failed``."""
    _staged(tmp_path, monkeypatch)
    scored.held.update(status="dropped", optimized=0.8)
    code, session_dir = _run(tmp_path, served, "--conc-sweep-concs", "4")
    assert code == 1
    out = capfd.readouterr().out
    assert "its speed is not a result to use as it stands" in out
    assert "the launch the campaign kept failed the accuracy check: the campaign has no result to deliver" in out
    assert "to carry it on:" not in out  # a resume would not mend it
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert final["status"] == "failed" and final["stop_reason"] == "test"
    breakdown = json.loads((session_dir / "session_breakdown.json").read_text())
    assert breakdown["outcome"]["status"] == "failed" and breakdown["close"]["status"] == "failed"
    assert final["accuracy_check"]["passed"] is False and final["accuracy_check"]["drop"] == 0.11
    report = (session_dir / "reports" / "final.md").read_text()
    assert "**The accuracy check failed:**" in report and "a drop of 0.1100, more than the tolerance of 0.05" in report
    assert "**It has no result to deliver: the launch the campaign kept failed the accuracy check.**" in report
    # The sweep the session asked for ran all the same: its figures are the session's.
    assert json.loads((session_dir / "manifest.json").read_text())["conc_sweep"]["state"] == "ended"


def test_a_campaign_that_did_not_finish_is_not_scored_and_a_resume_may_turn_the_check_off(
    tmp_path, served, environ, suite, scored, monkeypatch
):
    _staged(tmp_path, monkeypatch)
    monkeypatch.setenv("STAND_IN_CODE", "1")
    monkeypatch.setenv("STAND_IN_OUTCOME", "none")
    code, session_dir = _run(tmp_path, served)
    assert code == 1 and scored.calls == []
    monkeypatch.setenv("STAND_IN_CODE", "0")
    monkeypatch.setenv("STAND_IN_OUTCOME", "finished")
    assert optimize.main(["--resume-from", str(session_dir), "--no-agentx-accuracy"]) == 0 and scored.calls == []
    assert json.loads((session_dir / "manifest.json").read_text())["agentx_accuracy"] == {"asked": False}
    # Off stays off: a later resume that says nothing does not turn it on again.
    assert optimize.main(["--resume-from", str(session_dir)]) == 0 and scored.calls == []


def test_a_check_that_is_handed_over_is_carried_on_by_the_next_job_and_the_sweep_follows_it(
    tmp_path, served, environ, suite, scored, monkeypatch, capfd
):
    """Over several jobs: the check first, then the sweep, and the engine is not started again for either."""
    from hyperloom.frontdoor import api, sweep

    _staged(tmp_path, monkeypatch)
    swept = []

    def fake(session_dir, *, concs=(), environ=None, **_):
        swept.append(list(concs))
        return sweep.Sweep(exit_code=0, status="succeeded")

    def one_step(session_dir, concs=()):
        raise Refused("this stand-in is the whole sweep")

    monkeypatch.setattr(sweep, "sweep", fake)
    monkeypatch.setattr(api, "sweep", fake)  # what a flow's job calls
    # The flow lists a sweep as steps of its own, and as one step where it cannot list them: the stand-in is
    # that one step.
    monkeypatch.setattr(api, "sweep_steps", one_step)
    scored.held.update(exit_code=75, status="cancelled")
    code, session_dir = _run(tmp_path, served, "--conc-sweep-concs", "4")
    assert code == 75 and swept == []  # the sweep waits for the check
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["agentx_accuracy"]["state"] == "handed over" and "state" not in manifest["conc_sweep"]
    assert "what follows the campaign is handed over, not ended" in capfd.readouterr().out

    scored.held.update(exit_code=0, status="passed")
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert len(scored.calls) == 2 and swept == [[4]]
    assert not (session_dir / "engine" / "seen-2.json").exists()  # the engine was not started again
    assert (
        "the campaign finished in an earlier job: carrying its accuracy check and its concurrency sweep on"
        in capfd.readouterr().out
    )
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["agentx_accuracy"]["state"] == "ended" and manifest["conc_sweep"]["state"] == "ended"

    # A resume after everything ended starts the engine again, and what followed the campaign follows it again.
    assert optimize.main(["--resume-from", str(session_dir)]) == 0
    assert len(scored.calls) == 3 and swept == [[4], [4]] and (session_dir / "engine" / "seen-2.json").exists()


def test_the_switch_is_refused_for_a_campaign_that_is_not_agentx(tmp_path, served, environ, capfd):
    assert optimize.main(["--model", "/models/my-model", "--framework-path", str(served), "--no-agentx-accuracy"]) == 2
    assert "--no-agentx-accuracy is for an AgentX campaign" in capfd.readouterr().err
    assert not (tmp_path / "workspace").exists()  # refused before anything was made
    assert optimize.main(["--model", "/models/my-model", "--framework-path", str(served)]) == 0
    session_dir = next(path for path in (tmp_path / "workspace" / "my-model").iterdir() if path.is_dir())
    assert json.loads((session_dir / "manifest.json").read_text())["agentx_accuracy"] == {"asked": False}
    assert optimize.main(["--resume-from", str(session_dir), "--no-agentx-accuracy"]) == 2
    assert "--no-agentx-accuracy is for an AgentX campaign" in capfd.readouterr().err


def test_a_reading_of_an_agentx_session_is_a_replay_on_a_server_of_its_own(
    tmp_path, served, environ, suite, scored, monkeypatch
):
    _staged(tmp_path, monkeypatch)
    session_dir = tmp_path / "workspace" / "one"
    argv = [
        "--benchmark-config",
        _file(tmp_path),
        "--framework-path",
        str(served),
        "--max-hours",
        "12",
        "--session-dir",
        str(session_dir),
    ]
    assert optimize.main(argv) == 0
    rounds = []

    def run_round(config, run_dir, log, environ_):
        rounds.append(json.loads(config.read_text()))
        run_dir.mkdir()
        better = 1.0 + 0.25 * (len(rounds) - 1)  # the second replay answers a quarter faster
        report = {
            "run_status": "completed",
            "agentx": {
                "counts": {"successful": 90, "dropped_total": 2, "warmup_dropped": 2, "context_overflow": 0},
                "throughput": {
                    "total_tokens_per_second": 50000.0,
                    "output_tokens_per_second": 800.0,
                    "duration_seconds": 3600.0,
                },
                "latency_seconds": {"tpot_p50": 0.02},
                "e2e_norm_intvty": {"p50": 40.0 * better, "p90": 20.0 * better},
            },
        }
        (run_dir / "report.json").write_text(json.dumps(report))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    both = api.pair(session_dir)
    assert both.base.measured and both.candidate.measured and both.gain_pct == 25.0
    assert both.base.graded == 40.0 and both.base.output_throughput == 800.0
    assert both.base.of == {"launch": "start", "tree": both.base.of["tree"], "conc": 8, "workload": "agentx"}
    made = rounds[0]
    assert made["workload"] == {"kind": "agentx"} and "fixed" not in made and made["lifecycle"]["mode"] == "own"
    assert (
        made["agentx"] == json.loads((session_dir / "suite_round.yaml").read_text())["agentx"]
    )  # the campaign's replay
    assert made["deadlines"]["round_sec"] == 7800
    # A replay has no sequence shape to give, and another concurrency is the caller's to name.
    assert "has no sequence lengths to give" in api.reading(session_dir, isl=512).refused[0]
    assert api.reading(session_dir, conc=4).of["conc"] == 4 and rounds[-1]["agentx"]["concurrency"] == 4
    # The suite's own contract takes the round as written.
    pytest.importorskip("yaml", reason="inference_suite needs PyYAML")
    from inference_suite.contracts import SuiteConfig

    assert SuiteConfig.from_document(made).to_document()["workload"] == {"kind": "agentx"}


def test_only_the_suite_measures_an_agentx_campaign(tmp_path, served, environ, capfd):
    """The tests' environment asks for the engine's own bench, which replays nothing."""
    assert optimize.main(["--benchmark-config", _file(tmp_path), "--framework-path", str(served)]) == 2
    assert "HYPERLOOM_BENCH=engine is refused with --benchmark-config" in capfd.readouterr().err
    assert not (tmp_path / "workspace").exists()


# -- the deliverables --------------------------------------------------------------------------------------------------


def test_the_result_is_graded_on_interactivity(tmp_path):
    session_dir = tmp_path / "workspace" / "my-model" / "20270115T000000Z-abcd1234"
    folders = {"root_baseline": (30.0, 400.0), "iter_2": (33.0, 380.0)}
    for folder, (p50, output) in folders.items():
        place = session_dir / "engine" / folder / "host_bench"
        place.mkdir(parents=True)
        report = _report(e2e_norm_intvty={"p50": p50}, throughput={"output_tokens_per_second": output})
        (place / "bench.json").write_text(json.dumps(agentx.result(report, 0, cards=2)))
    manifest = {
        "schema": session.MANIFEST_SCHEMA, "session_id": session_dir.name, "created_utc": "20270115T000000Z",
        "model": "/models/my-model", "framework": "vllm", "gpu_type": "testcard", "workload": "agentx",
        "campaign": {"model": "/models/my-model", "framework": "vllm", "tp": 2, "conc": 8, "isl": 0, "osl": 0,
                     "max_hours": 12.0, "workload": "agentx"},
        "recorded": {}, "noted": [], "user_data_path": str(tmp_path / "workspace"),
        "engine": {"root": "/engine", "commit": "0123abcd"}, "starts": [{"utc": "20270115T000000Z", "pid": 1, "argv": []}],
    }  # fmt: skip
    rows = [
        {"iteration": "0", "decision": "BASELINE", "metric": "30.0", "change": "baseline measurement"},
        {"iteration": "2", "decision": "KEEP", "metric": "33.0", "change": "m-sched — another scheduler"},
    ]
    files = {
        session_dir / "manifest.json": manifest,
        session_dir / "engine_config.json": {"model_name": "my-model", "server_flags": "--x 1", "server_env": {}},
        session_dir / "engine" / "exit.json": {"schema": "arbor.exit/1", "reason": "deadline", "outcome": "finished"},
        session_dir / "engine" / "session.json": {"baseline": 30.0, "best_metric": 33.0, "lessons": rows},
    }  # fmt: skip
    for path, document in files.items():
        path.write_text(json.dumps(document))

    records = deliver.Records(session_dir)
    assert records.graded_on == "e2e_norm_intvty_p50" and records.gain_pct() == 10.0
    assert (records.baseline()["output_throughput"], records.final()["output_throughput"]) == (400.0, 380.0)
    assert records.final()["measured"]["e2e_norm_intvty_p90"] == 12.0
    deliver.write(session_dir)
    final = json.loads((session_dir / "reports" / "final.json").read_text())
    assert (final["graded_on"], final["graded"]) == ("e2e_norm_intvty_p50", {"baseline": 30.0, "final": 33.0})
    assert final["current_best"]["gain_pct"] == 10.0 and final["current_best"]["throughput"] == 380.0
    text = (session_dir / "reports" / "final.md").read_text()
    assert "+10.0%" in text and "graded on the p50 of normalized interactivity: 30.00 at the baseline, 33.00" in text


def test_1x_s_switch_makes_an_agentx_campaign_of_the_ordinary_flags(
    tmp_path, served, environ, suite, scored, monkeypatch, capfd
):
    """``HYPERLOOM_AGENTX=1`` with the flags a fixed campaign takes: the session keeps the workload as a file."""
    _staged(tmp_path, monkeypatch)
    monkeypatch.setenv(agentx.ENV_SWITCH, "1")
    session_dir = tmp_path / "workspace" / "two"
    argv = ["--model", "/models/my-model", "--framework", "vllm", "--framework-path", str(served), "--tp", "2", "--conc", "8",
            "--ep", "2", "--precision", "fp8", "--max-hours", "12", "--session-dir", str(session_dir)]  # fmt: skip
    assert optimize.main(argv) == 0
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["workload"] == "agentx" and manifest["campaign"]["benchmark_config"] is None
    assert json.loads((session_dir / "suite_round.yaml").read_text())["workload"] == {"kind": "agentx"}
    assert suite.queries[0]["workload"] == "agentx"
    # The file the session keeps is one --benchmark-config takes, in the form 1.x writes.
    kept = agentx.read(session_dir / "benchmark.yaml")
    assert kept["agentx"] == {"enabled": True, "mode": "canonical", "launch_overrides": {"version": 1}}
    assert agentx.bound(kept) == {"framework": "vllm", "model": "/models/my-model", "model_id": "/models/my-model",
                                  "precision": "fp8", "tp": 2, "conc": 8, "ep": 2}  # fmt: skip
    assert "AgentX: one measurement may take up to" in capfd.readouterr().out

    # A resume needs no switch: the session is an AgentX one.
    monkeypatch.delenv(agentx.ENV_SWITCH)
    assert optimize.main(["--resume-from", str(session_dir)]) == 0


def test_the_switch_refuses_what_an_agentx_campaign_has_no_use_for(tmp_path, served, environ, monkeypatch, capfd):
    monkeypatch.setenv(agentx.ENV_SWITCH, "true")
    with pytest.raises(Refused) as refused:
        flags.campaign(
            flags.parse(
                ["-m", "/m", "--isl", "512", "--target-tput", "900", "--extra-env", "AIPERF_X=1"], dict(os.environ)
            ),
            dict(os.environ),
        )
    said = "\n".join(refused.value.lines)
    assert (
        "--isl is refused with $HYPERLOOM_AGENTX=1" in said
        and "--target-tput is refused with $HYPERLOOM_AGENTX=1" in said
    )
    assert "--extra-env AIPERF_X is refused with $HYPERLOOM_AGENTX=1" in said
    with pytest.raises(Refused, match="needs the model"):
        flags.campaign(flags.parse([], dict(os.environ)), dict(os.environ))
    made = flags.campaign(flags.parse(["-m", "/m", "--framework", "sglang"], dict(os.environ)), dict(os.environ))
    assert (
        made.workload == "agentx"
        and made.conc == flags.DEFAULT_CONC
        and made.tp is None
        and made.benchmark_config is None
    )
    # The engine's own bench replays nothing.
    assert optimize.main(["--model", "/models/my-model", "--framework-path", str(served)]) == 2
    assert (
        "is refused with $HYPERLOOM_AGENTX=1: only a round of inference_suite replays AgentX" in capfd.readouterr().err
    )
    # A value that turns the switch off is a fixed campaign.
    monkeypatch.setenv(agentx.ENV_SWITCH, "0")
    assert flags.campaign(flags.parse(["-m", "/m"], dict(os.environ)), dict(os.environ)).workload != "agentx"


LAUNCHES = [
    (["--max-num-seqs", "64", "--speculative-config.rejection_sample_method", "synthetic",
      "--speculative-config.synthetic_acceptance_length", "2.5", "--speculative-config.num_speculative_tokens", "3"],
     {"A": "1"}),
    (["--speculative-config.rejection-sample-method=synthetic", "--speculative-config.rejection_sample_method", "strict",
      "--speculative-config.synthetic-acceptance-length=3"], {}),
    (["--speculative-config", '{"method": "mtp", "num_speculative_tokens": 3, "rejection_sample_method": "synthetic", '
                              '"synthetic_acceptance_length": 2.5}', "--tensor-parallel-size", "4"], {}),
    (['--speculative-config={"method": "mtp", "rejection_sample_method": "typical"}', "--x"], {}),
    (["--speculative-config", "not json", "--spec-decode-acceptance-rate", "0.5", "--spec-synth-len", "2", "3", "--keep", "me"],
     {"SGLANG_SIMULATE_ACC_LEN": "2.5", "SGLANG_SIMULATE_ACC_METHOD": "match-expected", "LLAMA_ARG_SPEC_SYNTH_X": "1",
      "SGLANG_USE_AITER": "1"}),
    (["positional", "--speculative-num-steps", "3", "--speculative-algorithm", "NEXTN"], {"HF_TOKEN": "h"}),
]  # fmt: skip


@pytest.mark.parametrize("words,env", LAUNCHES)
def test_a_launch_for_an_accuracy_round_has_no_simulated_acceptance_and_is_otherwise_the_same(words, env):
    got_words, got_env = agentx.real_acceptance(words, env, "vllm")
    said = " ".join(got_words) + " " + " ".join(got_env)
    assert "synthetic" not in said and "SIMULATE_ACC" not in said and "spec-synth" not in said
    assert "spec-decode-acceptance" not in said and "SPEC_SYNTH" not in said
    # What draws the draft stays, and so does everything that has nothing to do with acceptance.
    for word in (
        "--max-num-seqs",
        "num_speculative_tokens",
        "--tensor-parallel-size",
        "--keep",
        "positional",
        "--speculative-num-steps",
        "--speculative-algorithm",
        "--x",
        "strict",
        "typical",
        "not json",
    ):
        assert (word in " ".join(words)) == (word in said), word
    assert {name for name in env if name in ("A", "SGLANG_USE_AITER", "HF_TOKEN")} <= set(got_env)


@pytest.mark.parametrize("words,env", LAUNCHES)
def test_the_front_door_s_rule_is_the_suite_s_own(words, env):
    """The suite has the same rule for its golden layer; the front door may not import it, so the two are held
    together here: the same flags and values survive, in the same order."""
    pytest.importorskip("yaml", reason="inference_suite needs PyYAML")
    from inference_suite import golden

    # The suite is given a launch whose flags and values are separate words, as its layers hold them.
    words = [
        part for word in words for part in (word.split("=", 1) if word.startswith("--") and "=" in word else [word])
    ]
    ours, our_env = agentx.real_acceptance(words, env)
    theirs, their_env = golden.real_acceptance(words, env)

    def facts(argv):
        out = []
        for word in argv:
            head, eq, value = word.partition("=")
            for part in [head, value] if eq and head.startswith("--") else [word]:
                try:
                    out.append(json.dumps(json.loads(part), sort_keys=True) if part.startswith("{") else part)
                except ValueError:
                    out.append(part)
        return out

    assert facts(ours) == facts(list(theirs)) and our_env == their_env
