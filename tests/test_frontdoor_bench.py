# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The bench of record: the round's config the front door writes, the command the engine runs, and what the command
makes of a round's report."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom.frontdoor import Refused, bench, flags, launch, packages
from hyperloom.frontdoor.card import Card

ROOT = Path(__file__).resolve().parent.parent
CARD = Card(label="testcard", gfx="gfx950", memory_mib=1000, count=8)


def _campaign(*argv):
    return flags.campaign(flags.parse(["-m", "/models/my-model", "--gpu-type", "testcard", *argv], {}), {})


def _report(**fixed):
    figures = {
        "output_throughput": 2000.0, "total_token_throughput": 4000.0, "request_throughput": 2.0, "ttft_mean_ms": 400.0,
        "ttft_p50_ms": 380.0, "ttft_p90_ms": 600.0, "tpot_mean_ms": 9.0, "tpot_p50_ms": 8.0, "tpot_p90_ms": 10.0,
        "e2el_mean_ms": 9000.0, "completed_requests": 40, "requested_requests": 40, "failed_requests": 0,
        "duration_seconds": 50.0, "e2e_norm_intvty_p90": None,
    }  # fmt: skip
    figures.update(fixed)
    return {"schema": "inference-suite-report/4", "run_status": "completed", "failed_step": None, "fixed": figures}


# -- at a session's start ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "isl,osl,waves", [(512, 512, 10), (1024, 1024, 5), (2048, 2048, 5), (8000, 1000, 3), (16000, 1000, 2)]
)
def test_a_round_sends_1x_s_number_of_requests(isl, osl, waves):
    assert bench.prompts(64, isl, osl) == 64 * waves


def test_the_suite_measures_unless_the_engine_is_asked_for(tmp_path):
    assert bench.which({}) == bench.SUITE and bench.which({"HYPERLOOM_BENCH": " Engine "}) == bench.ENGINE
    with pytest.raises(Refused, match="HYPERLOOM_BENCH=aiperf is refused"):
        bench.which({"HYPERLOOM_BENCH": "aiperf"})


def test_the_tool_cache_is_the_workspace_s_or_the_one_named_and_must_be_staged(tmp_path):
    with pytest.raises(Refused) as refused:
        bench.tool_cache(tmp_path / "ws", {})
    cache = tmp_path / "ws" / "runtime" / "tool-cache"
    assert str(cache) in refused.value.lines[0]
    assert f"python -m inference_suite stage --tool-cache {cache}" in refused.value.lines[1]
    assert "HYPERLOOM_BENCH=engine" in refused.value.lines[2]
    for place, environ in (
        (cache, {}),
        (tmp_path / "elsewhere", {"HYPERLOOM_TOOL_CACHE": str(tmp_path / "elsewhere")}),
    ):
        place.mkdir(parents=True)
        (place / "staging_manifest.json").write_bytes(b'{"tools": 1}')
        assert bench.tool_cache(tmp_path / "ws", environ) == (
            place.resolve(),
            hashlib.sha256(b'{"tools": 1}').hexdigest(),
        )


def test_the_round_s_config_is_a_fixed_round_against_an_external_server(suite, tmp_path):
    campaign = _campaign("--framework", "vllm", "--tp", "2", "--conc", "8", "--isl", "1024", "--osl", "512")
    suite.state["args"] = ["--trust-remote-code"]
    base = launch.resolve(campaign, {}, card=CARD)
    config = bench.round_config(
        campaign, base, session_dir=tmp_path / "s", cache=tmp_path / "tools", manifest_sha256="ab" * 32,
        digest="sha256:" + "cd" * 32, port=8888,
    )  # fmt: skip
    assert config == {
        "schema": "inference-suite-config/1",
        "server": {
            "base": {"path": str(tmp_path / "s" / "base_launch.json"), "digest": "sha256:" + "cd" * 32},
            "model_path": "/models/my-model", "served_model_name": "my-model", "host": "127.0.0.1", "port": 8888,
            "gpus": [0, 1], "framework_python": sys.executable, "env": {"inherit": []},
        },
        "workload": {"kind": "fixed"},
        "fixed": {
            "concurrency": 8, "isl": 1024, "osl": 512, "random_range_ratio": 1.0, "num_prompts": 40, "num_warmups": 8,
            "seed": 0, "warmup_seed": 1, "tokenizer_mode": "auto", "trust_remote_code": True,
        },
        "profile": {"enabled": False},
        "eval": {"enabled": False, "num_fewshot": 5, "concurrency": 8,
                 "probe": {"enabled": False, "min_samples": 128, "length_ratio": 0.75}},
        "telemetry": {"gpu": {"enabled": True, "interval_sec": 1.0}, "kv": {"enabled": False}},
        "lifecycle": {"mode": "external", "pid_dir": None},
        "deadlines": {"boot_sec": 600, "round_sec": 3600, "eval_sec": 600, "silence_sec": 600},
        "paths": {"run_dir": str(tmp_path / "s" / "suite_runs"), "tool_cache": str(tmp_path / "tools"),
                  "tool_manifest_sha256": "ab" * 32},
    }  # fmt: skip
    (tmp_path / "s").mkdir()
    written = bench.write_round_config(config, tmp_path / "s")
    assert written.name == "suite_round.yaml" and json.loads(written.read_text()) == config


def test_the_suite_s_own_contract_takes_the_round_s_config(suite, tmp_path):
    """The config is one ``inference_suite`` parses: every key it requires, and none it does not know."""
    pytest.importorskip("yaml", reason="inference_suite needs PyYAML")
    from inference_suite.contracts import SuiteConfig

    campaign = _campaign("--framework", "vllm")
    config = bench.round_config(
        campaign, launch.resolve(campaign, {}, card=CARD), session_dir=tmp_path, cache=tmp_path,
        manifest_sha256="ab" * 32, digest="sha256:" + "cd" * 32, port=8123,
    )  # fmt: skip
    parsed = SuiteConfig.from_document(config)
    assert parsed.to_document()["lifecycle"]["mode"] == "external"
    assert parsed.to_document()["fixed"]["num_prompts"] == 320


def test_the_engine_is_given_a_command_and_the_file_to_read(tmp_path):
    given = bench.component(tmp_path / "s" / "suite_round.yaml")
    words = given["bench_command"].split()
    assert words[0] == sys.executable and Path(words[1]).name == "bench.py" and Path(words[1]).is_file()
    # The command is run by its path, so it names the folders this tree's packages are imported from.
    assert words[2:4] == [bench.IMPORT_PATH, packages.joined()]
    assert words[4:] == ["--config", str(tmp_path / "s" / "suite_round.yaml"), "--port", "{port}", "--out", "{out}"]
    assert given["bench_read"] == {
        "file": "bench.json",
        "keys": {"output_throughput": "output_throughput", "p90_interactivity": "p90_interactivity",
                 "output_throughput_total": "output_throughput_total"},
        "require": {"status": "ok"},
    }  # fmt: skip


def test_the_digest_is_the_suite_s_own_for_the_base_launch(tmp_path):
    """A real base launch, resolved offline from an operator's launch file, has the digest the suite printed."""
    pytest.importorskip("yaml", reason="inference_suite needs PyYAML")
    script = tmp_path / "launch.sh"
    script.write_text("vllm serve /models/my-model --tensor-parallel-size 1 --max-num-seqs 64\n")
    campaign = _campaign("--framework", "vllm", "--reference-script", str(script))
    base = launch.resolve(campaign, {"PATH": "/usr/bin:/bin"}, card=CARD)
    assert base.kind == "user_file" and "--max-num-seqs 64" in base.flags
    assert bench.base_digest(base.document) == base.document["digest"]
    with pytest.raises(Refused, match="not one a measured round takes"):
        bench.base_digest({"schema": launch.SCHEMA, "args": ["--x"]})


# -- at each measurement -----------------------------------------------------------------------------------------------


def test_a_completed_round_gives_the_pack_s_names_with_the_throughput_for_each_gpu():
    measured = bench.result(_report(), 0, cards=2)
    assert measured["status"] == "ok" and measured["source"] == "inference_suite"
    assert (measured["output_throughput"], measured["output_throughput_total"], measured["num_gpus"]) == (
        1000.0,
        2000.0,
        2,
    )
    assert (measured["p90_interactivity"], measured["p50_interactivity"]) == (100.0, 125.0)
    assert (measured["ttft_mean_ms"], measured["e2el_mean_ms"], measured["completed_requests"]) == (400.0, 9000.0, 40)
    assert "e2e_norm_intvty_p90" not in measured  # a figure the round did not measure is left out, not written as null
    for key in bench.READ_KEYS:
        assert isinstance(measured[key], float)


@pytest.mark.parametrize(
    "report,exit_code,said",
    [
        (None, 1, "left no report (inference_suite exited 1)"),
        (
            {"run_status": "failed", "failed_step": "staging_missing", "failure_detail": "no manifest"},
            1,
            "staging_missing: no manifest",
        ),
        (_report(), 1, "ended 'completed' (exit 1)"),
        (_report(completed_requests=39), 0, "39 of 40 requests were answered"),
        (_report(output_throughput=0.0), 0, "no output throughput"),
        (_report(tpot_p90_ms=None), 0, "no 90th-percentile time"),
    ],
)
def test_a_round_that_did_not_measure_gives_no_figure_and_says_why(report, exit_code, said):
    measured = bench.result(report, exit_code, cards=1)
    assert measured["status"].startswith("failed: ") and said in measured["status"]
    assert not set(bench.READ_KEYS) & set(measured)


def test_the_client_sees_this_process_s_environment_without_masks_and_secrets():
    names = bench.inherited({"PATH": "x", "HF_HOME": "x", "HF_TOKEN": "x", "ANTHROPIC_API_KEY": "x", "CUDA_VISIBLE_DEVICES": "0",
                             "VLLM_MAX_NUM_BATCHED_TOKENS": "1"})  # fmt: skip
    assert names == ["HF_HOME", "PATH", "VLLM_MAX_NUM_BATCHED_TOKENS"]
    # A round that reads its corpus from the hub is given the hub's token, by name.
    assert bench.inherited({"HF_TOKEN": "x", "ANTHROPIC_API_KEY": "x"}, hub_token=True) == ["HF_TOKEN"]


def test_a_round_on_a_model_named_by_its_hub_id_is_given_the_hub_s_token(tmp_path):
    """The client reads the tokenizer from the model's path, and for an id that is the hub; a gated model needs
    the token there. A model in a directory of this machine reads nothing from the hub."""
    local = tmp_path / "models" / "my-model"
    local.mkdir(parents=True)
    assert bench.from_the_hub({"server": {"model_path": "org/my-model"}}) is True
    assert bench.from_the_hub({"server": {"model_path": str(local)}}) is False
    assert bench.from_the_hub({"server": {}}) is False and bench.from_the_hub({}) is False
    # A path that is not here is still a path: a model whose files are missing is no reason to hand the token out.
    assert bench.from_the_hub({"server": {"model_path": str(tmp_path / "absent")}}) is False
    assert bench.from_the_hub({"server": {"model_path": "./models/x"}}) is False
    assert bench.from_the_hub({"server": {"model_path": str(local)}, "workload": {"kind": "agentx"}}) is True


@pytest.fixture
def round_config(tmp_path):
    config = {"schema": "inference-suite-config/1", "server": {"port": 8888, "gpus": [0, 1], "env": {"inherit": []}}}
    path = tmp_path / "suite_round.yaml"
    path.write_text(json.dumps(config))
    return path


def test_the_command_runs_one_round_at_the_engine_s_port_and_writes_bench_json(
    tmp_path, round_config, monkeypatch, capsys
):
    seen = {}

    def run_round(config, run_dir, log, environ):
        seen["config"], seen["run_dir"] = json.loads(config.read_text()), run_dir
        assert not run_dir.exists()  # the suite takes a run directory that is absent or empty
        run_dir.mkdir()
        (run_dir / "report.json").write_text(json.dumps(_report()))
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    monkeypatch.setenv("HF_TOKEN", "secret")
    out = tmp_path / "iter_1" / "host_bench"
    out.mkdir(parents=True)  # the engine makes it, empty
    assert bench.main(["--config", str(round_config), "--port", "9001", "--out", str(out)]) == 0
    assert seen["config"]["server"]["port"] == 9001 and seen["run_dir"] == out / "round"
    assert (
        "PATH" in seen["config"]["server"]["env"]["inherit"]
        and "HF_TOKEN" not in seen["config"]["server"]["env"]["inherit"]
    )
    measured = json.loads((out / "bench.json").read_text())
    assert measured["status"] == "ok" and measured["output_throughput"] == 1000.0
    assert json.loads(round_config.read_text())["server"]["port"] == 8888  # the session's own config is not changed
    assert "[hyperloom bench]" in capsys.readouterr().out


def test_the_command_exits_1_and_still_writes_bench_json_when_the_round_fails(tmp_path, round_config, monkeypatch):
    monkeypatch.setattr(bench, "run_round", lambda config, run_dir, log, environ: 1)
    out = tmp_path / "out"
    assert bench.main(["--config", str(round_config), "--port", "9001", "--out", str(out)]) == 1
    assert json.loads((out / "bench.json").read_text())["status"].startswith("failed: the round left no report")


def test_the_command_runs_by_its_path_from_any_directory(tmp_path):
    """The engine runs the command in a shell of its own: no working directory or PYTHONPATH can be counted on."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "hyperloom" / "frontdoor" / "bench.py"), "--help"],
        cwd=tmp_path, env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0 and "Measure one round of inference_suite" in done.stdout


def test_the_real_suite_refuses_a_round_with_nothing_staged_and_the_command_says_so(tmp_path):
    """The whole path with the real suite and no server: the round ends at its first check, the tool cache."""
    pytest.importorskip("yaml", reason="inference_suite needs PyYAML")
    script = tmp_path / "launch.sh"
    script.write_text("vllm serve /models/my-model --tensor-parallel-size 1 --max-num-seqs 64\n")
    campaign = _campaign("--framework", "vllm", "--reference-script", str(script))
    base = launch.resolve(campaign, {"PATH": "/usr/bin:/bin"}, card=CARD)
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "base_launch.json").write_text(json.dumps(base.document))
    config = bench.round_config(
        campaign, base, session_dir=session_dir, cache=tmp_path / "no-tools", manifest_sha256="ab" * 32,
        digest=bench.base_digest(base.document), port=8888,
    )  # fmt: skip
    path = bench.write_round_config(config, session_dir)
    measured = bench.measure(path, 8888, tmp_path / "out", {"PATH": "/usr/bin:/bin"})
    assert measured["status"].startswith("failed: ") and "staging_missing" in measured["status"], measured
    assert (tmp_path / "out" / "round" / "report.json").is_file() and (tmp_path / "out" / "suite.log").is_file()
