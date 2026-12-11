# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLI workload-env export regressions."""

from __future__ import annotations

import json
import os
import re

import pytest
import yaml

from hyperloom.rounds.workload.workload_envs import (
    BenchmarkTarget,
    FrameworkScriptMismatchError,
    LaunchLayer,
    materialize_config_with_envs,
    MaterializeOptions,
    WorkloadShape,
)


# ``_export_workload_envs_for_optimize`` writes TP/CONC straight into ``os.environ``, which ``monkeypatch`` cannot
# undo, so restore them here. The set covers every knob whose ladder has an environment rung: these tests assert
# what the flags, the state and the defaults produce, so the environment has to be empty rather than whatever the
# worker ran before them.
_EXPORTED_WORKLOAD_ENVS = ("TP", "CONC", "EP", "ISL", "OSL", "PRECISION", "MAX_MODEL_LEN")


@pytest.fixture(autouse=True)
def _restore_exported_workload_envs():
    saved = {key: os.environ.get(key) for key in _EXPORTED_WORKLOAD_ENVS}
    for key in _EXPORTED_WORKLOAD_ENVS:
        os.environ.pop(key, None)
    yield
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _write_yaml(path, framework, benchmark_script=None):
    bench = {"framework": framework, "model": "/m", "envs": {}}
    if benchmark_script:
        bench["benchmark_script"] = benchmark_script
    path.write_text(yaml.safe_dump({"benchmark": bench}), encoding="utf-8")


def _write_yaml_with_envs(path, framework, envs):
    bench = {"framework": framework, "model": "/m", "envs": dict(envs)}
    path.write_text(yaml.safe_dump({"benchmark": bench}), encoding="utf-8")


def test_framework_script_mismatch_fails_fast(tmp_path):
    """vllm framework + sglang script must raise before server boot."""
    src = tmp_path / "cfg.yaml"
    _write_yaml(src, "vllm", benchmark_script="sglang_mi300x.sh")
    with pytest.raises(FrameworkScriptMismatchError, match="framework/script mismatch"):
        materialize_config_with_envs(
            src,
            tmp_path / "out",
            target=BenchmarkTarget(model_path="/m", gpu_type="mi300x", benchmark_script="sglang_mi300x.sh"),
            options=MaterializeOptions(shape=WorkloadShape()),
        )


def test_framework_script_match_ok(tmp_path):
    """A vllm script on a vllm point raises no mismatch."""
    src = tmp_path / "cfg.yaml"
    _write_yaml(src, "vllm", benchmark_script="vllm_custom.sh")
    out = materialize_config_with_envs(
        src,
        tmp_path / "out",
        target=BenchmarkTarget(model_path="/m", gpu_type="mi300x"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    bench = yaml.safe_load(out.read_text())["benchmark"]
    assert bench["benchmark_script"] == "vllm_custom.sh"


def test_the_board_writes_no_runner_label_or_script(tmp_path):
    src = tmp_path / "cfg.yaml"
    _write_yaml(src, "vllm")
    out = materialize_config_with_envs(
        src,
        tmp_path / "out",
        target=BenchmarkTarget(model_path="/m", gpu_type="r9700"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    bench = yaml.safe_load(out.read_text())["benchmark"]
    assert "runner_type" not in bench
    assert "benchmark_script" not in bench


def test_r9700_materialized_config_is_lifecycle_eligible(tmp_path, monkeypatch):
    """An R9700 session's materialized config may hold one server across rounds (baseline, explore, conc sweep)."""
    from hyperloom.rounds.serving import server_lifecycle as sl

    monkeypatch.setattr(sl, "pick_server_port", lambda: 8888)
    src = tmp_path / "cfg.yaml"
    _write_yaml(src, "vllm")
    out = materialize_config_with_envs(
        src,
        tmp_path / "out",
        target=BenchmarkTarget(model_path="/m", gpu_type="r9700"),
        options=MaterializeOptions(shape=WorkloadShape()),
    )

    info = sl.resolve_lifecycle_params(out)
    assert info["eligible"] is True, info["reason"]
    assert info["framework"] == "vllm"


def test_operator_server_args_env_routes_to_vllm_args(tmp_path, monkeypatch):
    """One server-args injection point must reach vLLM YAML materialization."""
    monkeypatch.setenv(
        "INFERENCE_OPTIMIZER_SERVER_ARGS",
        "--gpu-memory-utilization 0.85 --kv-cache-dtype fp8_e4m3",
    )
    src = tmp_path / "cfg.yaml"
    _write_yaml(src, "vllm")

    out = materialize_config_with_envs(src, tmp_path / "out", options=MaterializeOptions(shape=WorkloadShape()))
    envs = yaml.safe_load(out.read_text())["benchmark"]["envs"]

    assert "EXTRA_VLLM_ARGS" in envs
    assert "--gpu-memory-utilization 0.85" in envs["EXTRA_VLLM_ARGS"]
    assert "--kv-cache-dtype fp8_e4m3" in envs["EXTRA_VLLM_ARGS"]


def test_operator_server_args_dedup_vllm_single_value_flags(tmp_path, monkeypatch):
    """Operator flags should override YAML defaults without duplicate vLLM keys."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_SERVER_ARGS", "--gpu-memory-utilization 0.85")
    src = tmp_path / "cfg.yaml"
    _write_yaml_with_envs(
        src,
        "vllm",
        {"EXTRA_VLLM_ARGS": "--gpu-memory-utilization 0.95 --trust-remote-code"},
    )

    out = materialize_config_with_envs(src, tmp_path / "out", options=MaterializeOptions(shape=WorkloadShape()))
    args = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]

    assert args.count("--gpu-memory-utilization") == 1
    assert "--gpu-memory-utilization 0.85" in args
    assert "--trust-remote-code" in args


def test_json_serve_arg_survives_append_merge_as_valid_json(tmp_path):
    """JSON-valued flags appended via extra_server_args stay valid JSON."""
    src = tmp_path / "cfg.yaml"
    _write_yaml_with_envs(src, "vllm", {"EXTRA_VLLM_ARGS": "--kv-cache-dtype fp8_e4m3"})
    # The extra_server_args reaching shape-capture already had their JSON quotes stripped by an upstream shlex
    # round-trip (observed in the session configs), so materialize receives the unquoted-bareword form.
    out = materialize_config_with_envs(
        src,
        tmp_path / "out",
        launch=LaunchLayer(
            extra_server_args="--compilation-config {cudagraph_mode:FULL} --speculative-config {method:ngram,num_speculative_tokens:7}",
            args_mode="append",
        ),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    args = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]
    blobs = re.findall(r"\{[^{}]*\}", args)
    assert blobs, f"no JSON blob found in materialized args: {args!r}"
    for blob in blobs:
        json.loads(blob)  # must parse: broken JSON was repaired, not passed through


def test_unquoted_json_with_a_path_value_is_repaired_for_warm_replay(tmp_path):
    """A stripped spec-decode blob whose draft model is an absolute path must still be repaired.

    Warm replay re-launches a recorded config whose ``--speculative-config`` lost its double quotes upstream; the draft
    model value is an absolute path (``/models/...``), which vLLM's ``json.loads`` rejected at boot when the repair left
    it untouched. The replayed flag follows the correctly quoted operator flag, so it is the one vLLM uses.
    """
    src = tmp_path / "cfg.yaml"
    _write_yaml_with_envs(
        src,
        "vllm",
        {
            "EXTRA_VLLM_ARGS": (
                '--speculative-config {"model":"/models/Draft-DSpark","num_speculative_tokens":5,"method":"dspark"}'
            )
        },
    )
    out = materialize_config_with_envs(
        src,
        tmp_path / "out",
        launch=LaunchLayer(
            extra_server_args="--speculative-config {model:/models/Draft-DSpark,num_speculative_tokens:5,method:dspark,"
            "attention_backend:ROCM_AITER_MLA,kv_cache_dtype:fp8,disable_eagle_block_drop:true}",
            args_mode="append",
        ),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    args = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]

    # vLLM's argparse keeps the last occurrence, so that is the value it hands to ``json.loads``.
    blob = args.rsplit("--speculative-config ", 1)[1].split(" --", 1)[0].strip()
    assert json.loads(blob) == {
        "model": "/models/Draft-DSpark",
        "num_speculative_tokens": 5,
        "method": "dspark",
        "attention_backend": "ROCM_AITER_MLA",
        "kv_cache_dtype": "fp8",
        "disable_eagle_block_drop": True,
    }


def test_json_serve_arg_survives_shape_capture_port_removal(tmp_path):
    """The shape-capture materialization path must remove its inherited port without corrupting a sibling JSON-valued server flag."""
    src = tmp_path / "cfg.yaml"
    _write_yaml_with_envs(
        src,
        "vllm",
        {"EXTRA_VLLM_ARGS": ('--compilation-config {"cudagraph_mode":"FULL"} --port 8888')},
    )

    out = materialize_config_with_envs(
        src,
        tmp_path / "out",
        launch=LaunchLayer(remove_args=["--port"]),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    args = yaml.safe_load(out.read_text())["benchmark"]["envs"]["EXTRA_VLLM_ARGS"]

    assert "--port" not in args
    blob = args.split("--compilation-config ", 1)[1].strip()
    assert json.loads(blob) == {"cudagraph_mode": "FULL"}
