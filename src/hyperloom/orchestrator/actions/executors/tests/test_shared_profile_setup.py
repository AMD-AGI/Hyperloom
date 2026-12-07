# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared instrumentation preserves each benchmark backend's launch contract."""

from copy import deepcopy
import json
import sys
from pathlib import Path

import pytest
import yaml

from hyperloom.inference_optimizer.session.paths import asset_root
from hyperloom.orchestrator.actions.executors._profile_setup import prepare_profile, speculative_tokens_per_step
from hyperloom.common.provenance import RESOLVED_FRAMEWORK_ENV, RESOLVED_FRAMEWORK_PYTHON_ENV
from hyperloom.orchestrator.actions.executors.workload._workload_envs import LaunchLayer, materialize_config_with_envs
from hyperloom.orchestrator.actions.executors.agentx_point import enable_profile


def load_benchmark(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["benchmark"]


@pytest.fixture(autouse=True)
def profile_environment(monkeypatch):
    for name in (
        "PROFILE_OSL",
        "HYPERLOOM_PROFILE_MAX_ITERS",
        "HYPERLOOM_PROFILE_DELAY_ITERS",
        "ISL",
        "OSL",
        "CONC",
        "TP",
    ):
        monkeypatch.delenv(name, raising=False)


def _fixed_profile(framework: str) -> dict:
    source = asset_root() / "assets" / "configs" / f"profile_{framework}.yaml"
    bench = yaml.safe_load(source.read_text(encoding="utf-8"))["benchmark"]
    bench["model"] = "Qwen/Qwen3-0.6B"
    bench["envs"].update({"TP": 1, "CONC": 4, "ISL": 256, "OSL": 8192})
    prepare_profile(bench, bench["envs"])
    return bench


def _native_config(tmp_path: Path, framework: str, **fields) -> Path:
    path = tmp_path / f"agentx_{framework}.yaml"
    bench = {
        "framework": framework,
        "model": "Qwen/Qwen3-0.6B",
        "precision": "bf16",
        "agentx": {"enabled": True},
        "envs": {"TP": "1", "CONC": "4"},
        "profiler": {"torch_profiler": {"enabled": False}},
        **fields,
    }
    path.write_text(yaml.safe_dump({"benchmark": bench}), encoding="utf-8")
    return path


@pytest.mark.parametrize("framework", ["sglang", "vllm"])
def test_native_and_fixed_profiles_do_not_share_launch_controls(tmp_path, framework):
    fixed = _fixed_profile(framework)
    path = _native_config(tmp_path, framework)
    original = load_benchmark(path)
    enable_profile(path)
    native = load_benchmark(path)
    assert native["profiler"]["torch_profiler"] == {
        "enabled": True,
        "num_steps": 256,
        "num_profiles": 1,
        "start_seconds": 300,
        "interval_seconds": 900,
        "detailed_annotations": True,
    }
    assert native["envs"]["TP"] == original["envs"]["TP"]
    assert native["envs"]["CONC"] == original["envs"]["CONC"]
    assert (
        not {"OSL", "NUM_PROMPTS", "PROFILE_EXTRA_BODY", "EXTRA_VLLM_ARGS", "EXTRA_SGLANG_ARGS"} & native["envs"].keys()
    )
    launch = native["agentx"].get("launch_overrides", {})
    assert launch.get("append_args", []) == []
    assert (
        not {
            "SGLANG_PROFILE_WITH_STACK",
            "SGLANG_PROFILE_RECORD_SHAPES",
            "SGLANG_GRAPH_BATCH_CAPTURE",
        }
        & launch.get("env", {}).keys()
    )
    if framework == "vllm":
        assert launch["env"]["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] == "1200"
        assert "--profiler-config.max_iterations 128" in fixed["envs"]["EXTRA_VLLM_ARGS"]
        assert "--profiler-config.detailed_trace_annotation True" in fixed["envs"]["EXTRA_VLLM_ARGS"]
        assert "--profiler-config.torch_profiler_record_shapes True" in fixed["envs"]["EXTRA_VLLM_ARGS"]
    else:
        assert json.loads(fixed["envs"]["PROFILE_EXTRA_BODY"])["num_steps"] == 128


@pytest.mark.parametrize("framework", ["sglang", "vllm"])
@pytest.mark.parametrize("detailed", [False, True])
def test_native_profile_preserves_explicit_capture_settings(tmp_path, monkeypatch, framework, detailed):
    monkeypatch.setenv("HYPERLOOM_PROFILE_MAX_ITERS", "7")
    monkeypatch.setenv("HYPERLOOM_PROFILE_DELAY_ITERS", "2")
    monkeypatch.setenv("PROFILE_OSL", "3")
    requested = {
        "enabled": False,
        "num_steps": 80,
        "num_profiles": 3,
        "start_seconds": 60,
        "interval_seconds": 45,
        "detailed_annotations": detailed,
    }
    path = _native_config(tmp_path, framework, profiler={"torch_profiler": deepcopy(requested)})
    enable_profile(path)
    assert load_benchmark(path)["profiler"]["torch_profiler"] == {**requested, "enabled": True}


def _site_with_vllm(root: Path, version: str) -> Path:
    info = root / f"vllm-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: vllm\nVersion: {version}\n", encoding="utf-8")
    return root


@pytest.mark.parametrize(("served", "annotated"), [("0.25.1", False), ("0.34.0rc1", True), (None, True)])
def test_a_vllm_profile_asks_for_detailed_annotations_only_of_a_vllm_that_takes_them(
    tmp_path, monkeypatch, served, annotated
):
    """vLLM's profiler config has detailed_trace_annotation from 0.26 and refuses a field it lacks. A vLLM served from
    this interpreter (the image's Python) is read here; a served venv with no vLLM found is taken as a current one."""
    monkeypatch.setenv(RESOLVED_FRAMEWORK_ENV, "vllm")
    if served is None:
        venv = tmp_path / "venv"
        (venv / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
        monkeypatch.setenv(RESOLVED_FRAMEWORK_PYTHON_ENV, str(venv / "bin" / "python"))
    else:
        monkeypatch.setenv(RESOLVED_FRAMEWORK_PYTHON_ENV, sys.executable)
        monkeypatch.syspath_prepend(str(_site_with_vllm(tmp_path / "site", served)))

    extra = _fixed_profile("vllm")["envs"]["EXTRA_VLLM_ARGS"]

    assert ("--profiler-config.detailed_trace_annotation True" in extra) is annotated
    assert "--profiler-config.torch_profiler_record_shapes True" in extra


def test_fixed_sequence_materialization_keeps_its_capture_plan(tmp_path):
    fixed = _fixed_profile("sglang")
    source = asset_root() / "assets" / "configs" / "profile_sglang.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["benchmark"]["model"] = "Qwen/Qwen3-0.6B"
    config["benchmark"]["envs"].update({"TP": 1, "CONC": 4, "ISL": 256, "OSL": 8192})
    path = tmp_path / "fixed.yaml"
    path.write_text(yaml.safe_dump(config))
    rendered = load_benchmark(materialize_config_with_envs(path, tmp_path / "fixed-run"))
    assert json.loads(rendered["envs"]["PROFILE_EXTRA_BODY"]) == json.loads(fixed["envs"]["PROFILE_EXTRA_BODY"])
    assert int(rendered["envs"]["OSL"]) == 512


@pytest.mark.parametrize("timeout,expected", [("600", "1200"), ("2400", "2400")])
def test_native_vllm_timeout_preserves_a_longer_server_timeout(tmp_path, timeout, expected):
    launch = {
        "version": 1,
        "env": {"VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": timeout},
        "unset_env": ["UNRELATED_ENV"],
    }
    path = _native_config(tmp_path, "vllm", agentx={"enabled": True, "launch_overrides": launch})
    enable_profile(path)
    actual = load_benchmark(path)["agentx"]["launch_overrides"]
    assert actual["env"]["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] == expected
    assert actual["unset_env"] == ["UNRELATED_ENV"]


@pytest.mark.parametrize("detailed", [False, True])
def test_native_setup_preserves_annotations_without_rewriting_client_body(tmp_path, detailed):
    client_body = json.dumps({"client_option": "retained", "detailed_annotations": not detailed})
    requested = {"enabled": False, "detailed_annotations": detailed, "num_steps": 21}
    path = _native_config(
        tmp_path,
        "sglang",
        envs={"CONC": "4", "PROFILE_EXTRA_BODY": client_body},
        profiler={"torch_profiler": requested},
    )
    enable_profile(path)
    native = load_benchmark(path)
    assert native["profiler"]["torch_profiler"] == {
        **requested,
        "enabled": True,
        "num_profiles": 1,
        "start_seconds": 300,
        "interval_seconds": 900,
    }
    assert native["envs"]["PROFILE_EXTRA_BODY"] == client_body
    assert "PROFILE_EXTRA_BODY" not in native["agentx"]["launch_overrides"]["env"]


def test_fixed_setup_preserves_request_options_and_capture_window(monkeypatch):
    monkeypatch.setenv("HYPERLOOM_PROFILE_MAX_ITERS", "9")
    monkeypatch.setenv("HYPERLOOM_PROFILE_DELAY_ITERS", "2")
    envs = {
        "CONC": 4,
        "OSL": 512,
        "PROFILE_EXTRA_BODY": json.dumps({"detailed_annotations": False, "client_option": "retained"}),
    }
    prepare_profile({"framework": "sglang", "model": "Qwen/Qwen3-0.6B"}, envs)
    assert json.loads(envs["PROFILE_EXTRA_BODY"]) == {
        "detailed_annotations": False,
        "client_option": "retained",
        "start_step": 2,
        "num_steps": 9,
    }


_SGLANG_MTP = (
    "--speculative-algorithm NEXTN --speculative-num-steps 5 --speculative-eagle-topk 1 "
    "--speculative-num-draft-tokens 6"
)
_SGLANG_EAGLE_TREE = (
    "--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 8 "
    "--speculative-num-draft-tokens 64"
)


@pytest.mark.parametrize(
    ("server_args", "expected"),
    [
        ("", 1),
        ("--tp 8 --mem-fraction-static 0.8", 1),
        (_SGLANG_MTP, 6),
        ("--speculative-algorithm EAGLE --speculative-num-steps=3 --speculative-num-draft-tokens=4", 4),
        ("--speculative-algorithm EAGLE --speculative-eagle-topk 4 --speculative-num-draft-tokens 8", 8),
        (_SGLANG_EAGLE_TREE, 6),
        ("--speculative-algorithm DSPARK --speculative-dspark-block-size 7 --speculative-num-draft-tokens 8", 8),
        ("--speculative-algorithm NEXTN", 8),
        ('--speculative-config {"method":"mtp","num_speculative_tokens":3}', 4),
        ("--speculative-config.method mtp --speculative-config.num_speculative_tokens=2", 3),
    ],
)
def test_speculative_tokens_per_step_reads_the_upper_bound(server_args, expected):
    assert speculative_tokens_per_step(server_args) == expected


def _materialized_profile(tmp_path: Path, framework: str, server_args: str, args_mode: str = "append") -> dict:
    source = asset_root() / "assets" / "configs" / f"profile_{framework}.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["benchmark"]["model"] = "Qwen/Qwen3-0.6B"
    config["benchmark"]["envs"].update({"TP": 1, "CONC": 64, "ISL": 1024, "OSL": 1024})
    path = tmp_path / f"{framework}.yaml"
    path.write_text(yaml.safe_dump(config))
    out = tmp_path / f"{framework}-{args_mode}-{len(server_args)}"
    launch = LaunchLayer(extra_server_args=server_args, args_mode=args_mode)
    rendered = materialize_config_with_envs(path, out, launch=launch)
    return load_benchmark(rendered)["envs"]


def _steps_at_full_acceptance(envs: dict, tokens_per_step: int) -> int:
    """Decode forward steps the run lasts if every draft token is accepted, the shortest it can be."""
    return int(envs["NUM_PROMPTS"]) * int(envs["OSL"]) // (int(envs["CONC"]) * tokens_per_step)


def test_sglang_speculative_launch_reaches_the_profile_window(tmp_path):
    """W186 shape: 776 prompts x OSL 1024 at CONC 64 put start_step at 6080, past an MTP run's last step."""
    plain = json.loads(_materialized_profile(tmp_path, "sglang", "")["PROFILE_EXTRA_BODY"])
    envs = _materialized_profile(tmp_path, "sglang", _SGLANG_MTP)
    body = json.loads(envs["PROFILE_EXTRA_BODY"])
    assert plain["start_step"] == 6080
    assert body["start_step"] == 6080 // 6
    assert body["num_steps"] == plain["num_steps"] == 128
    assert body["start_step"] + body["num_steps"] <= _steps_at_full_acceptance(envs, 6) // 2


def test_sglang_eagle_tree_launch_is_bounded_by_draft_depth_not_tree_size(tmp_path):
    """topk 8 verifies 64 tree nodes but accepts at most num_steps + 1 = 6, so the window stays past the first wave."""
    envs = _materialized_profile(tmp_path, "sglang", _SGLANG_EAGLE_TREE)
    body = json.loads(envs["PROFILE_EXTRA_BODY"])
    assert (body["start_step"], body["num_steps"], int(envs["NUM_PROMPTS"])) == (1013, 128, 856)


def test_sglang_plain_launch_keeps_its_capture_plan(tmp_path):
    envs = _materialized_profile(tmp_path, "sglang", "--mem-fraction-static 0.8")
    body = json.loads(envs["PROFILE_EXTRA_BODY"])
    assert (body["start_step"], body["num_steps"], int(envs["NUM_PROMPTS"])) == (6080, 128, 776)


@pytest.mark.parametrize("args_mode", ["append", "replace"])
def test_vllm_speculative_launch_reaches_the_profile_window(tmp_path, args_mode):
    """``replace`` drops the profiler flags, so the delay that ships is the one the restore re-adds."""
    spec = '--speculative-config {"method":"mtp","num_speculative_tokens":3}'
    plain = _materialized_profile(tmp_path, "vllm", "")
    envs = _materialized_profile(tmp_path, "vllm", spec, args_mode)
    assert "--profiler-config.delay_iterations 6080" in plain["EXTRA_VLLM_ARGS"]
    assert int(plain["NUM_PROMPTS"]) == 776
    args = envs["EXTRA_VLLM_ARGS"]
    assert args.count("delay_iterations") == 1
    assert f"--profiler-config.delay_iterations {6080 // 4}" in args
    assert int(envs["NUM_PROMPTS"]) == 824
    assert 6080 // 4 + 128 <= _steps_at_full_acceptance(envs, 4) // 2


def test_an_operator_capture_window_is_left_as_written(tmp_path, monkeypatch):
    monkeypatch.setenv("HYPERLOOM_PROFILE_MAX_ITERS", "16")
    monkeypatch.setenv("HYPERLOOM_PROFILE_DELAY_ITERS", "40")
    body = json.loads(_materialized_profile(tmp_path, "sglang", _SGLANG_MTP)["PROFILE_EXTRA_BODY"])
    assert (body["start_step"], body["num_steps"]) == (40, 16)
