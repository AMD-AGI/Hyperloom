# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A point YAML translated into a suite config: the server it launches, the workload it sends and what it refuses.

The launch the translation must produce is spelled out per framework: the base's defaults with the point's
``EXTRA_<FW>_ARGS`` on top, its knobs as config fields rather than server environment, and the GPUs masked by
``ROCR_VISIBLE_DEVICES`` (with ``HIP_VISIBLE_DEVICES`` numbering them from 0).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from hyperloom.common.env_safety import is_allowed_variant_env_key
from hyperloom.rounds.grid.grid_base import GridVariant, apply_variant_env
from hyperloom.rounds.suite.config import RoundSettings, fixed_workload, suite_config
from hyperloom.rounds.suite.rounds import point_server
from hyperloom.rounds.workload.workload_envs import (
    BenchmarkTarget,
    LaunchLayer,
    materialize_config_with_envs,
    MaterializeOptions,
    WorkloadShape,
)
from hyperloom.launch.tests._frozen_base import freeze_base
from inference_suite import LaunchQuery, SourceSnapshot, resolve_base
from inference_suite.argv import argv_flag_occurrences, canonical_flag_name, normalize_argv
from inference_suite.compose import READY_TIMEOUT_SEC, RoundFacts, compose
from inference_suite.contracts import (
    BaseLaunch,
    ConfigError,
    GpuTelemetry,
    Lifecycle,
    LifecycleMode,
    PromptDataset,
    RunPaths,
    SuiteConfig,
    Telemetry,
    Workload,
    WorkloadKind,
)
from inference_suite.contracts.launch import Launch, LayerSource, VersionCheck
from inference_suite.load.fixed import client_refusal
from inference_suite.recipe.resolve import UnreadSource

_MODEL = "/models/Qwen3-8B"
_MODEL_ID = "Qwen/Qwen3-8B"
_SHA = "0" * 64
_EXTRA = {
    "sglang": ("EXTRA_SGLANG_ARGS", "--context-length 8192 --cuda-graph-max-bs 64"),
    "vllm": ("EXTRA_VLLM_ARGS", "--max-num-seqs 64 --gpu-memory-utilization 0.9"),
    "atom": ("EXTRA_ATOM_ARGS", "--trust-remote-code"),
    "llamacpp": ("EXTRA_LLAMACPP_ARGS", "-np 4"),
    "loom": ("EXTRA_LOOM_ARGS", "--workers=4"),
}
_PYTHON = "/opt/venv/bin/python"
_SGLANG_ENTRY = (_PYTHON, "-m", "sglang.launch_server")
_VLLM_ENTRY = (_PYTHON, "-m", "vllm.entrypoints.cli.main", "serve")
_ATOM_ENTRY = (_PYTHON, "-m", "atom.entrypoints.openai_server")
_SERVED = ("--model", _MODEL, "--host", "127.0.0.1", "--port", "8888", "--served-model-name", _MODEL)
_SGLANG_ARGV = (
    *("--trust-remote-code", "--mem-fraction-static", "0.8", "--tensor-parallel-size", "2"),
    *("--context-length", "8192", "--cuda-graph-max-bs", "64", "--model-path", _MODEL, "--host", "127.0.0.1"),
    *("--port", "8888", "--served-model-name", _MODEL, "--enable-metrics"),
)
_VLLM_ARGV = (
    *("--trust-remote-code", "--tensor-parallel-size", "2", "--max-model-len", "8192", "--max-num-seqs", "64"),
    *("--gpu-memory-utilization", "0.9", *_SERVED),
)
_ATOM_ARGV = (
    *("-tp", "2", "--max-model-len", "8192", "--trust-remote-code", "--model", _MODEL, "--host", "127.0.0.1"),
    *("--server-port", "8888", "--served-model-name", _MODEL),
)
#: The server environment every framework gets from ``_point``: its non-knob variables and the round's GPU masks.
_POINT_ENV = {
    "PATH": "/opt/venv/bin:/usr/bin",
    "AITER_LOG_TUNED_CONFIG": "1",
    "ROCR_VISIBLE_DEVICES": "4,5",
    "HIP_VISIBLE_DEVICES": "0,1",
}
#: The guard's hold on each framework's own ready timeout, and on SGLang's wait for core dumps; ATOM has neither.
_SGLANG_READY = {"SGLANG_WARMUP_TIMEOUT": str(READY_TIMEOUT_SEC), "SGLANG_CUDA_COREDUMP_BEFORE_CRASH": "0"}
_VLLM_READY = {"VLLM_ENGINE_READY_TIMEOUT_S": str(READY_TIMEOUT_SEC)}
#: (server command under the framework python, argv after it, server environment) per framework and board.
_LAUNCH = {
    ("sglang", "mi300x"): (
        _SGLANG_ENTRY,
        _SGLANG_ARGV,
        {"SGLANG_USE_AITER": "1", "SGLANG_AITER_MLA_PERSIST": "1", **_SGLANG_READY},
    ),
    ("sglang", "mi355x"): (_SGLANG_ENTRY, _SGLANG_ARGV, {"SGLANG_USE_AITER": "1", **_SGLANG_READY}),
    ("vllm", "mi300x"): (_VLLM_ENTRY, _VLLM_ARGV, {"VLLM_ROCM_USE_AITER": "1", **_VLLM_READY}),
    ("vllm", "mi355x"): (_VLLM_ENTRY, _VLLM_ARGV, {"VLLM_ROCM_USE_AITER": "1", **_VLLM_READY}),
    ("atom", "mi300x"): (_ATOM_ENTRY, _ATOM_ARGV, {}),
    ("atom", "mi355x"): (_ATOM_ENTRY, _ATOM_ARGV, {}),
}


def _point_envs(framework: str) -> dict[str, str]:
    extra_name, extra = _EXTRA[framework]
    return {
        "TP": "2", "CONC": "64", "ISL": "1024", "OSL": "1024", "RANDOM_RANGE_RATIO": "1", "MAX_MODEL_LEN": "8192",
        "NUM_PROMPTS": "640", "NUM_WARMUPS": "8", "RUN_EVAL": "true", "ROCR_VISIBLE_DEVICES": "4,5",
        "PORT": "8888", "BENCH_TRUST_REMOTE_CODE": "1", "PATH": "/opt/venv/bin:/usr/bin",
        "AITER_LOG_TUNED_CONFIG": "1", extra_name: extra,
    }  # fmt: skip


def _point(framework: str, **envs: str) -> dict:
    return {
        "benchmark": {
            "framework": framework,
            "model": _MODEL,
            "envs": {**_point_envs(framework), **envs},
            "timeout_seconds": 7200,
            "profiler": {"torch_profiler": {"enabled": False}},
        }
    }


def _seeded(point: dict, base: BaseLaunch) -> dict:
    """``point`` as :mod:`hyperloom.measure.points` writes it: the base's args below its own, the base's variables
    under its own."""
    envs = point["benchmark"]["envs"]
    name = _EXTRA[point["benchmark"]["framework"]][0]
    envs[name] = " ".join((*base.args, envs.get(name, "")))
    for variable, value in base.env.items():
        envs.setdefault(variable, value)
    return point


def _base(framework: str, board: str = "mi355x", tp: int = 2) -> BaseLaunch:
    snapshot = SourceSnapshot(None, 1_793_000_000, unread=UnreadSource("InferenceX", "offline"))
    gfx = {"mi300x": "gfx942", "mi355x": "gfx950"}[board]
    query = LaunchQuery(_MODEL_ID, framework, board, Workload.FIXED, (64,), isl=1024, osl=1024, tp=tp, gfx=gfx)
    base = resolve_base(query, snapshot, gpus=8)
    assert isinstance(base, BaseLaunch), base
    return base


def _settings(mode: LifecycleMode = LifecycleMode.OWN) -> RoundSettings:
    return RoundSettings(
        base_path="/session/base_launch.json",
        paths=RunPaths("/session/runs/r0", "/tools", _SHA),
        framework_python=_PYTHON,
        lifecycle=Lifecycle(mode, None if mode is LifecycleMode.OWN else "/session/server"),
        telemetry=Telemetry(GpuTelemetry(True, 1.0), kv=True),
        silence_sec=600,
        env_inherit=("HOME",),
    )


def _launch(config: SuiteConfig, base: BaseLaunch) -> Launch:
    launch = compose(config, base, RoundFacts(_SHA, "0.0.0", VersionCheck.NOT_APPLICABLE))
    assert isinstance(launch, Launch), launch
    return launch


def _flags(argv: tuple[str, ...]) -> set[tuple[str, tuple[str, ...]]]:
    """Each flag the server applies -- the last of its spellings -- with its values."""
    tokens = normalize_argv(argv)
    flags: dict[str, tuple[str, ...]] = {}
    starts = [index for index, token in enumerate(tokens) if argv_flag_occurrences([token])]
    for start, end in zip(starts, [*starts[1:], len(tokens)], strict=True):
        flags[canonical_flag_name(tokens[start])] = tokens[start + 1 : end]
    return set(flags.items())


@pytest.mark.parametrize(("framework", "board"), sorted(_LAUNCH))
def test_the_translated_launch_is_the_base_under_the_points_server_layer(framework: str, board: str) -> None:
    base = _base(framework, board)
    launch = _launch(suite_config(_seeded(_point(framework), base), base, _settings()), base)
    entry, argv, env = _LAUNCH[(framework, board)]

    assert launch.entrypoint == entry
    assert _flags(launch.argv[len(entry) :]) == _flags(argv)
    assert dict(launch.env) == {**env, **_POINT_ENV}


@pytest.mark.parametrize(
    ("framework", "name"), [("vllm", "VLLM_ENGINE_READY_TIMEOUT_S"), ("sglang", "SGLANG_WARMUP_TIMEOUT")]
)
def test_a_base_that_raises_the_ready_timeout_still_composes_a_fixed_round(framework: str, name: str) -> None:
    """Recipes raise the framework's own ready timeout for a slow start; the point seeded from such a base re-states it
    in the round's user layer, and the guard's value replaces it there as it does the base's."""
    base = _base(framework)
    base = replace(base, env={**base.env, name: "7200"})
    launch = _launch(suite_config(_seeded(_point(framework), base), base, _settings()), base)

    entry = {entry.name: entry for entry in launch.env_sources}[name]
    assert (entry.value, entry.source) == (str(READY_TIMEOUT_SEC), LayerSource.GUARD)


def test_the_point_knobs_become_the_config_fields() -> None:
    config = suite_config(
        _point("sglang", HYPERLOOM_EVAL_LIMIT="200"),
        _base("sglang"),
        _settings(),
    )

    assert config.workload is WorkloadKind.FIXED
    fixed = config.fixed
    assert (fixed.concurrency, fixed.isl, fixed.osl, fixed.random_range_ratio) == (64, 1024, 1024, 1.0)
    assert (fixed.num_prompts, fixed.num_warmups, fixed.seed, fixed.warmup_seed) == (640, 8, 0, 1)
    assert (fixed.tokenizer_mode, fixed.trust_remote_code) == ("auto", True)
    assert (config.eval.enabled, config.eval.limit, config.eval.concurrency, config.eval.num_fewshot) == (
        True,
        200,
        64,
        5,
    )
    assert (config.eval.probe.enabled, config.eval.probe.min_samples, config.eval.probe.length_ratio) == (
        True,
        128,
        0.75,
    )
    assert (config.server.port, config.server.gpus, config.server.framework_python) == (
        8888,
        (4, 5),
        "/opt/venv/bin/python",
    )
    assert config.server.import_packages == ("aiter", "aiter_meta", "sgl_kernel")
    assert (config.deadlines.boot_sec, config.deadlines.round_sec, config.deadlines.silence_sec) == (7200, 7200, 600)
    assert config.server.base.digest == _base("sglang").digest()
    assert SuiteConfig.from_document(json.loads(json.dumps(config.to_document()))) == config


def test_the_fixed_workload_of_a_point_is_the_one_its_round_sends() -> None:
    point = _point("vllm", NUM_WARMUPS="16", HYPERLOOM_CLIENT_TOKENIZER_MODE="slow")

    assert fixed_workload(point) == suite_config(point, _base("vllm"), _settings()).fixed


def test_a_point_naming_a_prompt_dataset_sends_its_prompts_and_keeps_the_names_off_the_server() -> None:
    point = _point("vllm", DATASET_PATH="/data/prompts.jsonl")
    config = suite_config(point, _base("vllm"), _settings())

    assert config.fixed.dataset == PromptDataset("/data/prompts.jsonl")
    assert "DATASET_PATH" not in config.server.user.env_set
    assert fixed_workload(_point("vllm")).dataset is None


def test_a_prompt_dataset_the_operator_exports_reaches_the_materialized_point(tmp_path, monkeypatch) -> None:
    session = tmp_path / "session"
    base = freeze_base(session, _base("sglang"))
    monkeypatch.setenv("HYPERLOOM_CURRENT_SESSION_DIR", str(session))
    monkeypatch.setenv("DATASET_PATH", "/data/prompts.jsonl")
    source = tmp_path / "recipe.yaml"
    source.write_text(yaml.safe_dump(_point("sglang")), encoding="utf-8")
    point = materialize_config_with_envs(
        source,
        tmp_path / "point",
        target=BenchmarkTarget(model_path=_MODEL),
        options=MaterializeOptions(shape=WorkloadShape()),
    )

    config = suite_config(yaml.safe_load(point.read_text(encoding="utf-8")), base, _settings())
    assert config.fixed.dataset == PromptDataset("/data/prompts.jsonl")


def test_a_server_phase_point_boots_the_server_and_runs_no_load_or_eval() -> None:
    config = suite_config(_point("vllm", HYPERLOOM_RUN_PHASE="server"), _base("vllm"), _settings(LifecycleMode.BOOT))

    assert (config.workload, config.fixed, config.eval.enabled) == (WorkloadKind.NONE, None, False)
    assert "HYPERLOOM_RUN_PHASE" not in config.server.user.env_set


def test_an_eval_only_point_runs_the_eval_and_no_load_on_the_held_server() -> None:
    point = _point("vllm", RUN_EVAL="true", EVAL_ONLY="true")
    config = suite_config(point, _base("vllm"), _settings(LifecycleMode.REUSE))

    assert (config.workload, config.fixed, config.eval.enabled) == (WorkloadKind.NONE, None, True)
    assert "EVAL_ONLY" not in config.server.user.env_set


def test_without_a_gpu_mask_the_round_takes_the_first_tp_gpus() -> None:
    point = _point("sglang")
    del point["benchmark"]["envs"]["ROCR_VISIBLE_DEVICES"]

    assert suite_config(point, _base("sglang"), _settings()).server.gpus == (0, 1)


def test_a_round_takes_the_cards_its_topology_needs_from_the_front_of_a_wider_mask() -> None:
    point = _point("sglang", TP="1", ROCR_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", HYPERLOOM_ROCR_AUTOFILL="0,1,2,3,4,5,6,7")

    assert suite_config(point, _base("sglang", tp=1), _settings()).server.gpus == (0,)


def test_each_vllm_data_parallel_replica_takes_tp_cards_of_its_own() -> None:
    base = _base("vllm")
    base = replace(base, args=(*base.args, "--data-parallel-size", "2"))
    point = _point("vllm", ROCR_VISIBLE_DEVICES="2,3,4,5,6,7")

    assert suite_config(point, base, _settings()).server.gpus == (2, 3, 4, 5)


def test_a_mask_narrower_than_the_launch_is_refused() -> None:
    base = _base("vllm")
    base = replace(base, args=(*base.args, "--data-parallel-size", "2"))

    with pytest.raises(ConfigError, match="ROCR_VISIBLE_DEVICES='4,5' holds 2 GPUs; the launch needs 4"):
        suite_config(_point("vllm", ROCR_VISIBLE_DEVICES="4,5"), base, _settings())


def test_hierarchical_cache_drops_a_base_radix_cache_switch_as_sglangs_launcher_does() -> None:
    base = _base("sglang")
    base = replace(base, args=(*base.args, "--disable-radix-cache"))
    point = _seeded(_point("sglang", EXTRA_SGLANG_ARGS="--context-length 8192 --enable-hierarchical-cache"), base)
    launch = _launch(suite_config(point, base, _settings()), base)

    assert "--disable-radix-cache" not in launch.argv
    assert "--enable-hierarchical-cache" in launch.argv


def test_an_explicit_context_length_replaces_the_launcher_default() -> None:
    base = _base("vllm")
    point = _point("vllm", EXTRA_VLLM_ARGS="--max-model-len=16384")
    del point["benchmark"]["envs"]["MAX_MODEL_LEN"]
    launch = _launch(suite_config(point, base, _settings()), base)

    assert ("max-model-len", ("16384",)) in _flags(launch.argv[len(launch.entrypoint) :])
    assert launch.argv.count("--max-model-len") == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"framework": "vllm"}, "the point runs vllm, its base runs sglang"),
        ({"framework": "xdit"}, "the point runs xdit, its base runs sglang"),
        ({"benchmark_script": "mlperf_agentic_client.sh"}, "the harness scores its accuracy inline"),
        ({"profiler": {"torch_profiler": {"enabled": True}}}, "bounds no capture window"),
        ({"envs": {"PROFILE": "1"}}, "PROFILE without profiler.torch_profiler.enabled"),
        ({"envs": {"BENCHMARK_BASE_URL": "https://head:8888"}}, "is not http://<host>"),
        ({"envs": {"TP": "4"}}, "the point runs TP 4, its base runs 2"),
        ({"envs": {"CONC": None}}, "the point sets no CONC"),
        ({"envs": {"HYPERLOOM_EVAL_TASKS": "mmlu"}}, "evaluates 'mmlu'"),
        ({"timeout_seconds": 0}, "timeout_seconds must be a positive number"),
    ],
)
def test_a_point_the_translation_does_not_carry_is_refused(change: dict, message: str) -> None:
    point = _point("sglang")
    bench = point["benchmark"]
    for key, value in change.items():
        bench[key] = {**bench[key], **value} if key == "envs" else value

    with pytest.raises(ConfigError, match=message):
        suite_config(point, _base("sglang"), _settings())


def _profile_point(framework: str, **envs: str) -> dict:
    point = _point(framework, PROFILE="1", NUM_PROMPTS="96", **envs)
    point["benchmark"]["profiler"]["torch_profiler"]["enabled"] = True
    return point


def test_a_sglang_profile_point_opens_the_window_its_start_body_bounds() -> None:
    body = {"detailed_annotations": True, "start_step": 40, "num_steps": 16}
    config = suite_config(_profile_point("sglang", PROFILE_EXTRA_BODY=json.dumps(body)), _base("sglang"), _settings())

    profile = config.profile
    assert (profile.enabled, profile.num_prompts, profile.delay_iters, profile.max_iters) == (True, 96, 40, 16)
    assert profile.start_body == {"detailed_annotations": True}
    assert {"PROFILE", "PROFILE_EXTRA_BODY"}.isdisjoint(config.server.user.env_set)
    assert SuiteConfig.from_document(json.loads(json.dumps(config.to_document()))) == config


def test_a_vllm_profile_point_opens_the_window_its_profiler_flags_bound() -> None:
    args = "--max-num-seqs 64 --profiler-config.delay_iterations 8 --profiler-config.max_iterations=128"
    config = suite_config(_profile_point("vllm", EXTRA_VLLM_ARGS=args), _base("vllm"), _settings())

    assert (config.profile.delay_iters, config.profile.max_iters, config.profile.start_body) == (8, 128, None)


def test_an_atom_profile_point_captures_its_whole_profiled_pass() -> None:
    config = suite_config(_profile_point("atom"), _base("atom"), _settings())

    assert (config.profile.delay_iters, config.profile.max_iters, config.profile.num_prompts) == (0, 96, 96)


def test_a_point_naming_an_unknown_framework_is_refused_not_routed() -> None:
    point = _point("sglang")
    point["benchmark"]["framework"] = "tgi"

    with pytest.raises(ConfigError, match="not one inference_suite runs"):
        suite_config(point, _base("sglang"), _settings())


_PID_DIR = "/session/arm"


@pytest.mark.parametrize(
    ("block", "finds_server", "mode", "stop_after"),
    [
        (None, False, LifecycleMode.OWN, None),
        (None, True, LifecycleMode.OWN, None),
        ({"cleanup": False}, False, LifecycleMode.BOOT, None),
        ({"cleanup": True}, False, LifecycleMode.OWN, None),
        ({"cleanup": False}, True, LifecycleMode.REUSE, None),
        ({"cleanup": True}, True, LifecycleMode.REUSE, Path(_PID_DIR)),
    ],
)
def test_a_points_server_lifecycle_block_says_how_its_round_holds_the_server(
    tmp_path, block, finds_server, mode, stop_after
):
    point = _point("sglang")
    if block is not None:
        point["benchmark"]["server_lifecycle"] = {"enabled": True, "pid_dir": _PID_DIR, **block}
    path = tmp_path / "point.yaml"
    path.write_text(json.dumps(point), encoding="utf-8")

    server = point_server(path, finds_server=finds_server)

    assert server.lifecycle.mode is mode
    assert server.lifecycle.pid_dir == (_PID_DIR if mode in (LifecycleMode.BOOT, LifecycleMode.REUSE) else None)
    assert server.stop_after == stop_after


@pytest.mark.parametrize(
    ("point_url", "session_url", "address"),
    [
        (None, "http://10.0.0.2:30000", ("10.0.0.2", 30000)),
        ("http://head:8888/", "http://10.0.0.2:30000", ("head", 8888)),
        ("http://head", None, ("head", 80)),
    ],
)
def test_a_client_only_round_measures_the_external_server_and_samples_no_local_gpu(point_url, session_url, address):
    point = _point("sglang", **({} if point_url is None else {"BENCHMARK_BASE_URL": point_url}))

    config = suite_config(point, _base("sglang"), replace(_settings(LifecycleMode.BOOT), server_url=session_url))

    assert config.lifecycle == Lifecycle(LifecycleMode.EXTERNAL)
    assert (config.server.host, config.server.port) == address
    assert not config.telemetry.gpu.enabled
    assert "BENCHMARK_BASE_URL" not in config.server.user.env_set


def test_a_round_without_an_external_server_keeps_its_own_lifecycle_and_telemetry() -> None:
    config = suite_config(_point("sglang"), _base("sglang"), _settings(LifecycleMode.BOOT))

    assert config.lifecycle == _settings(LifecycleMode.BOOT).lifecycle
    assert (config.server.host, config.telemetry.gpu.enabled) == ("127.0.0.1", True)


#: What the AgentX switch writes into an MLPerf point (``agentx_switch.apply_agentx_switch``).
_MLPERF_ENVS = {
    "HYPERLOOM_AGENTIC_BACKEND": "mlperf",
    "MLPERF_AGENTIC_MODEL": "kimi-k3",
    "MLPERF_AGENTIC_FLOW": "smoke_test",
    "MLPERF_AGENTIC_HARDWARE": "mi355x",
    "MLPERF_ENDPOINTS_DIR": "/opt/mlperf-endpoints",
    "MLPERF_TOKENIZER_DIR": "/data/tokenizer",
    "AGENTIC_DATASET_PATH": "/data/agentic_combined_v6.jsonl",
    "AGENTIC_NUM_TRAJECTORIES": "150",
    "AGENTIC_CONCURRENCY": "16",
    "AGENTX_FAILED_REQUEST_THRESHOLD": "0.1",
    "MODEL": _MODEL,
    "FRAMEWORK": "sglang",
    "CONC": "16",
    "PORT": "30000",
    "RUN_EVAL": "false",
    "EXTRA_SGLANG_ARGS": "--context-length 8192",
}


def _mlperf_point(**envs: str | None) -> dict:
    point = _point("sglang", **_MLPERF_ENVS)
    point["benchmark"]["benchmark_script"] = "mlperf_agentic_client.sh"
    for name, value in envs.items():
        if value is None:
            point["benchmark"]["envs"].pop(name)
        else:
            point["benchmark"]["envs"][name] = value
    return point


def test_an_mlperf_point_runs_the_harness_against_a_server_serving_the_name_it_requests() -> None:
    base = _base("sglang")
    config = suite_config(_mlperf_point(), base, _settings())

    assert config.workload is WorkloadKind.MLPERF and config.mlperf is not None
    mlperf = config.mlperf
    assert (mlperf.concurrency, mlperf.trajectories, mlperf.flow, mlperf.hardware) == (16, 150, "smoke_test", "mi355x")
    assert (mlperf.dataset, mlperf.tokenizer) == ("/data/agentic_combined_v6.jsonl", "/data/tokenizer")
    assert mlperf.endpoints_dir == "/opt/mlperf-endpoints"
    assert config.server.served_model_name == mlperf.model == "kimi-k3"
    assert (config.server.port, config.lifecycle.mode, config.eval.enabled) == (30000, LifecycleMode.OWN, False)
    env = config.server.user.env_set
    assert not [name for name in env if name.startswith(("MLPERF_", "AGENTIC_", "AGENTX_"))]
    assert not {"HYPERLOOM_AGENTIC_BACKEND", "MODEL", "FRAMEWORK"} & set(env)
    assert env["SGLANG_TIMEOUT_KEEP_ALIVE"] == "900"
    launch = _launch(config, base)
    assert launch.argv[launch.argv.index("--served-model-name") + 1] == "kimi-k3"


def test_an_operator_keep_alive_is_kept() -> None:
    config = suite_config(_mlperf_point(SGLANG_TIMEOUT_KEEP_ALIVE="60"), _base("sglang"), _settings())

    assert config.server.user.env_set["SGLANG_TIMEOUT_KEEP_ALIVE"] == "60"


def test_an_mlperf_server_phase_point_boots_the_server_and_runs_no_harness() -> None:
    config = suite_config(_mlperf_point(HYPERLOOM_RUN_PHASE="server"), _base("sglang"), _settings(LifecycleMode.BOOT))

    assert (config.workload, config.mlperf) == (WorkloadKind.NONE, None)


def test_an_mlperf_server_phase_point_boots_the_server_its_measured_round_reuses() -> None:
    base = _base("sglang")
    boot = suite_config(_mlperf_point(HYPERLOOM_RUN_PHASE="server"), base, _settings(LifecycleMode.BOOT))
    reuse = suite_config(_mlperf_point(), base, _settings(LifecycleMode.REUSE))

    assert boot.server.served_model_name == reuse.server.served_model_name == "kimi-k3"
    assert _launch(boot, base).argv == _launch(reuse, base).argv


@pytest.mark.parametrize(
    ("envs", "bench", "message"),
    [
        (
            {"AGENTIC_DATASET_PATH": None, "MLPERF_TOKENIZER_DIR": None},
            {},
            "sets no AGENTIC_DATASET_PATH, MLPERF_TOKENIZER_DIR",
        ),
        ({"AGENTIC_CONCURRENCY": "8"}, {}, "AGENTIC_CONCURRENCY is not its CONC 16"),
        ({"RUN_EVAL": "true"}, {}, "scores its accuracy inline"),
        ({"BENCHMARK_BASE_URL": "http://head:30000"}, {}, "not the external server"),
        ({}, {"profiler": {"torch_profiler": {"enabled": True}}}, "an MLPerf round is not profiled"),
    ],
)
def test_an_mlperf_point_a_round_cannot_run_is_refused(envs: dict, bench: dict, message: str) -> None:
    point = _mlperf_point(**envs)
    point["benchmark"].update(bench)

    with pytest.raises(ConfigError, match=message):
        suite_config(point, _base("sglang"), _settings())


def test_the_points_rocr_mask_is_the_servers_gpus_and_its_fill_record_stays_out_of_the_server_env() -> None:
    point = _point("sglang", ROCR_VISIBLE_DEVICES="6,7", HYPERLOOM_ROCR_AUTOFILL="6,7")
    server = suite_config(point, _base("sglang"), _settings()).server

    assert server.gpus == (6, 7)
    assert "HYPERLOOM_ROCR_AUTOFILL" not in server.user.env_set


@pytest.mark.parametrize(
    ("layer", "gone", "kept"),
    [
        (LaunchLayer(remove_args=["--mem-fraction-static"]), "mem-fraction-static", "trust-remote-code"),
        (
            LaunchLayer(extra_server_args="--trust-remote-code --tensor-parallel-size 2", args_mode="replace"),
            "mem-fraction-static",
            "tensor-parallel-size",
        ),
    ],
    ids=["remove_args", "args_mode_replace"],
)
def test_a_point_that_drops_a_base_flag_launches_without_it(tmp_path, monkeypatch, layer, gone, kept) -> None:
    launch = _materialized_launch(tmp_path, monkeypatch, layer)
    flags = {name for name, _ in _flags(launch.argv[len(launch.entrypoint) :])}

    assert (gone in flags, kept in flags) == (False, True)


def test_a_point_that_drops_a_short_base_flag_keeps_the_one_spelled_in_the_other_case() -> None:
    base = _base("sglang")
    base = replace(base, args=(*base.args, "-c", "8192", "-C", "ff"))
    point = _seeded(_point("sglang"), replace(base, args=base.args[:-2]))

    config = suite_config(point, base, _settings())

    assert config.server.user.args_remove == ("-C",)
    assert "-c" in _launch(config, base).argv and "-C" not in _launch(config, base).argv


def test_a_point_that_unsets_a_base_variable_launches_without_it(tmp_path, monkeypatch) -> None:
    launch = _materialized_launch(tmp_path, monkeypatch, LaunchLayer(unset_envs=["SGLANG_USE_AITER"]))

    assert "SGLANG_USE_AITER" not in dict(launch.env)


def test_a_point_of_a_session_whose_base_occupies_more_cards_than_its_tp_is_pinned_on_the_base_s_cards(
    tmp_path, monkeypatch
) -> None:
    session = tmp_path / "session"
    base = _base("sglang")
    freeze_base(session, replace(base, args=(*base.args, "--dp-size", "2")))
    monkeypatch.setenv("HYPERLOOM_CURRENT_SESSION_DIR", str(session))
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    recipe = _point("sglang")
    del recipe["benchmark"]["envs"]["ROCR_VISIBLE_DEVICES"]
    source = tmp_path / "recipe.yaml"
    source.write_text(yaml.safe_dump(recipe), encoding="utf-8")

    point = materialize_config_with_envs(
        source,
        tmp_path / "point",
        target=BenchmarkTarget(model_path=_MODEL),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    envs = yaml.safe_load(point.read_text(encoding="utf-8"))["benchmark"]["envs"]

    assert (envs["TP"], envs["ROCR_VISIBLE_DEVICES"]) == (2, "0,1,2,3")
    assert "--dp-size 2" in envs["EXTRA_SGLANG_ARGS"]


def _materialized_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layer: LaunchLayer) -> Launch:
    """The launch a round composes from a point materialized on the session's frozen base."""
    session = tmp_path / "session"
    base = freeze_base(session, _base("sglang"))
    monkeypatch.setenv("HYPERLOOM_CURRENT_SESSION_DIR", str(session))
    recipe = _point("sglang")
    del recipe["benchmark"]["envs"]["EXTRA_SGLANG_ARGS"]
    source = tmp_path / "recipe.yaml"
    source.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    point = materialize_config_with_envs(
        source,
        tmp_path / "point",
        launch=layer,
        target=BenchmarkTarget(model_path=_MODEL),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    return _launch(suite_config(yaml.safe_load(point.read_text(encoding="utf-8")), base, _settings()), base)


def _program(tmp_path: Path) -> Path:
    program = tmp_path / "client.sh"
    program.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    program.chmod(0o755)
    return program


def test_a_point_naming_a_client_command_measures_and_scores_with_it(tmp_path: Path) -> None:
    program = _program(tmp_path)
    point = _point("vllm", HYPERLOOM_CLIENT_COMMAND=f"{program} --suite 'smoke run'")
    config = suite_config(point, _base("vllm"), _settings())

    client = config.fixed.client
    assert (client.program, client.args) == (str(program), ("--suite", "smoke run"))
    assert (config.fixed.num_warmups, config.eval.enabled) == (0, False)
    assert "HYPERLOOM_CLIENT_COMMAND" not in config.server.user.env_set
    assert SuiteConfig.from_document(json.loads(json.dumps(config.to_document()))) == config
    assert fixed_workload(point).client is None


@pytest.mark.parametrize("run_eval", ["true", "false"])
def test_a_client_command_scores_the_round_when_the_points_run_eval_asks_and_lm_eval_never_does(
    tmp_path: Path, run_eval: str
) -> None:
    point = _point("vllm", RUN_EVAL=run_eval, HYPERLOOM_CLIENT_COMMAND=str(_program(tmp_path)))
    config = suite_config(point, _base("vllm"), _settings())

    assert (config.fixed.client.evaluate, config.eval.enabled) == (run_eval == "true", False)


def test_a_point_without_a_client_command_configures_the_round_it_always_did(tmp_path: Path) -> None:
    config = suite_config(_point("vllm"), _base("vllm"), _settings())

    assert config.fixed.client is None and "client" not in config.to_document()["fixed"]
    assert (config.fixed.num_warmups, config.eval.enabled) == (8, True)


def test_an_eval_only_point_runs_inference_suites_eval_and_not_the_client_command(tmp_path: Path) -> None:
    point = _point("vllm", EVAL_ONLY="true", HYPERLOOM_CLIENT_COMMAND=str(_program(tmp_path)))
    config = suite_config(point, _base("vllm"), _settings())

    assert (config.fixed, config.eval.enabled) == (None, True)


def test_a_profile_point_keeps_the_inferencex_client_its_window_is_fitted_to(tmp_path: Path) -> None:
    point = _profile_point("atom", HYPERLOOM_CLIENT_COMMAND=str(_program(tmp_path)))
    config = suite_config(point, _base("atom"), _settings())

    assert (config.fixed.client, config.fixed.num_warmups) == (None, 8)


@pytest.mark.parametrize(
    ("command", "message"), [("'{program}", "names no program"), ("client.sh", "must be an absolute path")]
)
def test_a_client_command_the_point_cannot_name_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, message: str
) -> None:
    monkeypatch.chdir(tmp_path)
    point = _point("sglang", HYPERLOOM_CLIENT_COMMAND=command.format(program=_program(tmp_path)))

    with pytest.raises(ConfigError, match=message):
        suite_config(point, _base("sglang"), _settings())


def test_a_point_whose_harness_measures_its_own_load_refuses_a_client_command(tmp_path: Path) -> None:
    point = _point("sglang", RUN_EVAL="false", HYPERLOOM_CLIENT_COMMAND=str(_program(tmp_path)))
    point["benchmark"]["benchmark_script"] = "mlperf_agentic_client.sh"

    with pytest.raises(ConfigError, match="runs its own harness, not HYPERLOOM_CLIENT_COMMAND"):
        suite_config(point, _base("sglang"), _settings())


@pytest.mark.parametrize("eval_only", ["false", "true"])
def test_a_point_setting_a_client_command_and_a_prompt_dataset_is_refused(tmp_path: Path, eval_only: str) -> None:
    point = _point(
        "vllm",
        EVAL_ONLY=eval_only,
        HYPERLOOM_CLIENT_COMMAND=str(_program(tmp_path)),
        DATASET_PATH="/data/prompts.jsonl",
    )

    with pytest.raises(ConfigError, match="sets HYPERLOOM_CLIENT_COMMAND or DATASET_PATH, not both"):
        suite_config(point, _base("vllm"), _settings())


def test_a_candidate_can_neither_set_nor_unset_the_client_command() -> None:
    name = "HYPERLOOM_CLIENT_COMMAND"
    envs = {name: "session", "HSA_X": "1"}

    apply_variant_env(envs, GridVariant("candidate", unset_envs=[name, "HSA_X"]), None, None)

    assert envs == {name: "session"}
    assert is_allowed_variant_env_key("HSA_X") and not is_allowed_variant_env_key(name)


def _materialized_point(tmp_path: Path, name: str, launch: LaunchLayer = LaunchLayer()) -> dict:
    source = tmp_path / "recipe.yaml"
    source.write_text(yaml.safe_dump(_point("sglang")), encoding="utf-8")
    point = materialize_config_with_envs(
        source,
        tmp_path / name,
        launch=launch,
        target=BenchmarkTarget(model_path=_MODEL),
        options=MaterializeOptions(shape=WorkloadShape()),
    )
    return yaml.safe_load(point.read_text(encoding="utf-8"))


@pytest.fixture
def main_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setenv("HYPERLOOM_CURRENT_SESSION_DIR", str(tmp_path / "session"))
    monkeypatch.delenv("HYPERLOOM_CLIENT_COMMAND", raising=False)
    return monkeypatch


def test_the_main_flow_records_the_sessions_client_command_in_the_point(tmp_path, main_flow) -> None:
    program = _program(tmp_path)
    main_flow.setenv("HYPERLOOM_CLIENT_COMMAND", f"{program} --suite smoke")
    point = _materialized_point(tmp_path, "point")
    config = suite_config(point, _base("sglang"), _settings())

    assert point["benchmark"]["envs"]["HYPERLOOM_CLIENT_COMMAND"] == f"{program} --suite smoke"
    assert config.fixed.client.argv == (str(program), "--suite", "smoke")
    assert client_refusal(config.fixed) is None


def test_a_point_without_a_client_command_carries_none(tmp_path, main_flow) -> None:
    envs = _materialized_point(tmp_path, "point")["benchmark"]["envs"]

    assert "HYPERLOOM_CLIENT_COMMAND" not in envs


def test_a_candidates_launch_can_neither_set_nor_unset_the_sessions_client_command(tmp_path, main_flow) -> None:
    program, other = str(_program(tmp_path)), str(tmp_path / "other.sh")
    main_flow.setenv("HYPERLOOM_CLIENT_COMMAND", program)
    name = "HYPERLOOM_CLIENT_COMMAND"
    swapped, dropped = LaunchLayer(extra_envs={name: other}), LaunchLayer(unset_envs=[name])

    for label, launch in (("swapped", swapped), ("dropped", dropped)):
        assert _materialized_point(tmp_path, label, launch)["benchmark"]["envs"][name] == program
