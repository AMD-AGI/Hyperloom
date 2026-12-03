# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A point YAML translated into a suite config: the server it launches, the workload it sends and what it refuses.

The launch the translation must produce is spelled out per framework: the base's defaults with the point's
``EXTRA_<FW>_ARGS`` on top, its knobs as config fields rather than server environment, and the GPUs masked by
``ROCR_VISIBLE_DEVICES`` (with ``HIP_VISIBLE_DEVICES`` numbering them from 0).
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import yaml

from hyperloom.orchestrator.actions.executors._suite.config import RoundSettings, suite_config
from hyperloom.orchestrator.actions.executors.workload._workload_envs import (
    BenchmarkTarget,
    materialize_config_with_envs,
)
from hyperloom.orchestrator.state.tests._session_base import freeze_base
from inference_suite import LaunchQuery, SourceSnapshot, resolve_base
from inference_suite.argv import argv_flag_occurrences, canonical_flag_name, normalize_argv
from inference_suite.compose import READY_TIMEOUT_SEC, RoundFacts, compose
from inference_suite.contracts import (
    BaseLaunch,
    ConfigError,
    GpuTelemetry,
    Lifecycle,
    LifecycleMode,
    RunPaths,
    SuiteConfig,
    Telemetry,
    Workload,
    WorkloadKind,
)
from inference_suite.contracts.launch import Launch, VersionCheck
from inference_suite.recipe.resolve import UnreadSource

_MODEL = "/models/Qwen3-8B"
_MODEL_ID = "Qwen/Qwen3-8B"
_SHA = "0" * 64
_EXTRA = {
    "sglang": ("EXTRA_SGLANG_ARGS", "--context-length 8192 --cuda-graph-max-bs 64"),
    "vllm": ("EXTRA_VLLM_ARGS", "--max-num-seqs 64 --gpu-memory-utilization 0.9"),
    "atom": ("EXTRA_ATOM_ARGS", "--trust-remote-code"),
    "llamacpp": ("EXTRA_LLAMACPP_ARGS", "-np 4"),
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
    """``point`` as the main flow writes it: the base's args below its own, the base's variables under its own."""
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


def test_hierarchical_cache_drops_a_base_radix_cache_switch_as_sglangs_launcher_does() -> None:
    base = _base("sglang")
    base = replace(base, args=(*base.args, "--disable-radix-cache"))
    point = _seeded(_point("sglang", EXTRA_SGLANG_ARGS="--context-length 8192 --enable-hierarchical-cache"), base)
    launch = _launch(suite_config(point, base, _settings()), base)

    assert "--disable-radix-cache" not in launch.argv
    assert "--enable-hierarchical-cache" in launch.argv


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


def test_a_vllm_profile_point_opens_the_window_its_profiler_flags_bound() -> None:
    args = "--max-num-seqs 64 --profiler-config.delay_iterations 8 --profiler-config.max_iterations=128"
    config = suite_config(_profile_point("vllm", EXTRA_VLLM_ARGS=args), _base("vllm"), _settings())

    assert (config.profile.delay_iters, config.profile.max_iters, config.profile.start_body) == (8, 128, None)


def test_an_atom_profile_point_captures_its_whole_profiled_pass() -> None:
    config = suite_config(_profile_point("atom"), _base("atom"), _settings())

    assert (config.profile.delay_iters, config.profile.max_iters, config.profile.num_prompts) == (0, 96, 96)


#: What the AgentX switch writes into an MLPerf point (``_agentx_switch.apply_agentx_switch``).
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
    "EXTRA_SGLANG_ARGS": "--context-length 8192 --served-model-name kimi-k3",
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
    assert "--served-model-name" not in config.server.user.args_add
    launch = _launch(config, base)
    assert launch.argv[launch.argv.index("--served-model-name") + 1] == "kimi-k3"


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


def test_a_point_of_a_session_whose_base_occupies_more_cards_than_its_tp_is_pinned_on_the_base_s_cards(
    tmp_path, monkeypatch
) -> None:
    session = tmp_path / "session"
    base = _base("sglang")
    freeze_base(session, replace(base, args=(*base.args, "--dp-size", "2")))
    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(session))
    for name in ("INFERENCE_OPTIMIZER_SERVER_ARGS", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    recipe = _point("sglang")
    del recipe["benchmark"]["envs"]["ROCR_VISIBLE_DEVICES"]
    source = tmp_path / "recipe.yaml"
    source.write_text(yaml.safe_dump(recipe), encoding="utf-8")

    point = materialize_config_with_envs(source, tmp_path / "point", target=BenchmarkTarget(model_path=_MODEL))
    envs = yaml.safe_load(point.read_text(encoding="utf-8"))["benchmark"]["envs"]

    assert (envs["TP"], envs["ROCR_VISIBLE_DEVICES"]) == (2, "0,1,2,3")
    assert "--dp-size 2" in envs["EXTRA_SGLANG_ARGS"]
