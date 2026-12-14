# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""AgentX switch (``HYPERLOOM_AGENTX``) materialization tests."""

from __future__ import annotations

import json

import yaml

from hyperloom.rounds.workload import workload_envs as we

_AGENTX_ENV_KEYS = (
    "HYPERLOOM_AGENTX",
    "HYPERLOOM_AGENTIC_BACKEND",
    "AGENTX_DATASET",
    "AGENTX_CANONICAL_DATASET",
    "AGENTX_WARMUP_GRACE_PERIOD",
    "AGENTX_WARMUP_GRACE_CONC",
    "INFERENCE_OPTIMIZER_EXTRA_ENV",
    "AGENTX_MAX_CTX",
    "AGENTX_NUM_ENTRIES",
    "AGENTX_WARMUP_DURATION",
    "AGENTX_NUM_WARMUP_SESSIONS",
    "AGENTX_KEEP_SERVER",
    "AIPERF_BIN",
    "WEKA_LOADER_OVERRIDE",
    "RUN_EVAL",
    "MODEL_PATH",
    "PORT",
    "MLPERF_AGENTIC_FLOW",
    "AGENTIC_NUM_TRAJECTORIES",
    "AGENTIC_DATASET_PATH",
    "MLPERF_TOKENIZER_DIR",
)


def _clear_env(monkeypatch):
    for k in _AGENTX_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


def _write(path, **bench_extra):
    bench = {"framework": "vllm", "model": "/m", "envs": {}}
    bench.update(bench_extra)
    path.write_text(yaml.safe_dump({"benchmark": bench}), encoding="utf-8")
    return path


#: An AgentX session's rendering options: the mode is the session's, not the shell's.
_AGENTX_SESSION = we.MaterializeOptions(shape=we.WorkloadShape(benchmark_mode="agentx"))


def _materialize(src, out, **kw):
    kw.setdefault("options", we.MaterializeOptions(shape=we.WorkloadShape()))
    res = we.materialize_config_with_envs(src, out, **kw)
    return yaml.safe_load(res.read_text())["benchmark"]


# ── OFF path: zero regression ────────────────────────────────────────────────
def test_switch_off_keeps_the_point_script(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    src = _write(tmp_path / "base.yaml", benchmark_script="vllm_custom.sh")
    bench = _materialize(src, tmp_path / "out", target=we.BenchmarkTarget(gpu_type="mi300x", model_path="/m"))
    assert bench["benchmark_script"] == "vllm_custom.sh"
    assert not any(k.startswith("AGENTX") for k in bench.get("envs", {}))


def test_switch_off_no_agentx_leakage(tmp_path, monkeypatch):
    """OFF output must carry no trace of the AgentX feature."""
    _clear_env(monkeypatch)
    src = _write(tmp_path / "base.yaml")
    bench = _materialize(src, tmp_path / "out", target=we.BenchmarkTarget(gpu_type="mi300x", model_path="/m"))
    dumped = yaml.safe_dump(bench).lower()
    assert "aiperf" not in dumped
    assert "agentx" not in dumped
    assert "benchmark_script" not in bench


# ── ON path: authoritative overwrite + env injection ─────────────────────────


def _pin_extra_env(monkeypatch, **pins):
    """Pin as ``_export_operator_launch_shape`` does: each name in the environment, plus the handoff blob."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", json.dumps(pins))
    for name, value in pins.items():
        monkeypatch.setenv(name, value)


def test_switch_off_omits_workload_spec(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    src = _write(tmp_path / "base.yaml")
    bench = _materialize(src, tmp_path / "out", target=we.BenchmarkTarget(gpu_type="mi300x", model_path="/m"))
    assert "workload_spec" not in bench


# ── A3: parsing ──────────────────────────────────────────────────────────────


# ── Regression: the shared grid/baseline/profile rebuild path (E1 bug) ────────


def test_runtime_overrides_off_keeps_the_point_script(monkeypatch):
    _clear_env(monkeypatch)  # HYPERLOOM_AGENTX cleared => OFF
    from hyperloom.rounds.workload.benchmark_runtime import (
        apply_runtime_benchmark_overrides,
    )

    bench = {"framework": "vllm", "benchmark_script": "vllm_custom.sh"}
    apply_runtime_benchmark_overrides(bench, model_path="/m", gpu_type="mi300x")
    assert bench["benchmark_script"] == "vllm_custom.sh"


# ── Finding 1: framework injected so the wrapper delegates to the right builtin ─


def test_switch_on_mlperf_backend_pins_client_and_port(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("HYPERLOOM_AGENTIC_BACKEND", "mlperf")
    monkeypatch.setenv("CONC", "16")
    src = _write(tmp_path / "base.yaml", framework="sglang")
    bench = _materialize(
        src, tmp_path / "out", target=we.BenchmarkTarget(gpu_type="mi355x", model_path="/m"), options=_AGENTX_SESSION
    )
    assert bench["benchmark_script"] == "mlperf_agentic_client.sh"
    spec = bench.get("workload_spec") or {}
    assert spec.get("client") == "mlperf"
    assert spec.get("corpus") == "agentic_combined_v6"
    assert spec.get("num_entries") == 150
    assert spec.get("flow") == "smoke_test"
    assert bench["envs"]["PORT"] == "30000"
    assert bench["envs"]["HYPERLOOM_AGENTIC_BACKEND"] == "mlperf"
    assert bench["envs"]["AGENTIC_CONCURRENCY"] == "16"
    assert bench["envs"]["MLPERF_AGENTIC_MODEL"] == "kimi-k3"
    # Settled here once; the client requires them rather than defaulting its own.
    assert bench["envs"]["MLPERF_AGENTIC_FLOW"] == "smoke_test"
    assert bench["envs"]["AGENTIC_NUM_TRAJECTORIES"] == "150"
    assert "--served-model-name kimi-k3" in bench["envs"]["EXTRA_SGLANG_ARGS"]


def test_mlperf_hardware_names_the_session_label(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("HYPERLOOM_AGENTIC_BACKEND", "mlperf")
    monkeypatch.delenv("MLPERF_AGENTIC_HARDWARE", raising=False)
    monkeypatch.setenv("GPU_TYPE", "mi325x")
    src = _write(tmp_path / "base.yaml", framework="sglang")
    bench = _materialize(src, tmp_path / "out", target=we.BenchmarkTarget(model_path="/m"), options=_AGENTX_SESSION)
    assert bench["envs"]["MLPERF_AGENTIC_HARDWARE"] == "mi325x"


def test_mlperf_concurrency_follows_the_round_not_the_baseline(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("HYPERLOOM_AGENTIC_BACKEND", "mlperf")
    monkeypatch.setenv("AGENTIC_CONCURRENCY", "16")
    src = _write(
        tmp_path / "base.yaml",
        framework="sglang",
        envs={"CONC": 4, "AGENTIC_CONCURRENCY": "16"},
    )
    bench = _materialize(
        src,
        tmp_path / "out",
        target=we.BenchmarkTarget(gpu_type="mi355x", model_path="/models/kimi-k3"),
        options=_AGENTX_SESSION,
    )
    assert bench["envs"]["AGENTIC_CONCURRENCY"] == "4"
