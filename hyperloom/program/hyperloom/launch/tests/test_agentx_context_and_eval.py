# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""AgentX context-window and eval-opt-out wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from hyperloom.launch.server_args import (
    WorkloadTokenWindow,
    inject_sglang_context_length,
)

_NATIVE = 262144


def _model_dir(tmp_path: Path, max_pos: int | None = _NATIVE) -> str:
    d = tmp_path / "model"
    d.mkdir()
    cfg: dict[str, object] = {"model_type": "qwen3_5_moe_text"}
    if max_pos is not None:
        cfg["max_position_embeddings"] = max_pos
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return str(d)


def _clear(monkeypatch):
    monkeypatch.delenv("HYPERLOOM_BENCHMARK_CONFIG", raising=False)
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)


@pytest.fixture
def native_benchmark(tmp_path):
    """A canonical AgentX point; individual tests choose whether to activate it."""
    path = tmp_path / "agentx.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "framework": "sglang",
                    "model": "Qwen/Qwen3-0.6B",
                    "precision": "bf16",
                    "runner_type": "mi355x",
                    "docker_image": "example/sglang:pinned",
                    "agentx": {"enabled": True, "mode": "canonical"},
                    "envs": {"TP": "1", "EP_SIZE": "1", "CONC": "8"},
                }
            }
        )
    )
    return path


# --- MAX_MODEL_LEN resolution -------------------------------------------------


def _dataset_session(tmp_path, monkeypatch, bound: bool) -> None:
    """Name a prompt dataset the way an operator does: exported, or in the envs of the bound benchmark YAML."""
    _clear(monkeypatch)
    if not bound:
        monkeypatch.setenv("DATASET_PATH", "/data/prompts.jsonl")
        return
    monkeypatch.delenv("DATASET_PATH", raising=False)
    config = tmp_path / "benchmark.yaml"
    config.write_text(json.dumps({"benchmark": {"envs": {"DATASET_PATH": "/data/prompts.jsonl"}}}), encoding="utf-8")
    monkeypatch.setenv("HYPERLOOM_BENCHMARK_CONFIG", str(config))


# --- sglang --context-length --------------------------------------------------


def test_sglang_context_synthetic_path_unchanged(tmp_path, monkeypatch):
    """AgentX OFF still clamps to max(ISL+OSL+headroom, floor)."""
    _clear(monkeypatch)
    out = inject_sglang_context_length(
        "", "sglang", _model_dir(tmp_path), WorkloadTokenWindow(1024, 1024, max_model_len=6144)
    )
    assert out.strip() == "--context-length 6144"


def test_sglang_context_agentx_skips_isl_osl_cap(native_benchmark, tmp_path, monkeypatch):
    """AgentX ON sizes the window off the model, not the placeholder ISL/OSL."""
    _clear(monkeypatch)
    monkeypatch.setenv("HYPERLOOM_BENCHMARK_CONFIG", str(native_benchmark))
    out = inject_sglang_context_length(
        "", "sglang", _model_dir(tmp_path), WorkloadTokenWindow(1024, 1024, max_model_len=_NATIVE)
    )
    assert out.strip() == f"--context-length {_NATIVE}"


def test_sglang_context_dataset_skips_isl_osl_cap(tmp_path, monkeypatch):
    _dataset_session(tmp_path, monkeypatch, bound=False)
    out = inject_sglang_context_length("", "sglang", _model_dir(tmp_path), WorkloadTokenWindow(1024, 1024))
    assert out.strip() == f"--context-length {_NATIVE}"


def test_sglang_context_agentx_still_honours_explicit_ceiling(native_benchmark, tmp_path, monkeypatch):
    """An explicit MAX_MODEL_LEN ceiling keeps clamping under AgentX."""
    _clear(monkeypatch)
    monkeypatch.setenv("HYPERLOOM_BENCHMARK_CONFIG", str(native_benchmark))
    out = inject_sglang_context_length(
        "", "sglang", _model_dir(tmp_path), WorkloadTokenWindow(1024, 1024, max_model_len=131072)
    )
    assert out.strip() == "--context-length 131072"


def test_sglang_context_non_sglang_untouched(native_benchmark, tmp_path, monkeypatch):
    """vLLM runs never receive --context-length, AgentX or not."""
    _clear(monkeypatch)
    monkeypatch.setenv("HYPERLOOM_BENCHMARK_CONFIG", str(native_benchmark))
    assert inject_sglang_context_length("", "vllm", _model_dir(tmp_path), WorkloadTokenWindow(1024, 1024)) == ""


# --- eval opt-out -------------------------------------------------------------
