# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the llama.cpp rocprofv3 profile: the registry's profiler backend and the shipped profile config."""

from __future__ import annotations

from pathlib import Path

import yaml

from hyperloom.frameworks import framework_registry as fr
from hyperloom.rounds.serving.server_lifecycle import resolve_lifecycle_params
from hyperloom.rounds.suite import config as suite_config


def test_framework_registry_declares_rocprofv3_for_llamacpp_only() -> None:
    assert fr.profiler_backend("llamacpp") is fr.ProfilerBackend.ROCPROF_V3
    assert fr.is_profiled("llamacpp") is True
    assert fr.torch_profiled("llamacpp") is False

    assert fr.profiler_backend("vllm") is fr.ProfilerBackend.TORCH
    assert fr.is_profiled("vllm") is True
    assert fr.torch_profiled("vllm") is True

    assert fr.profiler_backend("sglang") is fr.ProfilerBackend.TORCH
    assert fr.is_profiled("sglang") is True
    assert fr.torch_profiled("sglang") is True

    assert fr.profiler_backend("xdit") is fr.ProfilerBackend.TORCH
    assert fr.is_profiled("xdit") is True


def test_shipped_profile_llamacpp_yaml_translates_to_enabled_profile() -> None:
    cfg_path = (
        Path(fr.__file__).resolve().parents[1] / "rounds" / "configs" / fr.shipped_config_name("profile", "llamacpp")
    )
    assert cfg_path.is_file()
    doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    bench = doc["benchmark"]
    point = suite_config._point_of(bench, 3600.0, 3600.0)
    profile_cfg = suite_config._fixed_profile(bench, point)
    assert profile_cfg.enabled is True
    assert profile_cfg.delay_iters == 0
    assert profile_cfg.max_iters is not None and profile_cfg.max_iters > 0

    eligibility = resolve_lifecycle_params(cfg_path)
    assert eligibility["eligible"] is False
    assert "rocprofv3" in eligibility["reason"]
