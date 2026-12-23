# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the llama.cpp rocprofv3 profile: the registry's profiler backend and the shipped profile config."""

from __future__ import annotations

from pathlib import Path

import yaml

from hyperloom.frameworks import framework_registry as fr
from inference_suite.frameworks import Framework, framework_facts
from hyperloom.rounds.serving.server_lifecycle import resolve_lifecycle_params
from hyperloom.rounds.suite import config as suite_config


def test_llamacpp_alone_runs_under_rocprofv3_and_not_the_torch_profiler() -> None:
    def wrapper(framework: str) -> str | None:
        profiler = framework_facts(Framework(framework)).profiler
        return None if profiler is None else profiler.wrapper

    assert (wrapper("llamacpp"), fr.torch_profiled("llamacpp")) == ("rocprofv3", False)
    for framework in ("vllm", "sglang", "xdit"):
        assert (wrapper(framework), fr.torch_profiled(framework)) == (None, True)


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
