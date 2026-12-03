# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The framework registry: each framework under the name a workload gives it, and what a sandbox applies of them."""

from __future__ import annotations

from pathlib import PurePosixPath

from hyperloom.measure.compile import COMPONENT_LAYOUTS
from hyperloom.sandbox.local_sandbox import SGLANG_JIT_CACHE_ENV
from hyperloom_multibranch.frameworks import FRAMEWORK_TRAITS, read_only_components, sandbox_env
from inference_suite.frameworks import Framework


def test_every_registered_framework_is_found_by_the_framework_a_workload_names() -> None:
    assert all(FRAMEWORK_TRAITS[name].name is name for name in FRAMEWORK_TRAITS)
    assert FRAMEWORK_TRAITS[Framework("sglang")].name is Framework.SGLANG


def test_a_sandbox_keeps_sglang_and_vllm_read_only_and_each_is_a_known_component() -> None:
    assert read_only_components() == ("sglang", "vllm")
    assert set(read_only_components()) <= set(COMPONENT_LAYOUTS)


def test_a_sandbox_puts_sglangs_jit_cache_below_the_cache_directory_it_is_given() -> None:
    assert sandbox_env(PurePosixPath("/scratch/cache")) == {SGLANG_JIT_CACHE_ENV: "/scratch/cache/sglang-jit"}
