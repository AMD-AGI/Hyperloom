# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The framework registry: each framework under the name a workload gives it, and what a sandbox applies of them."""

from __future__ import annotations

from pathlib import PurePosixPath

from hyperloom.measure.compile import COMPONENT_LAYOUTS
from hyperloom.sandbox.local_sandbox import SGLANG_JIT_CACHE_ENV
from hyperloom_multibranch.frameworks import FRAMEWORK_TRAITS, read_only_components, sandbox_env
from inference_suite.frameworks import Framework


def test_every_registered_framework_is_named_as_a_workload_names_it() -> None:
    assert set(FRAMEWORK_TRAITS) <= {framework.value for framework in Framework}
    assert all(FRAMEWORK_TRAITS[name].name == name for name in FRAMEWORK_TRAITS)


def test_a_sandbox_keeps_sglang_and_vllm_read_only_and_each_is_a_known_component() -> None:
    assert read_only_components() == ("sglang", "vllm")
    assert set(read_only_components()) <= set(COMPONENT_LAYOUTS)


def test_a_sandbox_puts_sglangs_jit_cache_below_the_cache_directory_it_is_given() -> None:
    assert sandbox_env(PurePosixPath("/scratch/cache")) == {SGLANG_JIT_CACHE_ENV: "/scratch/cache/sglang-jit"}
