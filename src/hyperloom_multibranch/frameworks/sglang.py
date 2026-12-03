# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""SGLang as a session's framework: its installed package is read-only in a sandbox, its JIT kernel cache is kept on
the sandbox's own disk, some of its variables need a server flag off, and its images build ``sgl_kernel`` from the
checkout they install SGLang from."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePath

from hyperloom.sandbox.local_sandbox import SGLANG_JIT_CACHE_ENV
from hyperloom_multibranch.frameworks.base import FrameworkTraits
from inference_suite.frameworks import Framework

#: SGLang's JIT kernel cache, below a sandbox's local directory.
JIT_CACHE_DIRNAME = "sglang-jit"


class SGLang(FrameworkTraits):
    name = Framework.SGLANG
    read_only_components = ("sglang",)
    flag_conflicts = {
        # The Qwen3.8 monokernel replaces ReplaySSM's linear-attention spec path, whose server asserts with both on.
        "SGLANG_ENABLE_QWEN4_MONOKERNEL": ("--enable-linear-replayssm-spec",),
    }
    image_component = "sgl_kernel"
    image_checkout = Path("/sgl-workspace/sglang")
    commit_env = "HYPERLOOM_BUILD_SGLANG_REF"

    # SGLang looks every prompt token up.
    prefix_cache_counters = ("prompt_tokens_total", "cached_tokens_total")

    def sandbox_env(self, local_dir: PurePath) -> Mapping[str, str]:
        # SGLang publishes a JIT build by renaming a directory, which a network file system refuses while it holds an
        # open file.
        return {SGLANG_JIT_CACHE_ENV: str(local_dir / JIT_CACHE_DIRNAME)}


__all__ = ["JIT_CACHE_DIRNAME", "SGLang"]
