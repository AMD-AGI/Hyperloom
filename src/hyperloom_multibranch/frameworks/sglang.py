# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""SGLang as a session's framework: its installed package is read-only in a sandbox, and its JIT kernel cache is kept
on the sandbox's own disk."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePath

from hyperloom.sandbox.local_sandbox import SGLANG_JIT_CACHE_ENV
from hyperloom_multibranch.frameworks.base import FrameworkTraits
from inference_suite.frameworks import Framework

#: SGLang's JIT kernel cache, below a sandbox's local directory.
JIT_CACHE_DIRNAME = "sglang-jit"


class SGLang(FrameworkTraits):
    name = Framework.SGLANG
    read_only_components = ("sglang",)

    def sandbox_env(self, local_dir: PurePath) -> Mapping[str, str]:
        # SGLang publishes a JIT build by renaming a directory, which a network file system refuses while it holds an
        # open file.
        return {SGLANG_JIT_CACHE_ENV: str(local_dir / JIT_CACHE_DIRNAME)}


__all__ = ["JIT_CACHE_DIRNAME", "SGLang"]
