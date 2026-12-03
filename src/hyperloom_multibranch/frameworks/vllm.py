# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM as a session's framework: its installed package is read-only in a sandbox."""

from __future__ import annotations

from hyperloom_multibranch.frameworks.base import FrameworkTraits
from inference_suite.frameworks import Framework


class VLLM(FrameworkTraits):
    name = Framework.VLLM
    read_only_components = ("vllm",)
    prefix_cache_counters = ("prefix_cache_queries", "prefix_cache_hits")
    image_component = "vllm"


__all__ = ["VLLM"]
