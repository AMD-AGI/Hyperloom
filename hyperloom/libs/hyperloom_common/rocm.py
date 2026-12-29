# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ROCm install the environment names."""

from __future__ import annotations

import os
from collections.abc import Mapping

# vLLM's ROCm build reads its toolchain root from CUDA_HOME too, so an image that sets it names the ROCm root there.
ROCM_ROOT_VARIABLES = ("ROCM_HOME", "CUDA_HOME", "ROCM_PATH", "HIP_PATH")
DEFAULT_ROCM_ROOT = "/opt/rocm"


def rocm_root(env: Mapping[str, str] | None = None) -> str:
    """The first of ``ROCM_HOME``, ``CUDA_HOME``, ``ROCM_PATH`` and ``HIP_PATH`` that is not blank, else ``/opt/rocm``."""
    source = os.environ if env is None else env
    return next(
        (value for name in ROCM_ROOT_VARIABLES if (value := (source.get(name) or "").strip())), DEFAULT_ROCM_ROOT
    )


__all__ = ["DEFAULT_ROCM_ROOT", "ROCM_ROOT_VARIABLES", "rocm_root"]
