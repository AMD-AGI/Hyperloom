# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""xDiT as a session's framework: its installed package is read-only in a sandbox, and the options of its CLI that
quantize the checkpoint's weights as it loads them set the served weights' precision."""

from __future__ import annotations

from hyperloom_multibranch.frameworks.base import FrameworkTraits
from inference_suite.frameworks import Framework


class XDiT(FrameworkTraits):
    name = Framework.XDIT
    read_only_components = ("xdit",)
    # Each quantizes the BF16 checkpoint's GEMM weights, or its text encoder's, at load; the VAE's dtype is its weights'.
    weight_precision_flags = {
        "--use_fp8_gemms": ("--use_fp8_gemms",),
        "--use_fp4_gemms": ("--use_fp4_gemms",),
        "--use_fp6_gemms": ("--use_fp6_gemms",),
        "--use_int8_gemms": ("--use_int8_gemms",),
        "--gemm_quantization": ("--gemm_quantization",),
        "--use_fp8_t5_encoder": ("--use_fp8_t5_encoder",),
        "--use_fp8_text_encoder": ("--use_fp8_text_encoder",),
        "--vae_dtype": ("--vae_dtype",),
    }


__all__ = ["XDiT"]
