# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ATOM as a session's framework: its installed package is read-only in a sandbox, InferenceX names its launch scripts
after it, and some launch flags of its server set the served weights' precision."""

from __future__ import annotations

from hyperloom_multibranch.frameworks.base import FrameworkTraits
from inference_suite.frameworks import Framework


class ATOM(FrameworkTraits):
    name = Framework.ATOM
    read_only_components = ("atom",)
    inferencex_script_infix = "_atom"
    # Its online quantization quantizes the weights as it loads them; its parser keeps the ``_`` of the option's name.
    weight_precision_flags = {
        "the checkpoint": ("--model",),
        "--online-quant-config": ("--online_quant_config",),
    }
    config_override_flags = ("--hf-overrides",)


__all__ = ["ATOM"]
