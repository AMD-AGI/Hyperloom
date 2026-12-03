# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ATOM as a session's framework: InferenceX names its launch scripts after it."""

from __future__ import annotations

from hyperloom_multibranch.frameworks.base import FrameworkTraits
from inference_suite.frameworks import Framework


class ATOM(FrameworkTraits):
    name = Framework.ATOM
    inferencex_script_infix = "_atom"


__all__ = ["ATOM"]
