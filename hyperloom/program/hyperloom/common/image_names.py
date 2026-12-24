# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The environment variables that name the image a machine runs (:mod:`hyperloom.measure.pins` reads them)."""

from __future__ import annotations

__all__ = ["IMAGE_DIGEST_VAR", "IMAGE_REF_VAR"]

IMAGE_REF_VAR = "HYPERLOOM_ACTIVE_IMAGE_REF"
IMAGE_DIGEST_VAR = "HYPERLOOM_ACTIVE_IMAGE_DIGEST"
