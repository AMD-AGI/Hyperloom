# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The environment variables a host declares its framework image with.

Nothing inside a container states its own image, so the operator or the hosting layer sets both.
"""

from __future__ import annotations

IMAGE_REF_VAR = "HYPERLOOM_ACTIVE_IMAGE_REF"
IMAGE_DIGEST_VAR = "HYPERLOOM_ACTIVE_IMAGE_DIGEST"

__all__ = ["IMAGE_DIGEST_VAR", "IMAGE_REF_VAR"]
