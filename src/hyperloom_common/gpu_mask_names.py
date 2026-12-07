# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The environment variables that select which GPUs a ROCm process sees, in ROCm's precedence order."""

from __future__ import annotations

__all__ = ["GPU_MASK_ENV_NAMES", "HIP_LEVEL_MASK_NAMES", "ROCR_LEVEL_MASK_NAMES"]

#: ROCr level: slices the cards and renumbers them ``0..N-1``. ``HSA_VISIBLE_DEVICES`` is the legacy spelling.
ROCR_LEVEL_MASK_NAMES: tuple[str, ...] = ("ROCR_VISIBLE_DEVICES", "HSA_VISIBLE_DEVICES")
#: HIP level: indexes into whatever ROCr exposed. ``GPU_DEVICE_ORDINAL`` is the legacy HIP filter.
HIP_LEVEL_MASK_NAMES: tuple[str, ...] = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
GPU_MASK_ENV_NAMES: tuple[str, ...] = ROCR_LEVEL_MASK_NAMES + HIP_LEVEL_MASK_NAMES
