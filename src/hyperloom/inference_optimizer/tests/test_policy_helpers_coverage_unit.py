# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU-count probing: a visible-device mask, when one is set, decides the count."""

from __future__ import annotations

from hyperloom_common.visible_devices import detect_gpu_count


# -- detect_gpu_count ------------------------------------------------------
def test_detect_gpu_count_env_mask(monkeypatch) -> None:
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1,2")
    assert detect_gpu_count() == 3


def test_detect_gpu_count_empty_mask_returns_zero(monkeypatch) -> None:
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    assert detect_gpu_count() == 0
