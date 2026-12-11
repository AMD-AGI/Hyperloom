# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Coverage for policy/gate.py pure helpers + PolicyGate path helpers: GPU-count probing,
lane ceilings and path allowlists.
"""

from __future__ import annotations

import subprocess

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


def test_detect_gpu_count_rocm_smi_fallback(monkeypatch) -> None:
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    class _CP:
        returncode = 0
        stdout = "GPU[0]\t: foo\nGPU[1]\t: bar\nother line\n"
        stderr = ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _CP())
    assert detect_gpu_count() == 2


def test_detect_gpu_count_rocm_smi_missing(monkeypatch) -> None:
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def _boom(*a, **k):
        raise FileNotFoundError("rocm-smi")

    monkeypatch.setattr(subprocess, "run", _boom)
    assert detect_gpu_count() == 0
