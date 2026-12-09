# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A generated tuner script runs on the device mask it inherits, and pins its own card only when it inherits none."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import pytest

from kernelforge.workflows.gemm_tune.tuners.vllm_dense_tunableop import _TUNABLEOP_SCRIPT_TEMPLATE
from kernelforge.workflows.gemm_tune.utils import run_subprocess


def _masks_seen(tmp_path: Path) -> str:
    """The HIP and CUDA masks the dense TunableOp script has set when it reaches its tuning settings."""
    script = _TUNABLEOP_SCRIPT_TEMPLATE.format_map(defaultdict(str, gpu_id="3"))
    head = script[: script.index('os.environ["PYTORCH_TUNABLEOP_ENABLED"]')]
    probe = head + "print(os.environ.get('HIP_VISIBLE_DEVICES'), os.environ.get('CUDA_VISIBLE_DEVICES'))\n"
    rc, out, _err = run_subprocess([sys.executable, "-c", probe], cwd=tmp_path, timeout_s=60)
    assert rc == 0
    return out.rstrip("\n")


@pytest.mark.parametrize(
    ("hip", "cuda", "seen"),
    [
        ("0,1", None, "0,1 None"),
        (None, "2", "None 2"),
        ("", None, " None"),
        (None, None, "3 None"),
    ],
)
def test_the_script_keeps_an_inherited_mask(
    hip: str | None, cuda: str | None, seen: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in (("HIP_VISIBLE_DEVICES", hip), ("CUDA_VISIBLE_DEVICES", cuda)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    assert _masks_seen(tmp_path) == seen
