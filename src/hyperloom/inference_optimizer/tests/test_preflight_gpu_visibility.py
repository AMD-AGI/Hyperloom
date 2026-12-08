# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the preflight GPU-visibility check."""

from __future__ import annotations

import pytest

from hyperloom.inference_optimizer.cli import preflight


def test_zero_visible_gpus_warn(monkeypatch, capsys):
    class _Proc:
        returncode = 0
        stdout = ""

    monkeypatch.setattr(preflight.subprocess, "run", lambda *_a, **_k: _Proc())

    preflight._check_gpu_visibility()

    out = capsys.readouterr().out
    assert "rocm-smi sees 0 GPUs" in out


class _FailedProc:
    returncode = 1
    stdout = ""


def _missing_rocm_smi(*_args, **_kwargs):
    raise FileNotFoundError("rocm-smi")


@pytest.mark.parametrize(
    ("run", "skip_reason"),
    [(_missing_rocm_smi, "rocm_smi_unavailable"), (lambda *_a, **_k: _FailedProc(), "rocm_smi_failed")],
)
def test_unprobeable_rocm_smi_is_a_skipped_step(monkeypatch, run, skip_reason):
    monkeypatch.setattr(preflight.subprocess, "run", run)

    outcome = preflight._check_gpu_visibility()

    assert outcome["status"] == "skipped"
    assert outcome["skip_reason"] == skip_reason
