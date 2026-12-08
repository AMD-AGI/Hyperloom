# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the preflight GPU-visibility check external-mode skip."""

from __future__ import annotations

import pytest

from hyperloom_common.env import EnvValueError
from hyperloom.inference_optimizer.cli import preflight


@pytest.fixture(autouse=True)
def _clear_safe_and_ext(monkeypatch):
    # Each test sets the hand-off itself; SAFE_API_* are cleared only to keep a developer's real credentials out of
    # the run, they do not affect the mode.
    for key in (
        "SAFE_API_URL",
        "HYPERLOOM_MN_EXT_SERVICE_URL",
        "INFERENCE_OPTIMIZER_NODES",
    ):
        monkeypatch.delenv(key, raising=False)


def _refuse_probe(monkeypatch):
    """Make any rocm-smi call an error, so a skip can be proven."""

    def _boom(*_args, **_kwargs):
        raise AssertionError("rocm-smi must not run here")

    monkeypatch.setattr(preflight.subprocess, "run", _boom)


def test_external_mode_skips_local_gpu_probe(monkeypatch, capsys):
    # In external multi-node mode the GPUs live on remote pods, so the local rocm-smi probe must be skipped instead of
    # warning "0 GPUs".
    monkeypatch.setenv("HYPERLOOM_MN_EXT_SERVICE_URL", "http://claw-rayjob:8000")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_NODES", "2")
    _refuse_probe(monkeypatch)

    preflight._check_gpu_visibility()

    out = capsys.readouterr().out
    assert "external multi-node mode" in out
    assert "benchmark will fail" not in out


def test_single_node_still_probes_despite_a_stray_handoff_url(monkeypatch, capsys):
    """A leaked HYPERLOOM_MN_EXT_* must not disarm the check on a single-node run."""
    monkeypatch.setenv("HYPERLOOM_MN_EXT_SERVICE_URL", "http://claw-rayjob:8000")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_NODES", "1")

    class _Proc:
        returncode = 0
        stdout = ""

    monkeypatch.setattr(preflight.subprocess, "run", lambda *_a, **_k: _Proc())

    preflight._check_gpu_visibility()

    out = capsys.readouterr().out
    assert "rocm-smi sees 0 GPUs" in out
    assert "external multi-node mode" not in out


def test_local_mode_still_warns_on_zero_gpus(monkeypatch, capsys):
    # Without an external URL the probe runs; a 0-GPU result keeps warning.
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


def test_a_malformed_tp_stops_the_check_naming_the_variable(monkeypatch):
    monkeypatch.setenv("TP", "eight")
    monkeypatch.setattr(preflight, "_rocm_smi_visible_gpus", lambda: (8, None))

    with pytest.raises(EnvValueError, match="TP='eight'"):
        preflight._check_gpu_visibility()
