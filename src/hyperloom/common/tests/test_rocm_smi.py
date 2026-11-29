# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the shared rocm-smi VRAM reader."""

from __future__ import annotations

import json

import pytest

from hyperloom.common import rocm_smi
from hyperloom.common.rocm_smi import GpuVram, gpu_vram_usage

_TOTAL_B = 288 * 1024**3
_TOTAL_MIB = 288 * 1024.0
#: The size of the card the NVIDIA cases describe: an RTX 5080 Laptop's 16 GB.
_CARD_MIB = 16303.0


class _FakeProc:
    def __init__(self, returncode: int = 0, stdout: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout


def _path_holds(monkeypatch: pytest.MonkeyPatch, *tools: str) -> None:
    """Give the host exactly ``tools`` on its ``PATH``, of the SMIs this module looks for."""
    monkeypatch.setattr(rocm_smi.shutil, "which", lambda tool: f"/usr/bin/{tool}" if tool in tools else None)


@pytest.fixture(autouse=True)
def _binary_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    _path_holds(monkeypatch, "rocm-smi")


def _stub_output(monkeypatch: pytest.MonkeyPatch, payload: object) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    monkeypatch.setattr(rocm_smi.subprocess, "run", lambda *a, **k: _FakeProc(0, text))


def _card(used_b: int) -> dict[str, str]:
    return {
        "VRAM Total Memory (B)": str(_TOTAL_B),
        "VRAM Total Used Memory (B)": str(used_b),
    }


def test_parses_used_and_total_per_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """Byte fields become MiB per card; rows without vram keys are skipped."""
    _stub_output(
        monkeypatch,
        {
            "card0": _card(100 * 1024**2),
            "card1": _card(250 * 1024**2),
            "system": {"Driver version": "6.1.4"},
        },
    )
    assert gpu_vram_usage() == [
        GpuVram(100.0, _TOTAL_MIB),
        GpuVram(250.0, _TOTAL_MIB),
    ]


def test_none_when_a_card_omits_total(monkeypatch: pytest.MonkeyPatch) -> None:
    """Used without total cannot answer a ratio gate, so the probe is unknown."""
    _stub_output(monkeypatch, {"card0": {"VRAM Total Used Memory (B)": str(512 * 1024**2)}})
    assert gpu_vram_usage() is None


def test_none_when_total_is_not_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    """A zero total would make the ratio undefined."""
    _stub_output(monkeypatch, {"card0": {"VRAM Total Memory (B)": "0", "VRAM Total Used Memory (B)": "0"}})
    assert gpu_vram_usage() is None


def test_none_when_binary_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """No rocm-smi on PATH."""
    _path_holds(monkeypatch)
    assert gpu_vram_usage() is None


def test_none_on_unusable_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-zero exit, blank stdout, bad JSON, non-object JSON, and exec errors."""
    monkeypatch.setattr(rocm_smi.subprocess, "run", lambda *a, **k: _FakeProc(1, "boom"))
    assert gpu_vram_usage() is None

    _stub_output(monkeypatch, "   ")
    assert gpu_vram_usage() is None

    _stub_output(monkeypatch, "{not json")
    assert gpu_vram_usage() is None

    _stub_output(monkeypatch, "[]")
    assert gpu_vram_usage() is None

    monkeypatch.setattr(rocm_smi.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no device")))
    assert gpu_vram_usage() is None


def _nvidia_host(monkeypatch: pytest.MonkeyPatch, cards: str, apps: str, returncode: int = 0) -> list[str]:
    """A host whose only SMI is ``nvidia-smi``, answering each query with ``cards`` or ``apps``; returns what it asked."""
    asked: list[str] = []
    _path_holds(monkeypatch, "nvidia-smi")

    def run(argv, **_kwargs):
        asked.append(" ".join(argv))
        return _FakeProc(returncode, cards if "--query-gpu=" in argv[1] else apps)

    monkeypatch.setattr(rocm_smi.subprocess, "run", run)
    return asked


def test_a_host_with_only_nvidia_smi_reads_the_compute_processes_figure(monkeypatch: pytest.MonkeyPatch) -> None:
    """The card's own used figure is not the question: a desktop client holds memory without holding a context."""
    asked = _nvidia_host(monkeypatch, "0, GPU-aaa, 16303\n1, GPU-bbb, 97887\n", "GPU-aaa, 2048\n")

    assert gpu_vram_usage() == [GpuVram(2048.0, _CARD_MIB), GpuVram(0.0, 97887.0)]
    # The card query never asks for memory.used, so the whole-card figure cannot be what answers the gate.
    assert "memory.used" not in asked[0]
    assert asked[0].endswith("--query-gpu=index,uuid,memory.total --format=csv,noheader,nounits")


def test_a_process_reported_against_every_card_holds_only_the_one_it_names(monkeypatch: pytest.MonkeyPatch) -> None:
    _nvidia_host(monkeypatch, "0, GPU-aaa, 16303\n1, GPU-bbb, 97887\n", "GPU-bbb, 512\nGPU-bbb, 512\n")

    assert gpu_vram_usage() == [GpuVram(0.0, _CARD_MIB), GpuVram(1024.0, 97887.0)]


def test_a_driver_reporting_no_per_process_figure_reads_as_nothing_held(monkeypatch: pytest.MonkeyPatch) -> None:
    """WDDM answers ``[N/A]``; refusing forever would be the only alternative, and it is the wrong one."""
    _nvidia_host(monkeypatch, "0, GPU-aaa, 16303\n", "GPU-aaa, [N/A]\n")

    assert gpu_vram_usage() == [GpuVram(0.0, _CARD_MIB)]


def test_cards_are_listed_in_their_own_index_order_not_as_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """A host with more than nine cards must not read card 10 before card 2."""
    _nvidia_host(monkeypatch, "10, GPU-j, 8000\n2, GPU-b, 16000\n", "")

    assert gpu_vram_usage() == [GpuVram(0.0, 16000.0), GpuVram(0.0, 8000.0)]


def test_a_card_query_that_fails_leaves_the_probe_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    _nvidia_host(monkeypatch, "", "", returncode=9)

    assert gpu_vram_usage() is None


def test_a_card_the_driver_reports_no_size_for_leaves_the_probe_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    _nvidia_host(monkeypatch, "0, GPU-aaa, [N/A]\n", "")

    assert gpu_vram_usage() is None
