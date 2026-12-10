# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the shared rocm-smi VRAM reader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.common import rocm_smi
from hyperloom.common.rocm_smi import GpuVram, gpu_vram_usage, vram_busy

_TOTAL_B = 288 * 1024**3
_TOTAL_MIB = 288 * 1024.0
_MIB = 1024**2
_GIB = 1024**3
#: A Radeon RX 9070 XT: 16,304 MiB, 519 MiB of it used by the driver with nothing running.
_RDNA4_TOTAL_B = 16304 * _MIB
_RDNA4_IDLE_B = 519 * _MIB


class _FakeProc:
    def __init__(self, returncode: int = 0, stdout: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


@pytest.fixture(autouse=True)
def kfd_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """rocm-smi is on PATH; the kernel's list is read from ``tmp_path / "kfd"``, absent until a test writes it."""
    monkeypatch.setattr(rocm_smi.shutil, "which", lambda _n: "/opt/rocm/bin/rocm-smi")
    monkeypatch.setattr(rocm_smi, "_KFD_ROOT", tmp_path / "kfd")
    return tmp_path / "kfd"


def _kfd(root: Path, gpus: dict[int, tuple[int, int]], resident: dict[int, dict[int, int]]) -> None:
    """A KFD tree: ``gpus`` maps a topology node to its ``(gpu_id, location_id)``; ``resident`` maps a pid to its bytes
    on each gpu_id. Node 0 is the CPU."""
    (root / "proc").mkdir(parents=True)
    for node, (gpu_id, location) in {0: (0, 0), **gpus}.items():
        path = root / "topology" / "nodes" / str(node)
        path.mkdir(parents=True)
        (path / "gpu_id").write_text(f"{gpu_id}\n")
        (path / "properties").write_text(f"cpu_cores_count 0\nlocation_id {location}\ndomain 0\n")
    for pid, on in resident.items():
        (root / "proc" / str(pid)).mkdir()
        for gpu_id, size in on.items():
            (root / "proc" / str(pid) / f"vram_{gpu_id}").write_text(f"{size}\n")


def _stub_output(monkeypatch: pytest.MonkeyPatch, payload: object) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    monkeypatch.setattr(rocm_smi.subprocess, "run", lambda *a, **k: _FakeProc(0, text))


def _card(used_b: int, bus: str | None = None, total_b: int = _TOTAL_B) -> dict[str, str]:
    card = {"VRAM Total Memory (B)": str(total_b), "VRAM Total Used Memory (B)": str(used_b)}
    return card if bus is None else {**card, "PCI Bus": bus}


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
    monkeypatch.setattr(rocm_smi.shutil, "which", lambda _n: None)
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


def _rdna4(used_b: int, bus: str) -> dict[str, str]:
    return {"VRAM Total Memory (B)": str(_RDNA4_TOTAL_B), "VRAM Total Used Memory (B)": str(used_b), "PCI Bus": bus}


def test_the_drivers_idle_reservation_on_a_16_gb_card_is_not_busy(monkeypatch, kfd_root):
    """519 MiB used with no process listed by the kernel is idle, though it is above 1% of the card (#2982)."""
    _kfd(kfd_root, {1: (4660, 0x0300)}, {})
    _stub_output(monkeypatch, {"card0": _rdna4(_RDNA4_IDLE_B, "0000:03:00.0")})

    [gpu] = gpu_vram_usage()

    assert gpu.held is False
    assert not vram_busy(gpu)


def test_a_process_the_kernel_lists_holds_the_card_rocm_smi_names_at_its_pci_address(monkeypatch, kfd_root):
    """rocm-smi's cards are matched to the kernel's GPUs by PCI address, whatever order each lists them in."""
    _kfd(kfd_root, {1: (4660, 0xC100), 2: (8800, 0x0300)}, {5150: {8800: 8 * _GIB}, 5151: {4660: _MIB}})
    _stub_output(
        monkeypatch,
        {"card0": _rdna4(9 * _GIB, "0000:03:00.0"), "card1": _rdna4(_RDNA4_IDLE_B + _MIB, "0000:C1:00.0")},
    )

    usage = gpu_vram_usage()

    assert [gpu.held for gpu in usage] == [True, False]
    assert [vram_busy(gpu) for gpu in usage] == [True, False]


def test_without_the_kernels_list_used_vram_above_one_gib_and_one_percent_decides(monkeypatch):
    """No KFD interface: the idle reservation of a 16 GB card stays below the 1 GiB floor; a large card keeps 1%."""
    _stub_output(
        monkeypatch,
        {
            "card0": _rdna4(_RDNA4_IDLE_B, "0000:03:00.0"),
            "card1": _rdna4(2 * _GIB, "0000:04:00.0"),
            "card2": _card(2 * _GIB),
            "card3": _card(4 * _GIB),
        },
    )

    usage = gpu_vram_usage()

    assert [gpu.held for gpu in usage] == [None] * 4
    assert [vram_busy(gpu) for gpu in usage] == [False, True, False, True]


def test_cards_rocm_smi_prints_at_one_address_fall_back_to_used_vram(monkeypatch, kfd_root):
    """The partitions of one card share its address in rocm-smi, so the kernel's GPU of each is not known."""
    _kfd(kfd_root, {1: (4660, 0x0300), 2: (4661, 0x0301)}, {5150: {4660: 8 * _GIB}})
    _stub_output(
        monkeypatch, {"card0": _rdna4(9 * _GIB, "0000:03:00.0"), "card1": _rdna4(_RDNA4_IDLE_B, "0000:03:00.0")}
    )

    usage = gpu_vram_usage()

    assert [gpu.held for gpu in usage] == [None, None]
    assert [vram_busy(gpu) for gpu in usage] == [True, False]


def test_a_card_the_kernels_list_does_not_name_falls_back_to_used_vram(monkeypatch, kfd_root):
    """A card whose node this view is refused, or that rocm-smi gives no address for, is judged by its used VRAM."""
    _kfd(kfd_root, {1: (4660, 0x0300)}, {})
    _stub_output(
        monkeypatch,
        {"card0": _rdna4(_RDNA4_IDLE_B, "0000:03:00.0"), "card1": _card(4 * _GIB), "card2": _rdna4(2 * _GIB, "N/A")},
    )

    usage = gpu_vram_usage()

    assert [gpu.held for gpu in usage] == [False, None, None]
    assert [vram_busy(gpu) for gpu in usage] == [False, True, True]


def test_on_a_card_the_kernel_lists_its_processes_decide_where_used_vram_would_not(monkeypatch, kfd_root):
    """Where the two rules disagree, the kernel's per-process figure decides: 40 GiB used of a 192 GiB card with no
    process over 1 GiB is free, though above 1% of it; a process with 2 GiB on a 288 GiB card makes it busy, though
    2.25 GiB used is under 1% of it."""
    _kfd(kfd_root, {1: (4660, 0x0500), 2: (8800, 0x0600)}, {5150: {4660: 512 * _MIB}, 5151: {8800: 2 * _GIB}})
    _stub_output(
        monkeypatch,
        {
            "card0": _card(40 * _GIB, "0000:05:00.0", total_b=192 * _GIB),
            "card1": _card(2 * _GIB + 256 * _MIB, "0000:06:00.0"),
        },
    )

    usage = gpu_vram_usage()

    assert [gpu.held for gpu in usage] == [False, True]
    fallback = [gpu.used_mib > max(gpu.total_mib * 0.01, 1024.0) for gpu in usage]
    assert fallback == [True, False], "the fixture is one where used VRAM alone would decide the other way"
    assert [vram_busy(gpu) for gpu in usage] == [False, True]


def _amd_smi_only(monkeypatch: pytest.MonkeyPatch, answers: dict[tuple[str, ...], object], code: int = 0) -> None:
    """An image with ``amd-smi`` and no ``rocm-smi``; ``answers`` maps the arguments before ``--json`` to the payload."""
    monkeypatch.setattr(rocm_smi.shutil, "which", lambda name: "/usr/bin/amd-smi" if name == "amd-smi" else None)

    def run(cmd: list[str], **_kwargs: object) -> _FakeProc:
        assert cmd[0] == "amd-smi" and cmd[-1] == "--json", cmd
        return _FakeProc(code, json.dumps(answers[tuple(cmd[1:-1])]))

    monkeypatch.setattr(rocm_smi.subprocess, "run", run)


def _amd_smi_answers(used_mib: dict[int, int], nodes: dict[int, int], bdfs: dict[int, str]) -> dict:
    mem = {"unit": "MB"}
    return {
        ("list",): {"gpu_data": [{"gpu": gpu, "node_id": node} for gpu, node in nodes.items()]},
        ("metric", "--mem-usage"): {
            "gpu_data": [
                {
                    "gpu": gpu,
                    "mem_usage": {"total_vram": {"value": 196592, **mem}, "used_vram": {"value": used, **mem}},
                }
                for gpu, used in used_mib.items()
            ]
        },
        ("static", "--bus"): {"gpu_data": [{"gpu": gpu, "bus": {"bdf": bdf}} for gpu, bdf in bdfs.items()]},
    }


def test_an_image_with_amd_smi_and_no_rocm_smi_reports_vram_in_rocm_card_order(monkeypatch, kfd_root):
    """amd-smi numbers cards in PCI order and ROCm in KFD node order; the list follows ROCm's, which is what a
    visible-device number indexes. A process the kernel lists on a card holds it, as it does with rocm-smi."""
    _kfd(kfd_root, {1: (111, 0x0400), 2: (222, 0x0300)}, {5150: {111: 2 * _GIB}})
    _amd_smi_only(
        monkeypatch,
        _amd_smi_answers({0: 100, 1: 5000}, nodes={0: 2, 1: 1}, bdfs={0: "0000:03:00.0", 1: "0000:04:00.0"}),
    )

    assert gpu_vram_usage() == [GpuVram(5000.0, 196592.0, True), GpuVram(100.0, 196592.0, False)]


def test_amd_smi_that_cannot_answer_leaves_the_vram_unread(monkeypatch):
    _amd_smi_only(monkeypatch, {("list",): []}, code=1)
    assert gpu_vram_usage() is None
