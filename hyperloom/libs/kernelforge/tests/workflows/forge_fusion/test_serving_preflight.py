# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A card someone else is holding is not a verdict about the kernel."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom_common import kfd
from kernelforge.workflows.forge_fusion import serving_smoke
from kernelforge.workflows.forge_fusion.serving_smoke import (
    SMOKE_STAGE_GPU_BUSY,
    SmokeServer,
    gpu_is_free_enough,
    serving_smoke_verdict,
)

#: The kernel's ids of the GPU nodes after a CPU node, as on a real machine.
_GPU_IDS = (28851, 28868, 28885, 28902)


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The kernel's topology of a machine with 4 GPUs and an empty process list; no GPU tool on PATH."""
    root = tmp_path / "kfd"
    (root / "proc").mkdir(parents=True)
    for node, gpu_id in enumerate((0, *_GPU_IDS)):
        (root / "topology" / "nodes" / str(node)).mkdir(parents=True)
        (root / "topology" / "nodes" / str(node) / "gpu_id").write_text(f"{gpu_id}\n")
    gpu_ids, resident_pids = kfd.gpu_ids, kfd.resident_pids
    monkeypatch.setattr(kfd, "gpu_ids", lambda: gpu_ids(root))
    monkeypatch.setattr(kfd, "resident_pids", lambda gpus: resident_pids(gpus, root))
    monkeypatch.setenv("PATH", str(tmp_path))
    return root


def _holds(root: Path, pid: int, card: int, vram: int) -> None:
    (root / "proc" / str(pid)).mkdir(exist_ok=True)
    (root / "proc" / str(pid) / f"vram_{_GPU_IDS[card]}").write_text(f"{vram}\n")


def test_a_card_someone_else_is_holding_is_reported(machine: Path) -> None:
    _holds(machine, 4242, 0, 8 << 30)

    ok, reason = gpu_is_free_enough({"HIP_VISIBLE_DEVICES": "0"})

    assert ok is False
    assert "4242" in reason
    assert "still holding the card" in reason


def test_an_idle_card_passes(machine: Path) -> None:
    _holds(machine, 4242, 0, 2 << 20)

    assert gpu_is_free_enough({"HIP_VISIBLE_DEVICES": "0"}) == (True, "")


def test_a_machine_without_the_kernel_interface_is_not_treated_as_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gpu_ids = kfd.gpu_ids
    monkeypatch.setattr(kfd, "gpu_ids", lambda: gpu_ids(tmp_path / "missing"))

    assert gpu_is_free_enough({"HIP_VISIBLE_DEVICES": "0"}) == (True, "")


@pytest.mark.parametrize(
    ("env", "ok"),
    [
        ({"HIP_VISIBLE_DEVICES": "0"}, True),
        ({"HIP_VISIBLE_DEVICES": "1"}, False),
        ({"HIP_VISIBLE_DEVICES": "0,1"}, False),
        ({"ROCR_VISIBLE_DEVICES": "2,3", "HIP_VISIBLE_DEVICES": "1"}, False),
        ({"ROCR_VISIBLE_DEVICES": "2,3", "HIP_VISIBLE_DEVICES": "0"}, True),
        ({"HIP_VISIBLE_DEVICES": "7"}, True),
    ],
    ids=[
        "another-card",
        "the-card",
        "one-of-the-cards",
        "inside-the-rocr-mask",
        "other-in-the-rocr-mask",
        "not-listed",
    ],
)
def test_the_check_reads_the_cards_the_server_would_use(machine: Path, env: dict[str, str], ok: bool) -> None:
    _holds(machine, 4242, 3 if "ROCR_VISIBLE_DEVICES" in env else 1, 8 << 30)

    assert gpu_is_free_enough(env)[0] is ok


def test_the_smoke_checks_the_card_its_server_is_given_inside_the_parent_mask(
    machine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The parent's HIP index 0 names card 2; the server's HIP index 1 names card 3, the held one.
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(serving_smoke, "_runtime_dir", lambda kind: tmp_path)

    def launched(*args: object, **kwargs: object) -> None:
        raise AssertionError("the server was launched on a held card")

    monkeypatch.setattr(serving_smoke.subprocess, "Popen", launched)
    _holds(machine, 4242, 3, 8 << 30)

    verdict = serving_smoke_verdict(SmokeServer("/m", {}, gpu="1"), timeout_s=1, log_path=str(tmp_path / "s.log"))

    assert verdict.stage == SMOKE_STAGE_GPU_BUSY
    assert "4242" in verdict.reason
