# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The visible-devices module: the mask variables, their parsing and the device count."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom_common import kfd
from hyperloom_common.visible_devices import (
    GPU_MASK_ENV_NAMES,
    detect_gpu_count,
    effective_devices,
    effective_mask_tokens,
    mask_tokens,
    parse_device_list,
    pin_cards,
)


# --------------------------------------------------------------------------- #
# The parsers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "tokens"),
    [
        ("4,5", ["4", "5"]),
        ("4;5", ["4", "5"]),
        (" 4 , 5 ", ["4", "5"]),
        ("4,,5", ["4", "5"]),
        ([" 4", 5], ["4", "5"]),
        ("", []),
        (None, []),
    ],
)
def test_mask_tokens_is_the_literal_split(raw: object, tokens: list[str]) -> None:
    assert mask_tokens(raw) == tokens


def test_a_mask_naming_a_device_twice_exposes_none() -> None:
    """``HIP_VISIBLE_DEVICES=1,1`` shows no device: ROCm refuses the mask whole."""
    assert mask_tokens("3,3,2") == ["3", "3", "2"]
    assert effective_mask_tokens("3,3,2") == []


def test_effective_tokens_drops_negative_ordinals_and_keeps_uuids() -> None:
    """A negative ordinal is not a device; a UUID is."""
    assert effective_mask_tokens("-1,2") == ["2"]
    assert effective_mask_tokens("GPU-a1b2c3,GPU-d4e5f6") == ["GPU-a1b2c3", "GPU-d4e5f6"]


def test_a_repeat_is_judged_on_the_ordinal_not_the_spelling() -> None:
    """``0`` and ``00`` name one device."""
    assert effective_mask_tokens("0,00") == []
    assert parse_device_list("0,00") == []


def test_parse_device_list_agrees_with_effective_tokens() -> None:
    """The ids are the numeric members of the effective set, never a wider one.

    This is the invariant that keeps ``gpu_pin["count"]`` and ``gpu_pin["ids"]``
    from disagreeing: counting the literal tokens inflates the count, and
    re-serializing the parsed ints deflates the id list.
    """
    for raw in ("4,5", "3,3,2", "-1,2", "GPU-a1b2c3,4", "", " 4, 4 ,5", "0,00"):
        ids = parse_device_list(raw)
        tokens = effective_mask_tokens(raw)
        assert len(ids) <= len(tokens)
        assert ids == [int(t) for t in tokens if t.lstrip("-").isdigit()]


@pytest.mark.parametrize(
    ("environ", "devices"),
    [
        ({}, None),
        ({"ROCR_VISIBLE_DEVICES": "4,5"}, ["4", "5"]),
        ({"ROCR_VISIBLE_DEVICES": "0,1", "HIP_VISIBLE_DEVICES": "1"}, ["1"]),
        ({"ROCR_VISIBLE_DEVICES": "4,5,6,7", "HIP_VISIBLE_DEVICES": "2,3"}, ["6", "7"]),
        ({"ROCR_VISIBLE_DEVICES": "1", "HIP_VISIBLE_DEVICES": "1"}, []),
        ({"ROCR_VISIBLE_DEVICES": ""}, []),
        ({"ROCR_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "0"}, []),
        ({"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "0,1"}, []),
        ({"CUDA_VISIBLE_DEVICES": "2,3"}, ["2", "3"]),
        ({"HIP_VISIBLE_DEVICES": "1,1"}, []),
        ({"HSA_VISIBLE_DEVICES": "1"}, None),
        ({"GPU_DEVICE_ORDINAL": "1"}, None),
        ({"HSA_VISIBLE_DEVICES": "1", "ROCR_VISIBLE_DEVICES": "0"}, ["0"]),
        ({"ROCR_VISIBLE_DEVICES": "GPU-a,GPU-b", "HIP_VISIBLE_DEVICES": "1"}, ["GPU-b"]),
    ],
)
def test_the_cards_a_process_sees_compose_rocr_then_hip(environ: dict[str, str], devices: list[str] | None) -> None:
    """Measured on ROCm with two cards: ROCR=0,1 + HIP=1 shows card 1, ROCR=1 + HIP=1 none, a blank mask none,
    HIP=1,1 none; HSA_VISIBLE_DEVICES and GPU_DEVICE_ORDINAL narrow nothing."""
    assert effective_devices(environ) == devices


@pytest.mark.parametrize(("raw", "count"), [("3,3,2", 0), ("0;1", 2), ("-1", 0), (",,", 0)])
def test_detect_gpu_count_counts_the_effective_mask(monkeypatch: pytest.MonkeyPatch, raw: str, count: int) -> None:
    """A set mask is counted from its effective devices and never falls through to the kernel's list."""
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", raw)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert detect_gpu_count() == count


def test_detect_gpu_count_counts_hip_inside_rocr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert detect_gpu_count() == 1


def _topology(root: Path, gpu_ids: tuple[int, ...]) -> Path:
    """A kernel topology whose nodes have ``gpu_ids`` (0 for a CPU node)."""
    (root / "proc").mkdir(parents=True)
    for node, gpu_id in enumerate(gpu_ids):
        (root / "topology" / "nodes" / str(node)).mkdir(parents=True)
        (root / "topology" / "nodes" / str(node) / "gpu_id").write_text(f"{gpu_id}\n")
    return root


@pytest.mark.parametrize(("gpu_ids", "count"), [((0, 28851, 28868, 28885), 3), ((0,), 0)])
def test_detect_gpu_count_counts_the_gpus_the_kernel_lists_without_a_gpu_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gpu_ids: tuple[int, ...], count: int
) -> None:
    """No mask: the kernel's topology says how many GPUs this view has, on an image with no rocm-smi or amd-smi."""
    for name in GPU_MASK_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    root = _topology(tmp_path / "kfd", gpu_ids)
    read = kfd.gpu_ids
    monkeypatch.setattr(kfd, "gpu_ids", lambda: read(root))
    assert detect_gpu_count() == count


def test_detect_gpu_count_is_zero_where_the_kernel_interface_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in GPU_MASK_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    read = kfd.gpu_ids
    monkeypatch.setattr(kfd, "gpu_ids", lambda: read(tmp_path / "missing"))
    assert detect_gpu_count() == 0


def test_pinning_cards_names_them_at_rocr_and_counts_them_at_hip() -> None:
    env = {"CUDA_VISIBLE_DEVICES": "5", "HSA_VISIBLE_DEVICES": "5", "PATH": "/bin"}
    pin_cards(env, [6, 2])
    assert env == {"ROCR_VISIBLE_DEVICES": "6,2", "HIP_VISIBLE_DEVICES": "0,1", "PATH": "/bin"}
    assert effective_devices(env) == ["6", "2"]
