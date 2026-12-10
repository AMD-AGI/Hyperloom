# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared rocm-smi VRAM reader.

A card counts as busy when the kernel lists a process with more than 1 GiB resident on it
(:mod:`hyperloom_common.kfd`), the rule the inference suite's GPU holder check applies. The VRAM rocm-smi reports as
used is not that figure: it includes what the driver reserves on an idle card, about 500 MiB on a 16 GB RDNA4 card.
Where the kernel's list cannot be read for a card, its used VRAM decides instead, above 1% of the card and at least
1 GiB.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any, NamedTuple

from hyperloom_common.amd_smi import AmdSmiError, gpu_rows, gpus_in_rocm_order, metric_value, read_amd_smi_json
from hyperloom_common.kfd import KFD_ROOT, KfdUnreadable, gpu_ids_by_pci_bus, resident_pids
from hyperloom_common.power_sources import bdf_by_gpu

_TIMEOUT_SEC = 20.0

#: Share of a card's VRAM above which something is resident on it, where the kernel's list cannot be read.
VRAM_BUSY_FRACTION = 0.01
#: The least used VRAM that counts as busy on that fallback: the driver's reservation on an idle card does not scale
#: with the card's memory, and is above 1% of a 16 GB card.
VRAM_BUSY_FLOOR_MIB = 1024.0
_KFD_ROOT = KFD_ROOT


class GpuVram(NamedTuple):
    """Per-GPU VRAM usage in MiB; ``held`` whether the kernel lists a process with more than 1 GiB resident on the
    card, ``None`` when that cannot be read."""

    used_mib: float
    total_mib: float
    held: bool | None = None


def vram_busy(gpu: GpuVram) -> bool:
    """Whether something holds VRAM on ``gpu``: a process the kernel lists on it, or, when that cannot be read, more
    used VRAM than :data:`VRAM_BUSY_FRACTION` of the card and :data:`VRAM_BUSY_FLOOR_MIB`."""
    if gpu.held is not None:
        return gpu.held
    return gpu.used_mib > max(gpu.total_mib * VRAM_BUSY_FRACTION, VRAM_BUSY_FLOOR_MIB)


def _held(buses: list[str | None]) -> list[bool | None]:
    """Whether the kernel lists a process holding each card at ``buses`` (rocm-smi's PCI addresses); ``None`` for a
    card the kernel's list does not name or whose address another card shares (rocm-smi prints the partitions of a
    card at the card's address), or for every card when the list cannot be read."""
    keys = [bus.lower() if bus and buses.count(bus) == 1 else None for bus in buses]
    try:
        by_bus = gpu_ids_by_pci_bus(_KFD_ROOT)
        ids = [by_bus.get(key) if key else None for key in keys]
        resident = resident_pids([gpu for gpu in ids if gpu is not None], _KFD_ROOT)
    except KfdUnreadable:
        return [None] * len(buses)
    return [None if gpu is None else bool(resident[gpu]) for gpu in ids]


def gpu_vram_usage() -> list[GpuVram] | None:
    """Return per-GPU VRAM usage in ROCm's card order via rocm-smi, or via amd-smi on a host that has no rocm-smi (the
    vLLM ROCm 10.1 image); None when it cannot be read."""
    if shutil.which("rocm-smi"):
        return _rocm_smi_vram()
    if shutil.which("amd-smi"):
        return _amd_smi_vram()
    return None


def _amd_smi_vram() -> list[GpuVram] | None:
    """The VRAM of each card from ``amd-smi metric --mem-usage``, in the order ROCm numbers the cards (amd-smi numbers
    them in PCI order), with each card's PCI address from ``amd-smi static --bus``."""
    try:
        order = gpus_in_rocm_order()
        memory = {row["gpu"]: row.get("mem_usage") for row in gpu_rows(read_amd_smi_json("metric", "--mem-usage"))}
        bdfs = bdf_by_gpu(read_amd_smi_json("static", "--bus"))
    except AmdSmiError:
        return None
    result: list[GpuVram] = []
    for gpu in order:
        mem = memory.get(gpu)
        if not isinstance(mem, dict):
            return None
        used, total = metric_value(mem.get("used_vram")), metric_value(mem.get("total_vram"))
        if used is None or total is None or total <= 0.0:
            return None
        result.append(GpuVram(used, total))
    if not result:
        return None
    held = _held([bdfs.get(gpu) for gpu in order])
    return [usage._replace(held=flag) for usage, flag in zip(result, held)]


def _rocm_smi_vram() -> list[GpuVram] | None:
    try:
        proc = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--showbus", "--json"],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SEC,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    result: list[GpuVram] = []
    buses: list[str | None] = []
    for fields in data.values():
        if not isinstance(fields, dict):
            continue
        raw: dict[str, Any] = {}
        for key, val in fields.items():
            kl = key.lower()
            if "vram" not in kl:
                continue
            # "VRAM Total Used Memory (B)" matches both, so used must win.
            if "used" in kl:
                raw["used"] = val
            elif "total" in kl:
                raw["total"] = val
        if not raw:
            continue
        try:
            usage = GpuVram(float(raw["used"]) / 1024**2, float(raw["total"]) / 1024**2)
        except (KeyError, TypeError, ValueError):
            return None
        if usage.total_mib <= 0.0:
            return None
        result.append(usage)
        bus = fields.get("PCI Bus")
        buses.append(bus if isinstance(bus, str) else None)
    if not result:
        return None
    return [usage._replace(held=held) for usage, held in zip(result, _held(buses))]


__all__ = ["VRAM_BUSY_FLOOR_MIB", "VRAM_BUSY_FRACTION", "GpuVram", "gpu_vram_usage", "vram_busy"]
