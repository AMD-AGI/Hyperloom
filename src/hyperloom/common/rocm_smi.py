# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared SMI VRAM reader: rocm-smi where ROCm is installed, nvidia-smi on a host without it."""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any, NamedTuple

_TIMEOUT_SEC = 20.0

#: Share of a card's VRAM above which something is resident on it.
VRAM_BUSY_FRACTION = 0.01

#: The tool a host without ROCm is read through, and the two queries it is asked. The second is what the reading is
#: taken from; the first gives each card's own size and the UUID that ties a process to it.
_NVIDIA_SMI = "nvidia-smi"
_NVIDIA_CARDS = "index,uuid,memory.total"
_NVIDIA_APPS = "gpu_uuid,used_memory"


class GpuVram(NamedTuple):
    """Per-GPU VRAM usage in MiB."""

    used_mib: float
    total_mib: float


def vram_busy(gpu: GpuVram) -> bool:
    """Whether something holds VRAM on ``gpu``."""
    return gpu.used_mib > gpu.total_mib * VRAM_BUSY_FRACTION


def gpu_vram_usage() -> list[GpuVram] | None:
    """Per-GPU VRAM usage in MiB from the SMI this host has, or None when it cannot be read.

    ``rocm-smi`` is read first, because it is the tool an AMD host ships and the figures it reports are unchanged. A
    host without it is read through ``nvidia-smi``, whose reading is described at :func:`_nvidia_vram_usage`.
    """
    if shutil.which("rocm-smi"):
        return _rocm_smi_vram_usage()
    if shutil.which(_NVIDIA_SMI):
        return _nvidia_vram_usage()
    return None


def _rocm_smi_vram_usage() -> list[GpuVram] | None:
    """Return per-GPU VRAM usage via rocm-smi, or None when it cannot be read."""
    try:
        proc = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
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
    return result or None


def _nvidia_vram_usage() -> list[GpuVram] | None:
    """Per-GPU usage on an NVIDIA host, counting only what the card's compute processes hold.

    The card's own used figure is not it: a desktop compositor, a browser with hardware acceleration and every other
    client drawing through the driver all hold memory on the card without holding a context a server would collide
    with, so a whole-card reading marks every workstation busy and refuses every run on it. The compute processes'
    own figure answers the question the caller is actually asking -- is a server already on this card.

    ``total_mib`` stays the card's own size, so the busy fraction is still taken against the card in use. A driver that
    publishes no per-process figure at all (WDDM) reads as holding nothing, which is the only reading that does not
    refuse forever.

    Returns:
        One entry per card in ``nvidia-smi`` index order, or None when the query itself cannot be read.
    """
    cards = _csv_rows((_NVIDIA_SMI, f"--query-gpu={_NVIDIA_CARDS}", "--format=csv,noheader,nounits"))
    if not cards:
        return None
    held: dict[str, float] = {}
    for row in _csv_rows(
        (_NVIDIA_SMI, f"--query-compute-apps={_NVIDIA_APPS}", "--format=csv,noheader,nounits")
    ) or ():
        if len(row) == 2:
            held[row[0]] = held.get(row[0], 0.0) + _mib(row[1])
    result: list[GpuVram] = []
    for _index, uuid, total in sorted(_numbered(cards)):
        total_mib = _mib(total)
        if total_mib <= 0.0:
            return None
        result.append(GpuVram(held.get(uuid, 0.0), total_mib))
    return result or None


def _numbered(cards: list[list[str]]) -> list[tuple[int, str, str]]:
    """``cards`` as (index, uuid, total MiB), so a host with more than nine cards is still read in its own order."""
    numbered = []
    for row in cards:
        padded = row + [""] * (3 - len(row))
        try:
            numbered.append((int(padded[0]), padded[1], padded[2]))
        except (TypeError, ValueError):
            return []
    return numbered


def _csv_rows(argv: tuple[str, ...]) -> list[list[str]] | None:
    """The ``nvidia-smi`` CSV query ``argv`` prints, one list of fields per line; None when it cannot be run."""
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=_TIMEOUT_SEC, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return [[field.strip() for field in line.split(",")] for line in proc.stdout.splitlines() if line.strip()]


def _mib(text: str) -> float:
    """``text`` as MiB; a driver that answers ``[N/A]`` counts as nothing."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


__all__ = ["VRAM_BUSY_FRACTION", "GpuVram", "gpu_vram_usage", "vram_busy"]
