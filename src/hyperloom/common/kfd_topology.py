# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The GPUs of the kernel's compute topology, numbered the way ``ROCR_VISIBLE_DEVICES`` numbers them, the PCI address
of each and the video memory in use on it.

The topology (the rule pack's ``kfd_process_listing``) has a node per device. A GPU node's ``gpu_id`` is the id the
kernel's process list names that GPU by, and the ROCm runtime numbers the GPU nodes it can read in node order: that
number is a card's here, in ``ROCR_VISIBLE_DEVICES`` and in the card pool. A container is refused (permission denied)
the ``gpu_id`` and ``properties`` of every GPU node it is not given, and the runtime leaves those nodes out when it
numbers the cards; so does this reader. A view that is refused every GPU node, or a card it cannot read, is not one
whose cards are free: its error is ``denied``.

A card's PCI address is the one its node's properties state (:func:`hyperloom_common.kfd.gpu_ids_by_pci_bus`, which
gives an address two nodes share to neither), which is how a tool that numbers cards by PCI address (rocm-smi, amd-smi)
is matched to it. A card's memory is read from the driver's counters (the rule pack's
``amdgpu_vram_counters``) in the device directory of the render node its node of the topology names. The DRM class
directory lists every GPU of the machine, other containers' as well, and neither its order nor rocm-smi's is the
runtime's, so a card is never found by a position.

A card counts as busy when the kernel lists a process with more than 1 GiB resident on the ``gpu_id`` of the card's node
(:func:`hyperloom_common.kfd.resident_pids`), the rule the inference suite's GPU holder check applies. The memory the
driver's counters report as used is not that figure: it includes what the driver reserves on an idle card, about 500 MiB
on a 16 GB RDNA4 card. Where the kernel's list of processes cannot be read, the used memory decides instead, above 1% of
the card and at least 1 GiB.

:data:`KFD_PATH` and :data:`DRM_PATH` are read when a reader is called, not when it is defined, so a test points every
reader of the machine at a tree of its own at once.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from hyperloom_common import kfd as common_kfd
from hyperloom_common.kfd import GpuNode, KfdUnreadable, gpu_topology, read_number

from hyperloom.common.outside_facts import (
    DRM_CLASS_ROOT,
    DRM_DEVICE_DIR,
    DRM_RENDER_NODE_PREFIX,
    DRM_VRAM_TOTAL_FILE,
    DRM_VRAM_USED_FILE,
    KFD_NODE_PROPERTIES,
    KFD_NODES,
    KFD_RENDER_MINOR_KEY,
    KFD_ROOT,
)

__all__ = [
    "DRM_PATH",
    "KFD_PATH",
    "VRAM_BUSY_FLOOR_MIB",
    "VRAM_BUSY_FRACTION",
    "GpuVram",
    "KfdUnreadable",
    "card_pci_addresses",
    "card_vram",
    "list_names",
    "render_minor",
    "select_gpus",
    "vram_busy",
]

KFD_PATH = Path(KFD_ROOT)
DRM_PATH = Path(DRM_CLASS_ROOT)
#: Share of a card's VRAM above which something is resident on it, where the kernel's list of processes cannot be read.
VRAM_BUSY_FRACTION = 0.01
#: The least used VRAM that counts as busy on that fallback: the driver's reservation on an idle card does not scale
#: with the card's memory, and is above 1% of a 16 GB card.
VRAM_BUSY_FLOOR_MIB = 1024.0
_MIB = 1 << 20
#: What listing an entry that is gone raises (a process's, which went with it).
_GONE = (FileNotFoundError, ProcessLookupError, NotADirectoryError)
_PERMISSION_DENIED = "permission denied"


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


def list_names(directory: Path) -> list[str]:
    """The names in a directory of the kernel's; none when it went away.

    Raises:
        KfdUnreadable: When this view is refused the directory (``denied``).
    """
    try:
        return [entry.name for entry in directory.iterdir()]
    except _GONE:
        return []
    except PermissionError as exc:
        raise KfdUnreadable(f"{directory} cannot be listed: {_PERMISSION_DENIED}", denied=True) from exc


def select_gpus(kfd: Path, cards: Sequence[int]) -> dict[int, GpuNode]:
    """The GPU of the topology under ``kfd`` each of ``cards`` is.

    Raises:
        KfdUnreadable: When the topology cannot be read (see :func:`hyperloom_common.kfd.gpu_topology`), or a card is not among the GPUs the
            kernel lists: a card that is not there is not a free one. It is ``denied`` when this view is refused GPU
            nodes, one of which may be that card.
    """
    gpus, denied = gpu_topology(kfd)
    missing = [card for card in cards if not 0 <= card < len(gpus)]
    if missing and denied:
        raise KfdUnreadable(
            f"card(s) {missing} are not among the {len(gpus)} GPUs this view can read ({denied} more are refused to it: "
            f"{_PERMISSION_DENIED})",
            denied=True,
        )
    if missing:
        raise KfdUnreadable(f"card(s) {missing} are not among the {len(gpus)} GPUs the kernel lists")
    return {card: gpus[card] for card in cards}


def render_minor(kfd: Path, node: int) -> int | None:
    """The minor of the render node of a GPU's topology node, or ``None`` when its properties do not say."""
    try:
        text = (kfd / KFD_NODES / str(node) / KFD_NODE_PROPERTIES).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        if key == KFD_RENDER_MINOR_KEY:
            return int(value) if value.strip().isdigit() and int(value) > 0 else None
    return None


def card_pci_addresses(cards: Sequence[int]) -> dict[int, str]:
    """The PCI address of each of ``cards`` (``0000:f5:00.0``), as :func:`hyperloom_common.kfd.gpu_ids_by_pci_bus` reads
    it from the domain and location_id of its node.

    Raises:
        KfdUnreadable: When a card is not one this view can read (see :func:`select_gpus`), a GPU node of this view
            states no PCI address, or a card shares its address with another node.
    """
    kfd = KFD_PATH
    gpus = select_gpus(kfd, cards)
    by_gpu_id = {gpu_id: bus for bus, gpu_id in common_kfd.gpu_ids_by_pci_bus(kfd).items()}
    shared = [card for card, gpu in gpus.items() if gpu.gpu_id not in by_gpu_id]
    if shared:
        raise KfdUnreadable(f"card(s) {shared} share their PCI address with another node of {kfd}")
    return {card: by_gpu_id[gpu.gpu_id] for card, gpu in gpus.items()}


def card_vram(cards: Sequence[int] | None = None) -> dict[int, GpuVram]:
    """The video memory of each of ``cards``, or of every GPU this view can read when ``None``, by card, and whether the
    kernel lists a process holding it.

    Raises:
        KfdUnreadable: When a card is not one this view can read (see :func:`select_gpus`), its node names no render
            node, or the counters of that render node are not there or state no memory.
    """
    kfd = KFD_PATH
    gpus = dict(enumerate(gpu_topology(kfd).gpus)) if cards is None else select_gpus(kfd, cards)
    held = _held(kfd, [gpu.gpu_id for gpu in gpus.values()])
    return {card: _vram(kfd, gpu, held.get(gpu.gpu_id)) for card, gpu in gpus.items()}


def _held(kfd: Path, gpu_ids: list[int]) -> dict[int, bool]:
    """Whether the kernel lists a process with more than 1 GiB resident on each of ``gpu_ids``; none when its list of
    processes cannot be read."""
    try:
        resident = common_kfd.resident_pids(gpu_ids, kfd)
    except KfdUnreadable:
        return {}
    return {gpu_id: bool(pids) for gpu_id, pids in resident.items()}


def _vram(kfd: Path, gpu: GpuNode, held: bool | None) -> GpuVram:
    minor = render_minor(kfd, gpu.node)
    if minor is None:
        raise KfdUnreadable(f"node {gpu.node} of the GPU topology of {kfd} names no render node")
    device = DRM_PATH / f"{DRM_RENDER_NODE_PREFIX}{minor}" / DRM_DEVICE_DIR
    used, total = read_number(device / DRM_VRAM_USED_FILE), read_number(device / DRM_VRAM_TOTAL_FILE)
    if used is None or total is None or total <= 0:
        raise KfdUnreadable(f"{device} states no video memory (used {used}, total {total})")
    return GpuVram(used / _MIB, total / _MIB, held)
