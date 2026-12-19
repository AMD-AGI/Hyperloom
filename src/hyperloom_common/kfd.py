# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-process, per-GPU resident memory, read from the kernel's list of the processes that use the GPUs.

``/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>`` holds the bytes process ``pid`` has resident on the GPU whose
``topology/nodes/<n>/gpu_id`` is ``gpu_id``. ROCm numbers the GPUs in the order of those topology nodes (the nodes whose
``gpu_id`` is not 0, by node number). A container shown a subset of the GPUs is refused the ``gpu_id`` of the other GPU
nodes; those nodes are left out and the GPUs are numbered among the readable ones, as the runtime numbers them
(``hyperloom.sandbox.card_occupancy`` reads the topology the same way). Unlike the VRAM a card reports as used, which
includes what the driver reserves on an idle card, this figure is only what processes hold.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

__all__ = [
    "KFD_ROOT",
    "OPENED_ONLY_VRAM_BYTES",
    "GpuNode",
    "GpuTopology",
    "KfdUnreadable",
    "gpu_ids",
    "gpu_ids_by_pci_bus",
    "gpu_topology",
    "read_number",
    "render_minors",
    "resident_pids",
]

#: The kernel's list of the processes that use the GPU compute interface, with the GPU topology beside it.
KFD_ROOT = Path("/sys/class/kfd/kfd")
#: A process that opened a card but runs nothing on it keeps 36-52 KiB of page tables there, up to 1.7 MiB once ROCr has
#: initialised the card (recorded on MI355X); a server or a compute job holds gigabytes. 1 GiB leaves room for a runtime
#: that maps larger staging buffers on every card it opens.
OPENED_ONLY_VRAM_BYTES = 1 << 30

_PROCESSES = "proc"
_NODES = "topology/nodes"
_NODE_GPU_ID = "gpu_id"
_NODE_PROPERTIES = "properties"
_VRAM_PREFIX = "vram_"
#: The ``properties`` line naming a GPU node's DRM render node, ``drm_render_minor 128``; a CPU node's reads 0.
_RENDER_MINOR = "drm_render_minor"
#: A process or node entry that went away while it was read.
_GONE = (FileNotFoundError, ProcessLookupError, NotADirectoryError)
_PERMISSION_DENIED = "permission denied"


class KfdUnreadable(Exception):
    """The kernel's files cannot be read as the reader needs them; the message says why, and ``denied`` whether it is
    because this view refuses them (permission denied) rather than because they are missing or malformed."""

    def __init__(self, message: str, *, denied: bool = False) -> None:
        super().__init__(message)
        self.denied = denied


class GpuNode(NamedTuple):
    """A GPU of the kernel's topology: its node number and the id the kernel's process list names it by."""

    node: int
    gpu_id: int


class GpuTopology(NamedTuple):
    """The GPUs of the topology this view can read, in the order ROCm numbers them, and how many GPU nodes it is
    refused."""

    gpus: list[GpuNode]
    denied: int


def read_number(path: Path) -> int | None:
    """The number in one file of the kernel's; ``None`` when its entry went away while it was read.

    Raises:
        KfdUnreadable: The file is refused to this view (``denied``) or does not hold a number.
    """
    try:
        return int(path.read_text(encoding="ascii").strip())
    except _GONE:
        return None
    except PermissionError as exc:
        raise KfdUnreadable(f"{path} is refused to this view: {_PERMISSION_DENIED}", denied=True) from exc
    except (OSError, ValueError) as exc:
        raise KfdUnreadable(f"{path} does not hold a number ({type(exc).__name__})") from exc


def gpu_topology(kfd: Path) -> GpuTopology:
    """The GPUs of the topology under ``kfd``, in the order ROCm numbers them: the nodes that are not a CPU, by node
    number, leaving out those this view is refused (another container's GPUs), as the runtime does.

    Raises:
        KfdUnreadable: The topology cannot be listed, a node went away or is unreadable for another reason than a
            refusal, or every GPU node is refused (``denied``).
    """
    try:
        nodes = sorted(int(entry.name) for entry in (kfd / _NODES).iterdir() if entry.name.isdigit())
    except OSError as exc:
        raise KfdUnreadable(f"the topology {kfd / _NODES} cannot be listed ({type(exc).__name__})") from exc
    gpus = []
    denied = 0
    for node in nodes:
        try:
            gpu_id = read_number(kfd / _NODES / str(node) / _NODE_GPU_ID)
        except KfdUnreadable as exc:
            if not exc.denied:
                raise
            denied += 1
            continue
        if gpu_id is None:
            raise KfdUnreadable(f"topology node {node} went away while it was read")
        if gpu_id:
            gpus.append(GpuNode(node, gpu_id))
    if denied and not gpus:
        raise KfdUnreadable(
            f"every one of the {denied} GPU nodes of {kfd / _NODES} is refused to this view: {_PERMISSION_DENIED}",
            denied=True,
        )
    return GpuTopology(gpus, denied)


def _gpu_nodes(kfd: Path) -> list[GpuNode]:
    """:func:`gpu_topology`'s GPUs, once the driver's process list is known to be there.

    Raises:
        KfdUnreadable: See :func:`gpu_ids`.
    """
    if not (kfd / _PROCESSES).is_dir():
        raise KfdUnreadable(f"{kfd / _PROCESSES} is not there: no AMD GPU driver interface in this view")
    return gpu_topology(kfd).gpus


def gpu_ids(kfd: Path = KFD_ROOT) -> list[int]:
    """The kernel's id of every GPU this view can read, in the order ROCm numbers them: the topology nodes that are not
    a CPU, by node number, leaving out the nodes whose ``gpu_id`` this view is refused (another container's GPUs).

    Raises:
        KfdUnreadable: There is no driver interface, the topology cannot be listed, a node went away or is unreadable
            for another reason than a refusal, or every GPU node is refused.
    """
    return [gpu_id for _node, gpu_id in _gpu_nodes(kfd)]


def _properties(path: Path) -> dict[str, str]:
    """The ``key value`` lines of a topology node's ``properties`` file.

    Raises:
        KfdUnreadable: The file cannot be read.
    """
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except OSError as exc:
        raise KfdUnreadable(f"{path} cannot be read ({type(exc).__name__})") from exc
    return dict(line.split(None, 1) for line in lines if len(line.split(None, 1)) == 2)


def gpu_ids_by_pci_bus(kfd: Path = KFD_ROOT) -> dict[str, int]:
    """The kernel's id of every GPU this view can read, keyed by its PCI address as ``dddd:bb:dd.f`` in lowercase
    (the ``domain`` and ``location_id`` of the node's properties). An address two nodes share is left out.

    Raises:
        KfdUnreadable: See :func:`gpu_ids`; or a node's properties cannot be read or name no address.
    """
    found: dict[str, list[int]] = {}
    for node, gpu_id in _gpu_nodes(kfd):
        path = kfd / _NODES / str(node) / _NODE_PROPERTIES
        props = _properties(path)
        try:
            domain, location = int(props["domain"]), int(props["location_id"])
        except (KeyError, ValueError) as exc:
            raise KfdUnreadable(f"{path} names no PCI address") from exc
        bus = f"{domain:04x}:{location >> 8:02x}:{(location >> 3) & 0x1F:02x}.{location & 0x7:x}"
        found.setdefault(bus, []).append(gpu_id)
    return {bus: ids[0] for bus, ids in found.items() if len(ids) == 1}


def render_minors(kfd: Path = KFD_ROOT) -> list[int]:
    """The minor number of the DRM render node of every GPU this view can read, in the order ROCm numbers them (the
    ``drm_render_minor`` of each node's properties).

    Raises:
        KfdUnreadable: See :func:`gpu_ids`; or a node's properties cannot be read or name no render node.
    """
    minors = []
    for node, _gpu_id in _gpu_nodes(kfd):
        path = kfd / _NODES / str(node) / _NODE_PROPERTIES
        value = _properties(path).get(_RENDER_MINOR, "").strip()
        if not value.isdigit() or not int(value):
            raise KfdUnreadable(f"{path} names no {_RENDER_MINOR}")
        minors.append(int(value))
    return minors


def resident_pids(gpus: Sequence[int], kfd: Path = KFD_ROOT) -> dict[int, list[int]]:
    """The processes with more than :data:`OPENED_ONLY_VRAM_BYTES` resident on each of ``gpus`` (kernel GPU ids).

    Raises:
        KfdUnreadable: The process list cannot be listed, or a process's file is refused or malformed.
    """
    try:
        pids = sorted(int(entry.name) for entry in (kfd / _PROCESSES).iterdir() if entry.name.isdigit())
    except OSError as exc:
        raise KfdUnreadable(f"the process list {kfd / _PROCESSES} cannot be listed ({type(exc).__name__})") from exc
    resident: dict[int, list[int]] = {gpu: [] for gpu in gpus}
    for pid in pids:
        process = kfd / _PROCESSES / str(pid)
        for gpu in resident:
            # A process has no vram file for a GPU it never opened, and none once it is gone: nothing resident.
            if (read_number(process / f"{_VRAM_PREFIX}{gpu}") or 0) > OPENED_ONLY_VRAM_BYTES:
                resident[gpu].append(pid)
    return resident
