# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether the GPUs a round starts its server on are visible to ``amd-smi`` and free of other processes.

A round's GPUs are the server's ``ROCR_VISIBLE_DEVICES`` numbers, which ROCm assigns in KFD node order while
``amd-smi process`` indexes cards in PCI order, so each is translated to its amd-smi card before its row is read. A GPU
another process holds would make the server fail, or worse, measure beside a foreign workload, so the round refuses
before it spawns anything. A ROCm process opens every GPU ROCr enumerates whatever its HIP mask (the round's own server
runs under a ROCr mask of its GPUs) and keeps its page tables and runtime context resident on each, so a process holds a
GPU only when it has more than 1 GiB resident on that GPU.

That figure is read from the kernel: ``/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>`` holds the bytes process ``pid`` has
resident on the GPU whose ``topology/nodes/<n>/gpu_id`` is ``gpu_id``. ROCm numbers the GPUs in the order of those
topology nodes (the nodes whose ``gpu_id`` is not 0, by node number), which is also the order of the ``node_id``
``amd-smi list`` reports per card, so ROCm GPU ``n`` is the ``n``-th such node and amd-smi card
``gpus_in_rocm_order()[n]``; :mod:`hyperloom_common.kfd` reads the figure and the topology. amd-smi's own per-process
figure is not used while the kernel's is readable: for a process that opened several cards (a vLLM worker opens the
render nodes of all eight GPUs) ``amd-smi process`` 26.2 reports one number on every card, the tensor-parallel rank 0's
resident bytes on all eight, while the kernel lists each rank's memory on its own GPU only. A container shown a subset
of the GPUs is refused the ``gpu_id`` of the other GPU nodes; those nodes are left out and the GPUs are numbered among
the readable ones, as the runtime numbers them (``hyperloom.sandbox.card_occupancy`` reads the topology the same way).
When the kernel's list cannot be read (no driver interface, the topology or the process list refused, every GPU node
refused, a process's file refused, or a topology whose GPU count differs from amd-smi's) the check logs why and
amd-smi's figure decides instead, as it did before, including its rule that an entry reporting no memory holds the GPU.

A GPU that is only held is read again until its holder exits or the release window passes, since the holder is most
likely the previous round's server still exiting; a GPU no wait can free refuses at once.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom_common.amd_smi import AmdSmiError, gpu_rows, gpus_in_rocm_order, metric_value, read_amd_smi_json
from hyperloom_common.kfd import KFD_ROOT, OPENED_ONLY_VRAM_BYTES, KfdUnreadable, gpu_ids, render_minors, resident_pids

from inference_suite.contracts.report import FailedStep
from inference_suite.runtime.watch import POLL_SEC, RoundGate, Stop

log = logging.getLogger(__name__)

#: How long a held GPU is waited on. A torn-down sglang server's ranks stay <defunct> or exiting, with their memory
#: still listed by amd-smi, for ~25 s after the round that ran them ended (recorded on MI355X between back-to-back
#: rounds on the same cards); 90 s covers a slow exit, and a holder that outlasts it is not the last round's server.
RELEASE_WAIT_SEC = 90.0
#: How often a held GPU is read again; each read runs ``amd-smi process``.
RELEASE_STEP_SEC = 5.0

_KFD_ROOT = KFD_ROOT


@dataclass(frozen=True)
class _Refusal:
    """Why one GPU, or the whole check, refuses; ``held`` when a holder exiting would clear it."""

    reason: str
    held: bool


def _holder(entry: object) -> str | None:
    """The process one ``process_list`` entry names when amd-smi's figure says it holds the GPU; amd-smi nests it under
    ``process_info`` on some releases, and an idle GPU's lone entry carries a sentence there instead. An entry that does
    not report its resident memory holds the GPU."""
    info = _info(entry)
    if info is None:
        return None
    memory = info.get("memory_usage")
    vram = metric_value(memory.get("vram_mem")) if isinstance(memory, Mapping) else None
    if vram is not None and vram <= OPENED_ONLY_VRAM_BYTES:
        return None
    return _named(info.get("pid", "?"), info.get("name"))


def _info(entry: object) -> Mapping[str, Any] | None:
    info = entry.get("process_info", entry) if isinstance(entry, Mapping) else None
    return info if isinstance(info, Mapping) else None


def _named(pid: object, name: object) -> str:
    return f"pid {pid} ({name or 'unnamed'})"


def _holders(row: Mapping[str, Any]) -> list[str]:
    return [holder for entry in row.get("process_list") or () if (holder := _holder(entry)) is not None]


def _kfd_holders(row: Mapping[str, Any], pids: Sequence[int]) -> list[str]:
    """``pids``, which the kernel lists with memory on the GPU, named the way amd-smi's row for its card names them."""
    names = {info.get("pid"): info.get("name") for entry in row.get("process_list") or () if (info := _info(entry))}
    return [_named(pid, names.get(pid)) for pid in pids]


#: The major number of every DRM character device on Linux.
_DRM_MAJOR = 226


class GpuAssignmentError(RuntimeError):
    """The OS identity of a round's card cannot be read."""


def gpu_assignment(gpus: Sequence[int], *, kfd: Path = _KFD_ROOT) -> str:
    """``gpus`` (``ROCR_VISIBLE_DEVICES`` numbers), in order, as HRX's ``HAL_AMD_GPU_ASSIGNMENT`` names cards: the DRM
    render node of each GPU's topology node, ``linux_device:226:<minor>``, comma-separated.

    Raises:
        GpuAssignmentError: The topology cannot be read, a GPU is not visible, or its node names no render node.
    """
    try:
        minors = render_minors(kfd)
    except KfdUnreadable as exc:
        raise GpuAssignmentError(str(exc)) from exc
    invisible = [gpu for gpu in gpus if gpu >= len(minors)]
    if invisible:
        raise GpuAssignmentError(
            f"GPUs {', '.join(map(str, invisible))} are not visible (this view reads {len(minors)})"
        )
    return ",".join(f"linux_device:{_DRM_MAJOR}:{minors[gpu]}" for gpu in gpus)


def _kfd_resident(gpus: Sequence[int], card_count: int, kfd: Path) -> dict[int, list[int]]:
    """The processes with more than :data:`~hyperloom_common.kfd.OPENED_ONLY_VRAM_BYTES` resident on each of ``gpus``
    (ROCm numbers that are all visible), from the kernel's per-process, per-GPU figure.

    Raises:
        KfdUnreadable: The kernel's list cannot be read in this view, or its GPUs are not the ``card_count`` cards
            amd-smi lists.
    """
    ids = gpu_ids(kfd)
    if len(ids) != card_count:
        raise KfdUnreadable(f"this view reads {len(ids)} GPUs in the kernel's topology and amd-smi lists {card_count}")
    resident = resident_pids([ids[gpu] for gpu in gpus], kfd)
    return {gpu: resident[ids[gpu]] for gpu in gpus}


def _refusal(
    gpu: int,
    rocm_order: Sequence[int],
    rows: Mapping[int, Mapping[str, Any]],
    resident: Mapping[int, Sequence[int]] | None,
) -> _Refusal | None:
    if gpu >= len(rocm_order):
        return _Refusal(f"GPU {gpu}: not visible (the host has GPUs 0-{len(rocm_order) - 1})", held=False)
    card = rocm_order[gpu]
    row = rows.get(card)
    if row is None:
        return _Refusal(f"GPU {gpu} (amd-smi card {card}): not listed by amd-smi process", held=False)
    holders = _holders(row) if resident is None else _kfd_holders(row, resident[gpu])
    if holders:
        return _Refusal(f"GPU {gpu} (amd-smi card {card}): held by {', '.join(holders)}", held=True)
    return None


def _refusals(gpus: Sequence[int], fallbacks: set[str]) -> list[_Refusal]:
    """One reading of why each of ``gpus`` cannot take a new server; empty when all are free. The kernel's per-GPU
    figure decides who holds a GPU; amd-smi's only when the kernel's list cannot be read, which is logged once per
    reason in ``fallbacks`` (the reasons already logged for this check)."""
    try:
        rocm_order = gpus_in_rocm_order()
        rows = {row["gpu"]: row for row in gpu_rows(read_amd_smi_json("process"))}
    except AmdSmiError as exc:
        return [_Refusal(f"GPUs {', '.join(map(str, gpus))} cannot be checked: {exc}", held=False)]
    visible = [gpu for gpu in gpus if gpu < len(rocm_order)]
    try:
        resident: dict[int, list[int]] | None = _kfd_resident(visible, len(rocm_order), _KFD_ROOT)
    except KfdUnreadable as exc:
        resident = None
        if str(exc) not in fallbacks:
            fallbacks.add(str(exc))
            log.warning(
                "GPUs %s: the kernel's per-GPU memory list cannot be read (%s); amd-smi's figure decides who holds them",
                ", ".join(map(str, gpus)),
                exc,
            )
    return [refusal for gpu in gpus if (refusal := _refusal(gpu, rocm_order, rows, resident)) is not None]


def _gated_sleep(seconds: float, gate: RoundGate) -> Stop | None:
    until = time.monotonic() + seconds
    while (now := time.monotonic()) < until:
        if (stop := gate.check(now)) is not None:
            return stop
        time.sleep(min(POLL_SEC, until - now))
    return None


def amd_smi_cards(gpus: Sequence[int]) -> tuple[int, ...]:
    """The amd-smi card behind each of ``gpus`` (``ROCR_VISIBLE_DEVICES`` numbers), in the same order.

    Raises:
        AmdSmiError: The card order cannot be read, or a GPU is not visible.
    """
    rocm_order = gpus_in_rocm_order()
    invisible = [gpu for gpu in gpus if gpu >= len(rocm_order)]
    if invisible:
        raise AmdSmiError(f"GPUs {', '.join(map(str, invisible))} are not visible (the host has {len(rocm_order)})")
    return tuple(rocm_order[gpu] for gpu in gpus)


def await_free_gpus(gpus: Sequence[int], gate: RoundGate) -> Stop | None:
    """``None`` once ``gpus`` (``ROCR_VISIBLE_DEVICES`` numbers) can take a new server; otherwise a
    ``GPUS_UNAVAILABLE`` stop naming each GPU that is held or not visible, or the stop ``gate`` trips while a held
    GPU is waited on."""
    deadline = time.monotonic() + RELEASE_WAIT_SEC
    fallbacks: set[str] = set()
    while refusals := _refusals(gpus, fallbacks):
        if not all(refusal.held for refusal in refusals) or time.monotonic() >= deadline:
            return Stop(FailedStep.GPUS_UNAVAILABLE, "; ".join(refusal.reason for refusal in refusals))
        if (stop := _gated_sleep(RELEASE_STEP_SEC, gate)) is not None:
            return stop
    return None


__all__ = [
    "RELEASE_STEP_SEC",
    "RELEASE_WAIT_SEC",
    "GpuAssignmentError",
    "amd_smi_cards",
    "await_free_gpus",
    "gpu_assignment",
]
