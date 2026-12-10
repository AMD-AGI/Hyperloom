# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the machine says about its GPUs: what card each is, power cap, partition mode, ECC counts, memory in use.

A card is numbered as ``ROCR_VISIBLE_DEVICES`` numbers it. The memory in use is read from the driver's counters of each
card and the kernel's list of the processes holding it (:mod:`hyperloom.common.kfd_topology`), the rest through
``amd-smi`` and ``rocm-smi``, which number the cards by PCI
address instead: an amd-smi row is a card's by its KFD node (:func:`~hyperloom_common.amd_smi.gpus_in_rocm_order`), a
rocm-smi row by the PCI address the card's node of the topology states. Each is ``None`` when it cannot be read. A value
that could not be read is never filled in, and a check that needs it is not made (the runner records that it was not).
A setting the sheet declares is the exception: one that cannot be read counts as differing from the declaration. The
settings check (:func:`check_settings`) finds the test's cards by the same KFD nodes and names each, in its problems
and in what it records, by its amd-smi index: the number ``amd-smi set`` takes.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hyperloom_common.amd_smi import NPM_ENABLED, AmdSmiError, gpu_rows, gpus_in_rocm_order, run_amd_smi
from hyperloom_common.gpu_card import GpuCard, cards_of
from hyperloom.common.gpu_partition import MODE_PARTITION_COUNTS, PartitionError, read_partition_modes
from hyperloom.common.gpu_power_settings import (
    NODE_POWER_LIMIT_W,
    NPM,
    PERF_LEVEL,
    POWER_CAP_W,
    SCLK_MAX_MHZ,
    DeclaredPowerSettings,
    declared_node_problems,
    declared_setting_problems,
    gpus_outside_session,
    read_gpu_power_settings,
    read_node_power_settings,
    socket_power_cap_w,
    visible_gpu_indices,
)
from hyperloom.common.kfd_topology import KfdUnreadable, card_pci_addresses, card_vram, vram_busy
from hyperloom.contracts.power_settings import CardSettings, ObservedSettings
from hyperloom.measure.declared_hardware import DeclaredHardware

log = logging.getLogger(__name__)

__all__ = [
    "CARD_RELEASE_WAIT_SEC",
    "EccCounts",
    "GpuFacts",
    "SettingsCheck",
    "busy_gpus",
    "check_hardware",
    "check_settings",
    "ecc_counts",
    "read_gpu_facts",
    "released_gpus",
]

_JSON = "--json"
_PARTITION_MODE = "partition_mode"
_UNREADABLE = "unreadable"
#: The power settings of a card ``amd-smi`` did not report them for.
_UNREAD_CARD: dict[str, Any] = dict.fromkeys((POWER_CAP_W, PERF_LEVEL, SCLK_MAX_MHZ))
#: How long a visible card that holds memory before the test is read again. A server that crashed in the test before on
#: the card frees its memory only once its processes are torn down, and a retry that starts at once finds the card still
#: held and fails; a holder that lasts longer is not the last test's. The card watch's settle (``EXCESS_SETTLE_SEC``) is for
#: a server that exited, which frees its memory in seconds.
CARD_RELEASE_WAIT_SEC = 60.0
_RELEASE_STEP_SEC = 1.0
_TIMEOUT_SEC = 30.0
Runner = Callable[[Sequence[str]], str | None]


@dataclass(frozen=True)
class GpuFacts:
    """What one GPU says about itself."""

    index: int
    card: GpuCard
    power_cap_w: float | None
    partition_mode: str | None


@dataclass(frozen=True)
class EccCounts:
    correctable: int
    uncorrectable: int


def _run_tool(tool: str, args: Sequence[str]) -> str | None:
    """The stdout of ``<tool> <args>``, or ``None`` when the tool is missing, fails or times out."""
    if not shutil.which(tool):
        return None
    try:
        done = subprocess.run([tool, *args], capture_output=True, text=True, timeout=_TIMEOUT_SEC)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def amd_smi_or_none(args: Sequence[str]) -> str | None:
    """The stdout of ``amd-smi <args>``, or ``None`` where :func:`~hyperloom_common.amd_smi.run_amd_smi`
    raises (amd-smi missing, failing or timing out): a reading the runner cannot make is recorded, not fatal."""
    try:
        return run_amd_smi(args)
    except AmdSmiError:
        return None


def rocm_smi_or_none(args: Sequence[str]) -> str | None:
    """The stdout of ``rocm-smi <args>``, or ``None`` when it is missing, fails or times out."""
    return _run_tool("rocm-smi", args)


def _gpu_data(args: Sequence[str], run: Runner) -> list[dict[str, Any]] | None:
    raw = run(args)
    if raw is None:
        return None
    try:
        document = json.loads(raw)
    except ValueError:
        return None
    data = document.get("gpu_data") if isinstance(document, dict) else document
    return gpu_rows(data) if isinstance(data, list) else None


def _amd_smi_cards(visible: Sequence[int]) -> dict[int, int] | None:
    """The amd-smi index of each visible card amd-smi lists, or ``None`` when it cannot say how it numbers them."""
    try:
        order = gpus_in_rocm_order()
    except AmdSmiError as exc:
        log.warning("which amd-smi card each of GPUs %s is cannot be read: %s", list(visible), exc)
        return None
    return {card: order[card] for card in visible if card < len(order)}


def read_gpu_facts(visible: Sequence[int], run: Runner = amd_smi_or_none) -> list[GpuFacts] | None:
    """The card, power cap and partition mode of each visible GPU, or ``None`` when ``amd-smi`` cannot say."""
    static = _gpu_data(["static", _JSON], run)
    indices = None if static is None else _amd_smi_cards(visible)
    if indices is None:
        return None
    rows = {row["gpu"]: row for row in static}
    visible_rows = {gpu: rows[index] for gpu, index in indices.items() if index in rows}
    try:
        cards = cards_of(list(visible_rows.values()))
    except AmdSmiError:
        return None
    partitions = {item["gpu"]: item.get("partition") for item in _gpu_data(["static", "--partition", _JSON], run) or []}
    return [_facts(gpu, cards[row["gpu"]], row, partitions.get(row["gpu"])) for gpu, row in visible_rows.items()]


def _facts(gpu: int, card: GpuCard, row: dict[str, Any], partition: dict[str, Any] | None) -> GpuFacts:
    modes = partition or {}
    mode = "/".join(str(modes[k]) for k in ("accelerator_partition", "memory_partition") if modes.get(k))
    return GpuFacts(gpu, card, socket_power_cap_w(row.get("limit")), mode or None)


def _every_card(
    visible: Sequence[int], cards: dict[int, int], listed: dict[int, EccCounts]
) -> dict[int, EccCounts] | None:
    """The counts of each visible card, from ``listed`` by the tool's index of each of ``cards``; ``None`` unless every
    visible card has them."""
    counts = {card: listed[index] for card, index in cards.items() if index in listed}
    return counts if counts and set(counts) == set(visible) else None


def _ecc(item: dict[str, Any]) -> EccCounts | None:
    ecc = item.get("ecc") or {}
    correctable, uncorrectable = ecc.get("total_correctable_count"), ecc.get("total_uncorrectable_count")
    if isinstance(correctable, int) and isinstance(uncorrectable, int):
        return EccCounts(correctable, uncorrectable)
    return None


def _amd_smi_ecc(visible: Sequence[int], run: Runner) -> dict[int, EccCounts] | None:
    data = _gpu_data(["metric", "--ecc", _JSON], run)
    cards = None if data is None else _amd_smi_cards(visible)
    if cards is None:
        return None
    return _every_card(visible, cards, {item["gpu"]: counts for item in data if (counts := _ecc(item)) is not None})


_RAS_GPU = re.compile(r"^GPU\[(\d+)\]:")
_RAS_BLOCK = re.compile(r"^\s*\w+\s+(?:ENABLED|DISABLED)\s+(\d+)\s+(\d+)\s*$")
_BUS = re.compile(r"^GPU\[(\d+)\]\s*:\s*PCI Bus:\s*(\S+)\s*$")


def _rocm_smi_cards(visible: Sequence[int], run: Runner) -> dict[int, int]:
    """The rocm-smi index of each visible card ``rocm-smi --showbus`` lists at the PCI address of the card's node of the
    topology; none when those addresses cannot be read."""
    try:
        addresses = card_pci_addresses(visible)
    except KfdUnreadable as exc:
        log.warning("the PCI addresses of GPUs %s cannot be read: %s", list(visible), exc)
        return {}
    matches = map(_BUS.match, (run(["--showbus"]) or "").splitlines())
    listed = {match[2].lower(): int(match[1]) for match in matches if match}
    return {card: listed[address] for card, address in addresses.items() if address in listed}


def _ras_totals(raw: str) -> dict[int, EccCounts]:
    """The counts ``rocm-smi --showrasinfo`` prints per block, summed per rocm-smi index; a block without counts adds
    nothing, so a GPU whose section has none is not in the result: it says nothing about its errors."""
    totals: dict[int, list[int]] = {}
    gpu: int | None = None
    for line in raw.splitlines():
        header, block = _RAS_GPU.match(line), _RAS_BLOCK.match(line)
        if header:
            gpu = int(header.group(1))
        elif block and gpu is not None:
            sums = totals.setdefault(gpu, [0, 0])
            sums[0] += int(block.group(1))
            sums[1] += int(block.group(2))
    return {index: EccCounts(*sums) for index, sums in totals.items()}


def _rocm_smi_ras(visible: Sequence[int], run: Runner) -> dict[int, EccCounts] | None:
    raw = run(["--showrasinfo"])
    return None if raw is None else _every_card(visible, _rocm_smi_cards(visible, run), _ras_totals(raw))


def ecc_counts(
    visible: Sequence[int], run: Runner = amd_smi_or_none, ras: Runner = rocm_smi_or_none
) -> dict[int, EccCounts] | None:
    """Accumulated correctable and uncorrectable ECC counts per visible GPU, or ``None`` when they cannot be read.

    ``amd-smi metric --ecc`` first; when it is missing or does not give every visible GPU, the RAS information of
    ``rocm-smi``.
    """
    counts = _amd_smi_ecc(visible, run)
    return counts if counts is not None else _rocm_smi_ras(visible, ras)


def busy_gpus(visible: Sequence[int]) -> list[int] | None:
    """The visible GPUs :func:`hyperloom.common.kfd_topology.vram_busy` counts busy (a process the kernel lists holds
    more than 1 GiB on it, or, where that list cannot be read, its used VRAM is above 1% of it and 1 GiB), or ``None``
    when the memory use of any of them cannot be read."""
    try:
        used = card_vram(visible)
    except KfdUnreadable as exc:
        log.warning("the memory use of GPUs %s cannot be read: %s", list(visible), exc)
        return None
    return [index for index in visible if vram_busy(used[index])]


def released_gpus(visible: Sequence[int]) -> list[int] | None:
    """:func:`busy_gpus`, read again every second while a card is busy, until it is released or
    :data:`CARD_RELEASE_WAIT_SEC` has passed; the last reading decides."""
    deadline = time.monotonic() + CARD_RELEASE_WAIT_SEC
    busy = busy_gpus(visible)
    while busy and time.monotonic() < deadline:
        time.sleep(_RELEASE_STEP_SEC)
        busy = busy_gpus(visible)
    return busy


def check_hardware(
    facts: Sequence[GpuFacts],
    *,
    card: GpuCard | None,
    gpu_count: int,
) -> list[str]:
    """What differs between the machine and the sheet's ``hardware``: too few GPUs, or a card of another kind than the
    sheet names. A card the sheet does not name is not compared."""
    problems = []
    if len(facts) < gpu_count:
        problems.append(f"{len(facts)} GPUs visible, {gpu_count} needed")
    for gpu in facts:
        if card is not None and not gpu.card.same_kind(card):
            problems.append(f"GPU {gpu.index} is {gpu.card.describe()}, not {card.describe()}")
    return problems


@dataclass(frozen=True)
class SettingsCheck:
    """What the test's cards and their node read as before the test, held to what its sheet declares: ``settings`` is
    ``None`` when nothing could be read, ``problems`` say where the machine is not as declared, and ``notes`` what
    could not be read that the sheet does not declare."""

    settings: ObservedSettings | None = None
    problems: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass
class _Found:
    """The problems and notes of a settings check, gathered as its readings are made."""

    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: The readings that failed and that the sheet declares nothing of, each with why; one note names them all.
    undeclared: list[str] = field(default_factory=list)

    def unread(self, what: str, why: Exception, declared: object) -> None:
        """``what`` could not be read: a problem when the sheet declares it, part of the check's note when it does not."""
        if declared:
            self.problems.append(f"the declared {what} cannot be checked: {why}")
        else:
            self.undeclared.append(f"the {what} ({why})")

    def all_notes(self) -> tuple[str, ...]:
        """The notes, with the one that names every undeclared reading that failed."""
        if not self.undeclared:
            return tuple(self.notes)
        return (*self.notes, f"undeclared settings that could not be read: {'; '.join(self.undeclared)}")


def _reading(value: Any) -> float | None:
    """A numeric reading as the result states it: ``None`` unless it is a finite number that is not negative."""
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value) if numeric and math.isfinite(value) and value >= 0 else None


def _power_rows(declared: DeclaredPowerSettings, found: _Found) -> dict[int, dict[str, Any]] | None:
    """The power cap, performance level and clock limit of every card ``amd-smi`` lists; ``None`` when it cannot say."""
    try:
        settings = read_gpu_power_settings()
    except AmdSmiError as exc:
        found.unread("GPU power settings", exc, any(declared.card_row().values()))
        return None
    return {
        gpu: {
            POWER_CAP_W: _reading(row.get(POWER_CAP_W)),
            PERF_LEVEL: row.get(PERF_LEVEL) or None,
            SCLK_MAX_MHZ: _reading(row.get(SCLK_MAX_MHZ)),
        }
        for gpu, row in settings.items()
    }


def _partition_modes(declared: str, found: _Found) -> dict[int, str] | None:
    """The compute-partition mode of every card ``amd-smi`` lists; ``None`` when it cannot say."""
    try:
        return read_partition_modes()
    except PartitionError as exc:
        found.unread("compute-partition mode", exc, declared)
        return None


def _mode_problems(rows: Mapping[int, Mapping[str, Any]], declared: str) -> list[str]:
    """Why the cards are not in the declared compute-partition mode. With none declared, cards split into partitions
    are the problem: a partition does not measure what a whole card does, and a session files its results under the
    mode it declares."""
    if declared:
        return [
            f"GPU {gpu} compute-partition mode is {row[_PARTITION_MODE] or _UNREADABLE!r}, declared {declared!r}"
            for gpu, row in rows.items()
            if row[_PARTITION_MODE] != declared
        ]
    split = {
        gpu: row[_PARTITION_MODE] for gpu, row in rows.items() if MODE_PARTITION_COUNTS.get(row[_PARTITION_MODE], 1) > 1
    }
    if not split:
        return []
    return [
        f"GPU(s) {', '.join(map(str, split))} are split into compute partitions "
        f"({', '.join(sorted(set(split.values())))}) and the sheet declares no compute-partition mode: "
        "a session on partitioned cards declares their mode"
    ]


def _card_rows(cards: set[int] | None, declared: DeclaredHardware, found: _Found) -> dict[int, dict[str, Any]]:
    """The settings of ``cards`` by ``amd-smi`` index, held to ``declared``: of every card listed for ``None``, and of
    none when neither the power settings nor the partition modes can be read."""
    power, modes = _power_rows(declared.power, found), _partition_modes(declared.partition_mode, found)
    if power is None and modes is None:
        return {}
    power_of, mode_of = power or {}, modes or {}
    rows = {
        gpu: {**_UNREAD_CARD, **power_of.get(gpu, {}), _PARTITION_MODE: mode_of.get(gpu)}
        for gpu in sorted({*power_of, *mode_of} if cards is None else cards)
    }
    if power is not None:
        found.problems += declared_setting_problems(rows, declared.power)
    if modes is not None:
        found.problems += _mode_problems(rows, declared.partition_mode)
    return rows


def _node_row(declared: DeclaredPowerSettings, found: _Found) -> dict[str, Any]:
    """The node's power management state and limit, held to ``declared``; empty when ``amd-smi`` cannot read them."""
    try:
        node = read_node_power_settings()
    except AmdSmiError as exc:
        found.unread("node power management settings", exc, any(declared.node_row().values()))
        return {}
    found.problems += declared_node_problems(node, declared)
    return {NPM: node.get(NPM) or None, NODE_POWER_LIMIT_W: _reading(node.get(NODE_POWER_LIMIT_W))}


def _cards_outside(
    node: Mapping[str, Any], declared: DeclaredHardware, environ: Mapping[str, str], found: _Found
) -> tuple[int, ...]:
    """The cards a node with power management enabled has outside the test: a problem unless the sheet allows them,
    because the node's firmware moves power between all of its cards."""
    if node.get(NPM) != NPM_ENABLED:
        return ()
    try:
        outside = tuple(gpus_outside_session(environ))
    except AmdSmiError as exc:
        outside, shared = (), f"the test's cards cannot be told from the node's others ({exc})"
    else:
        shared = f"GPU(s) {', '.join(map(str, outside))} are outside the test" if outside else ""
    if shared and not declared.allow_shared_npm_node:
        found.problems.append(
            f"node power management is enabled and {shared}: firmware shares one power budget across every card on "
            "the node, so work on the others moves this test's measurements; a session holds every GPU of such a node "
            "or declares that it may share it"
        )
    elif shared and not outside:
        found.notes.append(f"node power management is enabled and {shared}; the sheet allows a shared node")
    return outside


def check_settings(declared: DeclaredHardware, environ: Mapping[str, str]) -> SettingsCheck:
    """Read the power settings and compute-partition mode of the cards the visible-device masks in ``environ`` expose
    (of every card ``amd-smi`` lists, when it sets none) and the node's power management, and hold them to ``declared``.

    A mask number is a ROCm number, so the cards are named through ``amd-smi list``, never taken as ``amd-smi``
    indices. A declared value that differs, or cannot be read, is a problem; one the sheet does not declare is recorded
    when it can be read and noted when it cannot. Nothing is set.
    """
    found = _Found()
    rows: dict[int, dict[str, Any]] = {}
    try:
        cards = visible_gpu_indices(environ)
    except AmdSmiError as exc:
        declares_cards = declared.partition_mode or any(declared.power.card_row().values())
        found.unread("settings of the test's cards", exc, declares_cards)
    else:
        rows = _card_rows(cards, declared, found)
    node = _node_row(declared.power, found)
    settings = ObservedSettings(
        cards=tuple(CardSettings(gpu, **row) for gpu, row in rows.items()),
        npm=node.get(NPM),
        node_power_limit_w=node.get(NODE_POWER_LIMIT_W),
        shared_npm_node=_cards_outside(node, declared, environ, found),
    )
    read = settings != ObservedSettings()
    return SettingsCheck(settings if read else None, tuple(found.problems), found.all_notes())
