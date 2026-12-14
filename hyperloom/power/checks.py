# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session's start reads of the machine, records, and refuses.

Seven flags of ``hyperloom optimize`` declare what the machine is at: the compute-partition mode of the card, the
cards' power cap, performance level and clock limit, and the node's power management and its limit. Each is an
assertion and nothing more: an operator sets the machine before the run, and the run refuses to start when a
declared value is not what it reads, or cannot be read. What is read is recorded whether or not a flag was given,
so that a session's numbers can be told from another's measured under other settings.

The rules and their words are Hyperloom 1.x's launch-time checks, written here on its two readers
(``gpu_power_settings``, ``gpu_partition``). Three things 1.x does there are not here: it could set the cap and the
level itself (``--apply-gpu-power-settings``), it checked that the streams sharing a partition fit its memory
(``--streams-per-partition``), and it published the shape in the environment for a benchmark script to fan out
over. 2.0 sets nothing and places no work on a card's partitions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from hyperloom.power import gpu_partition
from hyperloom.power import gpu_power_settings as power_settings
from hyperloom.power.gpu_power_settings import DeclaredPowerSettings
from hyperloom_common.amd_smi import NPM_ENABLED, AmdSmiError

#: The card whose compute-partition state describes the session, when it is not card 0.
PARTITION_GPU_ENV = "HYPERLOOM_PARTITION_GPU"

#: The keys of the power settings' record, as Hyperloom 1.x's sessions keep it.
DECLARED, OBSERVED, NODE, SHARED_NPM_NODE = "declared", "observed", "node", "shared_npm_node"

_UNREADABLE_MODE = (
    "--compute-partition-mode {declared} was declared, but GPU {gpu}'s compute-partition state could not be read, "
    "or no card was read to size its partitions by, so the claim cannot be checked. The flag asserts what the card "
    "is already in; it does not set it. Drop the flag to run without the assertion"
)
_MODE_MISMATCH = (
    "GPU {gpu} is in {mode}, not the declared {declared}. Nothing in a run changes the mode, so this session would "
    "measure {mode} and record it under a name its command line did not mean. Set the card to {declared} before "
    "the run, or drop the flag"
)
_PARTITIONED = (
    "GPU {gpu} is in {mode}, and nothing in this session places work on single partitions, so the shape is recorded "
    "and no memory is checked against a partition. Which device a server lands on is not decided here: treat the "
    "numbers as those of an unknown part of the card"
)
_CARDS_NOT_AT = "the GPUs are not at the declared power settings (set them with amd-smi before the run)"
_NODE_NOT_AT = "the node is not at the declared power management settings (NPM is set on the BMC)"
_CARDS_UNCHECKED = "the declared GPU power settings cannot be checked"
_NODE_UNCHECKED = "the declared node power management settings cannot be checked"
_SHARED = (
    "{shared}: firmware shares one power budget across every card on the node, so work on the others moves this "
    "session's measurements; give the session every GPU on the node, or pass --allow-shared-npm-node (at every "
    "start and resume) to measure anyway"
)


@dataclass(frozen=True)
class Machine:
    """What a start read of the machine. ``refusals`` is empty when the session may start."""

    #: The card's partition shape, as the session keeps it (``compute_partition``); empty when none was read.
    compute_partition: dict[str, Any] = field(default_factory=dict)
    #: The power settings: what was declared, what each card reported, and the node's power management.
    gpu_power_settings: dict[str, Any] = field(default_factory=dict)
    #: One line for each declared value the machine is not at, or that could not be checked.
    refusals: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def partition_gpu(environ: Mapping[str, str]) -> tuple[int, str]:
    """The card whose partition state describes this session (card 0 unless ``$HYPERLOOM_PARTITION_GPU`` names
    another), and a warning when the variable names none."""
    raw = str(environ.get(PARTITION_GPU_ENV, "") or "").strip()
    if not raw:
        return 0, ""
    try:
        gpu = int(raw)
    except ValueError:
        gpu = -1
    if gpu < 0:
        return 0, (
            f"${PARTITION_GPU_ENV}={raw} is no card's number: compute partitioning is read from GPU 0, whose shape "
            "may not be this session's"
        )
    return gpu, ""


def _partition(
    declared_mode: str, environ: Mapping[str, str]
) -> tuple[dict[str, Any], list[str], list[str], list[str]]:
    """The card's partition shape and what a declared mode makes of it: (record, refusals, warnings, notes)."""
    gpu, warning = partition_gpu(environ)
    warnings = [warning] if warning else []
    layout = gpu_partition.observe_partition(gpu)
    if layout is None:
        # Nothing declared and nothing readable is the ordinary case on a host without amd-smi.
        refusals = [_UNREADABLE_MODE.format(declared=declared_mode, gpu=gpu)] if declared_mode else []
        return {}, refusals, warnings, []
    if declared_mode and layout.mode != declared_mode:
        return {}, [_MODE_MISMATCH.format(gpu=gpu, mode=layout.mode, declared=declared_mode)], warnings, []
    if layout.partitioned:
        warnings.append(_PARTITIONED.format(gpu=gpu, mode=layout.mode))
    record = {
        "mode": layout.mode,
        "partitions": layout.partitions,
        "cu_per_partition": layout.cu_per_partition,
        "gib_per_partition": layout.gib_per_partition,
        # 2.0 places no work on single partitions: what 1.x's record says of a session whose framework serves.
        "fanout_expected": False,
    }
    return record, [], warnings, [f"compute partitioning: {layout.describe()}"]


def _node(declared: DeclaredPowerSettings) -> tuple[dict[str, Any] | None, list[str]]:
    """The node's power management as read, and why the declared values do not hold. No reading and no refusal
    when it cannot be read and nothing about it was declared (an amd-smi without the command, a card without it)."""
    try:
        node = power_settings.read_node_power_settings()
    except AmdSmiError as error:
        return None, [f"{_NODE_UNCHECKED}: {error}"] if any(declared.node_row().values()) else []
    return node, [f"{_NODE_NOT_AT}: {problem}" for problem in power_settings.declared_node_problems(node, declared)]


def _shared_node(node: Mapping[str, Any] | None, environ: Mapping[str, str]) -> tuple[list[int] | None, str]:
    """The cards a node with power management on has outside this session, and why it is shared: ``([], "")`` when
    the management is off or the session has every card; the cards are ``None`` when the session's cannot be named."""
    if not node or node.get(power_settings.NPM) != NPM_ENABLED:
        return [], ""
    try:
        outside = power_settings.gpus_outside_session(environ)
    except AmdSmiError as error:
        return None, f"node power management is enabled and the cards this session uses cannot be named ({error})"
    if not outside:
        return [], ""
    return outside, (
        f"node power management is enabled and GPU(s) {', '.join(map(str, outside))} are outside this session"
    )


def _power(
    declared: DeclaredPowerSettings, *, allow_shared_npm_node: bool, environ: Mapping[str, str]
) -> tuple[dict[str, Any], list[str]]:
    """The cards' and the node's power settings as read, and why a declared one does not hold: (record, refusals).

    A declared value that cannot be read is refused: an assertion nobody verified is not a satisfied one. With the
    node's power management on, the session must also have every card of the node, unless it is allowed to share it.
    """
    said = declared.as_record()
    # The node's settings need neither the cards' reading nor the mask: only a card's declaration refuses without them.
    of_cards = any(declared.card_row().values())
    try:
        observed = power_settings.read_gpu_power_settings()
    except AmdSmiError as error:
        if of_cards:
            return {DECLARED: said}, [f"{_CARDS_UNCHECKED}: {error}"]
        if not said:
            node, _ = _node(declared)
            return _sharing({NODE: node} if node is not None else {}, [], allow_shared_npm_node, environ)
        observed = {}
    try:
        gpus = power_settings.visible_gpu_indices(environ)
    except AmdSmiError as error:
        if of_cards:
            return {DECLARED: said}, [f"{_CARDS_UNCHECKED}: {error}"]
        gpus = None
    record: dict[str, Any] = {
        DECLARED: said,
        OBSERVED: {str(gpu): row for gpu, row in sorted(observed.items()) if gpus is None or gpu in gpus},
    }
    node, of_node = _node(declared)
    if node is not None:
        record[NODE] = node
    of_the_cards = [
        f"{_CARDS_NOT_AT}: {problem}"
        for problem in power_settings.declared_setting_problems(observed, declared, gpus=gpus)
    ]
    return _sharing(record, [*of_the_cards, *of_node], allow_shared_npm_node, environ)


def _sharing(
    record: dict[str, Any], refusals: list[str], allowed: bool, environ: Mapping[str, str]
) -> tuple[dict[str, Any], list[str]]:
    """``record`` and ``refusals`` with what a node whose power management is on adds: the cards outside the
    session, recorded when the session may share the node, a refusal when it may not."""
    outside, shared = _shared_node(record.get(NODE), environ)
    if shared and allowed:
        record[SHARED_NPM_NODE] = outside
    elif shared:
        refusals = [*refusals, _SHARED.format(shared=shared)]
    return record, refusals


def at_a_resume(
    mode: str, declared: DeclaredPowerSettings, compute_partition: Mapping[str, Any], settings: Mapping[str, Any]
) -> tuple[str, DeclaredPowerSettings]:
    """What a resume asserts: what its command line gives, and for what it leaves out, what the session holds. The
    mode is the one the session was measured in (``compute_partition``), declared or not; the power settings are
    the ones a start declared (``settings``, the session's record). As in Hyperloom 1.x, a flag given at a resume
    takes the place of the session's, and the machine is held to it."""
    held = settings.get(DECLARED) if isinstance(settings.get(DECLARED), Mapping) else {}
    return (
        mode or str(compute_partition.get("mode") or ""),
        DeclaredPowerSettings(
            power_cap_w=declared.power_cap_w or held.get(power_settings.POWER_CAP_W),
            perf_level=declared.perf_level or str(held.get(power_settings.PERF_LEVEL) or ""),
            sclk_max_mhz=declared.sclk_max_mhz or held.get(power_settings.SCLK_MAX_MHZ),
            npm=declared.npm or str(held.get(power_settings.NPM) or ""),
            node_power_limit_w=declared.node_power_limit_w or held.get(power_settings.NODE_POWER_LIMIT_W),
        ),
    )


def read(
    mode: str = "",
    declared: DeclaredPowerSettings | None = None,
    *,
    allow_shared_npm_node: bool = False,
    environ: Mapping[str, str],
) -> Machine:
    """Read the machine and hold it to what was declared: ``mode`` (a compute-partition mode, "" for none) and
    ``declared`` (the power settings). ``environ`` names the session's cards, by its visible-device masks."""
    declared = declared or DeclaredPowerSettings()
    partition, refused, warnings, notes = _partition(mode, environ)
    settings, of_power = _power(declared, allow_shared_npm_node=allow_shared_npm_node, environ=environ)
    return Machine(
        compute_partition=partition,
        gpu_power_settings=settings,
        refusals=(*refused, *of_power),
        warnings=tuple(warnings),
        notes=tuple(notes),
    )


__all__ = [
    "DECLARED",
    "NODE",
    "OBSERVED",
    "PARTITION_GPU_ENV",
    "SHARED_NPM_NODE",
    "DeclaredPowerSettings",
    "Machine",
    "at_a_resume",
    "partition_gpu",
    "read",
]
