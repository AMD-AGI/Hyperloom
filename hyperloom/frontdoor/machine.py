# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The machine's settings a campaign is measured under: checked at a start and at a resume, and kept in the session.

Seven flags of Hyperloom 1.x declare what the machine is at, and set nothing:

- ``--compute-partition-mode``: the mode the card is partitioned in;
- ``--gpu-power-cap-w``, ``--gpu-perf-level``, ``--gpu-sclk-max-mhz``: the cards' power cap, performance level and
  graphics clock limit;
- ``--node-power-management``, ``--node-power-limit-w``: the node's power management and the limit it enforces;
- ``--allow-shared-npm-node``: the permission to measure on a node whose power management is on while the
  session's visible-device mask leaves some of its cards out.

``check`` reads the machine (``hyperloom.power.checks``), refuses with one line for each declared value the
machine is not at, and gives back what the session keeps: ``compute_partition`` and ``gpu_power_settings`` in its
manifest, under Hyperloom 1.x's names. It runs before anything of a session is made, and again at every resume,
where a flag the command line leaves out stands as the session holds it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from hyperloom.frontdoor import Refused
from hyperloom.frontdoor.flags import Settings
from hyperloom.power import checks
from hyperloom.power.gpu_power_settings import DeclaredPowerSettings

#: The manifest's keys for what a start read of the machine, as Hyperloom 1.x's sessions name them.
COMPUTE_PARTITION, GPU_POWER_SETTINGS = "compute_partition", "gpu_power_settings"


def declared(settings: Settings) -> tuple[str, DeclaredPowerSettings]:
    """What the command line declares of the machine: the partition mode ("" for none) and the power settings."""
    return (
        settings.compute_partition_mode or "",
        DeclaredPowerSettings(
            power_cap_w=settings.gpu_power_cap_w,
            perf_level=settings.gpu_perf_level or "",
            sclk_max_mhz=settings.gpu_sclk_max_mhz,
            npm=settings.node_power_management or "",
            node_power_limit_w=settings.node_power_limit_w,
        ),
    )


def check(
    settings: Settings,
    environ: Mapping[str, str],
    *,
    held: Mapping[str, Any] | None = None,
    say: Callable[[str], None] = lambda line: None,
) -> dict[str, Any]:
    """Read the machine and hold it to the command line, and at a resume to the session (``held``, its manifest).

    Returns the manifest's two records. Raises ``Refused`` with one line for each declared value the machine is
    not at, or that cannot be read. ``say`` is given what the reading notes and warns of.
    """
    mode, power = declared(settings)
    if held is not None:
        mode, power = checks.at_a_resume(
            mode,
            power,
            held.get(COMPUTE_PARTITION) if isinstance(held.get(COMPUTE_PARTITION), Mapping) else {},
            held.get(GPU_POWER_SETTINGS) if isinstance(held.get(GPU_POWER_SETTINGS), Mapping) else {},
        )
    read = checks.read(mode, power, allow_shared_npm_node=bool(settings.allow_shared_npm_node), environ=environ)
    if read.refusals:
        raise Refused(*read.refusals)
    for line in (*read.notes, *read.warnings):
        say(line)
    cards = read.gpu_power_settings.get(checks.OBSERVED) or {}
    if cards or read.gpu_power_settings.get(checks.NODE):
        node = read.gpu_power_settings.get(checks.NODE) or {}
        of_node = f"; node power management {node.get('npm') or 'not reported'}" if node else ""
        say(f"power settings read: {len(cards)} card(s){of_node}; they are recorded with the session")
    return {COMPUTE_PARTITION: read.compute_partition, GPU_POWER_SETTINGS: read.gpu_power_settings}


__all__ = ["COMPUTE_PARTITION", "GPU_POWER_SETTINGS", "check", "declared"]
