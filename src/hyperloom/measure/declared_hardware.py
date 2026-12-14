# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session declares its cards run at, as the instruction sheet's ``hardware`` section carries it.

An operator sets a power cap, a performance level, a clock limit or a compute-partition mode with ``amd-smi`` before
the session, and Node Power Management on the BMC; the session is told what was set, and every test's sheet carries
that declaration. A runner sets nothing from it: it holds its own cards to it before the test. Only the command that
runs a session on this machine's cards may set the declared cap and level, when it is given
``--apply-gpu-power-settings``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hyperloom_common.amd_smi import NPM_STATES
from hyperloom.common.gpu_partition import MODE_PARTITION_COUNTS
from hyperloom.common.gpu_power_settings import PERF_LEVELS, DeclaredPowerSettings
from hyperloom.measure.docs import DocumentError, Reader

__all__ = ["DeclaredHardware"]

_ALLOW_SHARED_NPM_NODE = "allow_shared_npm_node"


def _watts(r: Reader, key: str) -> float | None:
    """A declared power in watts; ``None`` when the sheet declares none."""
    watts = r.number(key, optional=True)
    if watts is not None and watts <= 0:
        raise DocumentError(f"{r.at(key)}: must be positive")
    return watts


@dataclass(frozen=True)
class DeclaredHardware:
    """The GPU power settings and the compute-partition mode (``""`` when none is declared) the session says its cards
    run at, and whether a test may run on part of a node whose power management is enabled."""

    power: DeclaredPowerSettings = DeclaredPowerSettings()
    partition_mode: str = ""
    allow_shared_npm_node: bool = False

    @classmethod
    def read(cls, r: Reader) -> "DeclaredHardware":
        """The declaration among the keys of a sheet's ``hardware``; an absent or null key declares nothing."""
        allowed = r.optional(_ALLOW_SHARED_NPM_NODE)
        if allowed is not None and not isinstance(allowed, bool):
            raise DocumentError(f"{r.at(_ALLOW_SHARED_NPM_NODE)}: expected a boolean")
        return cls(
            power=DeclaredPowerSettings(
                power_cap_w=_watts(r, "power_cap_w"),
                perf_level=r.choice("perf_level", PERF_LEVELS, optional=True) or "",
                sclk_max_mhz=r.integer("sclk_max_mhz", minimum=1, optional=True),
                npm=r.choice("npm", NPM_STATES, optional=True) or "",
                node_power_limit_w=_watts(r, "node_power_limit_w"),
            ),
            partition_mode=r.choice("partition_mode", tuple(MODE_PARTITION_COUNTS), optional=True) or "",
            allow_shared_npm_node=bool(allowed),
        )

    @classmethod
    def from_document(cls, document: Any) -> "DeclaredHardware":
        """The declaration :meth:`to_document` wrote, as a session keeps it; a key it does not write is refused."""
        r = Reader(document, "declared hardware")
        declared = cls.read(r)
        r.done()
        return declared

    def to_document(self) -> dict[str, Any]:
        """The keys of ``hardware`` that carry the declaration: the power cap and the partition mode always, null when
        not declared, and every other key only when declared."""
        power = self.power
        declared = {
            "perf_level": power.perf_level or None,
            "sclk_max_mhz": power.sclk_max_mhz,
            "npm": power.npm or None,
            "node_power_limit_w": power.node_power_limit_w,
            _ALLOW_SHARED_NPM_NODE: self.allow_shared_npm_node or None,
        }
        return {
            "power_cap_w": power.power_cap_w,
            "partition_mode": self.partition_mode or None,
            **{key: value for key, value in declared.items() if value is not None},
        }
