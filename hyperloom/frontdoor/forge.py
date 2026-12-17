# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""KernelForge in a campaign's kernel work: when a run asks for it, and what the engine is told.

The engine can work a kernel rewrite as a lane of its own inside a campaign: every few iterations some go to a
rewrite the campaign has planned, stage by stage, each stage with its own gate. Two of those stages, making the new
kernel correct and making it fast, the engine can hand to KernelForge, which this tree carries as the
``kernelforge`` package. Both are off unless a run asks, with Hyperloom 1.x's own switch:
``KERNEL_OPT_BACKEND_ORDER=forge``. Without it a campaign still changes kernels when its agent chooses to, as
ordinary iterations, and no forge runs.

``hyperloom setup`` prepares a host for it either way: it installs what ``kernelforge`` imports and checks that
its command starts. What a run that asks adds is here: the engine's config keys, the time a forge gets, and the
module path the engine finds ``kernelforge`` on.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, packages

ENV_ORDER = "KERNEL_OPT_BACKEND_ORDER"
ENV_MINUTES = "HYPERLOOM_FORGE_MINUTES"
FORGE = "forge"
#: The time one forge gets, in minutes, unless ``$HYPERLOOM_FORGE_MINUTES`` says another.
DEFAULT_MINUTES = 120
#: The least a forge is worth starting with: the engine starts none it must tell less than an hour, and keeps ten
#: minutes of the bound for ending and reporting.
LEAST_MINUTES = 70
#: The minutes the engine keeps of a bound for a forge's end and its report.
MARGIN_MINUTES = 10
#: What ``kernelforge`` imports beside what a campaign needs anyway: the module, and the requirement that installs
#: it (the ``forge`` extra's pins).
PACKAGES = (("click", "click>=8.0"), ("pydantic", "pydantic>=2.0"))
#: The command that shows KernelForge starts: the one the engine runs for a forge, asked for its help.
PROBE = ("-m", "kernelforge.cli", "forge-loop", "--help")


def backends(environ: Mapping[str, str]) -> list[str]:
    """The kernel backends ``$KERNEL_OPT_BACKEND_ORDER`` names, in order, in lower case."""
    return [part.strip().lower() for part in environ.get(ENV_ORDER, "").replace(";", ",").split(",") if part.strip()]


def asked(environ: Mapping[str, str]) -> bool:
    """Whether this run asks for KernelForge in its kernel work."""
    return FORGE in backends(environ)


def others(environ: Mapping[str, str]) -> list[str]:
    """The backends the variable names that 2.0 does not have: 1.x's own kernel agents."""
    return [name for name in backends(environ) if name != FORGE]


def minutes(environ: Mapping[str, str]) -> int:
    """The time one forge gets. Refuses a value that is no whole number, or too short for a forge to start."""
    given = environ.get(ENV_MINUTES, "").strip()
    if not given:
        return DEFAULT_MINUTES
    if not given.isdigit() or int(given) < LEAST_MINUTES:
        raise Refused(
            f"${ENV_MINUTES}={given} is refused: a forge needs a whole number of minutes, {LEAST_MINUTES} or more "
            f"(it is told ten less, and none is started with under an hour)"
        )
    return int(given)


def own_root() -> Path:
    """The directory ``kernelforge`` is imported from: where this tree keeps it, or where the package was
    installed."""
    kept = (folder for folder in packages.folders() if (folder / "kernelforge").is_dir())
    return next(kept, packages.PACKAGE.parent)


def module_path(environ: Mapping[str, str]) -> str:
    """``PYTHONPATH`` with this tree's folders of packages first, so that the engine's work finds
    ``kernelforge`` there."""
    return packages.module_path(environ)


def probe() -> list[str]:
    """The command that shows KernelForge starts under this Python."""
    return [sys.executable, *PROBE]


def engine_keys(forge_minutes: int) -> dict[str, Any]:
    """What the engine's config says for a campaign that asks: the kernel lane takes its turns and the forge is on
    in it (a forge runs only inside the lane, and the lane is off unless a config or a pack asks), the time one
    forge gets, and an agent phase long enough to hold one (a forge runs inside that phase, and is told ten minutes
    less than its bound)."""
    return {
        "policy": {"kernel_lane": "turns", "kernel_forge": "auto"},
        "forge": {"minutes": forge_minutes},
        "phase_minutes": {"agent": forge_minutes + MARGIN_MINUTES},
    }


__all__ = [
    "DEFAULT_MINUTES",
    "ENV_MINUTES",
    "ENV_ORDER",
    "LEAST_MINUTES",
    "PACKAGES",
    "asked",
    "backends",
    "engine_keys",
    "minutes",
    "module_path",
    "others",
    "own_root",
    "probe",
]
