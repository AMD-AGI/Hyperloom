# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The options of ``run`` that declare the GPU settings a session's cards run at and set its power budget, and what
they make of the parsed arguments."""

from __future__ import annotations

import argparse
import math

from hyperloom_common.amd_smi import NPM_STATES
from hyperloom.common.gpu_partition import MODE_PARTITION_COUNTS
from hyperloom.common.gpu_power_settings import PERF_LEVELS, DeclaredPowerSettings
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom_multibranch.contracts.toolbox import WorkloadKind


def _positive_error(option: str, value: float, rule: str) -> list[str]:
    """``option`` must be ``rule`` unless ``value`` is a finite positive number: a NaN is no value a card runs at or is
    held to, and neither is an infinite one."""

    return [] if value > 0 and math.isfinite(value) else [f"{option} must be {rule}"]


def add_gpu_settings_options(run: argparse.ArgumentParser) -> None:
    """What the operator says the session's cards run at, spelled as ``hyperloom optimize`` spells it. Each is an
    assertion: nothing in a session sets a card's power settings or its compute-partition mode."""

    run.add_argument(
        "--gpu-power-cap-w",
        type=float,
        default=None,
        metavar="WATTS",
        help=(
            "Declare the power cap (W) the session's GPUs run at, as set with `amd-smi set --power-cap` before the"
            " run. Nothing sets it: a session measured on this machine does not start, and every test's runner"
            " refuses to measure, on a card at another cap. What each test's cards read as is recorded whether or not"
            " this is given."
        ),
    )
    run.add_argument(
        "--gpu-perf-level",
        type=str.lower,
        choices=PERF_LEVELS,
        default=None,
        metavar="LEVEL",
        help=(
            f"Declare the DPM performance level the GPUs run at, one of {', '.join(PERF_LEVELS)}; asserted like"
            " --gpu-power-cap-w."
        ),
    )
    run.add_argument(
        "--gpu-sclk-max-mhz",
        type=int,
        default=None,
        metavar="MHZ",
        help=(
            "Declare the graphics clock (sclk) maximum the GPUs are limited to, in MHz, as `amd-smi metric --clock`"
            " reports it and `amd-smi set -L sclk max MHZ` sets it; asserted like --gpu-power-cap-w. A ceiling, not a"
            " locked clock: under load the cards may run below it."
        ),
    )
    run.add_argument(
        "--compute-partition-mode",
        type=str.upper,
        choices=tuple(MODE_PARTITION_COUNTS),
        default=None,
        metavar="MODE",
        help=(
            "Declare the compute-partition mode the GPUs are in: SPX (whole card), DPX (2), QPX (4) or CPX (8);"
            " asserted like --gpu-power-cap-w, and nothing changes the mode. Cards split into partitions are refused"
            " unless their mode is declared."
        ),
    )


def add_node_power_options(run: argparse.ArgumentParser) -> None:
    """What the operator says of the node's power management, which is set on the BMC, and the permission to measure
    on part of a node that has it enabled."""

    run.add_argument(
        "--node-power-management",
        type=str.lower,
        choices=NPM_STATES,
        default=None,
        metavar="STATE",
        help=(
            "Declare whether Node Power Management (MI350 series) is enabled or disabled on the node, as"
            " `amd-smi node -p` reports it; asserted like --gpu-power-cap-w."
        ),
    )
    run.add_argument(
        "--node-power-limit-w",
        type=float,
        default=None,
        metavar="WATTS",
        help=(
            "Declare the node power limit (W) firmware enforces under Node Power Management, as `amd-smi node -p`"
            " reports it, which can sit below the limit the BMC was asked for; asserted like --gpu-power-cap-w."
        ),
    )
    run.add_argument(
        "--allow-shared-npm-node",
        action="store_true",
        help=(
            "Measure on a node with Node Power Management enabled even though a test holds only some of its GPUs."
            " Without it such a test is refused: firmware shares one power budget across every card of the node, so"
            " work on the others moves the test's measurements. The cards outside each test are recorded with it. Kept"
            " with the session: a resume needs no option."
        ),
    )


def add_power_budget_options(run: argparse.ArgumentParser) -> None:
    """The ceilings on what a test's serving cards may draw, as their mean power over its measured rounds. A budget is
    held to what was measured: it sets no card."""

    run.add_argument(
        "--max-power-w",
        type=float,
        default=None,
        metavar="W",
        help=(
            "Commit no candidate whose test's serving GPUs together draw more than W watts, summed over their mean"
            " power across its measured rounds (e.g. 2800 for a TP of 4 budgeted at 700 W a card). A ceiling on each"
            " test, not on the machine. A test that reports no power is refused too, and the root's baseline tests"
            " must keep the budget or the session ends in PRELUDE; a session measured on this machine does not start"
            " where GPU power cannot be sampled. Not taken by a scriptable workload. Off by default."
        ),
    )
    run.add_argument(
        "--max-per-gpu-power-w",
        type=float,
        default=None,
        metavar="W",
        help=(
            "Commit no candidate in whose test a serving GPU draws more than W watts, as its mean power across the"
            " measured rounds: one ceiling for every serving card of every test, where `hyperloom optimize` takes one"
            " per card. Held to like --max-power-w, and may be given without it."
        ),
    )


def declared_errors(args: argparse.Namespace) -> list[str]:
    """What is wrong with the GPU settings the session declares: a power or a clock limit no card runs at."""

    watts = "a positive number of watts"
    declared = (
        ("--gpu-power-cap-w", args.gpu_power_cap_w, watts),
        ("--node-power-limit-w", args.node_power_limit_w, watts),
        ("--gpu-sclk-max-mhz", args.gpu_sclk_max_mhz, "a positive whole number of MHz"),
    )
    return [
        error for option, value, rule in declared if value is not None for error in _positive_error(option, value, rule)
    ]


def declared_hardware(args: argparse.Namespace) -> DeclaredHardware:
    """The GPU settings the session declares its cards run at, each left out when its option is not given."""

    power = DeclaredPowerSettings(
        power_cap_w=args.gpu_power_cap_w,
        perf_level=args.gpu_perf_level or "",
        sclk_max_mhz=args.gpu_sclk_max_mhz,
        npm=args.node_power_management or "",
        node_power_limit_w=args.node_power_limit_w,
    )
    return DeclaredHardware(power, args.compute_partition_mode or "", args.allow_shared_npm_node)


def power_budget_errors(args: argparse.Namespace) -> list[str]:
    """What is wrong with the session's power budget: a ceiling that is no positive number of watts, or one given to a
    scriptable workload, whose power is recorded over its whole script, model load and warmup included, and so says
    nothing of the runs it times."""

    budget = (("--max-power-w", args.max_power_w), ("--max-per-gpu-power-w", args.max_per_gpu_power_w))
    given = [(option, watts) for option, watts in budget if watts is not None]
    if WorkloadKind(args.workload) is WorkloadKind.SCRIPTABLE:
        return [
            f"{option} is not taken by a scriptable workload, whose power is recorded over its whole script"
            for option, _ in given
        ]
    return [error for option, watts in given for error in _positive_error(option, watts, "a positive number of watts")]


__all__ = [
    "add_gpu_settings_options",
    "add_node_power_options",
    "add_power_budget_options",
    "declared_errors",
    "declared_hardware",
    "power_budget_errors",
]
