# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The options of ``run`` that declare the GPU settings a session's cards run at and set its power budget, the one
that lets a command set the declared power cap and performance level, and what they make of the parsed arguments."""

from __future__ import annotations

import argparse
import math
import os

from hyperloom_common.amd_smi import NPM_STATES, AmdSmiError
from hyperloom.common.gpu_partition import MODE_PARTITION_COUNTS
from hyperloom.common.gpu_power_settings import PERF_LEVELS, DeclaredPowerSettings
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom_multibranch import gpu_power_apply
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from hyperloom_multibranch.scheduling.peers import PeersUnavailable


def _positive_error(option: str, value: float, rule: str) -> list[str]:
    """``option`` must be ``rule`` unless ``value`` is a finite positive number: a NaN is no value a card runs at or is
    held to, and neither is an infinite one."""

    return [] if value > 0 and math.isfinite(value) else [f"{option} must be {rule}"]


def add_gpu_settings_options(run: argparse.ArgumentParser) -> None:
    """What the operator says the session's cards run at, spelled as ``hyperloom optimize`` spells it. Each is an
    assertion: nothing in a session sets a card's power settings or its compute-partition mode, but for the power cap
    and the performance level under ``--apply-gpu-power-settings`` (:func:`add_apply_option`)."""

    run.add_argument(
        "--gpu-power-cap-w",
        type=float,
        default=None,
        metavar="WATTS",
        help=(
            "Declare the power cap (W) the session's GPUs run at, as set with `amd-smi set --power-cap` before the"
            " run. Nothing sets it but --apply-gpu-power-settings: a session measured on this machine does not start,"
            " and every test's runner refuses to measure, on a card at another cap. What each test's cards read as is"
            " recorded whether or not this is given."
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
            " reports it and `amd-smi set -L sclk max MHZ` sets it; asserted like --gpu-power-cap-w, and never set by"
            " --apply-gpu-power-settings. A ceiling, not a locked clock: under load the cards may run below it."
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


def add_apply_option(parser: argparse.ArgumentParser) -> None:
    """The permission to set the power cap and the performance level a session declares. It is the command's, not the
    session's: what a command set it puts back as it ends, so each command over a session takes it anew."""

    parser.add_argument(
        "--apply-gpu-power-settings",
        action="store_true",
        help=(
            "Let this command set the power cap and the performance level the session declares (--gpu-power-cap-w,"
            " --gpu-perf-level) on the cards of its integer ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES mask, once"
            " before it measures, and put back what they were at when it ends, on SIGINT, SIGTERM or SIGHUP too."
            " Needs root, as `amd-smi set` does. Nothing is set, and the command exits 1, without such a mask or on a"
            " card that is partitioned, holds a resident model or cannot be read. A command killed outright leaves"
            " the cards as it set them; the next one with this option and those cards in its mask puts them back"
            " first. Not kept with the session: run --resume, final-only and conc-sweep each take it again. Not taken"
            " with --measurement hosted."
        ),
    )


def apply_errors(args: argparse.Namespace, *, hosted: bool) -> list[str]:
    """What is wrong with ``--apply-gpu-power-settings`` as ``run`` is given it: the session's tests run in hosted
    sandboxes (``hosted``), on cards this process does not hold; it declares neither a power cap nor a performance
    level for the option to set; or its power cap is no whole number of watts, which is all ``amd-smi set`` takes. A
    command over an existing session is told the last two when it comes to set the cards
    (:func:`establish_declared_power`)."""

    if not args.apply_gpu_power_settings:
        return []
    option, cap, errors = "--apply-gpu-power-settings", args.gpu_power_cap_w, []
    if hosted:
        errors.append(f"{option} is not taken with --measurement hosted, whose tests run on cards it does not hold")
    if cap is None and not args.gpu_perf_level:
        errors.append(f"{option} needs --gpu-power-cap-w or --gpu-perf-level, the two settings it sets")
    if cap is not None and not float(cap).is_integer():
        errors.append(f"{option} sets a whole number of watts, and --gpu-power-cap-w is {cap:g}")
    return errors


def establish_declared_power(args: argparse.Namespace, declared: DeclaredPowerSettings) -> None:
    """What a command that measures on this machine does about the power cap and the performance level its session
    declares (``declared``), before it holds its cards to them
    (:func:`~hyperloom_multibranch.scheduling.peers.require_declared_settings`). Given
    ``--apply-gpu-power-settings`` it sets them on the cards of its visible-device mask
    (:func:`~hyperloom_multibranch.gpu_power_apply.apply_for_session`), for the command to put back as it ends
    (:func:`~hyperloom_multibranch.gpu_power_apply.restore_applied_settings`); raises :class:`PeersUnavailable`
    saying why nothing was set. Without the option nothing is set, and a card a killed command left as it had set it
    is warned of."""

    if not args.apply_gpu_power_settings:
        gpu_power_apply.warn_about_orphaned_cards()
        return
    try:
        gpu_power_apply.apply_for_session(declared, owner=f"pid {os.getpid()}")
    except AmdSmiError as exc:
        raise PeersUnavailable(f"the GPU power settings the session declares cannot be applied: {exc}") from exc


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
            " measured rounds: one ceiling for every serving card of every test. Held to like --max-power-w, and may"
            " be given without it."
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
    "add_apply_option",
    "add_gpu_settings_options",
    "add_node_power_options",
    "add_power_budget_options",
    "apply_errors",
    "declared_errors",
    "declared_hardware",
    "establish_declared_power",
    "power_budget_errors",
]
