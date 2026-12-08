# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The values ``run`` takes for the workload options it is not given, and where each came from.

Only ``--model`` must be given. The workload kind is ``inferencex``, or ``agentx`` when ``HYPERLOOM_AGENTX`` is on; the
framework is ``hyperloom optimize``'s default; an inferencex workload's ISL, OSL and concurrency are its defaults, a
scriptable one's concurrency is the one it takes, and an agentx one's must be given; TP and EP are 1, or the topology
of a base launch record ``--reference-script`` names; the precision is the one the checkpoint's ``config.json``
names, ``bf16`` when it names none; and the GPU type is the label of this machine's cards, read only where the session
measures on them. Variables such as ``TP`` or ``FRAMEWORK`` are not read: a value comes from the command line or from
here.
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable
from pathlib import Path

from hyperloom.common.model_paths import resolve_serving_model_path
from hyperloom.common.perf_metric import agentx_enabled
from hyperloom.common.workload_defaults import (
    DEFAULT_CONC,
    DEFAULT_EP,
    DEFAULT_ISL,
    DEFAULT_OSL,
    DEFAULT_PRECISION,
    DEFAULT_TP,
)
from hyperloom.inference_optimizer.framework_registry import DEFAULT_FRAMEWORK
from hyperloom.inference_optimizer.model_config_utils import detect_checkpoint_precision
from hyperloom_common import gpu_card
from hyperloom_common.env import EnvValueError
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from hyperloom_multibranch.scheduling.local_peers import LocalCards, machine_cards
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from inference_suite import UserFileError, parse_user_file
from inference_suite.contracts import BaseLaunch, BaseLaunchError

log = logging.getLogger(__name__)

#: Where a value of the workload came from.
PASSED, DEFAULT, DETECTED = "passed", "default", "detected"
#: The workload options a value is resolved for, in the order the startup line lists them.
RESOLVED = ("workload", "framework", "tp", "ep", "conc", "isl", "osl", "precision", "gpu_type")
#: The concurrency of a scriptable workload: its script makes one image at a time.
SCRIPTABLE_CONC = 1


def local_card_label() -> str:
    """The label of the cards of this machine a session would measure on (``mi355x`` for an AMD Instinct MI355X);
    raises ValueError asking for ``--gpu-type`` when they cannot be described."""

    try:
        return gpu_card.board_label(LocalCards(machine_cards()).card().name)
    except PeersUnavailable as exc:
        raise ValueError(f"this machine's GPU type cannot be read ({exc}); pass --gpu-type") from exc


def fill_run_defaults(args: argparse.Namespace, card_label: Callable[[], str] | None) -> dict[str, str]:
    """Set each workload option of ``args`` that was not given, and return where each one's value came from. The GPU
    type is read with ``card_label``, ``None`` where the session does not measure on this machine's cards, which leaves
    ``--gpu-type`` to be given. Raises ValueError naming an option that must be given."""

    sources = {name: PASSED for name in RESOLVED if getattr(args, name) is not None}
    if args.workload is None:
        _default(args, sources, "workload", _workload_kind())
    _default(args, sources, "framework", DEFAULT_FRAMEWORK)
    record = _base_record(args.reference_script, args.framework)
    if record is None:
        _default(args, sources, "tp", DEFAULT_TP)
        _default(args, sources, "ep", DEFAULT_EP)
    else:
        _default(args, sources, "tp", record.topology.tp, DETECTED)
        _default(args, sources, "ep", record.topology.ep, DETECTED)
    kind = WorkloadKind(args.workload)
    if kind is WorkloadKind.INFERENCEX:
        _default(args, sources, "isl", DEFAULT_ISL)
        _default(args, sources, "osl", DEFAULT_OSL)
    if kind is WorkloadKind.AGENTX and args.conc is None:
        raise ValueError("--conc is required for an agentx workload")
    _default(args, sources, "conc", SCRIPTABLE_CONC if kind is WorkloadKind.SCRIPTABLE else DEFAULT_CONC)
    _precision(args, sources)
    if args.gpu_type is None:
        if card_label is None:
            raise ValueError("--gpu-type is required where the session does not measure on this machine's cards")
        _default(args, sources, "gpu_type", card_label(), DETECTED)
    return sources


def workload_line(args: argparse.Namespace, sources: dict[str, str]) -> str:
    """Each resolved workload value of ``args`` with where it came from, in one line."""

    shown = [
        f"{name.replace('_', '-')}={getattr(args, name)} ({sources[name]})" for name in RESOLVED if name in sources
    ]
    return "workload: " + ", ".join(shown)


def _default(
    args: argparse.Namespace, sources: dict[str, str], name: str, value: object, source: str = DEFAULT
) -> None:
    if getattr(args, name) is None:
        setattr(args, name, value)
        sources[name] = source


def _workload_kind() -> str:
    try:
        agentx = agentx_enabled(os.environ)
    except EnvValueError as exc:
        raise ValueError(str(exc)) from exc
    return (WorkloadKind.AGENTX if agentx else WorkloadKind.INFERENCEX).value


def _base_record(path: Path | None, framework: str) -> BaseLaunch | None:
    """The base launch record ``--reference-script`` names, ``None`` for a shell script or none; one that cannot be read
    is left for the ``--reference-script`` check to name."""

    if path is None:
        return None
    try:
        launch = parse_user_file(str(path), path.read_bytes(), framework=framework).launch
    except (OSError, UserFileError, BaseLaunchError):
        return None
    return launch if isinstance(launch, BaseLaunch) else None


def _precision(args: argparse.Namespace, sources: dict[str, str]) -> None:
    """The checkpoint's precision where ``--precision`` is not given, ``bf16`` when it names none; a given one that is
    not the checkpoint's is kept, with a warning."""

    detected = detect_checkpoint_precision(resolve_serving_model_path(args.model))
    if args.precision is None:
        args.precision = detected or DEFAULT_PRECISION
        sources["precision"] = DETECTED if detected else DEFAULT
    elif detected and detected != args.precision:
        log.warning("--precision %s is kept, though the checkpoint's config names %s", args.precision, detected)


__all__ = ["DEFAULT", "DETECTED", "PASSED", "SCRIPTABLE_CONC", "fill_run_defaults", "local_card_label", "workload_line"]
