# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The values ``run`` takes for the workload options it is not given, and where each came from.

Only ``--model`` must be given. A base launch record ``--reference-script`` names gives the framework and the workload
kind it was resolved for; a flag that contradicts it is a usage error. Otherwise the workload kind is ``inferencex``,
or ``agentx`` when ``HYPERLOOM_AGENTX`` is on, and the framework is the one whose package this machine holds, refused
when it holds none or several. An inferencex workload's ISL, OSL and concurrency are its defaults, a scriptable one's
concurrency is the one it takes, and an agentx one's must be given. The precision is the one the checkpoint's
``config.json`` names, refused when it cannot be read or names none. The GPU type is the label of this machine's cards.
The TP, when not given, is the one the session's base launch resolves to on this machine's cards: the operator's launch
file's, else the recipe's, which also chooses the EP unless it is given; a scriptable workload's is 1. An EP not given
beside a given TP is the launch file's, else 1. What only this machine can tell must be given where the session does not
measure on its cards. Variables such as ``TP`` or ``FRAMEWORK`` are not read: a value comes from the command line or
from here.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from hyperloom.common.model_paths import resolve_serving_model_path
from hyperloom.common.benchmark_config import agentx_enabled
from hyperloom.common.workload_defaults import DEFAULT_CONC, DEFAULT_EP, DEFAULT_ISL, DEFAULT_OSL, DEFAULT_TP
from hyperloom.launch.resolve import BaseLaunchUnresolved, resolve_server_base
from hyperloom.model_facts.model_config_utils import detect_checkpoint_precision
from hyperloom_common import gpu_card
from hyperloom_common.env import EnvValueError
from hyperloom.contracts.toolbox import WorkloadKind
from hyperloom.session.local_peers import LocalCards, machine_cards, served_frameworks
from hyperloom.session.peers import PeersUnavailable
from hyperloom.session.base import LAUNCH_WORKLOADS, asked_launch
from inference_suite import UserFileError, parse_user_file
from inference_suite.contracts import BaseLaunch, BaseLaunchError, Topology

log = logging.getLogger(__name__)

#: Where a value of the workload came from.
PASSED, DEFAULT, DETECTED = "passed", "default", "detected"
#: The options a base launch record gives where they are not given.
WORKLOAD, FRAMEWORK = "workload", "framework"
#: The workload options a value is resolved for, in the order the startup line lists them.
RESOLVED = (WORKLOAD, FRAMEWORK, "tp", "ep", "conc", "isl", "osl", "precision", "gpu_type")
#: The concurrency of a scriptable workload: its script makes one image at a time.
SCRIPTABLE_CONC = 1
#: The session's workload kind by the workload a base launch was resolved for.
_RECORD_KINDS = {launch: kind for kind, launch in LAUNCH_WORKLOADS.items()}


class ThisMachine:
    """The cards of this machine a session measures on, and the framework it serves, each read when a default needs
    it; raises ValueError naming the option to give when it cannot be told."""

    def gpu_type(self) -> str:
        """The label of the cards (``mi355x`` for an AMD Instinct MI355X); for a card its driver names by its family
        alone (``AMD Radeon Graphics``), the label its gfx target is filed under (:data:`gpu_card.GPU_TYPE_BY_ARCH`),
        with a warning, since boards that share a target share it."""

        try:
            card = LocalCards(machine_cards()).card()
        except PeersUnavailable as exc:
            raise ValueError(f"this machine's GPU type cannot be read ({exc}); pass --gpu-type") from exc
        named = gpu_card.board_label(card.name)
        if named:
            return named
        label = gpu_card.GPU_TYPE_BY_ARCH.get(gpu_card.canon_arch(card.gfx), "")
        if not label:
            raise ValueError(
                f"this machine's GPU type cannot be told from its card, {card.describe()}; pass --gpu-type"
            )
        log.warning(
            "this machine's card, %s, carries no model name; its GPU type is taken as %r, the label its gfx target is "
            "filed under -- pass --gpu-type if the card is another board",
            card.describe(),
            label,
        )
        return label

    def card_count(self) -> int:
        return len(machine_cards())

    def framework(self) -> str:
        """The one framework whose package this machine holds."""

        served = served_frameworks()
        if len(served) != 1:
            found = ", ".join(served) or "none"
            raise ValueError(
                f"the framework cannot be told from the packages this machine holds ({found}); pass --framework"
            )
        return served[0]


THIS_MACHINE = ThisMachine()


def fill_run_defaults(args: argparse.Namespace, machine: ThisMachine | None) -> dict[str, str]:
    """Set each workload option of ``args`` that was not given but the topology (:func:`settle_topology`), and return
    where each one's value came from. ``machine`` is ``None`` where the session does not measure on this machine's
    cards, which leaves what only they tell to be given. Raises ValueError naming an option that must be given."""

    sources = {name: PASSED for name in RESOLVED if getattr(args, name) is not None}
    _adopt_record(args, sources, _base_record(args.reference_script))
    if args.workload is None:
        _default(args, sources, WORKLOAD, _workload_kind())
    if args.framework is None:
        _default(args, sources, FRAMEWORK, _on(machine, "--framework").framework(), DETECTED)
    kind = WorkloadKind(args.workload)
    if kind is WorkloadKind.INFERENCEX:
        _default(args, sources, "isl", DEFAULT_ISL)
        _default(args, sources, "osl", DEFAULT_OSL)
    if kind is WorkloadKind.AGENTX and args.conc is None:
        raise ValueError("--conc is required for an agentx workload")
    _default(args, sources, "conc", SCRIPTABLE_CONC if kind is WorkloadKind.SCRIPTABLE else DEFAULT_CONC)
    _precision(args, sources)
    if args.gpu_type is None:
        _default(args, sources, "gpu_type", _on(machine, "--gpu-type").gpu_type(), DETECTED)
    return sources


def settle_topology(args: argparse.Namespace, sources: dict[str, str], machine: ThisMachine | None) -> None:
    """Set the TP and EP of ``args`` that were not given, recording where each came from in ``sources``: those the
    session's base launch resolves to, on this machine's cards when no TP is given; raises ValueError when no base
    can be resolved, or the cards are needed and ``machine`` is ``None``."""

    if WorkloadKind(args.workload) is WorkloadKind.SCRIPTABLE:
        _default(args, sources, "tp", DEFAULT_TP)
    if args.tp is None or (args.ep is None and args.reference_script is not None):
        topology = _base_topology(args, args.tp or _on(machine, "--tp").card_count())
        _default(args, sources, "tp", topology.tp, DETECTED)
        _default(args, sources, "ep", topology.ep, DETECTED)
    _default(args, sources, "ep", DEFAULT_EP)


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


def _on(machine: ThisMachine | None, option: str) -> ThisMachine:
    if machine is None:
        raise ValueError(f"{option} is required where the session does not measure on this machine's cards")
    return machine


def _workload_kind() -> str:
    try:
        agentx = agentx_enabled(os.environ)
    except EnvValueError as exc:
        raise ValueError(str(exc)) from exc
    return (WorkloadKind.AGENTX if agentx else WorkloadKind.INFERENCEX).value


def _base_record(path: Path | None) -> BaseLaunch | None:
    """The base launch record ``--reference-script`` names, ``None`` for a shell script or none; one that cannot be read
    is left for the ``--reference-script`` check to name."""

    if path is None:
        return None
    try:
        # A record names its own framework: the one given here only reads a shell launch.
        launch = parse_user_file(str(path), path.read_bytes(), framework="").launch
    except (OSError, UserFileError, BaseLaunchError):
        return None
    return launch if isinstance(launch, BaseLaunch) else None


def _adopt_record(args: argparse.Namespace, sources: dict[str, str], record: BaseLaunch | None) -> None:
    """The framework and workload kind ``record`` was resolved for, where they are not given; raises ValueError when a
    given one is not the record's."""

    if record is None:
        return
    for name, value in ((FRAMEWORK, record.framework), (WORKLOAD, _RECORD_KINDS[record.query.workload].value)):
        given = getattr(args, name)
        if given is not None and given != value:
            raise ValueError(
                f"--{name} {given} is not the {value} the base launch record --reference-script names was resolved for"
            )
        _default(args, sources, name, value, DETECTED)


def _precision(args: argparse.Namespace, sources: dict[str, str]) -> None:
    """The checkpoint's precision where ``--precision`` is not given, refused when its config cannot be read or names
    none; a given one that is not the checkpoint's is kept, with a warning."""

    detected = detect_checkpoint_precision(resolve_serving_model_path(args.model))
    if args.precision is None:
        if not detected:
            raise ValueError(
                f"the checkpoint of {args.model} names no precision this machine can read (no config.json, or none in"
                " it); pass --precision"
            )
        _default(args, sources, "precision", detected, DETECTED)
    elif detected and detected != args.precision:
        log.warning("--precision %s is kept, though the checkpoint's config names %s", args.precision, detected)


def _base_topology(args: argparse.Namespace, gpus: int) -> Topology:
    """The topology the session's base launch resolves to on ``gpus`` cards, as the session will freeze it
    (:func:`~hyperloom.session.base.freeze_session_base`), its source choosing what ``args``
    leaves open."""

    reference = args.reference_script
    launch = asked_launch(
        args.model,
        WorkloadKind(args.workload),
        framework=args.framework,
        board=args.gpu_type,
        concurrencies=(args.conc,),
        gpus=gpus,
        tp=args.tp,
        ep=args.ep,
        isl=args.isl,
        osl=args.osl,
        reference="" if reference is None else str(reference.absolute()),
        inferencex_commit=args.inferencex_commit or "",
    )
    try:
        return resolve_server_base(launch).topology
    except BaseLaunchUnresolved as exc:
        raise ValueError(str(exc)) from exc


__all__ = [
    "DEFAULT",
    "DETECTED",
    "PASSED",
    "SCRIPTABLE_CONC",
    "THIS_MACHINE",
    "ThisMachine",
    "fill_run_defaults",
    "settle_topology",
    "workload_line",
]
