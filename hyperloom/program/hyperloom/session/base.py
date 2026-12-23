# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The base launch every test of a session runs on, frozen once in the toolbox's session directory.

Every inference_suite round refuses a session that froze no base launch
(:func:`hyperloom.launch.frozen_base.frozen_base`). A fresh session resolves its base with
:func:`~hyperloom.launch.resolve.resolve_server_base` for its workload, on the cards one test runs on, InferenceX read
at the operator's commit when one is given; a session that froze one, a resumed one, keeps it. The operator's
``--reference-script`` is the base as given: a base launch record is frozen without reading any recipe source. The
session's component agents are served the frozen base, the one the gate measures on, unless the operator gave them a
launch file (:func:`served_launch`). The workload fixes the topology every test is sized by, so a base on another one is
refused. A scriptable workload's base is the script its framework ships, or, for a framework that ships none
(``custom``), the operator's own script, frozen with its content as a user file; it takes no launch file, and no
operator's script in place of a shipped one.

Beside the base the session freezes the server flags the framework and ``--pin-server-args`` name
(:func:`freeze_server_pins`): a flag
the base launch sets is pinned at the value the base gives it, one it does not set is pinned unset, so the engine keeps
choosing its own value. A pin the launch every test starts with contradicts, such as a flag the session adds on its own
pinned unset, is refused before the session measures. Every round composes its launch with them (:mod:`hyperloom.rounds.suite.config`), which refuses
a round whose layers change a pinned flag or set one pinned unset before its server starts.
"""

from __future__ import annotations

import os
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hyperloom.common.model_paths import resolve_serving_model_path
from hyperloom.frameworks.framework_paths import OPERATOR_SCRIPTS_DIR_ENV, benchmark_script_in
from hyperloom.frameworks.framework_registry import FRAMEWORKS
from hyperloom.launch.resolve import BaseLaunchUnresolved, SessionLaunch, resolve_server_base
from hyperloom.launch.server_pins import ServerPins, read_server_pins, write_server_pins
from hyperloom.session.peers import PeersUnavailable
from hyperloom.session.settings import Workload
from hyperloom.contracts.toolbox import WorkloadKind
from inference_suite.argv import (
    FlagGroup,
    canonical_flag_name,
    decide_pin,
    flag_groups,
    normalize_argv,
    split_args_preserving_json,
    unset_pin_setter,
)
from inference_suite.contracts import BaseLaunchError
from inference_suite.contracts import Workload as LaunchWorkload
from inference_suite.frameworks import Framework, framework_facts

if TYPE_CHECKING:
    from hyperloom.launch.frozen_base import FrozenBase
    from hyperloom.measure.points import CanonicalMeasurement
    from inference_suite.contracts import BaseLaunch

#: The workload a base launch is resolved for, by the session's.
LAUNCH_WORKLOADS = {
    WorkloadKind.INFERENCEX: LaunchWorkload.FIXED,
    WorkloadKind.AGENTX: LaunchWorkload.AGENTX,
    WorkloadKind.SCRIPTABLE: LaunchWorkload.SCRIPTABLE,
}


def freeze_session_base(
    toolbox: Path,
    workload: Workload,
    reference_script: str,
    inferencex_commit: str = "",
    *,
    carried: BaseLaunch | None = None,
) -> FrozenBase:
    """Freeze the base launch of a session of ``workload`` in ``toolbox`` unless it froze one: ``carried``, the launch
    an earlier session of the same run froze, when one is given, else the one resolved from the operator's
    ``reference_script`` when one is given (``""`` for none), else from InferenceX at ``inferencex_commit`` (``""``
    for the head of its ``main``). Returns the frozen one; raises :class:`PeersUnavailable` when the frozen one is not
    what the session recorded, or none can be resolved."""

    from hyperloom.launch.frozen_base import BaseLaunchMismatch, freeze_base, frozen_base

    try:
        frozen = frozen_base(toolbox)
        if frozen is not None:
            return frozen
    except (BaseLaunchMismatch, BaseLaunchError) as exc:
        raise PeersUnavailable(f"the session's frozen base launch cannot be read: {exc}") from exc
    if carried is not None:
        return freeze_base(toolbox, carried)
    launch = _session_launch(workload, reference_script, inferencex_commit)
    try:
        base = _scriptable_base(launch, workload) if workload.scriptable else resolve_server_base(launch)
    except (BaseLaunchUnresolved, BaseLaunchError) as exc:
        raise PeersUnavailable(str(exc)) from exc
    return freeze_base(toolbox, base)


def _scriptable_base(launch: SessionLaunch, workload: Workload) -> BaseLaunch:
    """The base of a scriptable session: the script its framework ships, or the operator's own in its scripts
    directory, at the workload's topology."""

    from inference_suite import scriptable_base
    from inference_suite.contracts import LaunchModel, Topology

    if launch.reference:
        raise BaseLaunchError(f"--reference-script is a server launch; a {workload.framework} workload launches none")
    operator = workload.operator
    if operator is None and os.environ.get(OPERATOR_SCRIPTS_DIR_ENV, "").strip():
        raise BaseLaunchError(
            f"a multi-branch session runs the script {workload.framework} ships; unset {OPERATOR_SCRIPTS_DIR_ENV}"
        )
    script = None
    if operator is not None:
        script = benchmark_script_in(Path(operator.scripts_dir), workload.framework, workload.gpu_type)
    model = LaunchModel(launch.model_id, launch.model_path)
    return scriptable_base(launch.query(), script, model, Topology(tp=workload.tp, ep=workload.ep))


def served_launch(frozen: FrozenBase, agent_launch: str) -> str:
    """The launch file the session's component agents are served: the operator's ``agent_launch`` when one is given,
    else the session's ``frozen`` base, however it was resolved."""

    return agent_launch or str(frozen.path)


def asked_launch(model: str, kind: WorkloadKind, **fields: Any) -> SessionLaunch:
    """What a session of ``kind`` serving ``model`` resolves its base for, ``fields`` the rest of the
    :class:`~hyperloom.launch.resolve.SessionLaunch`: the model where the session serves it from,
    asked for by the name it was given when that is not the same."""

    served = resolve_serving_model_path(model)
    display = "" if served == model else model
    return SessionLaunch(model=served, workload=LAUNCH_WORKLOADS[kind], model_display_name=display, **fields)


def _session_launch(workload: Workload, reference_script: str, inferencex_commit: str) -> SessionLaunch:
    shape = workload.inferencex
    return asked_launch(
        workload.model,
        workload.kind,
        framework=workload.framework,
        board=workload.gpu_type,
        concurrencies=(workload.conc,),
        gpus=workload.tp,
        tp=workload.tp,
        ep=workload.ep,
        isl=None if shape is None else shape.isl,
        osl=None if shape is None else shape.osl,
        reference=reference_script,
        inferencex_commit=inferencex_commit,
    )


class PinRefused(ValueError):
    """The flags asked to be pinned cannot be held on the session's base launch."""


def pins_from_base(names: Sequence[str], base: BaseLaunch, served: str = "") -> ServerPins:
    """The pins of ``names`` on ``base``: each flag at the value ``base``'s launch (its golden layer last) gives it, or
    unset when that launch sets it in no way. ``served`` are the server arguments every test of the session starts its
    server with on that launch, the flags the session adds itself among them (:func:`freeze_server_pins`).

    Raises:
        PinRefused: When two names are one option, a name abbreviates a flag ``base`` sets, ``base`` sets a flag in
            more than one way a pin could not hold as one value, an unset pin names a flag the launcher passes on
            every round, or ``served`` sets a flag pinned unset or gives a pinned one another value.
    """
    from hyperloom.launch.frozen_base import server_argv
    from hyperloom.rounds.suite.config import flags_every_round_sets

    framework = Framework(base.framework)
    options = framework_facts(framework).options()
    groups = flag_groups(normalize_argv(server_argv(base)))
    served_groups = _served_groups(served)
    every_round = flags_every_round_sets(framework)
    pinned: list[str] = []
    unset: list[str] = []
    named: list[tuple[str, frozenset[str]]] = []
    for name in names:
        spellings = _spellings(name, options)
        twin = next((earlier for earlier, taken in named if taken & spellings), None)
        if twin is not None:
            raise PinRefused(f"--pin-server-args names {twin} and {name}, which are one option")
        named.append((name, spellings))
        flag = f"--{name}"
        index = unset_pin_setter(flag, groups, options)
        if index is None:
            _check_unset(name, spellings, options, groups, every_round)
            setter = unset_pin_setter(flag, served_groups, options)
            if setter is not None:
                raise PinRefused(
                    f"every test's launch sets {_shown(served_groups[setter])}, so {name} cannot be pinned unset"
                )
            unset.append(flag)
            continue
        spelled, values = groups[index]
        pin = (_long_spelling(spelled, options), values)
        if not decide_pin(pin, groups, options).keeps:
            raise PinRefused(f"the base launch sets {name} in a way no single value holds; pin another flag")
        launched = [*groups, *served_groups]
        decided = decide_pin(pin, launched, options)
        if not decided.keeps and decided.index is not None:
            raise PinRefused(
                f"the base launch gives {_shown(pin)} but every test's launch serves {_shown(launched[decided.index])}, "
                f"so {name} cannot be pinned"
            )
        pinned.extend((pin[0], *values))
    return ServerPins(tuple(pinned), tuple(unset))


def _served_groups(served: str) -> list[FlagGroup]:
    tokens = split_args_preserving_json(served)
    if tokens is None:
        raise PinRefused(f"the server arguments every test starts with cannot be read: {served}")
    try:
        return flag_groups(normalize_argv(tokens))
    except ValueError as exc:
        raise PinRefused(f"the server arguments every test starts with cannot be read: {exc}") from exc


def _shown(group: FlagGroup) -> str:
    return " ".join((group[0], *group[1]))


def _spellings(name: str, options: Collection[Collection[str]]) -> frozenset[str]:
    """The canonical names of every spelling of the option ``name`` names: ``name`` alone for one no option lists."""
    found = {name}
    for spelled in options:
        canonical = {canonical_flag_name(spelling) for spelling in spelled}
        if name in canonical:
            found |= canonical
    return frozenset(found)


def _long_spelling(spelled: str, options: Collection[Collection[str]]) -> str:
    """``spelled``, the way the base writes a flag, as the long spelling a pin must name."""
    if spelled.startswith("--"):
        return spelled
    key = canonical_flag_name(spelled)
    for group in options:
        if key in {canonical_flag_name(spelling) for spelling in group}:
            long = next((spelling for spelling in group if spelling.startswith("--")), None)
            if long is not None:
                return long
    raise PinRefused(f"the base launch sets {spelled}, which has no long spelling a pin can name")


def _check_unset(
    name: str,
    spellings: frozenset[str],
    options: Collection[Collection[str]],
    groups: Sequence[tuple[str, tuple[str, ...]]],
    every_round: frozenset[str],
) -> None:
    """Refuse an unset pin of ``name`` the launcher would break on every round, or a name no option of the framework
    lists that begins a flag the base sets, which is an abbreviation of that flag more likely than another flag."""
    if spellings & every_round:
        raise PinRefused(
            f"{name} is passed on every round, so it cannot be pinned unset; pin it at a value the base launch gives"
        )
    if any(name in {canonical_flag_name(spelling) for spelling in spelled} for spelled in options):
        return
    for flag, _ in groups:
        key = canonical_flag_name(flag)
        if key != name and key.startswith(name):
            raise PinRefused(f"{name} abbreviates --{key}, which the base launch sets; name the whole flag")


def freeze_server_pins(toolbox: Path, canonical: CanonicalMeasurement, names: Sequence[str]) -> ServerPins:
    """Freeze the pins of ``names`` on the frozen base of the session's ``canonical`` measurement in ``toolbox`` unless
    it froze them: a resumed session keeps the pins it froze, and is refused for another set. Each pin is held against
    what every test starts its server with, the launch a recipe that changes nothing is served
    (:func:`~hyperloom.measure.points.served_launch`). Returns them; raises :class:`PeersUnavailable` when they cannot
    be held or differ from the frozen ones."""
    try:
        pins = _session_pins(canonical, names)
        frozen = read_server_pins(toolbox)
    except (PinRefused, OSError, ValueError) as exc:
        raise PeersUnavailable(f"the session's server pins cannot be set: {exc}") from exc
    if frozen == pins:
        return pins
    if frozen:
        raise PeersUnavailable(
            f"the session froze the server pins {frozen.to_document()} and is asked for {pins.to_document()}"
        )
    write_server_pins(toolbox, pins)
    return pins


def _session_pins(canonical: CanonicalMeasurement, names: Sequence[str]) -> ServerPins:
    if canonical.frozen_base is not None:
        required = FRAMEWORKS[canonical.frozen_base.framework].pinned_server_args
        names = (*names, *(name for name in required if name not in names))
    if not names:
        return ServerPins()
    if canonical.frozen_base is None:
        raise PinRefused("the session froze no base launch to take them on")
    from hyperloom.contracts.recipe import LaunchConfig
    from hyperloom.measure.points import served_launch as test_launch

    return pins_from_base(names, canonical.frozen_base, test_launch(canonical, LaunchConfig()).args)


__all__ = [
    "LAUNCH_WORKLOADS",
    "PinRefused",
    "asked_launch",
    "freeze_server_pins",
    "freeze_session_base",
    "pins_from_base",
    "served_launch",
]
