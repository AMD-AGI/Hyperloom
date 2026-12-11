# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The base launch every test of a session runs on, frozen once in the toolbox's session directory.

Every inference_suite round refuses a session that froze no base launch
(:func:`hyperloom.launch.session_base.frozen_base`). A fresh session resolves its base as
``hyperloom optimize`` does (:func:`~hyperloom.launch.resolve.resolve_server_base`) for its
workload, on the cards one test runs on, InferenceX read at the operator's commit when one is given; a session that
froze one, a resumed one, keeps it. The operator's ``--reference-script`` is the base as it is for ``hyperloom
optimize``: a base launch record is frozen without reading any recipe source. The session's component agents are served
the frozen base, the one the gate measures on, unless the operator gave them a launch file (:func:`served_launch`). The
workload fixes the topology every test is sized by, so a base on another one is refused. A scriptable workload's base
is the script its framework ships, or, for a framework that ships none (``custom``), the operator's own script, frozen
with its content as a user file; it takes no launch file, and no operator's script in place of a shipped one.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hyperloom.common.model_paths import resolve_serving_model_path
from hyperloom.frameworks.framework_paths import OPERATOR_SCRIPTS_DIR_ENV, benchmark_script_in
from hyperloom.launch.resolve import BaseLaunchUnresolved, SessionLaunch, resolve_server_base
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from hyperloom_multibranch.scheduling.settings import Workload
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from inference_suite.contracts import BaseLaunchError
from inference_suite.contracts import Workload as LaunchWorkload

if TYPE_CHECKING:
    from hyperloom.launch.session_base import FrozenBase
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

    from hyperloom.launch.session_base import BaseLaunchMismatch, freeze_base, frozen_base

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


__all__ = ["LAUNCH_WORKLOADS", "asked_launch", "freeze_session_base", "served_launch"]
