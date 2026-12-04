# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The base launch every test of a session runs on, frozen once in the toolbox's session directory.

Every inference_suite round refuses a session that froze no base launch
(:func:`hyperloom.orchestrator.state.base_launch.frozen_base`). A fresh session resolves its base as
``hyperloom optimize`` does (:func:`~hyperloom.inference_optimizer.cli.base_launch.resolve_server_base`) for its
workload, on the cards one test runs on, InferenceX read at the operator's commit when one is given; a session that
froze one, a resumed one, keeps it. The operator's ``--reference-script`` is the base as it is for ``hyperloom
optimize``: a base launch record is frozen without reading any recipe source. What the operator's ``--server-args`` and
``--extra-env`` add is laid over the resolved base, whichever source gave it, before it is frozen, so the frozen record
and its digest carry it and a resumed session needs neither again. The session's component agents are served
the frozen base, the one the gate measures on, unless the operator gave them a launch file (:func:`served_launch`). The
workload fixes the topology every test is sized by, so a base on another one is refused. A scriptable workload's base
is the script its framework ships; it takes no launch file, and no operator's script in its place.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom.common.model_paths import resolve_serving_model_path
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from hyperloom_multibranch.scheduling.settings import OperatorLaunch, Workload
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from inference_suite.contracts import BaseLaunchError
from inference_suite.contracts import Workload as LaunchWorkload

if TYPE_CHECKING:
    from hyperloom.inference_optimizer.cli.base_launch import SessionLaunch
    from hyperloom.orchestrator.state.base_launch import FrozenBase
    from inference_suite.contracts import BaseLaunch

#: The workload a base launch is resolved for, by the session's.
_LAUNCH_WORKLOADS = {
    WorkloadKind.INFERENCEX: LaunchWorkload.FIXED,
    WorkloadKind.AGENTX: LaunchWorkload.AGENTX,
    WorkloadKind.SCRIPTABLE: LaunchWorkload.SCRIPTABLE,
}

log = logging.getLogger(__name__)


def freeze_session_base(
    toolbox: Path,
    workload: Workload,
    reference_script: str,
    inferencex_commit: str = "",
    operator_launch: OperatorLaunch = OperatorLaunch(),
) -> FrozenBase:
    """Freeze the base launch of a session of ``workload`` in ``toolbox`` unless it froze one, resolved from the
    operator's ``reference_script`` when one is given (``""`` for none), else from InferenceX at ``inferencex_commit``
    (``""`` for the head of its ``main``), under ``operator_launch``, and return the frozen one; raises
    :class:`PeersUnavailable` when the frozen one is not what the session recorded, none can be resolved, or
    ``operator_launch`` sets what the resolved base's runner or golden layer owns."""

    from hyperloom.inference_optimizer.cli.base_launch import BaseLaunchUnresolved, resolve_server_base
    from hyperloom.orchestrator.state.base_launch import BaseLaunchMismatch, freeze_base, frozen_base

    try:
        frozen = frozen_base(toolbox)
        if frozen is not None:
            return frozen
    except (BaseLaunchMismatch, BaseLaunchError) as exc:
        raise PeersUnavailable(f"the session's frozen base launch cannot be read: {exc}") from exc
    try:
        launch = replace(
            _session_launch(workload, reference_script, inferencex_commit),
            server_args=operator_launch.server_args,
            extra_env={**operator_launch.env, **{name: os.environ[name] for name in operator_launch.credentials}},
        )
        base = _scriptable_base(launch, workload) if workload.scriptable else resolve_server_base(launch)
    except (BaseLaunchUnresolved, BaseLaunchError) as exc:
        raise PeersUnavailable(str(exc)) from exc
    for warning in base.warnings:
        log.info("base launch: %s", warning)
    return freeze_base(toolbox, base)


def _scriptable_base(launch: SessionLaunch, workload: Workload) -> BaseLaunch:
    """The base of a scriptable session: the script its framework ships, at the workload's topology."""

    from hyperloom.inference_optimizer.framework_paths import OPERATOR_SCRIPTS_DIR_ENV
    from inference_suite import scriptable_base
    from inference_suite.contracts import LaunchModel, Topology

    if launch.reference:
        raise BaseLaunchError(f"--reference-script is a server launch; a {workload.framework} workload launches none")
    if os.environ.get(OPERATOR_SCRIPTS_DIR_ENV, "").strip():
        raise BaseLaunchError(
            f"a multi-branch session runs the script {workload.framework} ships; unset {OPERATOR_SCRIPTS_DIR_ENV}"
        )
    model = LaunchModel(launch.model_id, launch.model_path)
    return scriptable_base(launch.query(), None, model, Topology(tp=workload.tp, ep=workload.ep))


def served_launch(frozen: FrozenBase, agent_launch: str) -> str:
    """The launch file the session's component agents are served: the operator's ``agent_launch`` when one is given,
    else the session's ``frozen`` base, however it was resolved."""

    return agent_launch or str(frozen.path)


def _session_launch(workload: Workload, reference_script: str, inferencex_commit: str) -> SessionLaunch:
    from hyperloom.inference_optimizer.cli.base_launch import SessionLaunch

    shape = workload.inferencex
    served = resolve_serving_model_path(workload.model)
    return SessionLaunch(
        model=served,
        framework=workload.framework,
        board=workload.gpu_type,
        workload=_LAUNCH_WORKLOADS[workload.kind],
        concurrencies=(workload.conc,),
        gpus=workload.tp,
        tp=workload.tp,
        ep=workload.ep,
        isl=None if shape is None else shape.isl,
        osl=None if shape is None else shape.osl,
        model_display_name="" if served == workload.model else workload.model,
        reference=reference_script,
        inferencex_commit=inferencex_commit,
    )


__all__ = ["freeze_session_base", "served_launch"]
