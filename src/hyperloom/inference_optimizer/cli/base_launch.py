# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Resolve a fresh session's base launch and freeze it as ``base_launch.json``.

The base comes from the operator's ``--reference-script`` when one is given, otherwise from the first recipe source
that serves the session, otherwise, for a fixed workload only, from the default table, which also runs a fixed session
when a recipe source cannot be read. An AgentX session no recipe serves is refused, and so is a fixed one under
``--inferencex-commit``, which never takes the default table. Resolving reads every source once,
here, InferenceX at ``--inferencex-commit`` when one is given; a resume reads the frozen file instead. A scriptable
session launches no server: its base is the script it runs, the operator's from ``--benchmark-scripts-dir`` when it
holds one, else the one its framework ships. The MLPerf AgentX client drives its own traffic at a server that serves
any request, so its session resolves a fixed workload's base, which the default table always serves.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from hyperloom.common.agentx_workload import is_mlperf_backend
from hyperloom.common.perf_metric import is_agentx_mode
from hyperloom_common.visible_devices import detect_gpu_count, effective_devices
from inference_suite import scriptable_base
from inference_suite.contracts import BaseLaunch, BaseLaunchError, LaunchModel, Topology, Workload

from hyperloom.frameworks.framework_paths import operator_benchmark_script
from hyperloom.frameworks.framework_registry import is_scriptable
from hyperloom.launch.resolve import BaseLaunchUnresolved, SessionLaunch, resolve_server_base
from hyperloom.launch.session_base import freeze_base


def _refuse(message: str) -> NoReturn:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


def _session_launch(
    args: argparse.Namespace, *, framework: str, workload: Workload, concurrencies: Sequence[int]
) -> SessionLaunch:
    """The command line's session; an AgentX trace replay and a script name no sequence shape."""
    board = (getattr(args, "gpu_type", None) or "").strip()
    if not board:
        _refuse(
            "the base launch is resolved for a GPU label, and the session has none because no card was read; "
            "pass --gpu-type"
        )
    fixed = workload is Workload.FIXED
    return SessionLaunch(
        model=str(getattr(args, "model", "") or ""),
        framework=framework,
        board=board,
        workload=workload,
        concurrencies=tuple(concurrencies),
        gpus=_session_gpus(args),
        tp=args.operator_tp,
        ep=args.operator_ep,
        isl=int(args.isl) if fixed else None,
        osl=int(args.osl) if fixed else None,
        model_display_name=getattr(args, "model_display_name", "") or "",
        reference=(getattr(args, "reference_script", None) or "").strip(),
        inferencex_commit=(getattr(args, "inferencex_commit", None) or "").strip(),
    )


def _session_gpus(args: argparse.Namespace) -> int:
    """The GPUs the base launch may span: eight unless ``--gpus-per-node`` says otherwise.

    The session may be planned on a host that holds no GPU, so the count never comes from a probe of this one.
    """
    flag = getattr(args, "gpus_per_node", None)
    return int(flag) if flag is not None else 8


def _run_at_base_topology(args: argparse.Namespace, base: BaseLaunch) -> None:
    """Settle the session's TP and EP on ``base``, which chose them wherever the operator left them open.

    The manifest and state record them; ``$TP`` is exported for component scripts that fall back on it.
    """
    args.tp, args.ep = base.topology.tp, base.topology.ep
    os.environ["TP"] = str(base.topology.tp)


def _announce(base: BaseLaunch) -> None:
    where = base.source.locator or base.source.path or base.source.entry or base.source.repo or ""
    print(f"Base launch     : {base.source.kind.value} {where} ({len(base.args)} arg tokens, {len(base.env)} env(s))")


def _scriptable_base(launch: SessionLaunch, args: argparse.Namespace) -> BaseLaunch:
    """The base of a scriptable session: its script, at the TP and EP the session resolved."""
    query = launch.query()
    script = operator_benchmark_script(launch.framework, query.board.lower())
    model = LaunchModel(launch.model_id, launch.model_path)
    return scriptable_base(query, script, model, Topology(tp=int(args.tp), ep=int(args.ep)))


def server_session(
    args: argparse.Namespace, *, framework: str, benchmark_mode: str, concurrencies: Sequence[int]
) -> SessionLaunch:
    """The command line's server session: an AgentX trace replay, else a fixed workload."""
    replay = is_agentx_mode(benchmark_mode) and not is_mlperf_backend()
    workload = Workload.AGENTX if replay else Workload.FIXED
    return _session_launch(args, framework=framework, workload=workload, concurrencies=concurrencies)


def resolve_base_launch(
    args: argparse.Namespace,
    session_dir: Path,
    *,
    framework: str,
    benchmark_mode: str,
    concurrencies: Sequence[int],
) -> BaseLaunch:
    """Resolve the base of a fresh ``framework`` session and freeze it in ``session_dir``.

    The session then runs at the base's TP and EP, so this runs before anything records them. Exits 2 when the
    operator's launch file cannot serve as the base, the query is malformed, ``--inferencex-commit`` is refused, no
    source and no default serves the session (an AgentX session has no default), a scriptable session has no script to run, or the session's
    base needs more GPUs than this host sees.
    """
    if is_scriptable(framework):
        launch = _session_launch(args, framework=framework, workload=Workload.SCRIPTABLE, concurrencies=concurrencies)
        if launch.reference:
            _refuse(f"--reference-script is a server launch; a {framework} workload launches no server")
        try:
            script_base = _scriptable_base(launch, args)
        except BaseLaunchError as exc:
            _refuse(f"the scriptable base could not be frozen: {exc}")
        return _freeze(args, session_dir, script_base)
    launch = server_session(args, framework=framework, benchmark_mode=benchmark_mode, concurrencies=concurrencies)
    try:
        base = resolve_server_base(launch)
    except BaseLaunchUnresolved as exc:
        _refuse(str(exc))
    return _freeze(args, session_dir, base)


def _refuse_a_base_this_host_cannot_hold(base: BaseLaunch) -> None:
    """Exit 2 when the session's base needs more GPUs than this host sees.

    Every round of the session runs at the base's topology, so a host short of its cards can run none of them. A host
    whose GPUs cannot be counted (no mask, and rocm-smi shows none) may be planning a session that runs elsewhere, so
    it is not checked; a mask that leaves no card is a count.
    """
    visible = detect_gpu_count()
    counted = visible > 0 or effective_devices(os.environ) is not None
    if counted and visible < base.cards:
        _refuse(
            f"the base launch runs TP {base.topology.tp} and needs {base.cards} GPUs, but this host sees {visible} "
            "(its visible-device mask, else rocm-smi); expose more GPUs, or pass --tp or --gpus-per-node to resolve a "
            "base that fits"
        )


def _freeze(args: argparse.Namespace, session_dir: Path, base: BaseLaunch) -> BaseLaunch:
    _refuse_a_base_this_host_cannot_hold(base)
    freeze_base(session_dir, base)
    _run_at_base_topology(args, base)
    _announce(base)
    return base


__all__ = ["resolve_base_launch"]
