# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Sessions on a cluster handed over as a node list, PD-disaggregated or aggregated: its state, its frozen launch, its
rounds."""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from inference_suite import SGLANG_PROFILER_DIR_ENV
from inference_suite.contracts.base_launch import LaunchQuery
from inference_suite.multinode import (
    Cluster,
    NODE_LIST_ENV,
    RAN_RECORD_NAME,
    RECORD_NAME,
    LaunchError,
    LaunchOptions,
    NodeList,
    NodeListError,
    PdLaunch,
    PdMode,
    PdRecordError,
    PdResolveError,
    Role,
    SshError,
    cluster_commands,
    cluster_of,
    engine_urls,
    engines_gone,
    exportable_env_key,
    placed_launch,
    read_record,
    replace_flags,
    resolve_session,
    restart,
    split_launcher_flags,
    stop,
    worker_hosts,
    write_record,
)

from ._internal.external_state import load_multi_node_state
from ._internal.pd_handoff import (
    INFERA,
    PD_BACKENDS,
    PODS_KEY,
    PROFILE_TRACE_KEY,
    SSH_BACKENDS,
    STEADY_STATE_TRACE_KEY,
    TRACE_SHARE_ERROR_KEY,
    TRACE_SHARED_KEY,
    handed_node_list,
    is_pd_backend,
    is_pd_state,
    node_list_backend,
    pod,
)

log = logging.getLogger(__name__)

PD_LAUNCH_KEY = "pd_launch"
PD_DIGEST_KEY = "pd_launch_digest"
PREFILL_EXTRA_ENV = "PD_PREFILL_EXTRA_ARGS"
DECODE_EXTRA_ENV = "PD_DECODE_EXTRA_ARGS"
SERVER_LOG_DIR_ENV = "HYPERLOOM_MN_SERVER_LOG_DIR"
TRACE_SHARE_PROBE_TIMEOUT_S = 30
_POD_RANK_RE = re.compile(r"-TP-\d+")

_SUITE_ERRORS = (LaunchError, NodeListError, PdRecordError, PdResolveError, SshError, OSError, ValueError)


class PdSessionError(RuntimeError):
    """A PD session cannot resolve, verify, start or stop its launch."""


@contextmanager
def _as_session_error(what: str) -> Iterator[None]:
    """Re-raise a suite error of the block as a :class:`PdSessionError` prefixed with ``what``."""
    try:
        yield
    except _SUITE_ERRORS as exc:
        raise PdSessionError(f"{what}: {exc}") from exc


def freeze_launch(session_dir: Path, session: LaunchQuery, nodes: NodeList, inferencex_commit: str = "") -> PdLaunch:
    """Resolve the session's PD launch on ``nodes`` and freeze it as ``session_dir/pd_launch.json``.

    Raises:
        PdSessionError: no source serves the session, or the node list does not fit it.
    """
    with _as_session_error("the PD launch could not be resolved"):
        launch = resolve_session(session, nodes, None, inferencex_commit)
        write_record(launch, session_dir / RECORD_NAME)
    return launch


def _verified_launch(record: Path, digest: str) -> PdLaunch:
    """The frozen launch at ``record``, refused when it is not the one whose digest the session recorded.

    Raises:
        PdSessionError: the record is missing, unreadable, or carries another digest.
    """
    try:
        launch = read_record(record)
    except (PdRecordError, OSError) as exc:
        raise PdSessionError(f"the frozen PD launch {record} cannot be read: {exc}") from exc
    if digest and launch.digest() != digest:
        raise PdSessionError(f"the frozen PD launch {record} is {launch.digest()}, but the session froze {digest}")
    return launch


def _round_overrides(shared: str, prefill: str, decode: str, *, mode: PdMode) -> dict[str, list[str]]:
    """Per-role overrides of one round: ``shared`` for every engine, each PD role's own args replacing its flags; an
    aggregated launch's workers take ``shared`` alone."""
    common = shlex.split(shared)
    if mode is PdMode.AGGREGATED:
        return {Role.WORKER.value: common} if common else {}
    given = {
        Role.PREFILL.value: replace_flags(common, shlex.split(prefill)),
        Role.DECODE.value: replace_flags(common, shlex.split(decode)),
    }
    return {role: list(args) for role, args in given.items() if args}


def launch_options(forward_env: Mapping[str, str], ready_timeout_s: int) -> LaunchOptions:
    """The options a round runs with: ``forward_env`` exported to every engine (shell-safe keys the runner does not
    reserve), its server-log directory shared by the engines, and its torch profiler directory narrowed to
    ``<dir>/<role>`` for each engine role (the router gets none)."""
    env = {key: value for key, value in forward_env.items() if exportable_env_key(key)}
    log_dir = env.pop(SERVER_LOG_DIR_ENV, "")
    profiler_dir = env.pop(SGLANG_PROFILER_DIR_ENV, "").rstrip("/")
    roles = (Role.PREFILL.value, Role.DECODE.value)
    role_env = {role: {SGLANG_PROFILER_DIR_ENV: f"{profiler_dir}/{role}"} for role in roles} if profiler_dir else {}
    return LaunchOptions(extra_env=env, role_env=role_env, log_dir=log_dir, ready_timeout_s=ready_timeout_s)


class _SessionCluster(NamedTuple):
    """The frozen record, the launch placed on the node list's hosts, and the cluster to run it on."""

    record: Path
    launch: PdLaunch
    cluster: Cluster


def _session_cluster(state: dict[str, Any]) -> _SessionCluster:
    """The session's frozen launch on the handed-over cluster.

    Raises:
        PdSessionError: no node list is handed over, or the frozen launch is not the one the session recorded.
    """
    nodes = handed_node_list()
    if nodes is None:
        raise PdSessionError(f"a node-list session needs {NODE_LIST_ENV}, which is unset")
    record = Path(str(state.get(PD_LAUNCH_KEY) or ""))
    launch = _verified_launch(record, str(state.get(PD_DIGEST_KEY) or ""))
    return _SessionCluster(record, placed_launch(nodes, launch), cluster_of(nodes, record))


def bind_launch(state: dict[str, Any], record: Path, digest: str, trace_root: Path) -> str:
    """Record the launch frozen at ``record`` in ``state``: its path, its digest, the pod of every host it serves on
    and whether every engine host reads ``trace_root``; refused when ``digest`` is set and names another launch.

    Returns why the engine hosts do not share ``trace_root`` (``""`` when they do).

    Raises:
        PdSessionError: no node list is handed over, or the launch cannot be read, verified or placed.
    """
    state[PD_LAUNCH_KEY], state[PD_DIGEST_KEY] = str(record), digest
    with _as_session_error("the PD launch cannot be placed"):
        session = _session_cluster(state)
    state[PD_DIGEST_KEY] = session.launch.digest()
    _stamp_launch_pods(state, session.launch, session.cluster.nodes)
    return _record_trace_share(state, session, trace_root)


def restart_round(state: dict[str, Any], shared_args: str, options: LaunchOptions) -> PdLaunch:
    """Restart the session's cluster with one round's args over the frozen launch, record the pods of the launch as
    run in ``state``, and return it.

    ``shared_args`` apply to every engine; ``$PD_PREFILL_EXTRA_ARGS`` and ``$PD_DECODE_EXTRA_ARGS`` to their own PD
    role.

    Raises:
        PdSessionError: the launch cannot be verified, a host refused, or the cluster did not come up.
    """
    with _as_session_error("the PD cluster did not come up"):
        session = _session_cluster(state)
        overrides = _round_overrides(
            shared_args,
            os.environ.get(PREFILL_EXTRA_ENV, ""),
            os.environ.get(DECODE_EXTRA_ENV, ""),
            mode=session.launch.mode,
        )
        ran = restart(session.launch, _without_launcher_flags(session.launch, overrides), session.cluster, options)
        write_record(ran, session.record.with_name(RAN_RECORD_NAME))
    _stamp_launch_pods(state, ran, session.cluster.nodes)
    return ran


def _without_launcher_flags(launch: PdLaunch, overrides: Mapping[str, list[str]]) -> dict[str, list[str]]:
    """``overrides`` less the flags the launcher owns, which the frozen launch keeps; logs what each role dropped."""
    kept: dict[str, list[str]] = {}
    for role, args in overrides.items():
        role_args, dropped = split_launcher_flags(launch.framework, args)
        if dropped:
            log.warning("pd round: %s keeps the frozen launch's %s; the round's values are dropped", role, dropped)
        if role_args:
            kept[role] = list(role_args)
    return kept


def stop_cluster(state: dict[str, Any]) -> None:
    """Stop the session cluster's router and engines.

    Raises:
        PdSessionError: the launch cannot be verified, or a host refused.
    """
    with _as_session_error("the PD cluster could not be stopped"):
        session = _session_cluster(state)
        stop(session.launch, session.cluster)


def session_engine_urls(state: dict[str, Any]) -> dict[str, list[str]]:
    """The HTTP base URL of every prefill and decode engine worker, as the frozen launch is placed on the node list.

    Raises:
        PdSessionError: no node list is handed over, or the frozen launch cannot be verified or placed.
    """
    with _as_session_error("the PD engines cannot be placed"):
        session = _session_cluster(state)
        return engine_urls(session.launch, session.cluster.nodes)


def session_worker_hosts(state: dict[str, Any]) -> dict[str, list[tuple[str, ...]]]:
    """The hosts of every engine worker per role, each its first host first, in the order of
    :func:`session_engine_urls`.

    Raises:
        PdSessionError: no node list is handed over, or the frozen launch cannot be verified or placed.
    """
    with _as_session_error("the PD engines cannot be placed"):
        launch = _session_cluster(state).launch
        return {role.value: worker_hosts(launch.role(role)) for role in launch.served_roles}


def stage_geak_profile(role_node_traces: Mapping[str, list[str]], steady_state_trace: str, root: Path) -> None:
    """Copy each PD node's trace to ``root/<podIP>_<role>/`` and name ``root`` and ``steady_state_trace`` in the
    multi-node state file, the first-round profile GEAK reads.

    Node ``n`` of a role is the ``n``-th host across the role's workers; each copy is named by its first GPU's rank on
    that pod, 0.

    Raises:
        PdSessionError: the frozen launch cannot be placed, no trace falls on an engine pod, a trace cannot be copied,
            or the state cannot be written.
    """
    state = load_multi_node_state()
    hosts = {
        role: [host for worker in workers for host in worker] for role, workers in session_worker_hosts(state).items()
    }
    placed = [
        (host, role, trace)
        for role, traces in role_node_traces.items()
        for host, trace in zip(hosts.get(role, []), traces)
    ]
    if not placed:
        raise PdSessionError(f"no PD node trace is placed on an engine pod: {sorted(role_node_traces)}")
    with _as_session_error("the PD profile cannot be staged for GEAK"):
        for host, role, trace in placed:
            pod_dir = root / f"{host}_{role}"
            pod_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(trace, pod_dir / _POD_RANK_RE.sub("-TP-0", Path(trace).name, count=1))
    state[PROFILE_TRACE_KEY] = str(root)
    state[STEADY_STATE_TRACE_KEY] = steady_state_trace
    _save_profile_state(state)


def drop_geak_profile() -> None:
    """Remove the staged PD profile from the multi-node state file, so GEAK profiles on its own.

    Raises:
        PdSessionError: the state cannot be written.
    """
    state = load_multi_node_state()
    if PROFILE_TRACE_KEY not in state and STEADY_STATE_TRACE_KEY not in state:
        return
    state.pop(PROFILE_TRACE_KEY, None)
    state.pop(STEADY_STATE_TRACE_KEY, None)
    _save_profile_state(state)


def _save_profile_state(state: dict[str, Any]) -> None:
    """Write ``state`` to the multi-node state file.

    Raises:
        PdSessionError: the state file cannot be resolved or written.
    """
    from .cluster_access import _save_state

    try:
        _save_state(state)
    except (OSError, RuntimeError) as exc:
        raise PdSessionError(f"the multi-node state cannot be written: {exc}") from exc


def _stamp_launch_pods(state: dict[str, Any], launch: PdLaunch, nodes: NodeList) -> None:
    """Record every host of ``launch``, placed on ``nodes``, in ``state``'s ``pods`` as a pod with the command it
    serves, the shape readers of the multi-node state such as GEAK take a cluster in.

    Raises:
        PdSessionError: a host's command cannot be built.
    """
    with _as_session_error("the PD launch cannot be placed"):
        commands = cluster_commands(launch, nodes)
    indices: dict[str, int] = {}
    pods: list[dict[str, Any]] = []
    for command in commands:
        index = indices[command.role] = indices.get(command.role, -1) + 1
        pods.append({**pod(nodes, command.role, index, command.host), "launch_command": command.command})
    state[PODS_KEY] = pods


def _host_reads_marker(cluster: Cluster, host: str, marker: Path, token: str) -> str:
    """``""`` when ``host`` reads ``token`` from ``marker`` over SSH, else why it does not."""
    result = cluster.client.run(host, f"cat {shlex.quote(str(marker))}", TRACE_SHARE_PROBE_TIMEOUT_S)
    if result.returncode != 0:
        detail = result.stderr.strip()[-200:]
        return f"engine host {host}: cannot read {marker} (rc={result.returncode}) {detail}".strip()
    if result.stdout.strip() != token:
        return f"engine host {host}: {marker} is a different file there"
    return ""


def _record_trace_share(state: dict[str, Any], session: _SessionCluster, trace_root: Path) -> str:
    """Record on ``state`` whether every engine host of ``session`` reads a marker written here under
    ``trace_root``; returns why not (``""`` when shared)."""
    token = uuid.uuid4().hex
    marker = trace_root / f".share_probe-{token}"
    try:
        trace_root.mkdir(parents=True, exist_ok=True)
        marker.write_text(token, encoding="utf-8")
    except OSError as exc:
        reason = f"cannot write {marker}: {exc}"
    else:
        try:
            launch = session.launch
            hosts = dict.fromkeys(host for role in launch.served_roles for host in launch.role(role).hosts)
            reason = next(filter(None, (_host_reads_marker(session.cluster, h, marker, token) for h in hosts)), "")
        except _SUITE_ERRORS as exc:
            reason = f"the engine hosts cannot be probed: {exc}"
        finally:
            marker.unlink(missing_ok=True)
    state[TRACE_SHARED_KEY] = not reason
    if reason:
        state[TRACE_SHARE_ERROR_KEY] = reason
    else:
        state.pop(TRACE_SHARE_ERROR_KEY, None)
    return reason


def engines_lost(state: dict[str, Any]) -> str:
    """Why the session's engines are no longer served, or cannot be checked (``""`` when every one still runs)."""
    try:
        session = _session_cluster(state)
        gone = engines_gone(session.launch, session.cluster)
    except (*_SUITE_ERRORS, PdSessionError) as exc:
        return f"the PD engines cannot be checked: {exc}"
    return ", ".join(f"{command.role} engine on {command.host} is gone" for command in gone)


__all__ = [
    "INFERA",
    "PD_BACKENDS",
    "PD_DIGEST_KEY",
    "PD_LAUNCH_KEY",
    "PROFILE_TRACE_KEY",
    "SSH_BACKENDS",
    "STEADY_STATE_TRACE_KEY",
    "TRACE_SHARED_KEY",
    "TRACE_SHARE_ERROR_KEY",
    "PdSessionError",
    "bind_launch",
    "drop_geak_profile",
    "engines_lost",
    "freeze_launch",
    "handed_node_list",
    "is_pd_backend",
    "is_pd_state",
    "launch_options",
    "node_list_backend",
    "restart_round",
    "session_engine_urls",
    "session_worker_hosts",
    "stage_geak_profile",
    "stop_cluster",
]
