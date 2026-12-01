# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PD node-list sessions: the per-round cluster restart, the engine profiling calls and the per-node trace choice."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any

from hyperloom_common.env import env_flag
from hyperloom_common.io import safe_mtime, safe_size
from inference_suite.multinode import PD_ROLES

from .._multi_node_env import _read_state
from ._multi_node_restart_settings import PROFILE_START_TIMEOUT_S, ServerRestartFailed, profile_stop_timeout

log = logging.getLogger(__name__)

PD_PROFILE_ROLES = tuple(role.value for role in PD_ROLES)
PD_PROFILE_MODE_STEPS = "steps"
PD_PROFILE_MODE_TIME = "time"
# Per role: the step-count env override, its default, and whether the trace is split by forward stage.
_PD_ROLE_PROFILE_STEPS = {
    "prefill": ("HYPERLOOM_MN_PD_PREFILL_PROFILE_STEPS", 8, True),
    "decode": ("HYPERLOOM_MN_PD_DECODE_PROFILE_STEPS", 40, False),
}
_LOAD_PROBE_TIMEOUT_S = 10.0

_RANK_TRACE_RE = re.compile(r"\A(?P<batch>.+)-TP-(?P<rank>\d+)(?:-(?P<stage>[A-Z]+))?\.trace\.json\.gz\Z")
_POD_RANK_RE = re.compile(r"-TP-\d+")
_ROLE_STAGE = {"prefill": "EXTEND", "decode": "DECODE"}


async def restart_pd_round(extra_server_args: str, poll_timeout_s: int) -> None:
    """Restart a PD session's cluster with the round's args over its frozen launch; both roles get them.

    The caller has validated the args and holds the restart lock, the round's forwarded env and its trace dir.
    """
    from hyperloom.inference_optimizer.multi_node.cli import restart_pd_round as restart_cluster
    from hyperloom.inference_optimizer.multi_node.pd_session import PdSessionError

    log.info("restart_server_for_round: PD cluster, round args=%r", extra_server_args)
    try:
        await asyncio.to_thread(restart_cluster, extra_server_args, poll_timeout_s)
    except PdSessionError as exc:
        raise ServerRestartFailed(str(exc)) from exc


def pd_worker_trace_dir(root: str, role: str, worker: int) -> str:
    """Return the torch trace dir of one engine worker of ``role`` under a profiling round's trace root."""
    return str(Path(root) / role / str(worker))


def _first_gpu_traces(paths: list[Path], role: str, nodes: int) -> list[str]:
    """The first GPU's trace of each node from the newest batch in ``paths``; the heaviest file when none is per-rank.

    SGLang numbers TP ranks across a worker's nodes, so node ``n`` starts at rank ``n * ranks_per_node``. A stage-split
    trace prefers the role's own stage.
    """
    batches: dict[str, dict[int, dict[str, Path]]] = {}
    newest: dict[str, float] = {}
    for path in paths:
        match = _RANK_TRACE_RE.match(path.name)
        if match is None:
            continue
        batch = match["batch"]
        batches.setdefault(batch, {}).setdefault(int(match["rank"]), {})[match["stage"] or ""] = path
        newest[batch] = max(newest.get(batch, 0.0), safe_mtime(path))
    if not batches:
        return [str(max(paths, key=lambda p: (safe_size(p), p.name)))] if paths else []
    ranks = batches[max(newest, key=lambda batch: newest[batch])]
    per_node = -(-(max(ranks) + 1) // nodes)
    picks: list[str] = []
    for node in range(nodes):
        stages = ranks.get(node * per_node)
        if stages:
            picks.append(str(stages.get(_ROLE_STAGE.get(role, "")) or stages.get("") or sorted(stages.values())[0]))
    return picks


def select_pd_node_traces(root: str, since_unix: float) -> dict[str, list[str]]:
    """Return, per PD role, the first GPU's trace of each node written since ``since_unix``, worker by worker under
    ``<root>/<role>/<worker>``; nodes are numbered across the role's workers in order."""
    from hyperloom.inference_optimizer.multi_node.pd_session import is_pd_state, session_worker_hosts

    state = _read_state()
    workers = session_worker_hosts(state) if is_pd_state(state) else {}
    selected: dict[str, list[str]] = {}
    for role in PD_PROFILE_ROLES:
        picks: list[str] = []
        for worker, hosts in enumerate(workers.get(role, [])):
            fresh = [
                path
                for path in Path(pd_worker_trace_dir(root, role, worker)).glob("*.trace.json.gz")
                if path.is_file() and safe_mtime(path) >= since_unix
            ]
            picks += _first_gpu_traces(fresh, role, len(hosts))
        if picks:
            selected[role] = picks
    return selected


def stage_geak_profile_trace(role_node_traces: dict[str, list[str]], steady_state_trace: str, root: Path) -> None:
    """Copy each PD node's trace to ``root/<podIP>_<role>/`` and name ``root`` and ``steady_state_trace`` in the
    multi-node state, the first-round profile GEAK reads.

    Node ``n`` of a role is the ``n``-th host across the role's workers, as :func:`select_pd_node_traces` numbers them;
    each copy is named by its first GPU's rank on that pod, 0.

    Raises:
        PdSessionError: the frozen launch cannot be placed on the node list.
        OSError: a trace cannot be copied or the state cannot be written.
    """
    from hyperloom.inference_optimizer.multi_node.cluster_access import _save_state
    from hyperloom.inference_optimizer.multi_node.pd_session import (
        PROFILE_TRACE_KEY,
        STEADY_STATE_TRACE_KEY,
        session_worker_hosts,
    )

    state = _read_state()
    hosts = {
        role: [host for worker in workers for host in worker] for role, workers in session_worker_hosts(state).items()
    }
    for role, traces in role_node_traces.items():
        for host, trace in zip(hosts.get(role, []), traces):
            pod_dir = root / f"{host}_{role}"
            pod_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(trace, pod_dir / _POD_RANK_RE.sub("-TP-0", Path(trace).name, count=1))
    state[PROFILE_TRACE_KEY] = str(root)
    state[STEADY_STATE_TRACE_KEY] = steady_state_trace
    _save_state(state)


def pd_profile_mode() -> str:
    """The PD engine profiling mode, ``HYPERLOOM_MN_PD_PROFILE_MODE``: ``time`` (default) or ``steps``.

    Raises:
        ValueError: the variable names another mode.
    """
    mode = os.environ.get("HYPERLOOM_MN_PD_PROFILE_MODE", "").strip().lower() or PD_PROFILE_MODE_TIME
    if mode not in (PD_PROFILE_MODE_TIME, PD_PROFILE_MODE_STEPS):
        raise ValueError(
            f"HYPERLOOM_MN_PD_PROFILE_MODE={mode!r}: expected {PD_PROFILE_MODE_TIME!r} or {PD_PROFILE_MODE_STEPS!r}"
        )
    return mode


def _pd_step_window(role: str) -> dict[str, Any]:
    """The step-window fields of ``role``'s start body: its step count, stage split and shape recording."""
    env_key, default_steps, by_stage = _PD_ROLE_PROFILE_STEPS[role]
    steps = int(os.environ.get(env_key, "") or default_steps)
    return {"num_steps": max(1, steps), "profile_by_stage": by_stage, "record_shapes": True}


def _engine_targets(roles: tuple[str, ...] | list[str] | None) -> list[tuple[str, int, str]]:
    """``(role, worker, base_url)`` of every engine of ``roles`` (all PD roles when ``None``) in the PD session."""
    from hyperloom.inference_optimizer.multi_node.pd_session import session_engine_urls

    urls = session_engine_urls(_read_state())
    wanted = PD_PROFILE_ROLES if roles is None else tuple(roles)
    return [(role, worker, url) for role in wanted for worker, url in enumerate(urls.get(role, []))]


async def trigger_pd_engine_profile(
    action: str, body: dict | None = None, *, roles: tuple[str, ...] | list[str] | None = None
) -> list[str]:
    """POST /start_profile or /stop_profile to the prefill and decode engines of a PD session.

    Each engine worker is reached at its first host on its role's engine port, as the frozen launch is placed on the
    node list; the router writes no GPU traces. ``roles`` limits the call to those roles. A start sends ``output_dir``
    narrowed to ``<output_dir>/<role>/<worker>`` and ``with_stack`` (``HYPERLOOM_MN_PROFILE_WITH_STACK``, default off);
    in ``steps`` mode (:func:`pd_profile_mode`) it also sends the role's step window, after which each engine closes
    its own window.

    Returns:
        list[str]: The roles with at least one engine that answered without an error status.
    """
    targets = _engine_targets(roles)
    if not targets:
        log.warning("trigger_pd_engine_profile(%s): no prefill/decode engines to profile", action)
        return []
    import httpx as _httpx

    starting = action == "start"
    route = "start_profile" if starting else "stop_profile"
    output_dir = str((body or {}).get("output_dir") or "").strip() if starting else ""
    with_stack = env_flag("HYPERLOOM_MN_PROFILE_WITH_STACK", default=False)
    by_steps = pd_profile_mode() == PD_PROFILE_MODE_STEPS

    async def _post(client: Any, role: str, worker: int, base_url: str) -> bool:
        """Send ``route`` to one engine and return whether it answered without an error status."""
        url = f"{base_url}/{route}"
        payload: dict = _pd_step_window(role) if starting and by_steps else {}
        if output_dir:
            worker_dir = pd_worker_trace_dir(output_dir, role, worker)
            Path(worker_dir).mkdir(parents=True, exist_ok=True)
            payload["output_dir"] = worker_dir
        if starting:
            payload["with_stack"] = with_stack
        try:
            resp = await client.post(url, json=payload)
            log.info("pd profile %s %s -> %s HTTP %d", role, route, url, resp.status_code)
        except _httpx.HTTPError as exc:
            log.warning("pd profile %s -> %s failed (%s); continuing", route, url, exc)
            return False
        return resp.status_code < 400

    async with _httpx.AsyncClient(timeout=PROFILE_START_TIMEOUT_S if starting else profile_stop_timeout()) as client:
        answered = await asyncio.gather(*(_post(client, *target) for target in targets))
    return list(dict.fromkeys(role for (role, _worker, _url), ok in zip(targets, answered) if ok))


def _running_requests(load: Any) -> int | None:
    """The running requests in an SGLang ``/v1/loads`` body (one ``loads`` entry per DP rank), else ``None``."""
    entries = load.get("loads") if isinstance(load, dict) else None
    counts = [entry.get("num_running_reqs") for entry in entries or [] if isinstance(entry, dict)]
    if not counts or not all(isinstance(count, int) for count in counts):
        return None
    return sum(counts)


async def pd_role_busy(roles: tuple[str, ...] | list[str]) -> dict[str, bool | None]:
    """Whether every engine of each of ``roles`` is running requests, from its ``GET /v1/loads``.

    Returns:
        dict[str, bool | None]: Per role, ``True`` when all its engines run requests, ``False`` when one is idle, and
            ``None`` when an engine's load cannot be read.
    """
    import httpx as _httpx

    targets = _engine_targets(roles)

    async def _load(client: Any, base_url: str) -> int | None:
        """The running requests of one engine, ``None`` when its load cannot be read."""
        try:
            resp = await client.get(f"{base_url}/v1/loads", params={"include": "core"})
            return _running_requests(resp.json()) if resp.status_code == 200 else None
        except (_httpx.HTTPError, ValueError):
            return None

    async with _httpx.AsyncClient(timeout=_LOAD_PROBE_TIMEOUT_S) as client:
        loads = await asyncio.gather(*(_load(client, url) for _role, _worker, url in targets))
    busy: dict[str, bool | None] = {}
    for (role, _worker, _url), load in zip(targets, loads):
        if load is None or busy.get(role, True) is None:
            busy[role] = None
        else:
            busy[role] = busy.get(role, True) and load > 0
    return busy
