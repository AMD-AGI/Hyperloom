"""Cluster hand-off: synthesize multi-node state from the platform's topology file or HYPERLOOM_MN_EXT_* env vars.

``TOPOLOGY_HANDOFF_FILE`` (TopologyHandoff v1, see ``topology_file``) is read first; when it is unset the legacy
variables are read exactly as before.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from hyperloom_common.env import env_int
from inference_suite.multinode import NODE_LIST_ENV

from ..state_paths import resolve_state_file, session_state_file, state_file_safe_to_read
from .infera_support import ssh_role_port_offset
from .pd_handoff import (
    NODE_LIST_KEY,
    PODS_KEY,
    PROFILE_TRACE_KEY,
    STEADY_STATE_TRACE_KEY,
    TRACE_SHARE_ERROR_KEY,
    TRACE_SHARED_KEY,
    handed_node_list,
    node_list_backend,
    pd_state,
)
from .ssh_client import DEFAULT_SSH_PORT
from .topology_file import Lookup, handoff_lookup

log = logging.getLogger(__name__)

# Prefix shared by every session-bookkeeping key the CLI checkpoints (``last_restart_*``, ``last_kill_*``,
# ``last_server_*``).
_SESSION_KEY_PREFIX = "last_"

# Launcher-derived, cluster-specific keys that lack the ``last_`` prefix but must still survive a same-hand-off
# reload.
_HANDOFF_CARRIED_KEYS = (
    "pd_prefill_url",
    "pd_decode_url",
    "pd_launch",
    "pd_launch_digest",
    TRACE_SHARED_KEY,
    TRACE_SHARE_ERROR_KEY,
    PROFILE_TRACE_KEY,
    STEADY_STATE_TRACE_KEY,
)

# The fields that identify *which* cluster a state describes.
_HANDOFF_IDENTITY_KEYS = (
    "service_url",
    "head_pod_ip",
    "prefill_pod_ips",
    "decode_pod_ips",
    "worker_pod_ips",
)

#: The prefill-decode topology of a session, under the names ``optimize``'s ``--pd-*`` flags and the state give it.
PD_TOPOLOGY_KEYS = (
    "pd_mode",
    "pd_prefill_nodes",
    "pd_decode_nodes",
    "pd_prefill_tp",
    "pd_decode_tp",
    "pd_prefill_ep",
    "pd_decode_ep",
    "pd_transfer_backend",
    "pd_ib_device",
    "pd_prefill_extra_args",
    "pd_decode_extra_args",
)

#: An aggregated session's topology: it sets none of :data:`PD_TOPOLOGY_KEYS`.
_NO_PD: Mapping[str, Any] = MappingProxyType({})

# Port assumed when a ClusterIP service URL carries none.
_DEFAULT_FRONTEND_PORT = "8888"

_MN_BACKENDS = ("infera", "rayjob")
# Mirrors the CLI's --mn-backend default (cli/multi_node.py::_resolve_mn_backend) so a hand-off and a fresh `optimize`
# never disagree about the same cluster.
_DEFAULT_MN_BACKEND = "rayjob"


def _handoff_backend(get: Lookup, *, ssh_key: str, has_pod_ips: bool, head_ip: str) -> str:
    """Resolve which control plane a handed-over cluster speaks."""
    explicit = get("INFERENCE_OPTIMIZER_MN_BACKEND").strip().lower()
    if explicit in _MN_BACKENDS:
        return explicit
    if ssh_key and has_pod_ips:
        return "infera"
    if head_ip:
        return "rayjob"
    return _DEFAULT_MN_BACKEND


def _handoff_pod_count(pd_mode: str, *, prefill: list[str], decode: list[str], worker: list[str]) -> int:
    """How many GPU pods this hand-off actually puts to work."""
    used = prefill + decode if pd_mode == "disaggregated" else worker
    return len(set(used))


def _lookup_int(get: Lookup, name: str, default: int) -> int:
    """The integer ``get`` holds for ``name``, ``default`` when blank; a value that is not one raises
    :class:`~hyperloom_common.env.EnvValueError`."""
    return env_int(name, default, env={name: get(name)})


def _handoff_nodes(get: Lookup, pod_ip_count: int) -> int:
    """Resolve the run's node count from the only source allowed to state it."""
    if get("INFERENCE_OPTIMIZER_NODES").strip():
        stated = _lookup_int(get, "INFERENCE_OPTIMIZER_NODES", 1)
        if pod_ip_count and stated != pod_ip_count:
            log.warning(
                "external mode: INFERENCE_OPTIMIZER_NODES=%d disagrees with the %d GPU pod IPs "
                "handed over; honouring the stated value",
                stated,
                pod_ip_count,
            )
        return max(1, stated)
    if pod_ip_count > 1:
        log.warning(
            "external mode: the hand-off carries %d GPU pod IPs but INFERENCE_OPTIMIZER_NODES is "
            "unset, so this run takes the single-pod path and will start one detached server "
            "instead of one cluster. Pass --nodes %d.",
            pod_ip_count,
            pod_ip_count,
        )
    return 1


def _service_url(get: Lookup) -> str:
    """The benchmark URL the hand-off states, or empty when it is absent or not http(s)."""
    u = get("HYPERLOOM_MN_EXT_SERVICE_URL").strip()
    return u if u.startswith(("http://", "https://")) else ""


def external_service_url() -> str:
    """Return the handed-over cluster's benchmark URL, or empty when there is none."""
    nodes = handed_node_list()
    if nodes is not None:
        return str(nodes.service_url)
    return _service_url(handoff_lookup())


def _external_pods(ips: list[str], role: str, ssh_port: int) -> list[dict[str, Any]]:
    """Build SSH targets for one role, mirroring the pods' own port math."""
    base = ssh_port + ssh_role_port_offset(role)
    return [
        {
            "podIP": ip,
            "podId": f"external-{role}-{i}",
            "role": role,
            "lwsIndex": i,
            "sshPort": base + i,
        }
        for i, ip in enumerate(ips)
    ]


def _record_pd_split(state: dict[str, Any], pd_mode: str, pn: int, dn: int) -> None:
    """Record the prefill/decode node split of a disaggregated hand-off in ``state``."""
    if pd_mode == "disaggregated" and (pn > 0 or dn > 0):
        state["pd_prefill_nodes"] = pn
        state["pd_decode_nodes"] = dn
        state["last_restart_pd_prefill_nodes"] = pn
        state["last_restart_pd_decode_nodes"] = dn
        state["last_restart_pd_mode"] = "disaggregated"


def build_external_state_from_env(pd: Mapping[str, Any] = _NO_PD) -> dict[str, Any]:
    """Multi-node state from the hand-off (its file, else ``HYPERLOOM_MN_EXT_*``) and the session's ``pd`` topology."""
    nodes = handed_node_list()
    if nodes is not None:
        return {**pd, **pd_state(nodes, node_list_backend(nodes))}
    get = handoff_lookup()
    url = _service_url(get)
    if not url:
        return {}

    def _ips(name: str) -> list[str]:
        return [x.strip() for x in get(name).split(",") if x.strip()]

    ssh_key = get("HYPERLOOM_MN_EXT_SSH_KEY").strip()
    ssh_port = _lookup_int(get, "HYPERLOOM_MN_EXT_SSH_PORT", DEFAULT_SSH_PORT)
    known_hosts = get("HYPERLOOM_MN_EXT_SSH_KNOWN_HOSTS").strip()
    gpn = _lookup_int(get, "INFERENCE_OPTIMIZER_GPUS_PER_NODE", 8)
    pd_mode = str(pd.get("pd_mode") or "aggregated").strip().lower()

    prefill, decode, worker = (
        _ips("HYPERLOOM_MN_EXT_PREFILL_IPS"),
        _ips("HYPERLOOM_MN_EXT_DECODE_IPS"),
        _ips("HYPERLOOM_MN_EXT_WORKER_IPS"),
    )
    head_ip = get("HYPERLOOM_MN_EXT_HEAD_IP").strip()
    backend = _handoff_backend(
        get,
        ssh_key=ssh_key,
        has_pod_ips=bool(prefill or decode or worker),
        head_ip=head_ip,
    )
    nodes = _handoff_nodes(get, _handoff_pod_count(pd_mode, prefill=prefill, decode=decode, worker=worker))
    ray_address = f"{head_ip}:6379" if head_ip else ""
    ray_dash_token = get("HYPERLOOM_MN_EXT_RAY_DASHBOARD_TOKEN").strip()

    pn = int(pd.get("pd_prefill_nodes") or 0) or len(prefill)
    dn = int(pd.get("pd_decode_nodes") or 0) or len(decode)

    state: dict[str, Any] = {
        **pd,
        "backend": backend,
        "external": True,
        "service_url": url,
        "nodes": nodes,
        "gpus_per_node": gpn,
        "pd_mode": pd_mode,
        "ssh_port": ssh_port,
        "prefill_pod_ips": prefill,
        "prefill_pods": _external_pods(prefill, "prefill", ssh_port),
        "decode_pod_ips": decode,
        "decode_pods": _external_pods(decode, "decode", ssh_port),
        "worker_pod_ips": worker,
        "worker_pods": _external_pods(worker, "worker", ssh_port),
    }
    router = _ips("HYPERLOOM_MN_EXT_ROUTER_IPS")
    if router:
        state["router_pod_ips"] = router
        state["router_pods"] = _external_pods(router, "router", ssh_port)
    if ssh_key:
        state["ssh_key_path"] = ssh_key
    if known_hosts:
        state["ssh_known_hosts"] = known_hosts
    if head_ip:
        state["head_pod_ip"] = head_ip
        state["ray_address"] = ray_address
    if ray_dash_token:
        state["ray_dashboard_token"] = ray_dash_token
    _record_pd_split(state, pd_mode, pn, dn)
    return state


def external_has_ssh_control() -> bool:
    """True when the hand-off supplies an SSH key plus at least one GPU pod IP."""
    nodes = handed_node_list()
    if nodes is not None:
        return nodes.ssh is not None
    get = handoff_lookup()
    if not _service_url(get):
        return False
    if not get("HYPERLOOM_MN_EXT_SSH_KEY").strip():
        return False
    return any(
        get(k).strip()
        for k in (
            "HYPERLOOM_MN_EXT_PREFILL_IPS",
            "HYPERLOOM_MN_EXT_DECODE_IPS",
            "HYPERLOOM_MN_EXT_WORKER_IPS",
        )
    )


def external_has_server_control() -> bool:
    """True when external mode can restart servers (SSH for infera, head IP for rayjob)."""
    if not external_service_url():
        return False
    get = handoff_lookup()
    if get(NODE_LIST_ENV).strip():
        return external_has_ssh_control()
    if external_has_ssh_control():
        return True
    return bool(get("HYPERLOOM_MN_EXT_HEAD_IP").strip())


def _read_state_file(path: Path) -> dict[str, Any]:
    """Load a state dict from disk when the file is present and safe to read."""
    if not path.is_file():
        return {}
    if not state_file_safe_to_read(path):
        log.warning("multi_node state file %s failed ownership/permission check", path)
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("multi_node state file %s unreadable: %s", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def reachable_service_url(state: dict[str, Any]) -> str:
    """Return the cluster's frontend URL as this sandbox can actually reach it."""
    service_url = str(state.get("service_url") or "").strip()
    head_ip = str(state.get("head_pod_ip") or "").strip()
    if head_ip and ".svc.cluster.local" in service_url:
        matched = re.search(r":(\d+)$", service_url)
        return f"http://{head_ip}:{matched.group(1) if matched else _DEFAULT_FRONTEND_PORT}"
    return service_url


def _describes_same_handoff(disk: dict[str, Any], ext_state: dict[str, Any]) -> bool:
    """Whether an on-disk state was written against the cluster now handed over."""
    return all(disk.get(key) == ext_state.get(key) for key in _HANDOFF_IDENTITY_KEYS)


def _carry_disk_bookkeeping(disk: dict[str, Any], ext_state: dict[str, Any]) -> None:
    """Copy on-disk session bookkeeping into ``ext_state`` without overriding hand-off keys, and the session's
    prefill-decode topology over the aggregated default the hand-off alone gives."""
    for key, value in disk.items():
        carried = key.startswith(_SESSION_KEY_PREFIX) or key in _HANDOFF_CARRIED_KEYS
        if carried and key not in ext_state:
            ext_state[key] = value
    # The hand-off does not describe the prefill-decode topology; the session recorded it when it adopted the cluster.
    ext_state.update({key: disk[key] for key in PD_TOPOLOGY_KEYS if key in disk})
    # A node-list cluster's pods carry the commands of its launch, and its backend is the one adoption resolved; the
    # hand-off alone gives neither.
    if ext_state.get(NODE_LIST_KEY) is True:
        for key in (PODS_KEY, "backend"):
            if disk.get(key):
                ext_state[key] = disk[key]


def launched_value(state: dict[str, Any], key: str) -> Any:
    """``key`` as the cluster's last restart ran it, else as the session recorded it; ``None`` when neither did."""
    return state.get(f"{_SESSION_KEY_PREFIX}restart_{key}") or state.get(key) or None


def recorded_pd_topology(session_dir: Path) -> dict[str, Any]:
    """The prefill-decode topology the multi-node state in ``session_dir`` records, keyed as the ``--pd-*`` flags."""
    state = _read_state_file(session_state_file(session_dir))
    return {key: value for key in PD_TOPOLOGY_KEYS if (value := launched_value(state, key)) is not None}


def load_multi_node_state() -> dict[str, Any]:
    """Load multi-node state; a cluster hand-off wins over on-disk state."""
    if external_service_url():
        ext_state = build_external_state_from_env()
        if ext_state:
            try:
                path = resolve_state_file()
            except RuntimeError:
                return ext_state
            disk = _read_state_file(path)
            if disk and not disk.get("external"):
                log.warning(
                    "external mode: HYPERLOOM_MN_EXT_* env overrides stale "
                    "on-disk state at %s (non-external backend=%r)",
                    path,
                    disk.get("backend"),
                )
            elif disk and not _describes_same_handoff(disk, ext_state):
                log.warning(
                    "external mode: on-disk state at %s describes a different cluster; dropping its %s* bookkeeping",
                    path,
                    _SESSION_KEY_PREFIX,
                )
            elif disk:
                _carry_disk_bookkeeping(disk, ext_state)
            return ext_state

    try:
        path = resolve_state_file()
    except RuntimeError:
        return {}
    return _read_state_file(path)
