# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Helper that bridges the multi-node CLI state into benchmark rounds: the cluster's topology and the server URL a
client-only round measures."""

from __future__ import annotations

import logging
import os
from typing import Any, Iterable, Mapping

from hyperloom_common.coerce import to_int
from hyperloom_common.env import env_int
from hyperloom.common.env_safety import filter_untrusted_env_mapping, is_allowed_variant_env_key, operator_extra_env
from hyperloom.common.gpu_partition import published_shape
from hyperloom.inference_optimizer.multi_node import launched_value
from hyperloom.inference_optimizer.multi_node._internal.external_state import (
    external_service_url,
    load_multi_node_state,
    reachable_service_url,
)
from hyperloom.inference_optimizer.multi_node.state_paths import resolve_state_file
from hyperloom.inference_optimizer.recipe_snapshot_constants import KbTopology

log = logging.getLogger(__name__)

_NODES_ENV = "INFERENCE_OPTIMIZER_NODES"

_REMOTE_SERVER_ENV = "BENCHMARK_BASE_URL"


def _read_state() -> dict[str, Any]:
    """Best-effort read of multi-node state (file, else external env synthesis)."""
    return load_multi_node_state()


def is_multi_node() -> bool:
    """True iff the optimizer is operating on a >=2-node RayJob cluster."""
    state = _read_state()
    try:
        state_n = int(state.get("nodes") or 0)
    except (TypeError, ValueError):
        state_n = 0
    if state_n >= 2:
        return True
    return env_int(_NODES_ENV, 1) >= 2


def is_pd_session() -> bool:
    """Whether this multi-node session serves a node-list cluster the suite launches."""
    from hyperloom.inference_optimizer.multi_node.pd_session import is_pd_state

    return is_multi_node() and is_pd_state(_read_state())


def round_server_env(variant_envs: Mapping[str, Any] | None = None, unset_envs: Iterable[str] = ()) -> dict[str, str]:
    """The env a multi-node restart forwards to every rank, layered as a single-node round's ``benchmark.envs`` is.

    The session base's server env, the operator's ``--extra-env`` pins over it, and the round's own envs over both;
    the round's unsets drop what the base and the pins set. The forwarded env overrides what the pods were created
    with, so a layer left out here is lost on the server. The pins are held to the rule a single-node round's are, so
    a credential among them never reaches a rank.
    """
    from hyperloom.orchestrator.state.base_launch import session_server_base

    pins, dropped = filter_untrusted_env_mapping(operator_extra_env(), allow_predicate=is_allowed_variant_env_key)
    for name in dropped:
        log.warning("Dropping extra_envs key %s before the multi-node server restart", name)
    unset = set(unset_envs)
    merged = {k: v for k, v in {**session_server_base().env, **pins}.items() if k not in unset}
    merged.update({str(k): str(v) for k, v in (variant_envs or {}).items()})
    return merged


def _compute_partition_mode(state: dict[str, Any]) -> str:
    """The compute-partition mode a rank actually gets: state wins on resume, the live shape is the launch source.

    ``kb_hardware_slug`` drops SPX and an unpublished mode, so this stays "" for the overwhelming majority of runs.
    """
    partition = state.get("compute_partition")
    mode = str((partition or {}).get("mode") or "").strip().upper() if isinstance(partition, dict) else ""
    return mode or str((published_shape() or {}).get("mode") or "").strip().upper()


def launched_pd_mode() -> str:
    """The PD mode the cluster was last launched with, ``aggregated`` when the multi-node state names none."""
    return str(launched_value(_read_state(), "pd_mode") or "aggregated").strip().lower()


def resolve_kb_topology(*, session_tp: int, session_ep: int) -> KbTopology:
    """Resolve the node/GPU and PD-disaggregation topology for the KB hardware suffix.

    ``session_tp`` / ``session_ep`` are the session's own TP / EP, which name the formation before the first restart.
    """
    state = _read_state()
    nodes = to_int(state.get("nodes"), 0)
    if nodes < 2:
        nodes = env_int(_NODES_ENV, 1)
    gpn = to_int(state.get("gpus_per_node"), 0)
    if gpn <= 0:
        gpn = env_int("INFERENCE_OPTIMIZER_GPUS_PER_NODE", 8)

    # The cluster's last restart wins over the session's adoption record, as it does for the restarts themselves.
    # 0 when neither names a value; kb_hardware_slug reads tp/ep <= 0 as "unspecified" and omits the suffix.
    pd_mode = launched_pd_mode()
    pn = to_int(launched_value(state, "pd_prefill_nodes"), 0)
    dn = to_int(launched_value(state, "pd_decode_nodes"), 0)
    # Parallel formation (tp / ep) is fixed at launch, not explored, so it belongs in the KB key: a best_config tuned
    # at one split is invalid at another. Before the first restart the session's own TP / EP name it.
    tp = to_int(launched_value(state, "tp"), 0) or session_tp
    ep = to_int(launched_value(state, "ep"), 0) or session_ep

    # Multi-node backend: the one the adoption recorded, else the CLI's export, else the CLI's own default.
    backend = str(state.get("backend") or os.environ.get("INFERENCE_OPTIMIZER_MN_BACKEND") or "rayjob").strip().lower()

    return KbTopology(
        nodes=max(1, nodes),
        gpus_per_node=max(1, gpn),
        pd_mode=pd_mode,
        pd_prefill_nodes=pn,
        pd_decode_nodes=dn,
        tp=tp,
        ep=ep,
        partition_mode=_compute_partition_mode(state),
        backend=backend,
    )


def pd_topology_from_state() -> dict[str, Any]:
    """PD-disaggregation topology from multi-node state (empty unless disaggregated)."""
    if not is_multi_node():
        return {}
    st = _read_state()
    if str(launched_value(st, "pd_mode") or "").strip().lower() != "disaggregated":
        return {}

    def _iv(*keys: str) -> int:
        """First state value (by key) coercible to int, else 0."""
        for k in keys:
            v = st.get(k)
            try:
                if v is not None:
                    return int(v)
            except (TypeError, ValueError):
                continue
        return 0

    def _ips(key: str) -> list[str]:
        """String list from a state field, or ``[]`` when absent/not a list."""
        v = st.get(key)
        return [str(x) for x in v] if isinstance(v, list) else []

    return {
        "mode": "disaggregated",
        "prefill_nodes": _iv("last_restart_pd_prefill_nodes"),
        "decode_nodes": _iv("last_restart_pd_decode_nodes"),
        "prefill_tp": _iv("last_restart_pd_prefill_tp"),
        "decode_tp": _iv("last_restart_pd_decode_tp"),
        "prefill_ep": _iv("last_restart_pd_prefill_ep"),
        "decode_ep": _iv("last_restart_pd_decode_ep"),
        "transfer_backend": str(
            st.get("last_restart_pd_transfer_backend") or st.get("pd_transfer_backend") or ""
        ).strip(),
        "prefill_pod_ips": _ips("prefill_pod_ips"),
        "decode_pod_ips": _ips("decode_pod_ips"),
    }


def infera_ssh_env_from_state() -> dict[str, str]:
    """Env that routes kernel-agent GEAK GPU work to a Infera pod over SSH."""
    from hyperloom.inference_optimizer.multi_node._internal import infera_support
    from hyperloom.inference_optimizer.multi_node.pd_session import SSH_BACKENDS

    state = _read_state()
    if state.get("backend") not in SSH_BACKENDS:
        return {}
    targets = infera_support.gpu_ssh_targets_from_state(state)
    key = str(state.get("ssh_key_path") or "").strip()
    if not targets or not key:
        return {}
    first = targets[0]
    return {
        "KERNEL_AGENT_GPU_PLACEMENT": "ssh",
        "MN_SSH_HOST": str(first.get("podIP") or ""),
        "MN_SSH_PORT": str(first.get("sshPort") or state.get("ssh_port") or 2233),
        "MN_SSH_KEY": key,
    }


def _multi_node_service_url() -> str:
    """The multi-node cluster's benchmark URL as this host reaches it: the hand-off's, else the state's."""
    return external_service_url() or reachable_service_url(_read_state())


def client_only_server_url() -> str | None:
    """The URL of the server a round measures without starting it, or ``None`` when the round serves locally.

    Multi-node rounds measure the cluster's frontend; a single-node session measures the operator's
    ``BENCHMARK_BASE_URL`` when one is exported.
    """
    if is_multi_node():
        return _multi_node_service_url() or _warn_no_service_url()
    return os.environ.get(_REMOTE_SERVER_ENV, "").strip() or None


def _warn_no_service_url() -> None:
    log.warning(
        "INFERENCE_OPTIMIZER_NODES=%s but %s has no service_url; the round will try to launch a local server and "
        "likely fail. Multi-node needs the platform's cluster hand-off: check HYPERLOOM_MN_EXT_SERVICE_URL (or "
        "_HEAD_IP for rayjob) is set in the environment `python -m hyperloom optimize` runs in.",
        os.environ.get(_NODES_ENV),
        resolve_state_file(),
    )


def log_mn_banner(
    component: str,
    target_log: logging.Logger,
    **extra: Any,
) -> None:
    """Print a one-line ``[MN ...]`` banner when multi-node, no-op single-node."""
    if not is_multi_node():
        return
    state = _read_state()
    try:
        nodes = int(state.get("nodes") or 0)
    except (TypeError, ValueError):
        nodes = 0
    if nodes < 2:
        nodes = env_int(_NODES_ENV, 2)
    head = str(state.get("head_pod_ip") or "").strip()
    service_url = str(state.get("service_url") or "").strip()
    pairs = [
        f"component={component}",
        f"nodes={nodes}",
    ]
    if head:
        pairs.append(f"head={head}")
    if service_url:
        pairs.append(f"service_url={service_url}")
    for k, v in extra.items():
        if v is None or v == "":
            continue
        pairs.append(f"{k}={v}")
    target_log.info("[MN %s]", " ".join(pairs))


__all__ = [
    "client_only_server_url",
    "is_multi_node",
    "log_mn_banner",
    "resolve_kb_topology",
]
