"""Pure helpers for the Infera multi-node backend."""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from .server_args_safety import prepare_shell_safe_extra_args
from .ssh_client import DEFAULT_SSH_PORT

# SSH control plane: hostNetwork pods on the same node share one IP, so each role binds a distinct MN_SSH_PORT
# (decode offset by ROLE_STRIDE, the frontend by twice that).
INFERA_SSH_PORT_ROLE_STRIDE = 10

# Process the frontend pod serves the cluster with.
INFERA_FRONTEND_NEEDLE = "infera.server"
INFERA_FRONTEND_DEFAULT_PORT = 8000
INFERA_FRONTEND_LOG = "/tmp/hyperloom-infera-frontend.log"
INFERA_FRONTEND_READY_S = 120


def frontend_port(ip: str, service_url: str) -> int:
    """Listen port of the frontend on ``ip``: the ``service_url`` port when the URL names that pod, else the default.

    A service name in the URL maps its own port onto the pod, so only a URL naming the pod's IP fixes the port.
    """
    try:
        parts = urlsplit(service_url.strip())
        port = parts.port
    except ValueError:
        return INFERA_FRONTEND_DEFAULT_PORT
    return port if port and parts.hostname == ip else INFERA_FRONTEND_DEFAULT_PORT


def frontend_ensure_payload(port: int, model: str) -> str:
    """Bash that starts the frontend detached on the pod unless a frontend process already runs there, then waits up to
    ``INFERA_FRONTEND_READY_S`` for ``port`` to listen; exits non-zero with the log tail when it does not."""
    needle = shlex.quote("[" + INFERA_FRONTEND_NEEDLE[0] + "]" + INFERA_FRONTEND_NEEDLE[1:])
    command = (
        f"python3 -m {INFERA_FRONTEND_NEEDLE} --host 0.0.0.0 --port {port} --router-tokenizer-path {shlex.quote(model)}"
    )
    return (
        f"pgrep -f {needle} >/dev/null && exit 0\n"
        f"setsid nohup {command} >> {INFERA_FRONTEND_LOG} 2>&1 < /dev/null &\n"
        f"for _ in $(seq 1 {INFERA_FRONTEND_READY_S}); do\n"
        f"  (exec 3<>/dev/tcp/127.0.0.1/{port}) 2>/dev/null && exit 0\n"
        f"  pgrep -f {needle} >/dev/null || break\n"
        "  sleep 1\n"
        "done\n"
        f"echo 'infera frontend is not listening on :{port}' >&2\n"
        f"tail -n 20 {INFERA_FRONTEND_LOG} >&2\n"
        "exit 1\n"
    )


def ssh_role_port_offset(role: str) -> int:
    """Return the SSH port offset for a service role; ``router`` is the frontend."""
    r = (role or "").lower()
    if r == "decode":
        return INFERA_SSH_PORT_ROLE_STRIDE
    if r == "router":
        return 2 * INFERA_SSH_PORT_ROLE_STRIDE
    return 0


def pod_targets_from_lists(
    pods: list[dict[str, Any]] | None,
    ips: list[str] | None,
    *,
    default_port: int,
    default_role: str = "worker",
) -> list[dict[str, Any]]:
    """Build SSH targets from rich pod dicts or legacy IP-only state."""
    if pods:
        return [dict(p) for p in pods if isinstance(p, dict) and p.get("podIP")]
    out: list[dict[str, Any]] = []
    for ip in ips or []:
        ip = str(ip or "").strip()
        if not ip:
            continue
        out.append(
            {
                "podId": "",
                "podIP": ip,
                "role": default_role,
                "lwsIndex": None,
                "sshPort": int(default_port),
            }
        )
    return out


def role_ssh_targets(state: dict[str, Any], role: str) -> list[dict[str, Any]]:
    """SSH targets of one service role (``router``, ``prefill``, ``decode`` or ``worker``) from multi_node state."""
    return pod_targets_from_lists(
        state.get(f"{role}_pods"),
        state.get(f"{role}_pod_ips"),
        default_port=int(state.get("ssh_port") or DEFAULT_SSH_PORT) + ssh_role_port_offset(role),
        default_role=role,
    )


def gpu_ssh_targets_from_state(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve every GPU pod SSH target from multi_node state."""
    if (state.get("pd_mode") or "").lower() == "disaggregated":
        return role_ssh_targets(state, "prefill") + role_ssh_targets(state, "decode")
    return role_ssh_targets(state, "worker")


# sglang PD bootstrap rendezvous port (SaFE common.InferaBootstrapPort).
_INFERA_BOOTSTRAP_PORT = 30001


def disagg_flags(mode: str, kv_transfer_backend: str) -> str:
    """sglang PD disaggregation flags for a prefill/decode group."""
    m = (mode or "").strip().lower()
    if m not in ("prefill", "decode"):
        return ""
    parts = [f"--disaggregation-mode {m}"]
    kv = (kv_transfer_backend or "").strip()
    if kv:
        parts.append(f"--disaggregation-transfer-backend {kv}")
    parts.append(f"--disaggregation-bootstrap-port {_INFERA_BOOTSTRAP_PORT}")
    return " ".join(parts)


# Paths on the GPU pod, not on the controller: every SSH session must agree on them across invocations.
INFERA_POD_PID_FILE = "/tmp/mn_infera_server.pid"
INFERA_POD_LOG_FILE = "/tmp/mn_infera_server.log"


@dataclass(frozen=True)
class NodeLaunch:
    """One server group launch_infera_node.py starts on each pod; ``disagg_mode`` names its PD role, if any."""

    framework: str
    model: str
    tp: int
    nnodes: int
    ep: int = 1
    extra_args: str = ""
    disagg_mode: str = ""
    kv_transfer_backend: str = ""


def build_node_kill_args(framework: str) -> str:
    """Build the launch_infera_node.py argv string that only kills the server behind the session PID file."""
    parts = ["--framework", framework, "--kill-only", "--pid-file", INFERA_POD_PID_FILE]
    return " ".join(shlex.quote(x) for x in parts)


def build_node_launch_args(launch: NodeLaunch) -> str:
    """Build the argv string for launch_infera_node.py (shipped over SSH)."""
    parts = [
        "--framework",
        launch.framework,
        "--model",
        launch.model,
        "--tp",
        str(launch.tp),
        "--nnodes",
        str(launch.nnodes),
        "--pid-file",
        INFERA_POD_PID_FILE,
        "--log-file",
        INFERA_POD_LOG_FILE,
    ]
    ep = launch.ep
    if ep and int(ep) > 1:
        parts.extend(["--ep", str(ep)])
    quoted = " ".join(shlex.quote(x) for x in parts)
    # Fold the PD disaggregation flags into extra_args.
    merged_extra = (launch.extra_args or "").strip()
    df = disagg_flags(launch.disagg_mode, launch.kv_transfer_backend)
    if df:
        merged_extra = (merged_extra + " " + df).strip()
    if merged_extra:
        safe_extra = prepare_shell_safe_extra_args(
            merged_extra,
            context="build_node_launch_args",
        )
        quoted += " --extra-args " + shlex.quote(safe_extra)
    return quoted
