# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The command each host of a multi-node cluster runs, from the frozen launch and the node list.

Every host of a role runs the engine command its framework composes (:mod:`inference_suite.multinode.engines`). The
router (``sglang_router`` or ``atomesh``) runs on the router host in front of every worker, PD-disaggregated or over
plain worker URLs. Infera engines register with the platform's frontend through Kubernetes discovery, so an Infera
launch runs no router.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass

from inference_suite.frameworks import Framework, framework_facts
from inference_suite.multinode.engines import CommandError, EngineSeat, infera_command, multinode_facts
from inference_suite.multinode.infera_engine import INFERA_ENGINE
from inference_suite.multinode.nodes import ROUTER_PORT, LaunchMode, NodeList, engine_port, role_url
from inference_suite.multinode.record import FrontendType, PdLaunch, PdMode, Role, RoleLaunch

ROUTER = "router"
_PYTHON = "python3"
_BIND_ALL = ("--host", "0.0.0.0")
_PORT = "--port"


@dataclass(frozen=True)
class HostCommand:
    """What one host runs: its role, host, the host's rank in its worker, and the command line."""

    role: str
    host: str
    rank: int
    command: str


def worker_hosts(role: RoleLaunch) -> list[tuple[str, ...]]:
    """The role's hosts split into its workers, each its first host first.

    Raises:
        CommandError: the hosts do not split evenly into the role's workers.
    """
    if len(role.hosts) % role.workers:
        raise CommandError(f"{len(role.hosts)} hosts do not split into {role.workers} workers")
    span = len(role.hosts) // role.workers
    return [role.hosts[index : index + span] for index in range(0, len(role.hosts), span)]


def engine_urls(launch: PdLaunch, nodes: NodeList) -> dict[str, list[str]]:
    """The HTTP base URL of every engine worker per role: its first host on the role's engine port."""
    return {
        role.value: [f"http://{hosts[0]}:{engine_port(nodes, role)}" for hosts in worker_hosts(launch.role(role))]
        for role in launch.served_roles
    }


def engine_commands(launch: PdLaunch, nodes: NodeList, role: Role) -> list[HostCommand]:
    """One command per host of ``role``, worker by worker."""
    if launch.frontend.type is FrontendType.INFERA:
        compose = infera_command
    else:
        compose = multinode_facts(launch.framework).command
    seats = [
        EngineSeat(hosts, rank, engine_port(nodes, role), nodes.gpus_per_node)
        for hosts in worker_hosts(launch.role(role))
        for rank in range(len(hosts))
    ]
    return [HostCommand(role.value, seat.hosts[seat.rank], seat.rank, compose(launch, role, seat)) for seat in seats]


def _worker_urls(launch: PdLaunch, nodes: NodeList, role: Role) -> list[str]:
    """The URLs the router reaches a role at: the role's service URL in place, else each worker's first host."""
    service = role_url(nodes, role)
    if nodes.launch_mode is LaunchMode.IN_PLACE and service:
        return [service]
    port = engine_port(nodes, role)
    return [f"http://{hosts[0]}:{port}" for hosts in worker_hosts(launch.role(role))]


def _bootstrapped(urls: list[str], flag: str, bootstrap: int | None) -> list[str]:
    argv: list[str] = []
    for url in urls:
        argv += [flag, url, str(bootstrap)] if bootstrap is not None else [flag, url]
    return argv


def router_command(launch: PdLaunch, nodes: NodeList) -> HostCommand:
    """The router in front of every worker, with the frontend args of the launch: PD-disaggregated over the prefill
    and decode workers, else over the aggregated workers' URLs.

    Raises:
        CommandError: the launch's frontend is the platform's, which no host here runs.
    """
    if launch.frontend.type is FrontendType.INFERA:
        raise CommandError("the Infera frontend is the platform's; the launch runs no router")
    disaggregated = launch.mode is PdMode.DISAGGREGATED
    if launch.frontend.type is FrontendType.SGLANG_ROUTER:
        argv = [_PYTHON, "-m", "sglang_router.launch_router"]
    else:
        argv = ["atomesh", "launch"]
    argv += ["--pd-disaggregation"] if disaggregated else []
    argv += ["--backend", launch.framework.value] if launch.frontend.type is FrontendType.ATOMESH else []
    if disaggregated:
        prefill = _worker_urls(launch, nodes, Role.PREFILL)
        decode = _worker_urls(launch, nodes, Role.DECODE)
        bootstrap = multinode_facts(launch.framework).router_bootstrap
        argv += _bootstrapped(prefill, "--prefill", bootstrap) + _bootstrapped(decode, "--decode", None)
    else:
        argv += ["--worker-urls", *_worker_urls(launch, nodes, Role.WORKER)]
    argv += [*_BIND_ALL, _PORT, str(ROUTER_PORT), *launch.frontend.args]
    return HostCommand(ROUTER, nodes.router, 0, shlex.join(argv))


def runs_router(launch: PdLaunch) -> bool:
    """Whether the launch runs a router of its own: every frontend but the platform's Infera frontend."""
    return launch.frontend.type is not FrontendType.INFERA


def cluster_commands(launch: PdLaunch, nodes: NodeList) -> list[HostCommand]:
    """Every host's command: each role's engines in launch order, then the router when the launch runs one."""
    engines = [command for role in launch.served_roles for command in engine_commands(launch, nodes, role)]
    return [*engines, router_command(launch, nodes)] if runs_router(launch) else engines


def process_needle(role: str, framework: Framework, frontend: FrontendType) -> str:
    """``|``-separated cmdline substrings, any of which marks the server process of ``role`` on a host."""
    if role == ROUTER:
        return "sglang_router.launch_router|sglang::router" if frontend is FrontendType.SGLANG_ROUTER else "atomesh"
    if frontend is FrontendType.INFERA:
        return INFERA_ENGINE
    return framework_facts(framework).server_command.module[-1]


__all__ = [
    "INFERA_ENGINE",
    "ROUTER",
    "CommandError",
    "HostCommand",
    "cluster_commands",
    "engine_commands",
    "engine_urls",
    "process_needle",
    "router_command",
    "runs_router",
    "worker_hosts",
]
