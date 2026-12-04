# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What each framework fixes about a multi-node launch, and the engine command one host of it runs.

Every host of a role runs one engine process; a worker that spans several hosts runs one process per host, its first
host serving HTTP. SGLang (and Infera's ``infera.engine.sglang``) joins the hosts of a worker with ``--dist-init-addr``
/ ``--nnodes`` / ``--node-rank``; ATOM, whose TP stays within a node, spans them with multi-node data parallelism
(``--data-parallel-*``). The launcher sets the model, served name, context, bind address, ports, TP, and for a
disaggregated launch the role and KV transfer; everything else comes from the launch.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from inference_suite.frameworks import Framework, framework_facts
from inference_suite.multinode.infera_engine import EngineHost, sglang_argv
from inference_suite.multinode.record import PD_ROLES, FrontendType, PdLaunch, Role
from inference_suite.multinode.table import TableError, TableHit, TableQuery, compose_atom, compose_sglang

#: The multi-host rendezvous port and PD bootstrap port of an Infera engine.
INFERA_DIST_INIT_PORT = 5000
INFERA_BOOTSTRAP_PORT = 30001
PREFILL_BOOTSTRAP_PORT = 8998
DECODE_BOOTSTRAP_PORT = 9098
DIST_INIT_PORT = 20000
ATOM_HANDSHAKE_PORT = 6301
ATOM_DP_MASTER_PORT = 29500
ATOM_DP_BASE_PORT = 29501
#: The flag whose value the launcher takes as a disaggregated launch's KV transfer backend.
TRANSFER_BACKEND_FLAG = "disaggregation-transfer-backend"
#: Shell that appends ``--disaggregation-ib-device`` when the host names its RDMA devices in ``HL_IB_DEVICE``.
IB_DEVICE_TAIL = '${HL_IB_DEVICE:+--disaggregation-ib-device "$HL_IB_DEVICE"}'
_PYTHON = "python3"
_BIND_ADDRESS = "0.0.0.0"
_SGLANG_ENGINE_PORT = 8000
_ATOM_KV_ROLE = {Role.PREFILL: "kv_producer", Role.DECODE: "kv_consumer"}
_BOOTSTRAP = {Role.PREFILL: PREFILL_BOOTSTRAP_PORT, Role.DECODE: DECODE_BOOTSTRAP_PORT}


class CommandError(ValueError):
    """The launch cannot be laid out on the node list's hosts."""


@dataclass(frozen=True)
class EngineSeat:
    """Where one engine process runs: its worker's hosts, its rank among them, the port the worker serves on and the
    GPUs of one host."""

    hosts: tuple[str, ...]
    rank: int
    port: int
    gpus_per_node: int


def _context_args(framework: Framework, context_length: int | None) -> list[str]:
    if context_length is None:
        return []
    return [framework_facts(framework).server_flags.context_length.aliases[0], str(context_length)]


def _disaggregation_args(launch: PdLaunch, role: Role, bootstrap_port: int) -> list[str]:
    """SGLang's disaggregation flags of a PD role; none for an aggregated worker."""
    if role not in PD_ROLES:
        return []
    argv = ["--disaggregation-mode", role.value, "--disaggregation-transfer-backend", launch.transfer_backend]
    return [*argv, "--disaggregation-bootstrap-port", str(bootstrap_port)]


def _rendezvous_args(hosts: tuple[str, ...], rank: int, port: int) -> list[str]:
    """The flags joining host ``rank`` to a worker on ``hosts``; none for a worker on one host."""
    if len(hosts) == 1:
        return []
    return ["--dist-init-addr", f"{hosts[0]}:{port}", "--nnodes", str(len(hosts)), "--node-rank", str(rank)]


def _with_ib_device(command: str, role: Role) -> str:
    """``command`` with the RDMA device tail of a PD role."""
    return f"{command} {IB_DEVICE_TAIL}" if role in PD_ROLES else command


def _sglang_engine(launch: PdLaunch, role: Role, seat: EngineSeat) -> str:
    """``sglang.launch_server`` for one host of a worker."""
    launched = launch.role(role)
    facts = framework_facts(Framework.SGLANG)
    flags = facts.server_flags
    argv = [*facts.server_command.argv(_PYTHON), flags.model, launch.model]
    argv += [flags.served_model_name, launch.served_model_name, flags.host, _BIND_ADDRESS]
    argv += [flags.port, str(seat.port), "--tp-size", str(launched.tp)]
    argv += _disaggregation_args(launch, role, _BOOTSTRAP.get(role, 0))
    argv += _rendezvous_args(seat.hosts, seat.rank, DIST_INIT_PORT)
    argv += _context_args(Framework.SGLANG, launch.context_length)
    return _with_ib_device(shlex.join([*argv, *launched.args]), role)


def infera_command(launch: PdLaunch, role: Role, seat: EngineSeat) -> str:
    """``infera.engine.sglang`` for one host of a worker, advertised to the platform's frontend at the host's address;
    a PD leg skips the server warmup."""
    launched = launch.role(role)
    host = EngineHost(
        model=launch.model,
        tp=launched.tp,
        port=seat.port,
        advertise_host=seat.hosts[seat.rank],
        nnodes=len(seat.hosts),
        node_rank=seat.rank,
        leader=seat.hosts[0],
        dist_init_port=INFERA_DIST_INIT_PORT,
        ep=launched.ep,
    )
    extra = [
        *_disaggregation_args(launch, role, INFERA_BOOTSTRAP_PORT),
        *_context_args(Framework.SGLANG, launch.context_length),
        *launched.args,
    ]
    return _with_ib_device(shlex.join(sglang_argv(host, extra)), role)


def _atom_engine(launch: PdLaunch, role: Role, seat: EngineSeat) -> str:
    """``atom.entrypoints.openai_server`` for one host of a worker.

    Raises:
        CommandError: a worker spans hosts with a TP above one host's GPUs.
    """
    launched = launch.role(role)
    facts = framework_facts(Framework.ATOM)
    flags = facts.server_flags
    hosts = seat.hosts
    argv = [*facts.server_command.argv(_PYTHON), flags.model, launch.model]
    argv += [flags.host, _BIND_ADDRESS, flags.port, str(seat.port), "-tp", str(launched.tp)]
    if role in PD_ROLES:
        kv = {
            "kv_role": _ATOM_KV_ROLE[role],
            "kv_connector": launch.transfer_backend,
            "proxy_ip": hosts[seat.rank],
            "handshake_port": ATOM_HANDSHAKE_PORT,
        }
        argv += ["--kv-transfer-config", json.dumps(kv, separators=(",", ":"))]
    if len(hosts) > 1:
        if launched.tp > seat.gpus_per_node:
            raise CommandError(f"ATOM TP {launched.tp} cannot exceed the {seat.gpus_per_node} GPUs of one host")
        local = seat.gpus_per_node // launched.tp
        argv += ["--data-parallel-size", str(local * len(hosts)), "--data-parallel-size-local", str(local)]
        argv += ["--data-parallel-rank", str(seat.rank * local), "--data-parallel-master-ip", hosts[0]]
        argv += ["--data-parallel-master-port", str(ATOM_DP_MASTER_PORT)]
        argv += ["--data-parallel-base-port", str(ATOM_DP_BASE_PORT)]
    argv += _context_args(Framework.ATOM, launch.context_length)
    return shlex.join([*argv, *launched.args])


@dataclass(frozen=True)
class MultinodeFacts:
    """What one framework fixes about a multi-node launch.

    ``command`` is the engine command one host runs behind a router of the launch's own. ``frontends`` are the routers
    a session may name, ``default_frontend`` the one it runs when it names none. ``transfer_backend`` is the KV
    transfer backend of a launch no source names one for, ``pd_ports`` each PD role's engine port when the node list
    names no role URL, and ``pd_table`` composes the framework's row of the PD default table. ``router_bootstrap`` is
    the bootstrap port the router names beside each prefill URL, ``None`` when it names none. ``host_ip_env`` is the
    variable the engine reads its host address from, set with the host's RDMA device before it starts; ``None`` when
    it finds both itself. ``probes_flags`` fits a launch from another source to the flags the engine's ``--help``
    lists. ``pd_owned`` are the flags, in canonical spelling, a disaggregated launch's launcher sets for the engine
    beyond those it owns in every launch.
    """

    command: Callable[[PdLaunch, Role, EngineSeat], str]
    default_frontend: FrontendType
    frontends: tuple[FrontendType, ...]
    transfer_backend: str
    pd_ports: Mapping[Role, int]
    pd_table: Callable[[TableQuery], TableHit]
    router_bootstrap: int | None = None
    host_ip_env: str | None = None
    probes_flags: bool = False
    pd_owned: frozenset[str] = frozenset()


_FACTS: dict[Framework, MultinodeFacts] = {
    Framework.SGLANG: MultinodeFacts(
        command=_sglang_engine,
        default_frontend=FrontendType.SGLANG_ROUTER,
        frontends=(FrontendType.SGLANG_ROUTER, FrontendType.ATOMESH, FrontendType.INFERA),
        transfer_backend="mori",
        pd_ports={Role.PREFILL: _SGLANG_ENGINE_PORT, Role.DECODE: _SGLANG_ENGINE_PORT},
        pd_table=compose_sglang,
        router_bootstrap=PREFILL_BOOTSTRAP_PORT,
        host_ip_env="SGLANG_HOST_IP",
        probes_flags=True,
        pd_owned=frozenset(
            {
                "disaggregation-mode",
                "disaggregation-bootstrap-port",
                "disaggregation-ib-device",
                "dist-init-addr",
                "nnodes",
                "node-rank",
                TRANSFER_BACKEND_FLAG,
            }
        ),
    ),
    Framework.ATOM: MultinodeFacts(
        command=_atom_engine,
        default_frontend=FrontendType.ATOMESH,
        frontends=(FrontendType.SGLANG_ROUTER, FrontendType.ATOMESH),
        transfer_backend="mooncake",
        pd_ports={Role.PREFILL: 8010, Role.DECODE: 8020},
        pd_table=compose_atom,
        pd_owned=frozenset({"kv-transfer-config"}),
    ),
}
#: The frameworks a multi-node launch runs.
MULTINODE_FRAMEWORKS = tuple(_FACTS)


def multinode_facts(framework: Framework) -> MultinodeFacts:
    """The multi-node facts of ``framework``; a ``KeyError`` when it runs no multi-node launch."""
    return _FACTS[framework]


def _member_facts(framework: Framework) -> MultinodeFacts | None:
    """The multi-node facts of ``framework`` when it is a :class:`Framework` member that has them; a plain string
    spelling one is not that member here, although it hashes and compares as one."""
    return _FACTS.get(framework) if isinstance(framework, Framework) else None


def engine_facts(framework: Framework) -> MultinodeFacts:
    """The facts a launch's engines and router run with: ``framework``'s, else ATOM's, under which a launch of a
    framework with no multi-node facts is laid out."""
    facts = _member_facts(framework)
    return _FACTS[Framework.ATOM] if facts is None else facts


def compose_pd_table(framework: Framework, query: TableQuery) -> TableHit:
    """``framework``'s row of the PD default table for ``query.model_name``, composed for ``query``'s topology.

    Raises:
        TableError: the table has no rows of ``framework``, no row for the model, or a row cannot be composed.
    """
    facts = _member_facts(framework)
    if facts is None:
        raise TableError(f"the PD table has no {framework.value} rows")
    return facts.pd_table(query)


__all__ = [
    "IB_DEVICE_TAIL",
    "MULTINODE_FRAMEWORKS",
    "TRANSFER_BACKEND_FLAG",
    "CommandError",
    "EngineSeat",
    "MultinodeFacts",
    "compose_pd_table",
    "engine_facts",
    "infera_command",
    "multinode_facts",
]
