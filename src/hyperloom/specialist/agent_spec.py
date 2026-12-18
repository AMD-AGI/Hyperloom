# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What MB asks of an autonomous branch's agent, which the onboarding (:mod:`agent_onboarding`) and an agent's adapter
(:mod:`component_agent`) both derive the agent's config from."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from hyperloom.common.workload_defaults import DEFAULT_EP
from hyperloom.contracts.blackboard.records import OpShares

#: What the root's shares are, as the profile file names their source: its op shares, the blackboard's.
ROOT_PROFILE_SOURCE = "PRELUDE root profile"


@dataclass(frozen=True)
class AgentSpec:
    """What MB asks of the agent, which its config must be derived from: the workload, the metric it is judged on,
    ``served_args`` and ``served_envs``, the whole server arguments and environment a test starts its server with
    for the commit its branch starts on (:func:`~.component_agent.started_on`), ``workspace``, the framework
    checkout it edits, ``cards``, the GPUs it may use, ``seconds``, how long it may run,
    ``port``, the first of the ports its servers may listen on, ``client``, the command the gate measures a server
    on ``port`` with (empty when the session has none to give), ``client_seconds``, how long one measurement by it
    may take (``0`` when the agent's own cap bounds it), ``metric_file``, the file of its result directory
    ``client`` writes, and ``metric_field``, the dotted field of that file holding ``metric`` (both empty without
    ``client``), ``baseline``, what the gate measured of the metric on the session's root (``None`` before it did),
    ``knowledge``, the notes on the integration head the agent reads each iteration, and, for an agent run as a
    component, ``deadline``, the clock time it ends by, ``root``, the commit of ``workspace`` its patches are made
    against, and ``root_shares``, the op shares of the session root's profile (``None`` when it has none), which the
    profile file says came from ``root_shares_source``. An adapter (:mod:`component_agent`) is also given
    ``ep``, the expert-parallel size the workload is served at, ``server_args``, ``envs`` and ``remove_args``, the
    launch of that commit's recipe alone, its arguments, its environment and the flags it removes from the launch it
    adds to, and may be given ``plan``, the file of the branch's
    share of the session's directions, ``pack``, the name of the pack it runs (``None`` for the adapter's default),
    ``launch``, the file of the launch the recipe's adds to (``None`` when the recipe's is the whole launch),
    ``dossier``, the dossier the session's dossier pass wrote, for its checkout (``None`` without one), and
    ``review``, how its review gate is handed over (:data:`~.component_agent.REVIEW_HOST`
    when MB reviews before its branches open, :data:`~.component_agent.REVIEW_OFF` when
    nobody does, ``""`` to leave the config without either), and ``source_unkept``, why no change to the framework's
    source can be kept on this image (``""`` when one can). ``shared`` marks a lease interruptible by measurements.
    The onboarding model is told none of them."""

    model: str
    framework: str
    tp: int
    precision: str
    gpu_type: str
    workload: Mapping[str, object]
    metric: str
    server_args: str
    envs: Mapping[str, str]
    workspace: str
    cards: tuple[int, ...]
    seconds: float
    port: int
    client: str = ""
    client_seconds: float = 0.0
    metric_file: str = ""
    metric_field: str = ""
    baseline: float | None = None
    knowledge: str = ""
    deadline: float = 0.0
    root: str = ""
    root_shares: OpShares | None = None
    plan: str | None = None
    ep: int = DEFAULT_EP
    pack: str | None = None
    launch: str | None = None
    dossier: str | None = None
    root_shares_source: str = ROOT_PROFILE_SOURCE
    review: str = ""
    remove_args: tuple[str, ...] = ()
    source_unkept: str = ""
    served_args: str = ""
    served_envs: Mapping[str, str] = field(default_factory=dict)
    shared: bool = False

    def to_document(self) -> dict[str, object]:
        return {
            "model": self.model,
            "framework": self.framework,
            "tp": self.tp,
            "precision": self.precision,
            "gpu_type": self.gpu_type,
            "workload": dict(self.workload),
            "metric": self.metric,
            "served_args": self.served_args,
            "served_envs": dict(self.served_envs),
            "workspace": self.workspace,
            "cards": list(self.cards),
            "seconds": self.seconds,
            "port": self.port,
            "client": self.client,
            "metric_file": self.metric_file,
            "metric_field": self.metric_field,
            "baseline": self.baseline,
            "knowledge": self.knowledge,
            "deadline": self.deadline,
            "root": self.root,
        }
