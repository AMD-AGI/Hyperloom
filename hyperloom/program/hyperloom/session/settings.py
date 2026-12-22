# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What one multi-branch run is given: the InferenceX or AgentX workload, the wall-clock and GPU-hour budgets and the
hard limits."""

from __future__ import annotations

import os
import shlex
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from hyperloom.common.agentx_early_stop import EarlyStopMode, early_stop_mode
from hyperloom.common.benchmark_config import CLIENT_COMMAND_ENV
from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.common.workload_defaults import DEFAULT_EP
from hyperloom.frameworks.framework_paths import framework_root_env_names
from hyperloom.frameworks.framework_registry import profile_has_op_shares, serves_model_package
from hyperloom.measure.declared_hardware import DeclaredHardware
from hyperloom_common.fs_utils import lies_within
from hyperloom.contracts.toolbox import WorkloadKind
from hyperloom.common.agentx_objective import AgentXObjective
from hyperloom.common.model_paths import model_name
from hyperloom.rulegate.power import PowerBudget
from hyperloom.session.reference import ReferenceSource
from inference_suite.contracts import AGENTX_DEFAULT_DURATION_SEC

#: FINAL's sweep concs as multiples of an InferenceX workload's conc; the primary operating point is not one of them.
SWEEP_FACTORS = (0.5, 2.0)
#: How long the dossier pass that maps two or more component agents' directions may run, unless the run says otherwise.
#: A component agent starts its first iteration only with an hour and its 3 min margin left (its estimate with none
#: measured), and ends the pass as soon as the map is set.
DOSSIER_MINUTES = 90.0
#: The least time each component agent's share branch must have to its cutoff for the shares to open, unless the run
#: says otherwise: with less, that first iteration never starts. An agent may measure the root's GSM8K before it, a few
#: minutes on a small model and up to 30 on a large one, so a share given just this may still run nothing.
SHARE_MINUTES = 63.0
#: The first port of the blocks the component agents' servers take, unless the run names another. Sessions that share
#: a machine each name their own, since every agent serves on the host's network.
AGENT_PORT = 31100
#: The axis an AgentX session is graded on unless the run names another.
DEFAULT_AGENTX_OBJECTIVE = AgentXObjective.P50_INTERACTIVITY
#: The longest boot budget a run may give its tests' servers: six hours, past any checkpoint load a test would wait for.
#: The round raises the serving framework's own ready timeout above the budget (``inference_suite.compose``), so the
#: whole range buys the boot time it promises.
MAX_BOOT_BUDGET_SEC = 6 * 3600
#: The conc sweep's tests in flight by default: a concurrency's baseline and optimized point side by side.
DEFAULT_CONC_SWEEP_PARALLEL = 2


def sweep_concs(conc: int) -> tuple[int, ...]:
    """The concs FINAL sweeps around ``conc``, ascending, ``conc`` itself left to the reproduction."""

    return tuple(sorted({max(round(conc * factor), 1) for factor in SWEEP_FACTORS} - {conc}))


@dataclass(frozen=True)
class InferenceXShape:
    """The requests an InferenceX workload sends: random prompts of ``isl`` tokens answered to ``osl``, or, when
    ``dataset`` names one, the prompts of that ``DATASET_PATH`` file, as given when the session started, answered to at
    most ``osl``. ``max_model_len`` is the context its servers are given and its accuracy evaluation runs in, settled
    when the session started (:func:`~hyperloom.launch.context_length.resolve_run_max_model_len`); ``None`` in a
    manifest an earlier build wrote, whose servers took the benchmark configuration's. ``client_command`` is the
    ``HYPERLOOM_CLIENT_COMMAND`` line, as given when the session started, that measures every fixed round in place of
    InferenceX's client and scores it in place of lm-eval; ``""`` for none."""

    isl: int
    osl: int
    dataset: str = ""
    max_model_len: int | None = None
    client_command: str = ""

    def host_reads(self) -> dict[str, str]:
        """What the client command reads on this host besides the system roots and the model, each path by what names
        it: the program's directory, as named and as the program resolves, the interpreter its ``#!`` line names (and
        the program ``env`` runs) with its directory and, where it is a virtual or conda environment's root, the prefix
        above, whose ``pyvenv.cfg`` and ``lib`` it reads (:func:`_interpreter_dirs`), and each absolute path an
        argument names, an ``--option=value``'s value and an element of a path list too; none without a command."""

        if not self.client_command:
            return {}
        program, *args = shlex.split(self.client_command)
        paths = [os.path.dirname(program), os.path.dirname(os.path.realpath(program))]
        paths.extend(tree for interpreter in _interpreter(program) for tree in _interpreter_dirs(interpreter))
        paths.extend(_argument_paths(args))
        return {os.path.normpath(path): CLIENT_COMMAND_ENV for path in paths}


def _argument_paths(args: list[str]) -> list[str]:
    """Each absolute path ``args`` name: an argument, an ``--option=value``'s value, an element of a path list."""

    return [element for arg in args for element in arg.split("=", 1)[-1].split(os.pathsep) if os.path.isabs(element)]


#: The options of ``env`` that take the next word as their value; ``-S``'s string is split into the words that follow.
_ENV_VALUED_OPTIONS = frozenset({"-u", "--unset", "-C", "--chdir"})


def _interpreter(program: str) -> tuple[str, ...]:
    """The absolute interpreter ``program``'s ``#!`` line names, and for ``env`` (``#!/usr/bin/env python3``) the
    program it runs too, found on ``PATH`` past its options and ``NAME=value`` assignments; none for a binary or a
    file this host cannot read."""

    try:
        with open(program, "rb") as handle:
            line = handle.readline(256)
    except OSError:
        return ()
    words = line[2:].decode(errors="replace").split() if line.startswith(b"#!") else []
    if not words or not os.path.isabs(words[0]):
        return ()
    if os.path.basename(words[0]) != "env":
        return (words[0],)
    target = _env_program(words[1:])
    found = None if target is None else target if os.path.isabs(target) else shutil.which(target)
    return (words[0], found) if found else (words[0],)


def _env_program(words: list[str]) -> str | None:
    """The program ``env`` runs given ``words``: the first that is no option, an option's value or an assignment."""

    rest = iter(words)
    for word in rest:
        if word in _ENV_VALUED_OPTIONS:
            next(rest, None)
        elif not word.startswith("-") and "=" not in word:
            return word
    return None


def _interpreter_dirs(interpreter: str) -> list[str]:
    """What running ``interpreter`` needs (:func:`~hyperloom.common.isolation.confinement.program_dirs`), the prefix
    above its directory only where that is a virtual or conda environment's root (``pyvenv.cfg``, ``conda-meta``),
    whose ``lib`` it reads: any other prefix is a guess that may hold the session itself."""

    from hyperloom.common.isolation.confinement import program_dirs

    prefixes = {Path(alias).parent.parent for alias in (os.path.normpath(interpreter), os.path.realpath(interpreter))}
    return [
        str(tree)
        for tree in program_dirs(interpreter)
        if tree not in prefixes or (tree / "pyvenv.cfg").is_file() or (tree / "conda-meta").is_dir()
    ]


@dataclass(frozen=True)
class OperatorScript:
    """The operator's own script a ``custom`` scriptable workload runs: ``framework_path`` is the checkout it runs
    from, ``scripts_dir`` the directory its entrypoint is found in
    (:func:`~hyperloom.frameworks.framework_paths.benchmark_script_in`), and ``extra_env`` the pins, by name,
    every test's script is given (``--extra-env``)."""

    framework_path: str
    scripts_dir: str
    extra_env: tuple[tuple[str, str], ...] = ()

    def host_reads(self) -> dict[str, str]:
        """What the script reads on this host besides the model, each path by what names it: the scripts directory, and
        each absolute path a pin names, an element of a path list too, outside ``framework_path`` by its name and by
        the path it resolves to (a test reads one inside on its copy of the checkout)."""

        reads = {self.scripts_dir: "--benchmark-scripts-dir"}
        for name, value in self.extra_env:
            for element in value.split(os.pathsep):
                if os.path.isabs(element) and not lies_within(element, self.framework_path):
                    reads.setdefault(os.path.normpath(element), f"--extra-env {name}")
        return reads


@dataclass(frozen=True)
class ScriptableShape:
    """What a scriptable workload's script is asked for beside the model directory: for the script a framework ships
    (xDiT's), ``model_name``, the name the framework's own registry knows the model by (``XDIT_MODEL_NAME``); for the
    operator's own, ``operator``; and ``latency_budget_ms``, the ceiling ``--max-latency-ms`` puts on the mean end-to-end
    latency of every test it is judged on, 0 for none."""

    model_name: str = ""
    latency_budget_ms: float = 0.0
    operator: OperatorScript | None = None


@dataclass(frozen=True)
class Workload:
    """The fixed workload, spelled as the ``run`` command line spells it. ``inferencex`` is the request shape of an
    InferenceX workload and ``None`` for an AgentX trace replay, whose shape the trace fixes; ``conc`` is the primary operating point of either. ``ep`` is the
    expert-parallel size either is served at. ``scriptable`` is what a scriptable workload's script is asked for.
    ``agentx_duration_sec`` is an AgentX workload's trace window, ``None`` for the measuring harness's default.
    ``agentx_objective`` is the axis an AgentX workload is graded on; an InferenceX one is graded on output throughput.
    ``boot_budget_sec`` is at least how long the server of a test may take to be ready, which may also lengthen how
    long an attempt of the test may run (:func:`~hyperloom.session.local_peers.attempt_timeout_sec`); it
    never shortens either; ``None`` for the defaults of both. ``declared`` is what the operator says the session's cards
    run at, their power settings and compute-partition mode: every test's runner holds its cards to it, and nothing sets
    any of it but a command given ``--apply-gpu-power-settings``, which sets the power cap and the performance level.
    ``power_budget`` is the ceilings on what a test's serving cards may draw: the rule gate commits no
    candidate whose test breaks it, and a scriptable workload takes none.

    ``gpu_type`` is named, not detected: the toolbox writes it into every measurement spec, built before PRELUDE runs.
    """

    model: str
    framework: str
    tp: int
    conc: int
    precision: str
    gpu_type: str
    inferencex: InferenceXShape | None
    ep: int = DEFAULT_EP
    agentx_duration_sec: int | None = None
    agentx_objective: AgentXObjective = DEFAULT_AGENTX_OBJECTIVE
    boot_budget_sec: int | None = None
    scriptable: ScriptableShape | None = None
    declared: DeclaredHardware = DeclaredHardware()
    power_budget: PowerBudget = PowerBudget()

    def __post_init__(self) -> None:
        if self.inferencex is not None and self.scriptable is not None:
            raise ValueError("a workload is an InferenceX one or a scriptable one, not both")
        if self.scriptable is not None and self.power_budget:
            raise ValueError("a scriptable workload takes no power budget: its power is recorded over its whole script")

    @property
    def operator(self) -> OperatorScript | None:
        """The operator's own script the workload runs; ``None`` for the script a framework ships and for a server."""
        return None if self.scriptable is None else self.scriptable.operator

    @property
    def uses_user_tree(self) -> bool:
        """Whether this session takes its editable source from a local checkout or model package."""
        return self.operator is not None or serves_model_package(self.framework)

    @property
    def pinned_envs(self) -> frozenset[str]:
        """What the renderer pins in every point of a workload of the operator's own script: its ``--extra-env`` pins,
        and its checkout under every name a resolver reads it by; nothing for any other workload."""

        if self.operator is None:
            return frozenset()
        pins = (name for name, _ in self.operator.extra_env)
        return frozenset({*pins, *framework_root_env_names(self.framework)})

    @property
    def model_basename(self) -> str:
        return model_name(self.model)

    @property
    def kind(self) -> WorkloadKind:
        if self.scriptable is not None:
            return WorkloadKind.SCRIPTABLE
        return WorkloadKind.AGENTX if self.inferencex is None else WorkloadKind.INFERENCEX

    @property
    def agentx(self) -> bool:
        return self.kind is WorkloadKind.AGENTX

    @property
    def trace_window_sec(self) -> int:
        """The trace window each test of an AgentX workload replays: its own, else the measuring harness's default."""

        return self.agentx_duration_sec or AGENTX_DEFAULT_DURATION_SEC

    @property
    def benchmark_mode(self) -> str:
        """The benchmark mode the session records the workload under: ``agentx``, or ``synthetic`` for an InferenceX
        or a scriptable workload."""

        return "agentx" if self.agentx else "synthetic"

    @property
    def latency_budget_ms(self) -> float:
        """The ceiling ``--max-latency-ms`` puts on a scriptable workload's mean end-to-end latency, 0 for none."""

        return self.scriptable.latency_budget_ms if self.scriptable is not None else 0.0

    @property
    def metric(self) -> str:
        """The metric the session's values are read in: the frontier policy, final selection and the final recipe's
        metric. AgentX is graded on its objective's metric, the key its rule gate's baseline is written under."""

        return self.agentx_objective.metric if self.agentx else GRADED_OUTPUT

    @property
    def in_words(self) -> str:
        """The workload in words, as the specialists' role prompt names it."""

        shape = self.inferencex
        requests = (
            f"AgentX trace replay graded on {self.agentx_objective.title} ({self.metric})"
            if shape is None
            else f"ISL {shape.isl}, OSL {shape.osl}"
        )
        if self.operator is not None:
            requests = f"the operator's own server-less script graded on its reported throughput ({self.metric})"
        elif self.scriptable is not None:
            requests = f"a server-less script graded on images per second ({self.metric}) and image quality"
        return (
            f"{self.model_basename} on {self.framework}, {self.precision}, TP {self.tp}, "
            f"{requests}, concurrency {self.conc}, {self.gpu_type}"
        )

    @property
    def scheduler_profiles(self) -> bool:
        """Whether the scheduler profiles the root and the integration heads itself. It steers by the op shares an
        analysed profile leaves; a framework whose profile leaves none is profiled only when a specialist asks."""

        return profile_has_op_shares(self.framework)

    @property
    def profiles_moved_head_on_merge(self) -> bool:
        """Whether the integration head a large merge moved is profiled at once, or only once a branch opens on it.
        An AgentX profile replays the trace window, as long as a test, on one of the integration branch's slots, where
        it would hold up the merge tests offered on the moved head."""

        return not self.agentx

    @property
    def integration_k(self) -> int:
        """The K the integration branch opens at: 2 for InferenceX, whose merge tests and profiles are short; 1 for
        AgentX, whose merge test holds one of a few large slots for its whole trace window."""

        return 1 if self.agentx else 2

    @property
    def bundles_merges(self) -> bool:
        """Whether a merge round tests the commits it is offered together, in one merge test, before it tests them one
        by one. An AgentX merge test holds one of a few large slots for its whole trace window, so one test per commit
        is the integration branch's bottleneck; an InferenceX one is short, and attributes its gain to one commit."""

        return self.agentx

    @property
    def final_sweep_concs(self) -> tuple[int, ...]:
        """The concs FINAL sweeps a candidate at beside ``conc``, which its reproduction measures: the sweep around
        ``conc`` for InferenceX, none for AgentX, which defines no other operating point, nor for a workload its client
        command measures, which is graded at ``conc`` alone."""

        measured = self.kind is WorkloadKind.INFERENCEX and not self.measured_by_client
        return sweep_concs(self.conc) if measured else ()

    @property
    def measured_by_client(self) -> bool:
        """Whether the operator's client command measures the workload, with its own benchmark and eval."""

        return self.inferencex is not None and bool(self.inferencex.client_command)


class BranchKind(str, Enum):
    """Whether a branch is a specialist's or the integration branch, which the integrator owns."""

    SPECIALIST = "specialist"
    INTEGRATION = "integration"


@dataclass(frozen=True)
class RosterCaps:
    """The hard limits the judge's decisions are cut to. ``max_k_per_branch`` bounds the K of a specialist's branch;
    the integration branch is the scheduler's own lane for merge tests and the head's profiles, which only
    ``max_parallel_tests`` bounds."""

    max_branches: int
    max_k_per_branch: int
    max_parallel_tests: int

    def __post_init__(self) -> None:
        for name in ("max_branches", "max_k_per_branch", "max_parallel_tests"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")

    def clamp_k(self, k: int, kind: BranchKind) -> int:
        """``k`` cut to ``[1, ceiling]`` for a branch of ``kind``; a branch is brought to no tests by stopping it."""

        ceiling = self.max_parallel_tests if kind is BranchKind.INTEGRATION else self.max_k_per_branch
        return min(max(k, 1), ceiling)


@dataclass(frozen=True)
class RunSettings:
    """``max_hours`` is the whole session's wall-clock budget, PRELUDE included, ``max_gpu_hours`` the GPU hours
    the session may use, tests' GPU time plus card time any lease holds, and ``max_llm_usd`` the dollars the session's
    recorded LLM calls, the specialists' and the judge's and patch resolver's, may cost; 0 means no limit for any of
    them. ``user_directions`` are the directions the user
    wrote, each opening one branch where EXPLORE starts, ahead of the opening batch, within the branch cap; ``agents``
    the third-party agents the user named, each opening one autonomous branch the same way, and ``agent_directions``
    the directions map whose disjoint shares the component agents among them work, one share each (``""`` for none; see
    :mod:`~hyperloom.scheduling.agent_plans`), ``agent_pack`` the pack those component agents run (``""``
    for the adapter's default), ``agent_launch`` the file of the launch their recipe's adds
    to (``""`` for the session's frozen base), ``agent_dossier_minutes`` how long the dossier pass that maps
    two or more component agents' directions may run when no map is given (0: none, the map is generated from the root's
    shares; :mod:`~hyperloom.specialist.dossier_pass`), ``agent_share_minutes`` the least time to its
    cutoff a component agent's branch must have to open, a share branch of a split map included, and the least an agent branch whose lease is refused
    for want of cards must still have to run to keep waiting for them (0: they always open, and wait while any time is
    left), and ``agent_port`` the first port of the blocks
    their servers take, one block per agent branch, a mapping branch's included, and one for a pass before EXPLORE. ``stop_after_map`` ends the session
    once the component agents' directions are mapped, those of a single one too, before EXPLORE, and leaves the map and
    its dossier for a person to review; the run after the review is given that map as ``agent_directions`` and that
    dossier as ``agent_dossier``, which every agent branch gets in place of a dossier pass's (``""`` for none).
    ``review_gate`` has the component agents wait, once their map is made, until a person approves or rejects it
    (:mod:`.review`): the mapping branch waits in EXPLORE while the others go on, a given map pauses the session before
    EXPLORE. It tells each of them the host reviewed; off, nothing waits and each is started with its own gate off.
    ``references`` are the
    directories of reference material the run copies in before its first phase, each with the commit it was taken at.
    ``reference_script`` is the operator's launch file the session freezes as its base (``""`` to resolve it from the
    recipe sources; :mod:`~hyperloom.session.base`).
    ``dev_leases`` is how many dev sandboxes the session lends its specialists at once; 0 lends none.
    ``inferencex_commit`` is the commit a fresh session's base launch reads
    InferenceX at (``""`` for the head of its ``main``). ``agentx_early_stop`` is how the AgentX checkpoint treats an
    explore that trails its parent (``toolbox.agentx_checkpoint``): recorded only by default; the manifest keeps it,
    so a resumed session judges as it began. ``conc_sweep`` runs the concurrency sweep of the closed session after CLOSE
    (:class:`~hyperloom.scheduling.final.ConcSweep`); ``conc_sweep_concs`` are the operator's points, in
    place of the base's InferenceX arm's; ``conc_sweep_parallel`` is how many of the sweep's tests run at once, within
    ``caps.max_parallel_tests``. ``pin_server_args`` names the server flags every test holds at the value the base
    launch gives them, or unset when it sets none (:mod:`~hyperloom.session.base`); the
    manifest keeps them, so a resumed session holds the same.
    ``source_changes`` off has its toolbox refuse every test whose recipe holds a patch or a kernel artifact.
    ``map_rounds`` is how many map rounds the session's component agents get, at least one: with one a session
    maps once, and a further round maps again from the integration head when the round before has ended."""

    workload: Workload
    max_hours: float
    max_gpu_hours: float
    max_llm_usd: float
    caps: RosterCaps
    user_directions: tuple[str, ...] = ()
    agents: tuple[str, ...] = ()
    references: tuple[ReferenceSource, ...] = ()
    reference_script: str = ""
    dev_leases: int = 0
    agent_directions: str = ""
    agent_pack: str = ""
    agent_launch: str = ""
    agent_dossier_minutes: float = DOSSIER_MINUTES
    agent_share_minutes: float = SHARE_MINUTES
    agent_port: int = AGENT_PORT
    stop_after_map: bool = False
    agent_dossier: str = ""
    review_gate: bool = True
    inferencex_commit: str = ""
    agentx_early_stop: EarlyStopMode = EarlyStopMode.SHADOW
    conc_sweep: bool = False
    conc_sweep_concs: tuple[int, ...] = ()
    conc_sweep_parallel: int = DEFAULT_CONC_SWEEP_PARALLEL
    pin_server_args: tuple[str, ...] = ()
    source_changes: bool = True
    map_rounds: int = 1


def session_early_stop(environ: Mapping[str, str]) -> EarlyStopMode:
    """How a new session holds its explores to the AgentX checkpoint: the mode ``environ`` names, shadow when it names
    none; a resumed session keeps the mode its manifest recorded."""
    return early_stop_mode(environ, EarlyStopMode.SHADOW)


__all__ = [
    "AGENT_PORT",
    "DEFAULT_AGENTX_OBJECTIVE",
    "DEFAULT_CONC_SWEEP_PARALLEL",
    "DOSSIER_MINUTES",
    "MAX_BOOT_BUDGET_SEC",
    "SHARE_MINUTES",
    "SWEEP_FACTORS",
    "BranchKind",
    "InferenceXShape",
    "OperatorScript",
    "RosterCaps",
    "RunSettings",
    "ScriptableShape",
    "Workload",
    "sweep_concs",
    "session_early_stop",
]
