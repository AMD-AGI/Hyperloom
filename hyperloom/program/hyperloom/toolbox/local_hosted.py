# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The real toolbox with the local-sandbox executor: one call builds it, on one machine.

Every test runs in a fresh local sandbox started from the shipped runner (``hyperloom.measure.local_templates``), is
measured on cards leased from the card pool, and is accepted only as a signed bundle that verified against the key of
that sandbox. At most ``8 / TP`` tests run at once on one node.

The shared compiled-code cache is in ``LocalOptions.jit_store``, else in the directory the
``HYPERLOOM_JIT_STORE`` environment variable of the host process names, else in :data:`DEFAULT_JIT_STORE` and this
account's uid below this host's temporary directory (``TMPDIR`` honoured), not beside the session root: that lies on the
session's shared storage, where a CK module build crawls. Tests read the directory's verified snapshots before their
server starts, and what an accepted test compiled is published to it by this host. The runners load what it holds as
compiled code, so a link there, a directory that is not this account's own or that its group or others can write, and
one that cannot be made or checked are not used: the session then runs without the cache, as
:func:`~.jit_store.session_jit_store` says (:data:`~.jit_store.REFUSED_LOCAL`).

A test's server runs a branch's patches, so where bubblewrap can sandbox it, every sandbox runs confined
(:mod:`hyperloom.sandbox.confined`): it writes its own tree and reads its toolchain, its own signing key and what
:func:`runner_plan` names (the model, the Hugging Face hub cache, the trees its template's variables name and what an
operator's own script reads), never the session's other files, another sandbox's key, the app's credentials or its
processes. Where bubblewrap cannot, tests run as before, said once at WARNING. A model whose entry links into a
credential location (``~/.ssh``, ``~/.claude``, a login file) runs each test as before, said at WARNING: no mask would
hide what that bind shows.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from hyperloom.common import hf_cache
from hyperloom_common.env import env_bool
from hyperloom_common.fs_utils import VENV_MARKER, lies_within, local_path, path_aliases
from hyperloom.common.isolation.confinement import credential_paths, passwd_home
from hyperloom.common.outside_facts import ROCR_VISIBLE_DEVICES_ENV
from hyperloom.common.outside_facts.rule_pack import PACK_ENV, rule_pack_identity
from hyperloom.measure.archive import DirResultArchive
from hyperloom.measure.hosted import FILES_ROOT, HostedConfig, HostedMeasurementBackend
from hyperloom.measure.hosted_log import STATE_FINISHED
from hyperloom.measure.hosted_spec import SpecContext
from hyperloom.measure.live_log import last_output_below
from hyperloom.measure.framework.base import (
    SESSION_SNAPSHOT_DIR,
    SNAPSHOT_ENV,
    FrameworkBaseError,
    framework_envs,
    load_snapshot,
)
from hyperloom.measure.jit.native.config import BUILD_STORE_ENV, BUILD_TRUST_ENV
from hyperloom.measure.local_templates import (
    host_hf_env,
    host_prefetch_env,
    launch_env,
    local_runner_template,
)
from hyperloom.measure.runner.cache_layout import CACHE_ENV as RUNNER_CACHE_ENV
from hyperloom.measure.runner.cache_layout import DEFAULT_CACHE_DIR as DEFAULT_RUNNER_CACHE
from hyperloom.measure.pins import ActiveImage
from hyperloom.measure.rule_pack_stage import rule_pack_envs
from hyperloom.measure.runner.jit import JIT_CACHE_ENV
from hyperloom.measure.user_tree import USER_TREE_ENV
from hyperloom.rounds.suite.rounds import SERVER_CPUS_ENV
from hyperloom.sandbox.card_occupancy import (
    CARD_GUARD_ENV,
    CardGuard,
    CardReading,
    card_guard,
    read_listed,
    read_settled_holders,
)
from hyperloom.sandbox.gated_pool import GatedPool
from hyperloom.sandbox.gpu_pool import GpuPool
from hyperloom.sandbox.local import CARD_RELEASE_WAIT_SEC, LocalSandboxProvider, ProcessUsers, RunnerPlan
from hyperloom.sandbox.node import node_name
from hyperloom.sandbox.rooted import open_rooted
from hyperloom.sandbox.socket import SandboxDenied, SandboxProvider
from hyperloom.sandbox.templates import LocalTemplate
from hyperloom.blackboard import LocalBlackboard
from hyperloom.contracts.blackboard.interfaces import BlackboardError
from hyperloom.contracts.blackboard.vocab import LeaseKind
from hyperloom.contracts.lifecycle import HOME
from hyperloom.contracts.toolbox import BranchLease, LeaseCharge, MeasurementCapacity
from hyperloom.toolbox.attempts import DEFAULT_MAX_INFRA_RETRIES, INFRA_BACKOFF_SECONDS
from hyperloom.toolbox.branch_leases import BranchLeases, CardDrain
from hyperloom.toolbox.hosted_executor import DEFAULT_TEST_TIMEOUT_SEC, HostedExecutor
from hyperloom.toolbox.jit_store import (
    JIT_STORE_ENV,
    named_jit_store,
    session_jit_store,
)
from hyperloom.toolbox.lease_ledger import LeaseLedger
from hyperloom.toolbox.merge_smoke import merge_smoke_from
from hyperloom.toolbox.node_cards import NodeCards
from hyperloom.toolbox.node_leases import NodeLeases
from hyperloom.toolbox.pending_builds import BuildDriver
from hyperloom.toolbox.queue import QueuePolicy
from hyperloom.toolbox.resume_guard import MeasuredOn
from hyperloom.toolbox.native_builds import (
    BUILD_DEP_PREFIX_ENV,
    NativeBuilds,
    base_bins_env,
    native_builds,
    with_native_plan,
)
from hyperloom.toolbox.submission_log import SubmissionLog
from hyperloom.toolbox.tools.knob_tune import KNOB_TUNE_TOOL, knob_tune_tool
from hyperloom.toolbox.tools.base import AsyncTool, ToolJobs
from hyperloom.toolbox.tools.trace import trace_tool
from hyperloom.toolbox.toolbox import RealToolbox, ToolboxStores, ToolboxTuning
from hyperloom.toolbox.acceptance import AcceptanceSetup

__all__ = [
    "DEFAULT_JIT_STORE",
    "HOST_TOOL_REPO_ENVS",
    "JIT_STORE_ENV",
    "LocalHostedToolbox",
    "LocalOptions",
    "LocalSession",
    "MAX_CARDS_PER_NODE",
    "OperatorReadRefused",
    "SHARE_CARDS_ENV",
    "build_local_toolbox",
    "hide_checkout",
    "host_tool_repos",
    "hub_cache",
    "runner_cache_dir",
    "runner_plan",
    "session_tools",
]

#: One node serves at most eight cards, so at most ``8 / TP`` tests run at once.
MAX_CARDS_PER_NODE = 8
#: Whether a local TP=1 session may lend its only card while no measurement needs it.
SHARE_CARDS_ENV = "HYPERLOOM_SHARE_MEASUREMENT_CARDS"
#: The shared compiled-code cache below this host's temporary directory when neither the options nor the environment
#: name one, followed by ``-<uid>``: each account on the host keeps its own.
DEFAULT_JIT_STORE = "hyperloom-jit-store"
#: The variables that name where a runner clones the tools its tests run (InferenceX) from. A local runner starts from an
#: emptied environment, so :func:`host_tool_repos` carries them from this host's.
HOST_TOOL_REPO_ENVS: Final = ("INFERENCEX_REPO",)
#: The runner template's variables naming what a confined runner reads: the framework snapshot, the staged rule pack,
#: the compiled-code store, the runner cache (the suite staging), the native build store and its trust
#: file, a local InferenceX repository, and the session's snapshot of the operator's checkout, which each test copies
#: (never the checkout itself).
RUNNER_READS: Final = (
    SNAPSHOT_ENV,
    USER_TREE_ENV,
    PACK_ENV,
    JIT_CACHE_ENV,
    RUNNER_CACHE_ENV,
    BUILD_STORE_ENV,
    BUILD_TRUST_ENV,
    *HOST_TOOL_REPO_ENVS,
)
#: A Hugging Face hub repository's directory starts so; its snapshots' files, nested ones too, link into its ``blobs``.
_HUB_REPOS = ("models--", "datasets--", "spaces--")
_BLOBS = "blobs"
#: What lies at the top of a conda environment.
_CONDA_MARKER = "conda-meta"
_SANDBOXES = "sandboxes"
_BRANCH_SANDBOXES = "branch-sandboxes"
#: Where a session's verified bundles, submit log and tool results are, below its directory.
_ARCHIVE, _SUBMISSIONS, _TOOL_RESULTS = "archive", "toolbox/submissions.jsonl", "tool-results"
#: Where the base builds of the frameworks built from a pinned checkout are laid for the tests to run.
_BASE_BUILDS = "base-builds"
_KNOB_TUNE = "knob-tune"
_RULE_PACK = "rule-pack"
_POLL_INTERVAL_SEC = 2.0
LEAKED_CARDS_REASON = "sandbox processes not provably gone"
FREED_CARDS_REASON = "nothing of the sandbox that held them runs any more"
#: A local sandbox's root, below its directory: a running test's files are below it at ``FILES_ROOT``.
_ROOT = "fs"
logger = logging.getLogger(__name__)


class LocalHostedToolbox(RealToolbox):
    """A :class:`RealToolbox` that also owns its hosted backend and local sandbox provider; ``close`` releases them.

    Its measurement cards are what its ``leases`` leave, attached by :meth:`attach_leases` before it starts: it leases
    cards from its provider's pool, hands branches a :class:`~hyperloom.contracts.toolbox.BranchLease`, reports the
    cards tests can still run on and starts the tests that cards given back let run. The start ends the leases an
    earlier toolbox left open in the blackboard, and the close those this one still holds
    (:class:`~hyperloom.toolbox.lease_ledger.LeaseLedger`).

    ``sandboxes`` is the provider's directory, where a running test's live files are read for :meth:`progress`. The
    cards tests can run on are the provider's pool less the cards kept out of it (``provider.quarantined``) and the
    leases. Those the provider no longer counts on (``lost_cards``) are recorded as lost, and one an earlier process
    recorded stays lost.
    """

    backend: HostedMeasurementBackend
    provider: LocalSandboxProvider
    leases: BranchLeases
    sandboxes: Path
    #: The leases on the cards of the session's other nodes, with the account of those cards; ``None`` on one node.
    node_leases: NodeLeases | None = None
    _reported_cards: frozenset[int] = frozenset()
    _loop: asyncio.AbstractEventLoop | None = None
    _ledger: LeaseLedger | None = None

    async def measurement_capacity(self) -> MeasurementCapacity:
        """The cards the leases count, with the cards leased to branch sandboxes in ``leased_cards``."""

        return self.leases.capacity()

    async def lease_branch_sandbox(
        self,
        branch_id: str,
        cards: int,
        *,
        wait_sec: float | None = None,
        charge: LeaseCharge | None = None,
        lifetime_sec: float | None = None,
    ) -> BranchLease:
        """Take ``cards`` cards for ``branch_id``'s agent, waiting for running tests to give them back; they stay until
        released, whatever ``lifetime_sec`` says."""

        charge = charge or LeaseCharge(LeaseKind.DEV, branch_id)
        return await self.leases.lease(branch_id, cards, charge=charge, wait_sec=wait_sec)

    def attach_leases(self, leases: BranchLeases) -> None:
        """Take ``leases`` as the leases on the toolbox's cards: the tests the cards they give back let run start, and
        the blackboard records their grants and returns."""

        self.leases = leases
        leases.on_release = self._pump_soon
        leases.ledger = self._lease_ledger()

    def _lease_ledger(self) -> LeaseLedger:
        if self._ledger is None:
            self._ledger = LeaseLedger(self._lease_sink, self._clock)
        return self._ledger

    def _pump_soon(self) -> None:
        """Start what the cards just given back let run, on the toolbox's loop; safe from any thread, and nothing before
        :meth:`start` or after the loop ended."""

        if self._loop is not None:
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._pump)

    def _parallel_limit(self) -> int:
        return self.leases.tests_at_once()

    def lease_shares(self) -> bool:
        return self.leases.shares()

    def measurements_idle(self) -> bool:
        """Read only on the pump's loop. A submit may be publishing an accepted test before it appears in the queue."""
        return (
            asyncio.get_running_loop() is self._loop
            and not self._closed
            and not self._lock.locked()
            and not self._queue.items()
        )

    def attach_nodes(self, nodes: Mapping[str, Sequence[int]], cards_per_agent: int) -> NodeCards:
        """Take ``nodes``, the cards of the session's other nodes by name, as cards an agent's branch may be leased:
        the account that says where the next agent's branch can start, which is returned, and the leases on those
        cards, recorded in the blackboard as this toolbox's own are. Every test stays on this machine's cards."""

        account = NodeCards(nodes, cards_per_agent, self.leases.can_lease)
        leases = NodeLeases(
            account, self.trace_root / _BRANCH_SANDBOXES, lambda: self.leases.capacity().measurement_cards
        )
        leases.ledger = self._lease_ledger()
        self.node_leases = leases
        return account

    async def lease_placed_sandbox(
        self, branch_id: str, node: str, cards: int, *, charge: LeaseCharge, lifetime_sec: float | None = None
    ) -> BranchLease:
        """Take ``cards`` cards for the agent of ``branch_id``, which the scheduler placed on ``node``: of this
        machine's pool for the home node, as :meth:`lease_branch_sandbox` takes them, or of another node of the
        session, which leaves the cards tests run on as they were."""

        if node != HOME and self.node_leases is not None:
            return await self.node_leases.lease(branch_id, node, cards, charge=charge)
        lease = await super().lease_placed_sandbox(branch_id, node, cards, charge=charge, lifetime_sec=lifetime_sec)
        if self.node_leases is not None:
            self.node_leases.account.taken_at_home(branch_id)
        return lease

    async def release_branch_sandbox(self, lease_id: str) -> None:
        if self.node_leases is None or not self.node_leases.release(lease_id):
            self.leases.release(lease_id)

    async def start(self) -> None:
        """Start, after taking back the leaks an earlier run of this host recorded in the blackboard and ending the
        leases an earlier toolbox left open there."""

        await self._restore_leaked_cards()
        self._loop = asyncio.get_running_loop()
        ledger = self._lease_ledger()
        ledger.bind(self._loop)
        await ledger.recover()
        await super().start()

    async def _restore_leaked_cards(self) -> None:
        """A card an earlier process lost for good stays lost: its old holder may still run.

        The blackboard holds those cards as events of this node with ``gpu_ids``. The provider is fresh and owns every
        card, so they are leased once here (the pool has no call to take out one card) and never released, exactly as
        a leak in this process; the others go straight back.
        """

        node = self.provider.hostname
        recorded = {gpu for event in await self._quarantine.cards() if event.node == node for gpu in event.gpu_ids}
        pool = self.provider.pool
        lost = frozenset(recorded & set(pool.free_cards()))
        if not lost:
            return
        leased = GpuPool.acquire(pool, len(pool.free_cards()), 0.0)  # the pool's own: a leak is kept whoever holds it
        pool.release([card for card in leased if card not in lost])
        self.provider.quarantined.update(lost)
        self._reported_cards |= lost

    async def _housekeeping(self) -> None:
        """Take back the cards the provider freed, then tell the blackboard about cards it lost since last time: one
        event for all the new ones.

        The provider only says which cards those are; this asks after each settled test, on every tick and at the close,
        so the sandbox layer knows nothing of the blackboard. A refused write is retried at the next poll.
        """

        await self._take_back_freed_cards()
        new = self.provider.lost_cards() - self._reported_cards
        if not new:
            return
        try:
            await self._quarantine.add_cards(self.provider.hostname, new, LEAKED_CARDS_REASON)
        except (BlackboardError, OSError):  # the blackboard refused or was not reached: the next poll retries
            logger.warning("could not record leaked cards in the blackboard", exc_info=True)
            return
        self._reported_cards |= new

    async def _take_back_freed_cards(self) -> None:
        """Release the cards of ended sandboxes nothing of which runs any more
        (:meth:`~hyperloom.sandbox.local.LocalSandboxProvider.release_freed_cards`): they go back to the pool once the
        kernel's list shows them free, or after :data:`~hyperloom.sandbox.local.CARD_RELEASE_WAIT_SEC` at most. Lift their
        record in the blackboard and start the tests they let run.

        A refused lift is not retried: the blackboard keeps the cards recorded as lost, which is read back only by a
        restart into this session, and keeps them out of the pool there.
        """

        freed = frozenset(await asyncio.to_thread(self.provider.release_freed_cards))
        if not freed:
            return
        logger.info(
            "cards %s are released and go back to the pool once the kernel lists them free (up to %g s): %s",
            sorted(freed),
            CARD_RELEASE_WAIT_SEC,
            FREED_CARDS_REASON,
        )
        recorded = freed & self._reported_cards
        if recorded:
            try:
                await self._quarantine.return_cards(self.provider.hostname, recorded, FREED_CARDS_REASON)
            except (BlackboardError, OSError):  # refused or not reached: the cards stay recorded lost
                logger.warning(
                    "could not record in the blackboard that cards %s are back", sorted(recorded), exc_info=True
                )
            else:
                self._reported_cards -= recorded
        self._pump_soon()

    async def close(self) -> None:
        """Close as :class:`RealToolbox` does, then end in the blackboard every lease still out, before the backend gives
        the cards back."""

        await super().close()
        await self._lease_ledger().close()
        self.leases.close()
        if self.node_leases is not None:
            self.node_leases.close()
        await asyncio.to_thread(self.backend.close)
        await asyncio.to_thread(self.provider.close)
        await self._housekeeping()  # a sandbox that could not be reaped at shutdown has leaked its cards too

    async def _last_output(self, request_id: str) -> tuple[float, str] | None:
        """The newest live log in the sandbox the backend's journal names for the test's unfinished attempt."""

        return await asyncio.to_thread(self._live_log, request_id)

    def _live_log(self, request_id: str) -> tuple[float, str] | None:
        """The live log of the sandbox the backend's journal names for the test's unfinished attempt, reached from the
        sandbox's root by a walk no link its processes made leads out of (they write ``/out``). ``None`` when there is
        none or it cannot be read: the sandbox's processes change that tree as it is walked, and a test's progress is
        reported without a live line rather than not at all."""
        record = self.backend.journal.latest(request_id)
        if record is None or record.state == STATE_FINISHED or not record.sandbox_id:
            return None
        try:
            files = open_rooted(self.sandboxes / record.sandbox_id / _ROOT, FILES_ROOT, os.O_RDONLY | os.O_DIRECTORY)
        except (OSError, SandboxDenied):
            return None
        try:
            return last_output_below(files, time.time())
        except OSError:
            logger.debug("the live log of sandbox %s could not be read", record.sandbox_id, exc_info=True)
            return None
        finally:
            os.close(files)


def max_parallel_tests(cards: int, tp: int) -> int:
    """How many tests of ``tp`` cards run at once on ``cards`` cards: ``min(cards, 8) // tp``, at least one."""
    if tp < 1:
        raise ValueError("tp must be at least 1")
    if cards < tp:
        raise ValueError(f"{cards} cards cannot run a test of TP={tp}")
    return min(cards, MAX_CARDS_PER_NODE) // tp


@dataclass(frozen=True)
class LocalSession:
    """Where and on what the toolbox runs.

    ``session_dir`` is the session directory. Below it: ``sandboxes/`` (the sandboxes), ``archive/`` (verified
    bundles, unless an archive is given), ``hosted/`` (the backend's journal; a restart re-attaches from it),
    ``toolbox/submissions.jsonl`` (the submit log) and ``tests/<request_id>/attempt-<n>`` (landed output).
    ``run_id`` is the run's id, the first part of every sandbox's idempotency key. ``cards`` is the card pool, for
    example ``[6, 7]``; at most eight are used for concurrency. ``tp`` is the tensor-parallel size of every test, that
    is the cards of one runner sandbox. ``hostname`` is the node name the local provider reports; this machine's by
    default.
    """

    session_dir: Path
    run_id: str
    cards: Iterable[int]
    tp: int = 1
    hostname: str | None = None


@dataclass(frozen=True)
class LocalOptions:
    """What :func:`build_local_toolbox` may be told besides the session, the blackboard, acceptance and the spec.

    ``policy`` is the quota policy; its ``global_concurrency`` is lowered to ``8 // tp`` when higher.
    ``runner_envs`` add to the launch variables the runner template carries (for example ``INFERENCEX_REPO``) and win
    over the same name in the host's ``INFERENCEX_REPO``, which the template carries when set.
    ``archive`` is the result archive, a directory archive below ``session_dir`` when omitted. ``python`` is the interpreter the
    runner and the measurement run with. ``timeout_sec`` is the timeout of one attempt, ``boot_budget_sec`` how long, at
    least, its server may take to be ready (``TestCall.boot_budget_sec``; ``None`` for the default share of the timeout),
    ``max_infra_retries`` the
    infrastructure retries per test before it ends as ``measurement_failed``, ``infra_backoff_seconds`` the wait before
    each one after a failure that is not the node's (:class:`~.attempts.InfraBackoff`) and ``poll_interval_sec`` how
    often the backend polls a runner for its result. ``tools`` are the asynchronous tools ``start_analysis``
    may reach; ``None``
    is the local set: the digest of a profile test's trace (no model and no card) and ``knob_tune`` where the native builds
    pin a component with a kernel knob compiled for the session's GPU architecture and the pool can spare a card for it
    without leaving fewer than one test needs (it leases the card from the pool the branches' sandboxes lease from).
    ``framework_configs`` is the directory of aiter's tuned tables that every test reads private
    copies of, snapshotted below ``session_dir/framework`` as the toolbox is built: the image's when omitted, ``""`` for
    none (the tests then share the tables). ``jit_store`` is the directory of the shared compiled-code cache: the
    runners read it (``HYPERLOOM_JIT_CACHE`` in their template, which therefore wins over the same name in
    ``runner_envs``) and this host publishes into it; ``None`` takes ``HYPERLOOM_JIT_STORE`` of the host environment,
    and without either :data:`DEFAULT_JIT_STORE` and this account's uid below this host's temporary directory; a link
    there, one that is not this account's own or that its group or others can write, or one that cannot be made or
    checked, is not used: the session runs without the cache and refuses candidates that patch aiter's ``csrc`` or
    ``hsa`` (:func:`~.jit_store.session_jit_store`).
    ``card_guard`` is what is done about a process that holds a card of a test or of a lease: observed
    (kept and recorded) or enforced (the test refused and retried, the card not handed out); ``None`` takes
    ``HYPERLOOM_CARD_GUARD`` of the host environment, and without it the guard enforces. The runners get the same
    setting. ``card_holders`` says who holds some cards, which the pool asks before it hands a card out: the kernel's list
    of the machine unless a test of this module says otherwise; ``card_memory`` lists what the kernel has on some cards,
    which a released lease and an ended test's sandbox wait on before their cards go back
    (:func:`~hyperloom.sandbox.card_occupancy.read_listed` unless a test says otherwise). The runners read this host's
    runner cache (``HYPERLOOM_RUNNER_CACHE``, ``/runner-cache`` when unset; ``HYPERLOOM_RUNNER_CACHE`` in their
    template, which therefore wins over the same name in ``runner_envs``), the branches' sandboxes are not told.
    ``operator_reads`` is what a scriptable workload's operator script reads on this host besides the model, each
    path by what names it (:meth:`~hyperloom.session.settings.OperatorScript.host_reads`), to which
    :func:`build_local_toolbox` adds the directories the native builds read; a confined
    runner reads each that exists, as :func:`runner_plan` allows; ``None`` for none. ``operator_checkout`` is that
    script's checkout, which no confined test sees (each runs on its own copy); ``None`` for none. ``user_tree``
    is the session snapshot each test reads, of that checkout or of a served model package. An interruptible
    lease borrows the only card at TP=1 when no measurement needs it where ``HYPERLOOM_SHARE_MEASUREMENT_CARDS`` in
    the host environment says so; the default is off.
    """

    policy: QueuePolicy | None = None
    runner_envs: Mapping[str, str] | None = None
    archive: DirResultArchive | None = None
    python: str = sys.executable
    timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC
    boot_budget_sec: int | None = None
    max_infra_retries: int = DEFAULT_MAX_INFRA_RETRIES
    infra_backoff_seconds: tuple[float, ...] = INFRA_BACKOFF_SECONDS
    poll_interval_sec: float = _POLL_INTERVAL_SEC
    tools: Sequence[AsyncTool] | None = None
    framework_configs: str | None = None
    jit_store: Path | None = None
    card_guard: CardGuard | None = None
    card_holders: Callable[[Sequence[int]], CardReading] = read_settled_holders
    card_memory: Callable[[Sequence[int]], CardReading] = read_listed
    operator_reads: Mapping[str, str] | None = None
    operator_checkout: str | None = None
    user_tree: Path | None = None


def _attach_local_leases(toolbox: LocalHostedToolbox, leases: BranchLeases, session: LocalSession) -> None:
    """Only a single-card, TP=1 session can opt in to borrowing the idle measurement card."""
    if len(session.cards) == session.tp == 1:
        if env_bool(SHARE_CARDS_ENV):
            leases.idle_for_sharing = toolbox.measurements_idle
    toolbox.attach_leases(leases)


def card_guard_of(options: LocalOptions) -> CardGuard:
    """The guard ``options`` (or ``HYPERLOOM_CARD_GUARD``) names; enforcing when neither does.

    Raises:
        ValueError: When the environment names something that is not a guard.
    """
    return options.card_guard or card_guard(os.environ)


def jit_store_root(options: LocalOptions, environ: Mapping[str, str] | None = None) -> Path:
    """The absolute directory of the shared compiled-code cache: the one ``options`` (or ``HYPERLOOM_JIT_STORE``) names,
    else :data:`DEFAULT_JIT_STORE` and this account's uid below this host's temporary directory.

    The runner starts in a directory of its own, so a relative path is made absolute here, once. A link is not resolved:
    :func:`~.jit_store.private_jit_store` judges what stands under the name, and a link there is refused, never followed.
    """
    named = named_jit_store(options.jit_store, os.environ if environ is None else environ)
    return named or Path(tempfile.gettempdir(), f"{DEFAULT_JIT_STORE}-{os.getuid()}").absolute()


def aiter_builds_missing(runner_envs: Mapping[str, str]) -> str | None:
    """Why the tests of runners with ``runner_envs`` cannot build the aiter modules a ``csrc``/``hsa`` patch touches,
    ``None`` when they can: a runner builds them in the test's own aiter JIT directory, which only the shared
    compiled-code cache gives (the CPU build of touched modules seeds that directory too); rebuilding every module
    (``AITER_REBUILD``) does not, as the runner refuses such a test without that directory first."""
    if runner_envs.get(JIT_CACHE_ENV, "").strip():
        return None
    return f"no JIT store ({JIT_STORE_ENV}) gives its tests an aiter JIT directory to build the touched modules in"


def host_tool_repos(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The variables of :data:`HOST_TOOL_REPO_ENVS` that ``environ`` (this process's by default) sets to a value.

    A local runner does not inherit the host's environment, yet it clones InferenceX from the repository these name:
    without them a session whose commit exists only in a local mirror fails at the runner's start. Hosted (sandbox)
    runners get theirs from their own template and never from here.
    """
    source = os.environ if environ is None else environ
    return {name: source[name] for name in HOST_TOOL_REPO_ENVS if source.get(name, "").strip()}


def hub_cache(environ: Mapping[str, str] | None = None) -> Path | None:
    """This host's Hugging Face hub cache, where a model's snapshot links point: ``HF_HUB_CACHE``, else ``hub`` below
    ``HF_HOME``, ``$XDG_CACHE_HOME/huggingface`` or ``~/.cache/huggingface``; ``None`` when that is not a directory.
    Never the login files beside it."""
    hub = hf_cache.hub_cache(os.environ if environ is None else environ)
    return hub if hub is not None and hub.is_dir() else None


def _named_path(value: str) -> Path | None:
    """The local path a variable's value names (:func:`~hyperloom_common.fs_utils.local_path`); ``None`` for anything
    else."""
    path = local_path(value)
    return None if path is None else Path(path)


def _real(path: str | os.PathLike[str]) -> Path:
    return Path(os.path.realpath(path))


def _at_or_below(path: Path, tree: Path) -> bool:
    return path == tree or tree in path.parents


class OperatorReadRefused(ValueError):
    """A path the operator named for a confined runner to read (one the operator's own script reads, or the native
    builds' dependency directory) lies where its bind would show credentials."""


@dataclass(frozen=True)
class _LinkRule:
    """Where a model entry's link may lead (all paths resolved): never to or below one of the credential
    ``locations``, except below one of the ``homes`` outside its hidden entries, unless a tree the plan reads whole
    anyway (``bound``) holds the link's target and is itself in that credential location."""

    homes: tuple[Path, ...]
    locations: tuple[Path, ...]
    bound: tuple[Path, ...]

    def refusal(self, entry: str | Path, tree: Path) -> str | None:
        """Why ``entry``'s bind of ``tree`` would show credentials no mask hides (masks open a credential location up
        around a bound path, so nothing in that path is masked); ``None`` when it would not: ``tree`` is in no
        credential location (below a home it may be, outside the hidden entries, ``~/.ssh``, ``~/.config``,
        ``~/.netrc``, where tools keep their logins by name), or each one it is in holds a tree the plan reads whole
        that holds ``tree`` too, whose masks are opened up around it already. A tree the plan reads whole above the
        location (a hub cache that is a home's parent) is no excuse: its masks hide the location, and the link's bind
        would open them up."""
        for where, location in self._credentials(tree):
            if not any(_at_or_below(tree, bound) and _at_or_below(bound, location) for bound in self.bound):
                return f"{entry} links to {tree}, {where}, which its bind would show unmasked"
        return None

    def _credentials(self, tree: Path) -> Iterator[tuple[str, Path]]:
        """Each credential location ``tree`` is at or below, said, with the location: one of ``locations``, or a
        hidden entry of one of ``homes``."""
        for location in dict.fromkeys((*self.locations, *self.homes)):
            if tree == location:
                yield "a credential location", location
            elif location in tree.parents:
                hidden = location / tree.relative_to(location).parts[0]
                if location not in self.homes:
                    yield f"below the credential location {location}", location
                elif hidden.name.startswith("."):
                    yield f"in {hidden}, a hidden entry of a home where tools keep their logins", hidden

    def environment(self, tree: Path) -> Path | None:
        """The Python virtual or conda environment ``tree`` lies in below a credential location (``~/.venv``,
        ``~/.conda/envs/x``), when it holds no credential location itself: an interpreter and its packages, which a
        bind may show whole; ``None`` for any other tree."""
        stops = {*self.homes, *self.locations}
        for root in (tree, *tree.parents):
            if root in stops:
                return None
            if (root / VENV_MARKER).is_file() or (root / _CONDA_MARKER).is_dir():
                return None if any(root in stop.parents for stop in stops) else root
        return None


def _link_rule(model_dir: Path | None, hub: Path | None, envs: Mapping[str, str]) -> _LinkRule:
    """The rule for the links of the model at ``model_dir``: the homes of the app (this process's environment, the one
    place the masks read it from, and its passwd entry) and of the runner (``envs``), every credential location of
    either (:func:`~hyperloom.common.isolation.confinement.credential_paths` with nothing allowed names each, whole), and the
    model's directory and the hub cache ``hub``, which the plan reads whole."""
    homes = (os.environ.get("HOME"), envs.get("HOME"), passwd_home())
    return _LinkRule(
        homes=tuple(dict.fromkeys(_real(home) for home in homes if home and os.path.isabs(home))),
        locations=credential_paths(envs),
        bound=tuple(_real(tree) for tree in (model_dir, hub) if tree is not None),
    )


def _model_trees(model_dir: Path, rule: _LinkRule) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    """The model's directory and what its entries link to, and why a link of it cannot be bound safely. Each link
    binds its target itself, never the directory it is in (a link to a file in the home would show the whole home),
    except a hub snapshot's links, whose repository's ``blobs`` is bound whole, so that the snapshot's nested links
    resolve too. A link whose bind ``rule`` refuses (one into a credential location: ``~/.ssh``, ``~/.claude``, a
    login file) binds nothing; the reason is kept instead, and a sandbox of the plan runs as before, said at WARNING."""
    linked, refused = [], []
    with contextlib.suppress(OSError):
        for entry in model_dir.iterdir():
            if not entry.is_symlink():
                continue
            tree = _linked_tree(_real(entry))
            why = rule.refusal(entry, tree)
            if why is None:
                linked.append(tree)
            else:
                refused.append(why)
    return (model_dir, *dict.fromkeys(linked)), tuple(refused)


def _linked_tree(target: Path) -> Path:
    """What a model entry linking to ``target`` (resolved) binds: the hub repository's ``blobs`` directory for a
    blob, else ``target``."""
    blobs = target.parent
    return blobs if blobs.name == _BLOBS and blobs.parent.name.startswith(_HUB_REPOS) else target


def runner_plan(
    session_dir: Path,
    model_dir: Path | None,
    envs: Mapping[str, str],
    python: str,
    operator_reads: Mapping[str, str] | None = None,
) -> RunnerPlan:
    """What a confined runner of the session at ``session_dir`` reads besides its toolchain (its launcher's
    interpreter's, this process's), its own tree and its key: the interpreter ``python`` its template starts it with,
    the trees its template's variables ``envs`` name (:data:`RUNNER_READS`; a repository named by URL names none), the
    session's model and what its entries link to (:func:`_model_trees`), and this host's Hugging Face hub cache
    (:func:`hub_cache` of this process's environment), and the shared tuned tables the framework snapshot
    was taken from (:func:`_snapshot_source`), which each test hashes to show it changed none of them, read-only as
    every other tree here, and the paths of ``operator_reads`` that exist (:func:`_operator_trees`). No bind may show
    the session's directory whole: it holds the blackboard, every sandbox and key, and the leases. A model link into a
    credential location is refused (:attr:`~hyperloom.sandbox.local.RunnerPlan.refused`), so no test sandbox of the
    plan runs confined with it.

    Raises:
        OperatorReadRefused: A path of ``operator_reads`` lies in a credential location (:func:`_operator_trees`)."""
    named = [_named_path(envs.get(name, "")) for name in RUNNER_READS]
    hub = hub_cache()
    rule = _link_rule(model_dir, hub, envs)
    model: tuple[Path, ...] = ()
    refused: tuple[str, ...] = ()
    if model_dir is not None:
        model, refused = _model_trees(model_dir, rule)
    operator = _operator_trees(operator_reads or {}, rule)
    found = (_named_path(python), *named, *_snapshot_source(envs), *model, *operator, hub)
    return RunnerPlan(
        readable=tuple(dict.fromkeys(path for path in found if path is not None)),
        app_only=(Path(session_dir),),
        refused=refused,
    )


def hide_checkout(plan: RunnerPlan, checkout: str) -> RunnerPlan:
    """``plan`` with the operator's ``checkout``, as named and resolved, hidden from every test
    (:attr:`~hyperloom.sandbox.local.RunnerPlan.hidden`): each test runs on its own copy, and a bind above the checkout
    (``/opt``, a system root) would show it.

    Raises:
        OperatorReadRefused: A path ``plan`` reads lies in ``checkout``, whose mask would hide it.
    """
    inside = [str(path) for path in plan.readable if lies_within(path, checkout)]
    if inside:
        raise OperatorReadRefused(
            f"{', '.join(inside)} lies in the checkout {checkout}, which no test may see: move it out"
        )
    return replace(plan, hidden=path_aliases(checkout))


def _operator_trees(reads: Mapping[str, str], rule: _LinkRule) -> tuple[Path, ...]:
    """What a confined runner binds of the paths of ``reads`` that exist: each path as named and, when it differs, as
    it resolves (:func:`~hyperloom_common.fs_utils.path_aliases`), since the script opens it by that name (a link's name may matter, as a hub snapshot's file's does), or,
    for one in a credential location (``rule``), the Python or conda environment it lies in
    (:meth:`_LinkRule.environment`).

    Raises:
        OperatorReadRefused: A path lies in a credential location outside such an environment: a test would run
            unconfined with it, or not find it.
    """
    trees, refused = [], []
    for path, named_by in reads.items():
        if not os.path.exists(path):
            continue
        for tree in path_aliases(path):
            why = rule.refusal(named_by, tree)
            if why is None:
                trees.append(tree)
            elif (environment := rule.environment(tree)) is not None:
                trees.append(environment)
            else:
                refused.append(why)
    if refused:
        raise OperatorReadRefused(
            f"{'; '.join(refused)}: a confined test cannot read it, so name it outside the home's hidden entries"
        )
    return tuple(dict.fromkeys(trees))


def _snapshot_source(envs: Mapping[str, str]) -> tuple[Path, ...]:
    """The directory of shared tuned tables the framework snapshot ``envs`` names was taken from; none without one."""
    directory = envs.get(SNAPSHOT_ENV, "")
    if not directory:
        return ()
    try:
        return (load_snapshot(Path(directory)).source,)
    except FrameworkBaseError:
        return ()  # no snapshot was taken: each test says so in its result


def _runner_template(session: LocalSession, options: LocalOptions, variables: Mapping[str, str]) -> LocalTemplate:
    """The runner template: ``variables``, the host's Hugging Face settings
    (:func:`~hyperloom.measure.local_templates.host_hf_env`), its checkpoint prefetch switch
    (:func:`~hyperloom.measure.local_templates.host_prefetch_env`) and tool repositories (:func:`host_tool_repos`),
    ``runner_envs`` over them, and the variable that names the session's rule pack. ``runner_envs`` add to
    ``variables``, never replace them: without ``ROCM_PATH`` and ``LD_LIBRARY_PATH`` the runner cannot import torch on
    an image whose ROCm libraries are not in the loader's path."""
    envs = {
        **variables,
        **host_hf_env(),
        **host_prefetch_env(),
        **host_tool_repos(),
        **(options.runner_envs or {}),
    }
    template = local_runner_template(f"runner-{session.tp}", gpus=session.tp, python=options.python, envs=envs)
    pack = rule_pack_envs(Path(session.session_dir) / _RULE_PACK)
    return replace(template, envs={**template.envs, **pack})


def runner_cache_dir(environ: Mapping[str, str]) -> Path:
    """This host's runner cache as its runners are told it, made absolute: a runner starts elsewhere. It holds the
    inference_suite staging every test runs."""
    return Path(environ.get(RUNNER_CACHE_ENV) or DEFAULT_RUNNER_CACHE).expanduser().resolve()


def _shared_dirs(jit_store: Path | None, environ: Mapping[str, str]) -> dict[str, str]:
    """The host directories the runners are told, by the variable each reads, for the shared stores: the compiled-code
    cache when it is on, and always the runner cache, which holds the inference_suite staging every test runs. The
    runner's environment is cleared, so without it a runner reads the default cache, where nothing was published."""
    named = {JIT_CACHE_ENV: jit_store, RUNNER_CACHE_ENV: runner_cache_dir(environ)}
    return {name: str(path) for name, path in named.items() if path is not None}


def _measured_template(
    session: LocalSession,
    template: LocalTemplate,
    options: LocalOptions,
    shared_dirs: Mapping[str, str],
    base_bins: Mapping[str, str] | None = None,
) -> LocalTemplate:
    """The runner template that also carries the session's framework tables, the card guard, the directories of the
    shared stores that are on, the CPUs this host pins a measured server to (``HYPERLOOM_SERVER_CPUS``, when it names
    them), the session's snapshot of the operator's checkout (``HYPERLOOM_USER_TREE``) when the session runs one, and
    the directories of the base builds' executables the runner puts ahead of its ``PATH`` (``base_bins``,
    :func:`~hyperloom.toolbox.native_builds.base_bins_env`): none is part of the environment the branches'
    own sandboxes get."""
    framework = framework_envs(Path(session.session_dir) / SESSION_SNAPSHOT_DIR, options.framework_configs)
    guard = {CARD_GUARD_ENV: card_guard_of(options).value}
    named = os.environ.get(SERVER_CPUS_ENV, "").strip()
    cpus = {SERVER_CPUS_ENV: named} if named else {}
    tree = {} if options.user_tree is None else {USER_TREE_ENV: str(options.user_tree)}
    return replace(
        template, envs={**template.envs, **framework, **shared_dirs, **guard, **cpus, **tree, **(base_bins or {})}
    )


def _provider(
    session: LocalSession,
    cards: tuple[int, ...],
    template: LocalTemplate,
    options: LocalOptions,
    model_dir: Path | None,
) -> LocalSandboxProvider:
    """The provider of the runner ``template`` (:func:`_measured_template`). Its cards are handed out, to a test's
    sandbox and to a lease alike, under the same guard. Its sandboxes are confined by the runner's plan
    (:func:`runner_plan`) where bubblewrap can sandbox a test.
    """
    plan = runner_plan(Path(session.session_dir), model_dir, template.envs, options.python, options.operator_reads)
    if options.operator_checkout is not None:
        plan = hide_checkout(plan, options.operator_checkout)
    provider = LocalSandboxProvider(
        [template],
        gpus=cards,
        base_dir=Path(session.session_dir) / _SANDBOXES,
        hostname=session.hostname,
        users=ProcessUsers(plan=plan),
    )
    provider.pool = GatedPool(cards, card_guard_of(options), read=options.card_holders)
    provider.card_memory = options.card_memory
    return provider


def _kept_tools(tools: Sequence[AsyncTool], acceptance: AcceptanceSetup) -> Sequence[AsyncTool]:
    """``tools`` without ``knob_tune`` in a session that keeps launch configuration only: what it returns, a patch,
    is refused by its acceptance, and it holds a card while it runs."""
    if acceptance.source_changes:
        return tools
    return [tool for tool in tools if tool.name != KNOB_TUNE_TOOL]


def _local_tools(
    leases: BranchLeases, options: LocalOptions, native: NativeBuilds | None, directory: Path
) -> Sequence[AsyncTool]:
    """What ``options`` serves: its own tools, or the trace digest and, where the native builds pin a component with a
    kernel knob compiled for their GPU architecture, the knob sweep (its builds laid below ``directory``); the last is
    served only where a card can be spared for it. The first reads a trace that is already there."""
    if options.tools is not None:
        return options.tools
    tuners: list[AsyncTool] = []
    if leases.can_lease(1) and native is not None:
        sweep = knob_tune_tool(leases, native.session, directory / _KNOB_TUNE)
        tuners.extend([sweep] if sweep is not None else [])
    return (trace_tool(), *tuners)


def capped_policy(policy: QueuePolicy | None, parallel: int) -> QueuePolicy:
    """``policy`` with its global concurrency lowered to what the cards can run in parallel."""
    base = policy or QueuePolicy()
    return replace(base, global_concurrency=min(base.global_concurrency, parallel))


def started_backend(provider: SandboxProvider, config: HostedConfig) -> HostedMeasurementBackend:
    """A hosted backend over ``provider``, started."""
    backend = HostedMeasurementBackend(provider, config)
    backend.start()
    return backend


def session_archive(archive: DirResultArchive | None, directory: Path) -> DirResultArchive:
    """``archive``, or the directory archive below the session's ``archive/``."""
    return archive or DirResultArchive(directory / _ARCHIVE)


def session_stores(
    blackboard: LocalBlackboard, directory: Path, run_id: str, builds: BuildDriver | None = None
) -> ToolboxStores:
    """The submit log below the session directory and the blackboard as every port the toolbox
    writes to; ``builds`` drives the native build store when the host configured one (without it no test waits for a
    build)."""
    return ToolboxStores(
        log=SubmissionLog(directory / _SUBMISSIONS, run_id),
        sink=blackboard,  # type: ignore[arg-type]
        health=blackboard,  # type: ignore[arg-type]
        leases=blackboard,
        claims=blackboard,  # type: ignore[arg-type]
        records=blackboard,  # type: ignore[arg-type]
        builds=builds,
    )


def session_tools(tools: Sequence[AsyncTool], blackboard: LocalBlackboard, directory: Path) -> ToolJobs:
    """``tools`` as the jobs ``start_analysis`` starts, their results landing below the session's ``tool-results/``."""
    return ToolJobs(tools, blackboard, directory / _TOOL_RESULTS)  # type: ignore[arg-type]


def build_local_toolbox(
    session: LocalSession,
    blackboard: LocalBlackboard,
    acceptance: AcceptanceSetup,
    spec: SpecContext,
    *,
    options: LocalOptions = LocalOptions(),
) -> LocalHostedToolbox:
    """Build a :class:`RealToolbox` whose tests run in local sandboxes; call ``await toolbox.start()`` before use.
    A confined test reads the directories the native builds read (``HYPERLOOM_BUILD_DEP_PREFIX``) as it reads
    ``options.operator_reads``.

    Args:
        session: Where and on what the toolbox runs, see :class:`LocalSession`.
        blackboard: The blackboard; it takes the requests and results, holds the quarantine list and the claims, and is
            searched when a restart recovers unfinished tests.
        acceptance: The repository the parent recipes are read from, the planner (its ``plan`` must return a
            ``hyperloom.measure.points.AcceptedMeasurement``; ``HostedPlanner`` does), the active framework image
            and the campaign's workload, see :class:`~hyperloom.toolbox.acceptance.AcceptanceSetup`.
        spec: What the instruction sheet needs besides the call: image, GPU type, commits, blob store.
        options: Everything else, see :class:`LocalOptions`.
    """

    directory, cards, tp = Path(session.session_dir), tuple(session.cards), session.tp
    parallel = max_parallel_tests(len(cards), tp)
    jit_store = session_jit_store(jit_store_root(options))
    jit_root = None if jit_store is None else jit_store.root
    native = native_builds(os.environ, spec.blobs, acceptance.active_image_digest or spec.image_digest)
    acceptance = with_native_plan(acceptance, native)
    config = HostedConfig(
        session_dir=directory,
        run_id=session.run_id,
        spec=spec,
        runner_templates={tp: f"runner-{tp}"},
        rule_pack_digest=rule_pack_identity()["digest"],
        archive=session_archive(options.archive, directory),
        max_parallel_tests=parallel,
        poll_interval_sec=options.poll_interval_sec,
        jit_store=jit_store,
    )
    # The runner compares the sheet's image with the one it is told it runs, which the session may have pinned after
    # this process was launched: its launch environment does not show that.
    pinned = ActiveImage(spec.image_ref, spec.image_digest).env()
    template = _runner_template(session, options, {**launch_env(), **pinned})
    if jit_root is None:  # a refused store is not read either, whatever the runner environment names
        template = replace(template, envs={name: v for name, v in template.envs.items() if name != JIT_CACHE_ENV})
    # An agent's lease starts where a test's runner does, so what it tries on its cards runs as the test will measure it.
    lease_envs = template.envs
    shared_dirs = {**_shared_dirs(jit_root, os.environ), **(native.runner_envs if native else {})}
    acceptance = replace(acceptance, aiter_builds_missing=aiter_builds_missing({**template.envs, **shared_dirs}))
    base_bins = base_bins_env(native, directory / _BASE_BUILDS)
    measured = _measured_template(session, template, options, shared_dirs, base_bins)
    reads = {str(path): BUILD_DEP_PREFIX_ENV for path in (native.reads if native else ())}
    options = replace(options, operator_reads={**(options.operator_reads or {}), **reads})
    provider = _provider(session, cards, measured, options, spec.model_dir)
    backend = started_backend(provider, config)
    leases = BranchLeases(provider, directory / _BRANCH_SANDBOXES, tp, lease_envs, CardDrain(options.card_memory))
    executor = HostedExecutor(
        backend,
        directory,
        timeout_sec=options.timeout_sec,
        boot_budget_sec=options.boot_budget_sec,
        workload_kind=acceptance.workload_kind,
    )
    executor.smoke = merge_smoke_from(os.environ, spec.card)
    toolbox = LocalHostedToolbox(
        session_stores(blackboard, directory, session.run_id, native.driver if native else None),
        executor,
        acceptance,
        tools=session_tools(
            _kept_tools(_local_tools(leases, options, native, directory), acceptance), blackboard, directory
        ),
        tuning=ToolboxTuning(
            policy=capped_policy(options.policy, parallel),
            max_infra_retries=options.max_infra_retries,
            infra_backoff_seconds=options.infra_backoff_seconds,
        ),
    )
    toolbox.backend, toolbox.provider, toolbox.trace_root = backend, provider, directory
    _attach_local_leases(toolbox, leases, session)
    toolbox.sandboxes, toolbox.blobs = directory / _SANDBOXES, spec.blobs
    # What the session's baseline is measured on, recorded when the first root test is accepted.
    toolbox.measured_on = MeasuredOn(directory, node_name(), spec.image_digest, len(cards))
    if base_bins:
        toolbox.base_probe_env = {**base_bins, ROCR_VISIBLE_DEVICES_ENV: ",".join(map(str, cards[:1]))}
    return toolbox
