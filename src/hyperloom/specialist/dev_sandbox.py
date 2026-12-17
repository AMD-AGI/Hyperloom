# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A specialist's dev sandbox: a few of the toolbox's cards lent to its branch for a while, to check that a change
runs and to time a kernel before a full test, through five MCP tools.

The session lends at most :attr:`DevLimits.cap` sandboxes (default zero), one per branch. Requests may receive fewer
cards, up to :attr:`DevLimits.partial_cards`. A branch refused for capacity joins a FIFO line; each offer lasts
:attr:`DevLimits.hold_s`. Short leases expire on idle, timeout or queue pressure. Long leases can outlive a specialist
session while busy, never their branch or :attr:`DevLimits.long_max_s`. A branch must cool down after its lease ends.

Both terms are interruptible on a shared card. Only an active long lease renews, and only while no test waits.
A waiting test reclaims the card at idle or after a bounded grace. For a managed :class:`ForgeJob` the branch
keeps its logical slot while paused, not the GPU. Its original deadline, spend ledger and process number span
all segments. A resume must win a new idle-only grant. A release cancels the job, including a pending resume.

Commands run in a :class:`~hyperloom.specialist.agent_sandbox.LocalAgentSandbox` on the leased cards, at a
lower CPU priority, in bubblewrap where it can sandbox an agent here, or, on the hosted backend, in the leased ``dev``
sandbox (:class:`~hyperloom.specialist.remote_sandbox.RemoteAgentSandbox`), whose root is on the shared
storage below the branch's directory. Either way they import the branch worktree's source, with every JIT and kernel cache in
the sandbox's :attr:`DevSandbox.cache_root`: a cache beside the package it compiles for would be in the worktree, and
its files in the next patch. A lease's sandbox lives as long as the lease asks, unless the toolbox lets it live less, which then bounds the
lease. A lease whose sandbox is not up within :attr:`DevLimits.lease_wait_s` answers that it is starting, so the MCP
call returns, and the specialist's next lease call waits for the same sandbox again; a command meanwhile is refused
(``lease_not_ready``). Nothing a dev sandbox measures is written as a test, claim or judgement; its records are branch-log notices and the LLM spend the
Forge runs under its root keep in their ledgers, charged to the branch every :attr:`DevLimits.spend_s` and when the
lease ends.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from hyperloom.common.env_safety import operator_extra_env
from hyperloom.common.outside_facts.component_layout import TREE_BASE
from hyperloom.hosted.mcp_server import CallContext, InvalidParamsError, McpServer, ToolError
from hyperloom.frameworks.framework_paths import framework_root_env_names
from hyperloom.measure.compile import COMPONENT_LAYOUTS
from hyperloom.measure.user_tree import relocate, session_tree
from hyperloom.specialist.launch.launch_env import worktree_git_dirs
from hyperloom.sandbox.socket import SandboxUnavailable
from hyperloom.contracts.branch_log import BranchLogEntry, BranchLogType
from hyperloom.contracts.blackboard.interfaces import BlackboardError
from hyperloom.contracts.blackboard.records import BranchLogRecord, LlmUsage, LlmUsageRecord
from hyperloom.contracts.blackboard.vocab import LeaseKind, UsageSource
from hyperloom.contracts.llm_prices import TokenCounts
from hyperloom.contracts.toolbox import (
    BranchLease,
    LeaseCharge,
    QueueState,
    RequestRejected,
)
from hyperloom.specialist.agent_onboarding import AgentProcess, AgentSandbox
from hyperloom.common.isolation.agent_isolation import BwrapIsolation
from hyperloom.specialist.agent_sandbox import (
    FrameworkProtection,
    LocalAgentSandbox,
    SandboxIsolation,
    SandboxPaths,
    framework_protection,
    sandbox_isolation,
)
from hyperloom.specialist.agent_session import Processes
from hyperloom.specialist.agent_watch import GRACE_SECONDS
from hyperloom.specialist.dev_limits import MINUTE, DevLimits, shared_card_idle
from hyperloom.specialist.forge_pause import ForgeJob
from hyperloom.specialist.framework_guard import FrameworksUnguarded
from hyperloom.specialist.judging import NOTICE
from hyperloom.specialist.remote_sandbox import RemoteAgentSandbox, forwarded_env
from hyperloom.specialist.tools import WorktreeFor
from hyperloom.specialist.worktree import BranchWorktree
from hyperloom.toolbox.hosted_leases import HostedBranchLease
from hyperloom.toolbox.mcp_tools import on_home_loop

logger = logging.getLogger(__name__)

#: The cache variables a sandbox command gets, each a directory below the lease root's ``cache``.
CACHE_DIRS = {"TRITON_CACHE_DIR": "triton", "AITER_JIT_DIR": "aiter-jit", "TORCH_EXTENSIONS_DIR": "torch-extensions"}
#: Lines of output a reply carries unless the caller asks for others.
LINES = 100
#: Where, in a branch's directory, the roots of its hosted dev sandboxes are, one per lease.
DEV_DIR = "dev"
CARDS_BUSY = "cards_busy"
_NO_LEASE = "no_lease"
_RESUME_REFUSED = "resume_refused"
#: The refusals that put a branch in line: every lease lent out, or no card free (the hosted backend's quota included).
CAPACITY = frozenset({"cap_reached", CARDS_BUSY})
#: The refusals fewer cards may not meet: too few free, or too few left for a test.
TOO_MANY = frozenset({CARDS_BUSY, "lease_leaves_no_measurement"})
_YIELD = "A test is waiting for the shared card. Save progress and yield with dev_sandbox_release now."
_PAUSE = (
    "Forge is yielding to tests. Keep this process number: the runtime resumes a verified checkpoint automatically."
)


class LeaseTerm(str, Enum):
    """How long a lease may last: ``short`` for a check or a kernel timing, ``long`` for a run of hours."""

    SHORT = "short"
    LONG = "long"


class LeaseSource(Protocol):
    """The toolbox, as far as its cards are lent."""

    async def queue_state(self) -> QueueState: ...

    async def lease_branch_sandbox(
        self,
        branch_id: str,
        cards: int,
        *,
        wait_sec: float | None = None,
        charge: LeaseCharge | None = None,
        lifetime_sec: float | None = None,
    ) -> BranchLease: ...

    async def release_branch_sandbox(self, lease_id: str) -> None: ...


class DevSandbox(AgentSandbox, Protocol):
    #: The sandbox's own directory, on this host's file system, where the specialist's files go.
    root: Path

    @property
    def cache_root(self) -> Path:
        """Where the sandbox's JIT and kernel caches go."""

    @property
    def lifetime_s(self) -> float:
        """How long the sandbox lives from its lease; ``math.inf`` when only a stop ends it."""

    def alive(self) -> bool:
        """Whether any process of the sandbox is left."""

    async def stop(self) -> None:
        """Kill every process of the sandbox."""


class BranchLogAppender(Protocol):
    async def append_branch_log(self, entry: BranchLogEntry) -> BranchLogRecord: ...

    async def record_llm_usage(self, usage: LlmUsage) -> LlmUsageRecord: ...


#: The sandbox of a branch's lease.
SandboxFor = Callable[[str, BranchLease], DevSandbox]


class DevRefused(ToolError):
    """A dev sandbox call refused; ``code`` names the check, for the specialist to react to."""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(f"{code}: {reason}")
        self.code, self.reason = code, reason


@dataclass(frozen=True)
class Granted:
    lease_id: str
    cards: int
    asked: int
    root: str
    ports: tuple[int, int]
    expires_in_s: float


@dataclass(frozen=True)
class _SharedGrant(Granted):
    max_lifetime_s: float
    notice: str
    interruptible: bool = True


@dataclass(frozen=True)
class Starting:
    detail: str
    state: str = "starting"


@dataclass(frozen=True)
class Ran:
    returncode: int
    output: str


@dataclass(frozen=True)
class Started:
    process: int


@dataclass(frozen=True)
class Read:
    process: int
    running: bool
    returncode: int | None
    matched: bool
    output: str


@dataclass(frozen=True)
class _YieldingRead(Read):
    notice: str = _YIELD


@dataclass(frozen=True)
class Released:
    seconds: float


#: What one Forge ledger says its runs spent: dollars and tokens.
Spend = tuple[float, TokenCounts]


@dataclass
class _Lease:
    lease: BranchLease
    sandbox: DevSandbox
    slot: int
    granted: float
    expires: float
    hard_end: float
    last_call: float
    term: LeaseTerm = LeaseTerm.SHORT
    queued_since: float | None = None
    commands: set[asyncio.Task[Any]] = field(default_factory=set)
    processes: dict[int, AgentProcess] = field(default_factory=dict)
    charged: dict[Path, Spend] = field(default_factory=dict)
    charged_at: float = 0.0
    #: Whether the branch log says the lease outlived a run, since the branch's last call.
    kept_noted: bool = False
    forge: ForgeJob | None = None
    parked: bool = False
    transfer: asyncio.Lock = field(default_factory=asyncio.Lock)
    resuming: asyncio.Task[None] | None = None

    def yielding(self) -> bool:
        return self.parked or (self.forge is not None and (self.forge.marker is not None or self.transfer.locked()))

    def busy(self) -> bool:
        """A long lease with something running: its own rules keep it, its specialist's runs aside."""
        return self.term is LeaseTerm.LONG and (self.yielding() or self.sandbox.alive())


class DevLeases:
    """The session's dev sandboxes, shared by its branches; every method runs on the session's loop."""

    def __init__(
        self,
        toolbox: LeaseSource,
        sandboxes: SandboxFor,
        blackboards: Callable[[str], BranchLogAppender],
        *,
        limits: DevLimits = DevLimits(),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._toolbox, self._sandboxes, self._blackboards = toolbox, sandboxes, blackboards
        self._limits, self._clock = limits, clock
        self._slots: dict[str, int] = {}
        self._held: dict[str, _Lease] = {}
        self._starting: dict[str, asyncio.Task[Granted]] = {}
        self._ended: dict[str, float] = {}
        self._reclaimed: dict[str, str] = {}
        #: The branches refused for capacity, first come first, each until it is granted or stopped; the first as many
        #: as there are free slots have one held for them, until the time in ``_holds``.
        self._line: list[str] = []
        self._holds: dict[str, float] = {}
        self._watch: asyncio.Task[None] | None = None

    @property
    def limits(self) -> DevLimits:
        return self._limits

    async def lease(
        self, branch: str, cards: int, minutes: float, term: LeaseTerm = LeaseTerm.SHORT
    ) -> Granted | Starting:
        """Lease ``cards`` for ``minutes`` at most; :class:`Starting` when its sandbox is not up within
        :attr:`DevLimits.lease_wait_s`, and the lease the branch's next call waits for again."""

        pending = self._starting.get(branch)
        if pending is None:
            self._reclaimed.pop(branch, None)
            await self._admit(branch)
            # A failed shared grant must not re-announce the same offer on every retry.
            if not self._limits.shared:
                self._holds.pop(branch, None)
            slot = min(set(range(self._limits.slots)) - set(self._slots.values()))
            self._slots[branch] = slot
            longest = self._limits.long_max_s if term is LeaseTerm.LONG else self._limits.short_max_s
            pending = asyncio.get_running_loop().create_task(
                self._granted(branch, cards, min(minutes * MINUTE, longest), term)
            )
            self._starting[branch] = pending
        done, _ = await asyncio.wait({pending}, timeout=self._limits.lease_wait_s)
        if not done:
            return Starting("the sandbox is starting; call dev_sandbox_lease again for it")
        self._starting.pop(branch, None)
        try:
            granted = pending.result()
        except DevRefused as refused:
            if refused.code not in CAPACITY:
                self._leave_line(branch)
                raise
            if branch not in self._line:
                self._line.append(branch)
            raise DevRefused(refused.code, f"{refused.reason}; {self._place(branch)}") from refused
        except BaseException:
            self._leave_line(branch)
            raise
        finally:
            await self._offer()
        return granted

    async def _granted(self, branch: str, cards: int, seconds: float, term: LeaseTerm) -> Granted:
        """Lease ``branch``'s sandbox for ``seconds`` at most, the slot taken; a sandbox the toolbox lets live less
        bounds the lease."""

        slot = self._slots[branch]
        try:
            lease = await self._leased(branch, cards, seconds)
            try:
                sandbox = self._sandboxes(branch, lease)
            except BaseException:
                await self._toolbox.release_branch_sandbox(lease.lease_id)
                raise
        except BaseException:
            await self._free(branch)
            raise
        now, seconds = self._clock(), min(seconds, sandbox.lifetime_s)
        first = min(seconds, self._limits.shared_slice_s) if self._limits.shared else seconds
        self._held[branch] = _Lease(
            lease, sandbox, slot, granted=now, expires=now + first, hard_end=now + seconds, last_call=now, term=term
        )
        self._leave_line(branch)
        self._watching()
        given = len(lease.gpu_ids)
        what = (
            f"{given} card(s)"
            if given == cards
            else f"{given} of the {cards} card(s) asked for, all that could be lent now"
        )
        message = f"dev sandbox leased ({term.value}): {what} for up to {first / MINUTE:g} min"
        if self._limits.shared:
            notice = "Interruptible: a queued test can end this shared lease early. Save progress frequently."
            if term is LeaseTerm.LONG:
                notice += (
                    " While a process runs and no test waits, slices renew automatically for up to "
                    f"{seconds / MINUTE:g} min total. Set Forge's deadline within max_lifetime_s."
                )
            await self._note(branch, f"{message}. {notice}")
            return _SharedGrant(
                lease.lease_id, given, cards, str(sandbox.root), self._ports(slot), first, seconds, notice
            )
        await self._note(branch, message)
        return Granted(lease.lease_id, given, cards, str(sandbox.root), self._ports(slot), seconds)

    async def run(self, branch: str, command: str, cwd: str | None, timeout_s: float) -> Ran:
        timeout = min(timeout_s, self._limits.run_s)
        async with self._command(branch) as held:
            done = await held.sandbox.run(command, _cwd(held, cwd), _caches(held.sandbox.cache_root), timeout)
        return Ran(done.returncode, done.output)

    async def start(self, branch: str, command: str, cwd: str | None) -> Started:
        async with self._command(branch) as held:
            process = await held.sandbox.start(command, _cwd(held, cwd), _caches(held.sandbox.cache_root))
        number = len(held.processes) + 1
        held.processes[number] = process
        return Started(number)

    async def start_forge(self, branch: str, args: list[str]) -> Started:
        """Start one managed forge-loop, without replaying any setup commands when its card returns."""
        async with self._command(branch) as held:
            if not self._limits.shared or held.term is not LeaseTerm.LONG:
                raise InvalidParamsError("forge_loop_args requires a long shared lease")
            if len(held.commands) != 1 or held.sandbox.alive():
                raise DevRefused("sandbox_busy", "start forge-loop alone in its sandbox")
            left = held.hard_end - self._clock()
            job = ForgeJob.fresh(len(held.processes) + 1, held.sandbox.root, args, left)
            held.forge = job
            try:
                await self._launch_forge(held, job)
            except BaseException:
                held.forge = None
                raise
            return Started(job.number)

    async def _launch_forge(self, held: _Lease, job: ForgeJob) -> None:
        sandbox = held.sandbox
        held.processes[job.number] = await sandbox.start(job.command(), sandbox.root, _caches(sandbox.cache_root))

    @asynccontextmanager
    async def _command(self, branch: str) -> AsyncIterator[_Lease]:
        """A shared lease can lose the card even while a command awaits its pre-launch checks."""
        held = self._touch(branch)
        task = None
        if self._limits.shared:
            queued = (await self._toolbox.queue_state()).queued
            if self._held.get(branch) is not held:
                raise DevRefused(_NO_LEASE, "your dev sandbox ended")
            if held.forge is not None and (held.busy() or held.commands):
                raise DevRefused("forge_managed", "use dev_sandbox_read or dev_sandbox_release for managed Forge")
            held.forge = None
            await self._check_shared(branch, held, queued)
            if self._held.get(branch) is not held:
                raise DevRefused(_NO_LEASE, "your dev sandbox ended: " + self._reclaimed.get(branch, "reclaimed"))
            if queued:
                raise DevRefused("tests_waiting", _YIELD)
            task = asyncio.current_task()
            if task is not None:
                held.commands.add(task)
        try:
            yield held
        except FrameworksUnguarded as error:
            raise DevRefused("frameworks_unguarded", str(error)) from error
        except asyncio.CancelledError:
            if task is not None and self._held.get(branch) is not held:
                raise DevRefused(_NO_LEASE, "your dev sandbox was reclaimed") from None
            raise
        finally:
            if task is not None:
                held.commands.discard(task)

    async def read(self, branch: str, number: int, wait_s: float, until: str | None) -> Read:
        held = self._touch(branch)
        process = held.processes.get(number)
        if process is None:
            raise InvalidParamsError(f"your dev sandbox started no process {number}")
        try:
            pattern = re.compile(until) if until else None
        except re.error as error:
            raise InvalidParamsError(f"until is no regular expression: {error}") from error
        deadline = time.monotonic() + min(wait_s, self._limits.read_s)
        while True:
            process = held.processes[number]
            output = await process.output()
            if self._held.get(branch) is not held and held.forge:
                raise DevRefused(_NO_LEASE, "the managed Forge job ended")
            if process is not held.processes[number]:
                continue
            matched = pattern is not None and pattern.search(output) is not None
            if held.yielding() and held.forge and held.forge.number == number:
                return _YieldingRead(number, True, None, matched, output, _PAUSE)
            if self._limits.shared and held.queued_since is not None:
                return _YieldingRead(number, process.returncode is None, process.returncode, matched, output)
            if process.returncode is not None or matched or time.monotonic() >= deadline:
                break
            await asyncio.sleep(self._limits.read_poll_s)
        return Read(number, process.returncode is None, process.returncode, matched, output)

    async def release(self, branch: str) -> Released:
        held = self._touch(branch)
        await self._end(branch, "released by the specialist")
        return Released(self._clock() - held.granted)

    def busy(self, branch: str) -> bool:
        """Whether ``branch`` holds a long lease with a process running."""
        held = self._held.get(branch)
        return held is not None and held.busy()

    def waiting(self) -> frozenset[str]:
        """The branches in line for a lease, whether or not one is held for them now; one whose held slot lapsed has
        left the line by :meth:`_offer`'s rule, even before ``_offer`` next runs to pass the slot on."""
        now = self._clock()
        return frozenset(branch for branch in self._line if self._holds.get(branch, math.inf) > now)

    async def reclaim(self, branch: str, reason: str) -> None:
        """Take back ``branch``'s lease, if it holds one or one is starting."""
        self._leave_line(branch)
        await self._cancel_start(branch)
        if branch in self._held:
            await self._end(branch, reason)
        await self._offer()

    async def reclaim_unless_busy(self, branch: str, reason: str) -> None:
        """Take back ``branch``'s lease, if it holds one, unless it is :meth:`busy`: that one stays until its own rules
        end it, and the branch log says so once until the branch calls again, so the next session reads its process."""
        await self._cancel_start(branch)
        held = self._held.get(branch)
        if held is None:
            return
        if not held.busy():
            await self._end(branch, reason)
        elif not held.kept_noted:
            held.kept_noted = True
            running = ", ".join(str(number) for number, process in held.processes.items() if process.returncode is None)
            what = f"process {running}" if running else "what you started"
            await self._note(
                branch,
                f"dev sandbox kept, though {reason}: its long lease still runs {what}; read it with dev_sandbox_read",
            )

    async def _cancel_start(self, branch: str) -> None:
        """Abandon ``branch``'s lease that is starting; the toolbox ends its sandbox once made."""
        pending = self._starting.pop(branch, None)
        if pending is None:
            return
        # A start that finished is no longer starting: a lease it granted is held, and ends only by the held rules.
        abandoned = not pending.done()
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        if abandoned and branch in self._held:
            await self._end(branch, "it was abandoned while starting")
        elif branch in self._slots and branch not in self._held:
            # A start cancelled before its first step never ran, so never freed its slot itself.
            await self._free(branch)

    async def sweep(self) -> None:
        """Take back every lease that expired, sat idle, or kept tests waiting for cards too long."""
        await self._offer()
        if not self._held:
            return
        state = await self._toolbox.queue_state()
        queued = state.queued
        now = self._clock()
        for branch, held in list(self._held.items()):
            # Ending an earlier lease awaits, and a release or reclaim meanwhile may have ended this one.
            if self._held.get(branch) is not held:
                continue
            if held.parked:
                await self._resume_forge(branch, held, state)
                continue
            if self._limits.shared:
                await self._check_shared(branch, held, queued)
                if self._held.get(branch) is not held or held.parked:
                    continue
            elif not queued:
                held.queued_since = None
            elif held.queued_since is None:
                held.queued_since = now
            reason = self._overdue(held, now)
            if reason:
                await self._end(branch, reason)
            elif now - held.charged_at >= self._limits.spend_s:
                held.charged_at = now
                await self._charge(branch, held)

    def _stop_at(self, held: _Lease) -> float:
        """Reserve one poll for queue detection and the local sandbox's shutdown time inside the grace."""
        if held.parked:
            return held.hard_end
        if held.queued_since is None:
            return held.expires
        cooperative = max(0.0, self._limits.shared_grace_s - self._limits.poll_s - GRACE_SECONDS)
        return min(held.expires, held.queued_since + cooperative)

    async def _check_shared(self, branch: str, held: _Lease, queued: int) -> None:
        now = self._clock()
        if queued or held.yielding():
            first = held.queued_since is None
            if first:
                held.queued_since = now
            if now >= self._stop_at(held) or not held.sandbox.alive():
                if held.yielding():
                    await self._park_forge(branch, held)
                else:
                    await self._end(branch, "a test was waiting for the shared card")
            elif first:
                managed = held.forge and held.forge.number in held.processes and held.forge.request_stop()
                await self._note(branch, _PAUSE if managed else _YIELD)
            return
        held.queued_since = None
        if now >= held.expires:
            if now >= held.hard_end or not held.busy():
                await self._end(branch, "it expired")
            else:
                held.expires = min(held.hard_end, now + self._limits.shared_slice_s)

    async def _park_forge(self, branch: str, held: _Lease) -> None:
        """Return the physical lease before waiting. Keep the process handle, workspace, charges and deadline."""
        async with held.transfer:
            if held.parked or self._held.get(branch) is not held:
                return
            await self._return_card(held)
            if self._held.get(branch) is not held:
                return
            checkpoint = held.forge and held.forge.checkpoint()
        if not checkpoint:
            await self._end(branch, "Forge did not leave a resumable checkpoint; its workspace was preserved")
            return
        await self._charge(branch, held)
        await self._note(branch, "Forge paused; its card was returned for measurement")

    async def _resume_forge(self, branch: str, held: _Lease, state: QueueState) -> None:
        if self._clock() >= held.hard_end or (held.forge and time.time() >= held.forge.deadline):
            await self._end(branch, "the original lease expired while Forge was paused")
            return
        if not shared_card_idle(state):
            return
        async with held.transfer:
            if not held.parked or self._held.get(branch) is not held:
                return
            try:
                await self._restart(branch, held)
            except DevRefused as error:
                if error.code in TOO_MANY:
                    return  # A test won the race or driver cleanup has not finished.
                reason = str(error)
            except (asyncio.TimeoutError, OSError, FrameworksUnguarded, SandboxUnavailable) as error:
                reason = str(error) or "sandbox startup timed out"
            else:
                await self._note(branch, "Forge resumed in the same workspace on an idle measurement card")
                return
        if self._held.get(branch) is held:
            await self._end(branch, f"Forge could not resume: {reason}")

    async def _restart(self, branch: str, held: _Lease) -> None:
        job = held.forge
        if job is None or not job.ready():
            raise DevRefused(_RESUME_REFUSED, "the Forge checkpoint changed")
        lease = await self._lease_now(branch, 1, held.hard_end - self._clock())
        try:
            # LocalAgentSandbox.stop closes the holder, not the workspace. A new start creates a fresh holder.
            if lease.gpu_ids != held.lease.gpu_ids or lease.env != held.lease.env or not job.ready():
                raise DevRefused(_RESUME_REFUSED, "the GPU, environment or Forge checkpoint changed")
            now = self._clock()
            left = min(held.hard_end - now, job.deadline - time.time())
            if self._held.get(branch) is not held or left <= 0:
                raise DevRefused(_RESUME_REFUSED, "the lease ended while Forge was waiting for its card")
            held.lease = lease
            held.queued_since = None
            held.expires = min(held.hard_end, now + self._limits.shared_slice_s)
            held.resuming = asyncio.create_task(self._launch_forge(held, job))
            await asyncio.wait_for(held.resuming, min(left, self._limits.poll_s))
            held.parked = False
        except asyncio.CancelledError:
            if self._held.get(branch) is not held:
                raise DevRefused(_RESUME_REFUSED, "the branch cancelled Forge") from None
            raise
        finally:
            held.resuming = None
            if held.parked:
                if held.lease is lease:
                    await self._return_card(held)
                else:
                    await self._toolbox.release_branch_sandbox(lease.lease_id)

    def _overdue(self, held: _Lease, now: float) -> str:
        limits, quiet = self._limits, now - held.last_call
        if now >= held.expires:
            return "it expired"
        if held.term is LeaseTerm.LONG:
            return "" if held.busy() or quiet < limits.idle_s else f"it sat idle for {quiet / MINUTE:.0f} min"
        if not limits.shared and held.queued_since is not None and now - held.queued_since >= limits.queued_s:
            return f"tests waited {limits.queued_s / MINUTE:g} min for its cards"
        if quiet >= limits.idle_running_s or quiet >= limits.idle_s and not held.sandbox.alive():
            return f"it sat idle for {quiet / MINUTE:.0f} min"
        return ""

    async def _admit(self, branch: str) -> None:
        """Refuse a lease the session's rules do not allow now."""
        if self._limits.slots < 1:
            raise DevRefused("disabled", "this session lends no dev sandboxes; submit_test is how you measure")
        if branch in self._slots:
            raise DevRefused("lease_exists", "you hold a dev sandbox already; use it or release it")
        since = self._clock() - self._ended.get(branch, -math.inf)
        if since < self._limits.cooldown_s:
            left = (self._limits.cooldown_s - since) / MINUTE
            raise DevRefused(
                "cooldown", f"your last dev sandbox ended {since / MINUTE:.0f} min ago; {left:.0f} min left"
            )
        state = await self._toolbox.queue_state()
        if state.queued:
            raise DevRefused("tests_waiting", "tests are waiting for cards; submit your test instead")
        if branch in self._slots:
            raise DevRefused("lease_exists", "you hold a dev sandbox already; use it or release it")
        await self._offer(state)
        if branch not in self._holds and len(self._slots) + len(self._holds) >= self._limits.slots:
            if branch not in self._line:
                self._line.append(branch)
            raise DevRefused(
                "cap_reached",
                f"the session's {self._limits.slots} dev sandbox(es) are all lent out; {self._place(branch)}",
            )

    async def _offer(self, state: QueueState | None = None) -> None:
        """Pass on the holds that lapsed, and hold each free slot for the next branch in line, telling it so."""
        if self._limits.shared and self._line:
            self._watching()
            if not shared_card_idle(state or await self._toolbox.queue_state()):
                # Tests take priority even during a hold. Preserve queue order, not a ticking reservation.
                self._holds.clear()
                return
        now = self._clock()
        for branch, until in list(self._holds.items()):
            if now >= until:
                self._leave_line(branch)
                await self._note(branch, "the dev sandbox held for you passed to the next in line; ask again to rejoin")
        free = self._limits.slots - len(self._slots)
        for branch in [waiting for waiting in self._line if waiting not in self._slots][:free]:
            if branch not in self._holds:
                self._holds[branch] = now + self._limits.hold_s
                await self._note(
                    branch,
                    f"a dev sandbox is free and held for you for {self._limits.hold_s / MINUTE:g} min: "
                    "call dev_sandbox_lease to take it",
                )

    async def _free(self, branch: str) -> None:
        del self._slots[branch]
        await self._offer()

    def _leave_line(self, branch: str) -> None:
        self._holds.pop(branch, None)
        if branch in self._line:
            self._line.remove(branch)

    def _place(self, branch: str) -> str:
        return (
            f"you are {_ordinal(self._line.index(branch) + 1)} in line: keep working and call dev_sandbox_lease "
            f"again later; a lease given back is held for the first in line for {self._limits.hold_s / MINUTE:g} min"
        )

    async def _leased(self, branch: str, cards: int, lifetime_sec: float) -> BranchLease:
        """``cards`` if they are free now, else as many as are, up to :attr:`DevLimits.partial_cards`; refused as for
        ``cards`` when not even one is, or when the toolbox takes no other count (the hosted backend's TP)."""
        try:
            return await self._lease_now(branch, cards, lifetime_sec)
        except DevRefused as refused:
            if refused.code not in TOO_MANY:
                raise
            for fewer in range(min(cards - 1, self._limits.partial_cards), 0, -1):
                try:
                    return await self._lease_now(branch, fewer, lifetime_sec)
                except DevRefused as again:
                    if again.code not in TOO_MANY:
                        break
            raise refused

    async def _lease_now(self, branch: str, cards: int, lifetime_sec: float) -> BranchLease:
        """Take only cards free now: waiting would reserve cards a test may need."""
        charge = LeaseCharge(LeaseKind.DEV, branch, interruptible=self._limits.shared)
        try:
            return await self._toolbox.lease_branch_sandbox(
                branch, cards, wait_sec=0, charge=charge, lifetime_sec=lifetime_sec
            )
        except RequestRejected as error:
            raise DevRefused(error.code, error.reason) from error
        except SandboxUnavailable as error:
            raise DevRefused(CARDS_BUSY, f"no {cards} card(s) are free now") from error

    def _touch(self, branch: str) -> _Lease:
        held = self._held.get(branch)
        if held is None and branch in self._starting:
            raise DevRefused("lease_not_ready", "your dev sandbox is still starting; call dev_sandbox_lease for it")
        if held is None:
            why = self._reclaimed.pop(branch, "")
            raise DevRefused(_NO_LEASE, "you hold no dev sandbox" + (f": it was taken back, {why}" if why else ""))
        held.last_call = self._clock()
        held.kept_noted = False
        return held

    async def _end(self, branch: str, reason: str) -> None:
        held = self._held.pop(branch)
        self._starting.pop(branch, None)
        del self._slots[branch]
        self._ended[branch] = self._clock()
        self._reclaimed[branch] = reason
        if held.resuming:
            held.resuming.cancel()
        async with held.transfer:
            if not held.parked:
                await self._return_card(held)
            if held.forge:
                held.forge.clear_stop()
        await self._offer()
        minutes = (self._clock() - held.granted) / MINUTE
        await self._note(branch, f"dev sandbox ended after {minutes:.1f} min: {reason}")
        await self._charge(branch, held)

    async def _return_card(self, held: _Lease) -> None:
        for command in held.commands:
            command.cancel()
        try:
            await held.sandbox.stop()
        finally:
            await self._toolbox.release_branch_sandbox(held.lease.lease_id)
            held.parked = True

    async def _charge(self, branch: str, held: _Lease) -> None:
        """Record what the Forge runs under the lease spent since the last charge."""
        spent = await asyncio.to_thread(forge_spend, held.sandbox.root)
        cost, tokens = 0.0, TokenCounts()
        for ledger, now in spent.items():
            before = held.charged.get(ledger, (0.0, TokenCounts()))
            # A ledger whose total fell was restarted by a rerun in the same directory: all it holds is new.
            new = now if _fell(now, before) else (now[0] - before[0], now[1].less(before[1]))
            cost, tokens = cost + new[0], tokens + new[1]
        if cost <= 0 and tokens == TokenCounts():
            return
        held.charged.update(spent)
        await self._blackboards(branch).record_llm_usage(
            LlmUsage(branch, UsageSource.SPECIALIST, cost, tokens, f"forge:{held.lease.lease_id}")
        )

    def _watching(self) -> None:
        if self._watch is None or self._watch.done():
            self._watch = asyncio.get_running_loop().create_task(self._watch_leases())
            self._watch.add_done_callback(_report_failure)

    async def _watch_leases(self) -> None:
        while self._held or (self._limits.shared and self._line):
            delay = self._limits.poll_s
            if self._limits.shared and self._held:
                delay = min(delay, min(map(self._stop_at, self._held.values())) - self._clock())
            await asyncio.sleep(delay)
            try:
                await self.sweep()
            except Exception:
                if self._limits.shared:
                    # A new grant during cleanup needs its own watch. This one can no longer enforce handback.
                    self._watch = None
                    for branch in list(self._held):
                        await self._end(branch, "the dev sandbox watch failed")
                raise

    async def _note(self, branch: str, content: str) -> None:
        entry = BranchLogEntry(branch, BranchLogType.RESULT, f"{NOTICE} {content}")
        try:
            await self._blackboards(branch).append_branch_log(entry)
        except BlackboardError:
            logger.warning("the branch log of %s did not take: %s", branch, content, exc_info=True)

    def _ports(self, slot: int) -> tuple[int, int]:
        first = self._limits.port + slot * self._limits.ports
        return first, first + self._limits.ports - 1


#: The ledger Forge's loop and FlyDSL rewrite keep in each experiments directory (``kernelforge.tracker.usage_ledger``):
#: the running total of the LLM calls made from it.
FORGE_LEDGER = "llm_usage.json"
#: The directories forge-loop clones its workspace into for one fan-out round (``kernelforge``'s ``LANE_ROOT_PREFIX``)
#: and removes after it: a lane's ledger is a copy of its run's, whose process records the lane's spend itself.
FORGE_LANE_PREFIX = "forge-lanes-"


def forge_spend(root: Path) -> dict[Path, Spend]:
    """What each Forge ledger under ``root`` says its runs spent on LLM calls, by ledger path."""
    spent = {}
    for directory, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if not name.startswith(FORGE_LANE_PREFIX)]
        if FORGE_LEDGER not in files:
            continue
        path = Path(directory) / FORGE_LEDGER
        try:
            ledger = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        tokens = TokenCounts(
            input=int(ledger.get("input_tokens", 0)),
            output=int(ledger.get("output_tokens", 0)),
            cache_read=int(ledger.get("cache_read_input_tokens", 0)),
            cache_write=int(ledger.get("cache_creation_input_tokens", 0)),
        )
        spent[path] = (float(ledger.get("total_cost_usd", 0.0)), tokens)
    return spent


def _ordinal(place: int) -> str:
    digits = f"0{place}"
    return f"{place}{'th' if digits[-2] == '1' else {'1': 'st', '2': 'nd', '3': 'rd'}.get(digits[-1], 'th')}"


def _fell(now: Spend, before: Spend) -> bool:
    return now[0] < before[0] or any(getattr(now[1], f.name) < getattr(before[1], f.name) for f in fields(now[1]))


def _report_failure(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.error("the dev sandbox watch failed", exc_info=task.exception())


def _cwd(held: _Lease, cwd: str | None) -> Path:
    if not cwd:
        return held.sandbox.root
    if not Path(cwd).is_absolute():
        raise InvalidParamsError(f"cwd must be an absolute path, not {cwd!r}")
    return Path(cwd)


def _caches(root: Path) -> dict[str, str]:
    return {name: str(root / directory) for name, directory in CACHE_DIRS.items()}


def local_dev_sandboxes(
    worktrees: WorktreeFor,
    processes: Processes | None,
    limits: DevLimits = DevLimits(),
    choose: Callable[[], SandboxIsolation] = sandbox_isolation,
) -> SandboxFor:
    """Sandboxes on this host, importing the source of every component the branch's worktree holds. Where bubblewrap
    can sandbox an agent here (asked once, at the first lease, of ``choose``), each runs in one that writes the
    lease's root only: the worktree, what its links point at and its repository
    (:func:`~hyperloom.specialist.launch.launch_env.worktree_git_dirs`) are read-only, as the specialist edits
    its worktree, never a lease's command. Else each runs as before, with the image's installed frameworks protected.
    A worktree that holds the operator's own checkout runs with the checkout's paths moved onto it (:func:`_onto_tree`).

    Raises:
        IsolationRefused: In a hosted run, where bubblewrap cannot sandbox an agent.
    """

    chosen: list[SandboxIsolation] = []
    protected: list[FrameworkProtection] = []

    def sandbox(branch: str, lease: BranchLease) -> LocalAgentSandbox:
        if not chosen:
            chosen.append(choose())
        isolation, base_env, lease_env = chosen[0], {**os.environ, **lease.env}, lease.env
        worktree, niceness = worktrees(branch), limits.niceness
        sources = _sources(worktree)
        if (onto := _onto_tree(worktree)) is not None:
            base_env, lease_env = onto(base_env), onto(lease_env)
        if isinstance(isolation, BwrapIsolation):
            paths = SandboxPaths(readable=(worktree.path, *worktree.linked, *worktree_git_dirs(worktree.admin)))
            forwarded = forwarded_env(os.environ)
            return LocalAgentSandbox(
                lease.gpu_ids,
                sources,
                lease.root,
                processes,
                branch,
                base_env,
                niceness=niceness,
                isolation=isolation,
                paths=paths,
                forwarded=forwarded,
                lease_env=lease_env,
            )
        if not protected:
            protected.append(framework_protection())
        return LocalAgentSandbox(
            lease.gpu_ids, sources, lease.root, processes, branch, base_env, niceness=niceness, frameworks=protected[0]
        )

    return sandbox


def _onto_tree(worktree: BranchWorktree) -> Callable[[Mapping[str, str]], dict[str, str]] | None:
    """What moves an environment onto ``worktree``'s copy of the operator's checkout, when its base laid one out: the
    names the operator's script reads the checkout by, as this session set them, and its pins, as the session's blob
    names them (:func:`~hyperloom.common.env_safety.operator_extra_env`), added, and every path into the checkout or
    the session's snapshot of it moved into the worktree; ``None`` for any other worktree."""

    held = [
        name for name, layout in COMPONENT_LAYOUTS.items() if layout.source_base == TREE_BASE and worktree.holds(name)
    ]
    if not held:
        return None
    roots = (name for component in held for name in framework_root_env_names(component))
    named = {**{name: os.environ[name] for name in roots if name in os.environ}, **operator_extra_env()}
    moves = session_tree().moves_to(worktree.path)
    return lambda env: relocate({**env, **named}, moves)


def hosted_dev_sandboxes(worktrees: WorktreeFor, branch_dir: Callable[[str], Path]) -> SandboxFor:
    """The leased ``dev`` sandboxes of the hosted backend, importing what :func:`local_dev_sandboxes` imports, each
    rooted on the shared storage at ``dev/<lease id>`` below the branch's directory, ``branch_dir`` gives."""

    def sandbox(branch: str, lease: BranchLease) -> RemoteAgentSandbox:
        if not isinstance(lease, HostedBranchLease):
            raise TypeError(f"lease {lease.lease_id} holds no hosted sandbox")
        return RemoteAgentSandbox(
            lease.sandbox,
            branch_dir(branch) / DEV_DIR / lease.lease_id,
            _sources(worktrees(branch)),
            len(lease.gpu_ids),
            forwarded_env(os.environ),
            lifetime_s=lease.lifetime_sec,
        )

    return sandbox


def _sources(worktree: BranchWorktree) -> tuple[Path, ...]:
    """The source directory of every component ``worktree`` holds, each once."""

    sources = (worktree.source_dir(component) for component in COMPONENT_LAYOUTS if worktree.holds(component))
    return tuple(dict.fromkeys(sources))


# -- the MCP tools --------------------------------------------------------------------------------------------------

_STRING, _INTEGER, _NUMBER = "string", "integer", "number"
_COMMAND = {"type": _STRING, "minLength": 1, "description": "A bash command."}
_CWD = {"type": _STRING, "description": "An absolute directory to run in; the lease's root when omitted."}
_LINES = {"type": _INTEGER, "minimum": 1, "maximum": 2000, "description": f"Lines of output returned ({LINES})."}


def _schema(properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def register_dev_sandbox_tools(
    server: McpServer, *, leases: DevLeases, home: asyncio.AbstractEventLoop | None = None
) -> None:
    """Register the five dev sandbox tools; ``home`` is the session's loop, which ``leases`` live on (the service
    answers each call on a loop of its own). Without it, calls run on the caller's loop."""

    for build in (_lease_tool, _run_tool, _start_tool, _read_tool, _release_tool):
        tool = build(leases)
        server.register(
            tool.name,
            description=tool.description,
            schema=tool.schema,
            handler=_handler(home, tool.call),
        )


#: A dev sandbox tool's call, on the calling branch with the call's arguments.
_DevCall = Callable[[str, dict[str, Any]], Coroutine[Any, Any, Any]]


@dataclass(frozen=True)
class _DevTool:
    name: str
    description: str
    schema: dict[str, Any]
    call: _DevCall


def _lease_tool(leases: DevLeases) -> _DevTool:
    most, longest = leases.limits.short_max_s / MINUTE, leases.limits.long_max_s / MINUTE
    terms = (
        "short (default): taken back when idle or when tests queue for its cards; long: "
        "kept while a process it started runs, until it expires."
    )
    if leases.limits.shared:
        terms = (
            "Both terms are interruptible. Short (default): one slice. Long: slices of up to "
            f"{leases.limits.shared_slice_s / MINUTE:g} min renew automatically while a process runs and no test waits. "
            f"A queued test takes the card when idle or forces shutdown within {leases.limits.shared_grace_s:g} s. "
            "Checkpoint frequently. expires_in_s covers the first slice, max_lifetime_s the whole request."
        )
    return _DevTool(
        "dev_sandbox_lease",
        "Lease cards of your own for a while, to check a change runs and time a kernel before a full test, or, as a "
        "long lease, to run a tool for hours (a Forge fusion or rewrite); refused while tests wait for cards. Its "
        "results never enter the gate. Asking for more cards than are free gives you those that are, up to "
        f"{leases.limits.partial_cards}: cards in the answer is how many you got. A sandbox may take minutes to "
        "start: while this answers starting, call it again. Refused because all are lent out, you are put in line and "
        "told your place: keep working and call it again; a lease given back is held for the first in line for a few "
        "minutes.",
        _schema(
            {
                "cards": {"type": _INTEGER, "minimum": 1, "description": f"How many cards ({leases.limits.cards})."},
                "minutes": {
                    "type": _NUMBER,
                    "exclusiveMinimum": 0,
                    "description": f"How long, at most {most:g} short or {longest:g} long (the most).",
                },
                "term": {
                    "type": "string",
                    "enum": [term.value for term in LeaseTerm],
                    "description": terms,
                },
            }
        ),
        lambda branch, a: leases.lease(
            branch, a.get("cards", leases.limits.cards), a.get("minutes", math.inf), _term(a)
        ),
    )


def _term(arguments: dict[str, Any]) -> LeaseTerm:
    try:
        return LeaseTerm(arguments.get("term", LeaseTerm.SHORT.value))
    except ValueError as error:
        raise InvalidParamsError(f"term is short or long, not {arguments.get('term')!r}") from error


def _run_tool(leases: DevLeases) -> _DevTool:
    run_s = leases.limits.run_s
    return _DevTool(
        "dev_sandbox_run",
        f"Run a command in your dev sandbox to its end, at most {run_s:g} s; its output's last lines.",
        _schema({"command": _COMMAND, "cwd": _CWD, "timeout_s": {"type": _NUMBER}, "lines": _LINES}, ("command",)),
        lambda branch, a: leases.run(branch, a["command"], a.get("cwd"), a.get("timeout_s", run_s)),
    )


def _start_tool(leases: DevLeases) -> _DevTool:
    properties = {"command": _COMMAND, "cwd": _CWD}
    if leases.limits.shared:
        properties["forge_loop_args"] = {
            "type": "array",
            "items": {"type": _STRING},
            "description": (
                "For a long shared lease, pass fresh forge-loop arguments instead of command and cwd, including "
                "--workspace and its absolute directory below the lease root. The runtime handles pause and --resume."
            ),
        }

    async def start(branch: str, args: dict[str, Any]) -> Started:
        if "forge_loop_args" in args:
            if "command" in args or "cwd" in args:
                raise InvalidParamsError("forge_loop_args replaces command and cwd")
            return await leases.start_forge(branch, args["forge_loop_args"])
        if "command" not in args:
            raise InvalidParamsError("provide command or forge_loop_args")
        return await leases.start(branch, args["command"], args.get("cwd"))

    return _DevTool(
        "dev_sandbox_start",
        "Start a command in your dev sandbox in the background (a server, a longer benchmark).",
        _schema(properties, () if leases.limits.shared else ("command",)),
        start,
    )


def _read_tool(leases: DevLeases) -> _DevTool:
    notice = " A queued test also ends the wait with a notice to yield." if leases.limits.shared else ""
    return _DevTool(
        "dev_sandbox_read",
        f"Wait, at most {leases.limits.read_s:g} s, until a started process exits or its output matches until; "
        f"its state and output's last lines.{notice}",
        _schema(
            {
                "process": {"type": _INTEGER, "minimum": 1},
                "wait_s": {"type": _NUMBER, "minimum": 0},
                "until": {"type": _STRING, "description": "A regular expression to wait for in the output."},
                "lines": _LINES,
            },
            ("process",),
        ),
        lambda branch, a: leases.read(branch, a["process"], a.get("wait_s", 0.0), a.get("until")),
    )


def _release_tool(leases: DevLeases) -> _DevTool:
    return _DevTool(
        "dev_sandbox_release",
        "Kill everything in your dev sandbox and give its cards back.",
        _schema({}),
        lambda branch, a: leases.release(branch),
    )


def _handler(home: asyncio.AbstractEventLoop | None, call: _DevCall) -> Callable[[dict[str, Any], CallContext], Any]:
    async def handle(arguments: dict[str, Any], ctx: CallContext) -> dict[str, Any]:
        done = asdict(await on_home_loop(home, call(ctx.principal.branch, arguments)))
        if "output" in done:
            done["output"] = "\n".join(done["output"].splitlines()[-arguments.get("lines", LINES) :])
        return done

    return handle


__all__ = [
    "CACHE_DIRS",
    "DevLeases",
    "DevLimits",
    "DevRefused",
    "DevSandbox",
    "LeaseSource",
    "SandboxFor",
    "Starting",
    "forge_spend",
    "hosted_dev_sandboxes",
    "local_dev_sandboxes",
    "register_dev_sandbox_tools",
]
