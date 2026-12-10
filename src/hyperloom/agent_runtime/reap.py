# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The reap loop: poll an agent CLI until it finishes, falls silent or reaches its deadline, and kill its tree.

Whoever launched the CLI hands :func:`reap` the process, what to watch (:class:`~.reap_watch.ReapWatch`) and how
(:class:`ReapPolicy`); a stale or timed-out CLI is killed through :func:`kill_tree_of` before :func:`reap` returns.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from typing import Any

from hyperloom.common.deadline import CancelScope, current_cancel_scope
from hyperloom.common.deadline import Deadline
from hyperloom_common.proctree import STOP_GATE_POLL_SECONDS, collect_tree, kill_tree

from .launch_env import SandboxedProcess, agent_pid
from .reap_watch import ReapWatch, cli_alive

__all__ = [
    "UNBOUNDED_REAP_CAP_SEC",
    "ExecutionCleanupUnconfirmed",
    "ReapKillUnconfirmed",
    "ReapPolicy",
    "kill_tree_of",
    "raise_if_cancelled",
    "reap",
]

#: How long the reaper waits on a CLI nobody bounded, matching the largest deadline a specialist dispatch hands down.
UNBOUNDED_REAP_CAP_SEC: float = 4 * 60 * 60.0


class ExecutionCleanupUnconfirmed(RuntimeError):
    """Physical cleanup did not acknowledge release of an execution's resources.
    Raised so the caller can act on it, and kept by whoever records the
    execution as a LEAD FOR AN OPERATOR; it is not expressed as retained
    admission capacity. Nothing probes it: a served process is setsid'd by
    design, so it leaves the group its spawn created, and three attempts to
    prove a lane free from identities like this one were refuted in review.
    What it is still good for is telling a human where to start looking when a
    process is suspected alive.

    Attributes:
        result: The outcome the raise site had reached, for the caller's record; None where it has none.
        tree_pgid: Process group whose teardown went unconfirmed, or None when
            the raise site has no local group to name -- a cleanup that failed
            before any process existed.
    """

    def __init__(
        self,
        message: str,
        *,
        result: Any = None,
        tree_pgid: int | None = None,
    ) -> None:
        super().__init__(message)
        self.result = result
        self.tree_pgid = tree_pgid


class ReapKillUnconfirmed(ExecutionCleanupUnconfirmed):
    """The reap loop's stale or deadline kill went unconfirmed; ``outcome`` is the result the loop decided on."""

    def __init__(self, message: str, *, outcome: dict[str, Any], tree_pgid: int | None) -> None:
        super().__init__(message, tree_pgid=tree_pgid)
        self.outcome = outcome


@dataclass(frozen=True)
class ReapPolicy:
    """How the reaper polls a CLI and how long it may be silent.

    Attributes:
        poll_interval_seconds: How often the reaper polls the done files, the process and its liveness.
        quiet_window_seconds: Liveness window for the CLI's output, as :func:`~.reap_watch.cli_alive` reads it. A
            process that never writes any output is reaped after this window. After output has appeared, its mtime
            can refresh the liveness clock for one window before the subsequent stale window expires, yielding about
            two windows of silence before reap.
        extension_seconds: Read every poll: seconds the kill instant has moved past the deadline since the CLI
            started. None: it never moves.
        while_running: Awaited every poll the CLI is still running, with the seconds since it started.
    """

    poll_interval_seconds: float
    quiet_window_seconds: float
    extension_seconds: Callable[[], float] | None = None
    while_running: Callable[[float], Awaitable[None]] | None = None


def raise_if_cancelled(scope: CancelScope | None) -> None:
    """Raise ``CancelledError`` with the scope's reason once the action's cancel scope is cancelled."""
    if scope is not None and scope.cancelled:
        raise CancelledError(scope.reason)


async def _sleep_unless_cancelled(scope: CancelScope | None, seconds: float) -> None:
    """Sleep ``seconds``, raising within :data:`STOP_GATE_POLL_SECONDS` of ``scope`` being cancelled.

    The dispatcher's cancel grace budgets that one poll for noticing a cancel, whatever interval the caller waits on.
    """
    until = time.monotonic() + seconds
    while (left := until - time.monotonic()) > 0:
        raise_if_cancelled(scope)
        await asyncio.sleep(min(left, STOP_GATE_POLL_SECONDS))
    raise_if_cancelled(scope)


async def reap(
    proc: Any,
    watch: ReapWatch,
    policy: ReapPolicy,
    *,
    deadline: Deadline | None,
    started: float,
) -> dict[str, Any]:
    """Poll the subprocess until it finishes, stalls, or times out.

    Each tick checks (in order): a done-file at any candidate path (graceful exit with a short grace window),
    natural process exit, activity staleness (process.log or the dsh session log, unless the CLI waits on a tool it
    started; see :func:`~.reap_watch.cli_alive`), and the hard wall-clock cap. A stale or timed-out run is killed via
    :func:`kill_tree_of` once the loop ends; an unconfirmed kill raises :class:`ReapKillUnconfirmed`.

    Args:
        proc (Any): The running agent subprocess — a ``subprocess.Popen``. Only ``poll`` / ``returncode`` / ``pid``
            are used.
        watch (ReapWatch): The task workspace and its done-file candidates.
        policy (ReapPolicy): How often to poll, how long the CLI may be silent, and the caller's per-poll hooks.
        deadline (Deadline | None): Absolute instant to kill at; ``None``
            falls back to :data:`UNBOUNDED_REAP_CAP_SEC` from spawn.
        started (float): ``time.monotonic()`` value at spawn time.

    Returns:
        dict[str, Any]: Outcome with ``exit_code``, ``elapsed``, ``timed_out``, ``stale_heartbeat``, ``error``.
    """
    outcome: dict[str, Any] = {
        "exit_code": None,
        "elapsed": 0.0,
        "timed_out": False,
        "stale_heartbeat": False,
        "error": "",
    }
    # An unbounded caller still gets a finite instant.
    hard_stop = deadline if deadline is not None else Deadline.after(UNBOUNDED_REAP_CAP_SEC, now=started)
    last_heartbeat_seen: float = started
    scope = current_cancel_scope()

    while True:
        await _sleep_unless_cancelled(scope, policy.poll_interval_seconds)
        now = time.monotonic()
        elapsed = now - started
        outcome["elapsed"] = elapsed

        # done.json appeared — graceful exit with up to 30s grace.
        if any(p.exists() for p in watch.done_files):
            await _reap_after_done_file(proc, now, scope)
            outcome["elapsed"] = time.monotonic() - started
            break

        # Process exited on its own.
        if proc.poll() is not None:
            break

        if policy.while_running is not None:
            await policy.while_running(elapsed)

        # Liveness check, the rule ``poll`` applies too: alive while the CLI's output changed within the window, or
        # while it waits on a tool it started after that output. The hard wall-clock cap below still bounds a
        # hung subprocess, a tool in flight included.
        window = policy.quiet_window_seconds
        if await asyncio.to_thread(
            cli_alive, watch.workspace, agent_pid(proc), window_sec=window, now_unix=time.time()
        ):
            last_heartbeat_seen = now

        if (now - last_heartbeat_seen) > policy.quiet_window_seconds:
            outcome["stale_heartbeat"] = True
            outcome["error"] = (
                f"heartbeat stale for {now - last_heartbeat_seen:.0f}s (> {policy.quiet_window_seconds:.0f}s threshold)"
            )
            break

        # Hard stop — the extension is re-read every poll so one granted mid-run actually moves the kill instant.
        extension = policy.extension_seconds() if policy.extension_seconds is not None else 0.0
        if now >= hard_stop.at + extension:
            outcome["timed_out"] = True
            outcome["error"] = f"specialist subprocess killed {elapsed:.0f}s in, at its deadline"
            break

    if outcome["stale_heartbeat"] or outcome["timed_out"]:
        try:
            kill_tree_of(proc)
        except ExecutionCleanupUnconfirmed as exc:
            raise ReapKillUnconfirmed(str(exc), outcome=outcome, tree_pgid=exc.tree_pgid) from exc
        outcome["elapsed"] = time.monotonic() - started
    outcome["exit_code"] = proc.returncode
    return outcome


async def _reap_after_done_file(proc: Any, now: float, scope: CancelScope | None) -> None:
    """Give a process that wrote its done-file up to 30s from ``now`` to exit, then kill it."""
    grace_until = now + 30.0
    while time.monotonic() < grace_until and proc.poll() is None:
        await _sleep_unless_cancelled(scope, 2.0)
    raise_if_cancelled(scope)
    # Still alive after grace — reap it so no orphaned subprocess leaks.
    if proc.poll() is None:
        kill_tree_of(proc)


def kill_tree_of(proc: Any) -> bool:
    """Confirm teardown of the live specialist tree before releasing ownership.

    A sandbox's agent is asked first (:meth:`SandboxedProcess.stop_agent`): a SIGTERM to bubblewrap would end it
    without its own stop.
    """
    if isinstance(proc, SandboxedProcess):
        stopped, proc = proc.stop_agent(), proc.process
        if stopped:
            return True
    if proc.poll() is not None:
        # A re-parented descendant can outlive its root and old process group.
        raise ExecutionCleanupUnconfirmed(
            f"specialist pid={proc.pid}: exited root has no verifiable tree", tree_pgid=proc.pid
        )
    try:
        tree = collect_tree([proc.pid])
        if not any(pid == proc.pid for pid, _ in tree.members) or not kill_tree(tree):
            raise ExecutionCleanupUnconfirmed(
                f"specialist pid={proc.pid}: tree cleanup unconfirmed", tree_pgid=proc.pid
            )
        proc.wait(timeout=1.0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExecutionCleanupUnconfirmed(
            f"specialist pid={proc.pid}: tree cleanup failed: {exc}", tree_pgid=proc.pid
        ) from exc
    return True
