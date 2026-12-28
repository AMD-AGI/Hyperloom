# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How an agent is launched: as another account, in a bubblewrap sandbox, or unconfined as before.

There is no switch. :func:`choose_agent_isolation` takes the account tier (:class:`AccountIsolation`) when
``HYPERLOOM_SPECIALIST_USER`` names an account this process can start a child as and later signal, else bubblewrap
(:class:`BwrapIsolation`) when its probe passes. When neither works, a launch that must be isolated refuses with
:class:`IsolationRefused`, naming the reasons of both; any other launch runs unconfined as before
(:class:`NoIsolation`, carrying both reasons). A launch that runs unconfined says so itself
(:func:`unconfined_launch`): the process's one WARNING the first time, then one INFO line for each new reason.

Isolation is required for a specialist wherever ``HYPERLOOM_SPECIALIST_USER`` is set. An agent sandbox's commands
(:func:`choose_sandbox_isolation`) never run as an account, and neither do a local test sandbox's processes no account
was named for (:func:`choose_test_isolation`); both run unconfined where bubblewrap cannot run them.

A run uses the ``bwrap`` on ``PATH``, and the probe refuses a setuid one. The probe is
:func:`hyperloom.common.isolation.bwrap.bwrap_probe`: once per process for each binary, interpreter, ids, namespaces and
user-namespace sysctls, and an answer that did not come in time is not kept.

Where the root mount cannot be bound, the probe picks the first ``unshare`` tier its canary holds under: ``unshare
--mount`` (root), else ``unshare --user --map-current-user --mount --propagation private`` (an app that is not root,
on a node that lets it make user namespaces). Under the second tier every launch has a user namespace of its own, so a
sandbox whose commands join a holder's namespaces (agent and dev sandboxes, local tests) cannot use it, while
specialists run under it.

Under bubblewrap the agent is the app's own kernel uid, confined by its namespaces and an empty root: no app-side trust
may derive from the ownership, mode, mtime or content of a path the agent can write.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from hyperloom.common.isolation.bwrap import NO_JOIN, BwrapPolicy, BwrapPolicyError, BwrapProbe, bwrap_probe
from hyperloom_common.env import env_str

from hyperloom.common.env_safety import (
    SPECIALIST_USER_ENV,
    RunAs,
    RunAsError,
    missing_launch_capabilities,
    resolve_run_as,
)
from hyperloom_common.credential_names import is_credential_env_name

__all__ = [
    "ACCOUNT",
    "BWRAP",
    "NONE",
    "REFUSED",
    "SANDBOX_ACCOUNT",
    "TEST_ACCOUNT",
    "AccountIsolation",
    "AgentIsolation",
    "BwrapIsolation",
    "IsolationRefused",
    "NoIsolation",
    "bwrap_isolation",
    "choose_agent_isolation",
    "choose_sandbox_isolation",
    "choose_test_isolation",
    "isolation_required",
    "unconfined_launch",
]

log = logging.getLogger(__name__)

#: The account tier's reason for an agent sandbox, whose commands run as the app's own account.
SANDBOX_ACCOUNT = "an agent sandbox runs its commands as the app's own account"
#: The account tier's reason for a local test sandbox whose provider names no account for its processes.
TEST_ACCOUNT = "a test sandbox runs as the app's own account where its provider names none for it"
#: What a WARNING says of agents that run unconfined.
UNCONFINED = "run unconfined on this host, as before: they can read this account's files and credentials"

#: How a launch is isolated, as the report names it.
ACCOUNT = "account"
BWRAP = "bwrap"
NONE = "none"
REFUSED = "refused"


class IsolationRefused(RunAsError):
    """No tier can isolate an agent that must be. A :class:`RunAsError`, so every launch path that refuses on one
    refuses on this. ``transient``: bubblewrap's probe gave no answer in time, so a later attempt may succeed."""

    def __init__(self, reasons: Sequence[str], *, transient: bool = False) -> None:
        self.reasons = tuple(reasons)
        self.transient = transient
        super().__init__("agents cannot be isolated on this host: " + "; ".join(self.reasons))


@dataclass(frozen=True)
class AccountIsolation:
    """The agent runs as ``run_as``, another account."""

    run_as: RunAs
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class BwrapIsolation:
    """The agent runs in a bubblewrap sandbox with the probed bubblewrap; ``notes`` say why not as an account."""

    probe: BwrapProbe
    notes: tuple[str, ...] = ()

    @property
    def shown(self) -> str:
        """``X.Y.Z PATH`` of the bubblewrap in use."""
        version = ".".join(map(str, self.probe.version or ()))
        return f"{version} {self.probe.path}"

    def launch(
        self,
        argv: Sequence[str],
        policy: BwrapPolicy,
        env: Mapping[str, str],
        *,
        marks: Sequence[str] = (),
        status_fd: int | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        """``argv`` in ``policy``'s sandbox: the bubblewrap command line, and the environment to start it with.

        The variables ``marks`` names leave ``env`` and are set inside with ``--setenv``, so bubblewrap's own
        processes carry no mark and a reaper's TERM reaches only the sandbox (their values show in bubblewrap's
        command line: never a secret). ``--die-with-parent`` is kept only on the main thread: it follows the thread
        that starts bubblewrap, and one that ends first would SIGKILL the sandbox with no grace.

        Raises:
            IsolationRefused: ``policy`` names a problem for this bubblewrap's version (nothing was started).
            ValueError: a mark's name is secret-shaped.
        """
        secret = [name for name in marks if is_credential_env_name(name)]
        if secret:
            raise ValueError(f"marks show in bubblewrap's command line, so never a secret: {', '.join(secret)}")
        child_env = dict(env)
        moved = tuple((name, child_env.pop(name)) for name in marks if name in child_env)
        on_main = threading.current_thread() is threading.main_thread()
        policy = dataclasses.replace(
            policy,
            marks=(*policy.marks, *moved),
            die_with_parent=policy.die_with_parent and on_main,
        )
        try:
            return policy.argv(self.probe, argv, status_fd=status_fd), child_env
        except BwrapPolicyError as refused:
            raise IsolationRefused(refused.problems) from None


@dataclass(frozen=True)
class NoIsolation:
    """Unconfined, as before: a launch that need not be isolated, where no tier works. ``reasons`` name both tiers';
    ``transient``: bubblewrap's probe gave no answer in time, so this holds for this launch only and a later attempt
    may succeed."""

    reasons: tuple[str, ...]
    transient: bool = False

    @property
    def why(self) -> str:
        """The reasons as one line."""
        return "; ".join(self.reasons)


AgentIsolation = AccountIsolation | BwrapIsolation | NoIsolation


@dataclass
class _Process:
    """What this process was told at start-up and what it has logged (``warned_unconfined``: the WARNING that agents
    run unconfined)."""

    logged: set[str] = field(default_factory=set)
    warned_unconfined: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


_STATE = _Process()


def _log_once(level: int, message: str) -> None:
    with _STATE.lock:
        if message in _STATE.logged:
            return
        _STATE.logged.add(message)
    log.log(level, "%s", message)


def _warn_unconfined(message: str) -> None:
    """Log ``message`` as this process's one WARNING that agents run unconfined, or at INFO once one was."""
    with _STATE.lock:
        first, _STATE.warned_unconfined = not _STATE.warned_unconfined, True
    _log_once(logging.WARNING if first else logging.INFO, message)


def _configured(user: str | None) -> str:
    return ((env_str(SPECIALIST_USER_ENV) if user is None else user) or "").strip()


def isolation_required(user: str | None = None) -> bool:
    """Whether a specialist launched now must be isolated: with an account configured (``user``, default
    ``HYPERLOOM_SPECIALIST_USER``)."""
    return bool(_configured(user))


def _account(name: str) -> tuple[RunAs | None, str]:
    """The account to run the agent as, or why there is none (the checks of the launch paths' account test)."""
    if not name:
        return None, f"{SPECIALIST_USER_ENV} is not set"
    try:
        run_as = resolve_run_as(name)
    except RunAsError as exc:
        return None, str(exc)
    if run_as is None:
        return None, f"{SPECIALIST_USER_ENV} is not set"
    missing = missing_launch_capabilities()
    if missing:
        return None, f"running a specialist as another user needs root or {', '.join(missing)}"
    return run_as, ""


def _bwrap(known: BwrapProbe | None = None) -> BwrapProbe:
    """The probe of the bubblewrap on ``PATH``. The probe is the module's :func:`bwrap_probe`, looked up at the call,
    the one source of every answer, unless ``known`` is a failing answer the caller already has for this bubblewrap (a
    test sandbox whose own paths it cannot bind safely, :func:`choose_test_isolation`). A ``known`` answer that would
    launch is never taken: only the probe says a bubblewrap may launch."""
    if known is None or known.ok:
        return bwrap_probe()
    return known


def _bwrap_reasons(found: BwrapProbe) -> tuple[str, ...]:
    """The probe's problems, each naming the bubblewrap where its own line does not."""
    where = ", ".join(str(part) for part in (found.path, found.version and ".".join(map(str, found.version))) if part)
    prefix = f"bubblewrap ({where}): " if where else "bubblewrap: "
    return tuple(line if line.startswith("bubblewrap") else prefix + line for line in found.problems)


def _unaccounted(
    account_reason: str, *, required: bool, warn: bool, known: BwrapProbe | None = None, joins: bool = False
) -> BwrapIsolation | NoIsolation:
    """Bubblewrap, else a refusal (``required``) or unconfined; ``warn`` logs once that an account was asked for;
    ``joins``: the launches join a :class:`~hyperloom.common.isolation.bwrap.Holder`'s namespaces, which a bubblewrap that runs
    each launch in a user namespace of its own (:attr:`~hyperloom.common.isolation.bwrap.BwrapProbe.joins`) cannot."""
    note = f"running them as an account: {account_reason}"
    found = _bwrap(known)
    if joins and found.ok and not found.joins:
        found = dataclasses.replace(found, problems=(NO_JOIN,))
    if found.ok:
        if warn:
            _log_once(logging.WARNING, f"agents run under bubblewrap: {note}")
        return BwrapIsolation(found, (note,))
    reasons = (note, *_bwrap_reasons(found))
    if required:
        raise IsolationRefused(reasons, transient=found.transient)
    _log_once(logging.INFO, "agents cannot run under bubblewrap here: " + "; ".join(reasons[1:]))
    return NoIsolation(reasons, transient=found.transient)


def choose_agent_isolation(user: str | None = None) -> AgentIsolation:
    """How to launch a specialist now (see the module doc). ``user`` defaults to ``HYPERLOOM_SPECIALIST_USER``.

    Raises:
        IsolationRefused: The specialist must be isolated and neither tier works here.
    """
    name = _configured(user)
    run_as, reason = _account(name)
    if run_as is not None:
        return AccountIsolation(run_as)
    return _unaccounted(reason, required=isolation_required(name), warn=bool(name))


def choose_sandbox_isolation(*, known: BwrapProbe | None = None) -> BwrapIsolation | NoIsolation:
    """How to launch an agent sandbox's commands now: bubblewrap, else unconfined. ``known`` as for
    :func:`choose_test_isolation` (a sandbox whose own paths bubblewrap cannot bind safely,
    :class:`~hyperloom.specialist.agent_sandbox.LocalAgentSandbox`)."""
    return _unaccounted(SANDBOX_ACCOUNT, required=False, warn=False, known=known, joins=True)


def choose_test_isolation(*, known: BwrapProbe | None = None) -> BwrapIsolation | NoIsolation:
    """How to launch the processes of a local test sandbox no account was named for (the server a branch's patches
    run in): bubblewrap, else unconfined. ``known``: the probe's answer as the caller already has it (one whose problems
    say why this sandbox's own paths cannot be bound safely, :meth:`~hyperloom.sandbox.confined.SandboxConfiner.confine`),
    decided as a fresh probe's would be; one with no problems is not taken, and the probe is asked instead."""
    return _unaccounted(TEST_ACCOUNT, required=False, warn=False, known=known, joins=True)


def bwrap_isolation() -> BwrapIsolation | NoIsolation:
    """Bubblewrap alone, for a launcher with an account tier of its own (a native compile), which decides what to do
    without it; where its probe finds a problem, :class:`NoIsolation` naming bubblewrap's reasons, ``transient`` where
    the probe gave no answer in time."""
    found = _bwrap()
    return BwrapIsolation(found) if found.ok else NoIsolation(_bwrap_reasons(found), found.transient)


def unconfined_launch(isolation: NoIsolation) -> None:
    """Say that an agent was just launched unconfined, as ``isolation`` says why: this process's one WARNING that agents
    run unconfined when nothing said it yet, else one INFO line for each reason."""
    _warn_unconfined(f"agents {UNCONFINED} ({isolation.why})")
