# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The session commands of ``hyperloom`` (and ``hyperloom-multibranch``): command-line entry for a session.

``run`` takes the fixed workload, the wall-clock budget and the hard limits the judge works within. Of the workload only ``--model`` is
required: the other options take the values :mod:`~hyperloom.cli.run_defaults` gives, logged with where each
came from. ``--workload`` names the workload
kind: ``inferencex`` takes ``--isl`` and ``--osl``, and ``agentx`` refuses them, as the trace it replays fixes its
requests; either takes ``--ep``, the expert-parallel size its server runs at; ``agentx`` takes
``--agentx-duration-sec``, the trace window its tests replay (the measuring harness's default when not given), and
``--agentx-objective``, the axis it is graded on (``p50_interactivity`` when not given, or
``total_token_throughput``), and ``inferencex`` refuses both. An agentx session serves its
model in the image the session runs on, and a ``--model`` that is a directory is recorded by its
resolved path, which its benchmark pins. An operator environment whose ``HYPERLOOM_AGENTX`` says otherwise than
``--workload``, or that names a benchmark YAML in ``HYPERLOOM_BENCHMARK_CONFIG``, is refused.
``--boot-budget-sec`` (at most 6 h; the round raises the server's own start timeout above it) is how long, at least,
a test's server may take to be ready: it only lengthens, so a test runs for its trace window, if any, half an hour more
and that budget when that is longer than its default timeout, and a boot may take the budget when that is longer than
half of the timeout.
``--max-gpu-hours`` caps the GPU hours the session uses, tests' GPU time plus card time any lease holds: EXPLORE ends
with ``gpu_hours_exhausted`` once only FINAL's share is left, and FINAL still runs.
``--max-llm-usd`` caps the dollars the session's LLM calls cost: EXPLORE
ends with ``llm_budget_exhausted`` once their recorded spend reaches it, and FINAL still runs. Each call is priced from
the price sheet, cached tokens at cache rates: a specialist launch's calls from its log when the launch ends, a launch
cut short, lost or stopped included, so the stop can come up to one launch late, and each call of the scheduler's own
judge, patch resolver and the rule gate's fix critic as it returns. A cap is a usage error when the price sheet has no
rate for the model the specialists run on or the one the judge, the patch resolver and the fix critic ask, whose calls
would record tokens only.
``--playbook`` says which scheduling playbook the session plays from the RSI archive ``HYPERLOOM_RSI_ARCHIVE`` names:
``champion``, ``challenger``, which plays the oldest playbook on trial in the pool beside it and the champion while
none is, or ``auto`` (the default), a challenger session when the session's id draws it, half of them, so the
playbooks on trial are played without anyone asking; the manifest fingerprint and the session's manifest record the
label under ``playbook`` in
``policy_versions``, and a challenger's fallback to the champion under ``playbook_fallback``. Under
``HYPERLOOM_RSI_WRITE_ONLY=1`` the session plays none and is judged as before the RSI: no stall evidence, safety
envelope or probation.
Each ``--autonomous-agent SOURCE`` opens one branch where EXPLORE starts, after the user's directions and within
``--max-branches``, whose specialist runs that third-party agent end to end in a sandbox of its own; a source that
carries credentials in its URL is a usage error. ``--agent-directions FILE`` names a directions map that is split, after
PRELUDE, into disjoint shares, one per component agent (an agent an installed adapter recognises), each its
``component.plan``; a map with no directions, or one given with no agent, is a usage error. Without one, two or more
component agents split the map of a dossier pass, one run of the first on a mapping branch EXPLORE opens beside the
others, for at most ``--agent-dossier-minutes`` (default 90), or, when it gives none or the minutes are 0, a map the
adapter generates from the root's profile (its op shares, else its kernel shares); each share then opens as a branch of
its own, when it still has ``--agent-share-minutes`` (default 63, 0 for always) to its cutoff, the least in which a
component agent runs one iteration. A negative or non-finite value of either, as of any other limit, is a usage error.
``--agent-pack NAME`` names the pack those component agents run instead of the adapter's default; a name that is not
one directory, or one given with no agent, is a usage error, and a pack the agent's checkout lacks is refused when the
branch starts. The component agents are served the session's frozen base launch, resolved from the recipe sources or
``--reference-script``, and check their launch against it. ``--agent-launch FILE`` serves them that launch file
instead; a file the adapter cannot use, an unfilled template among them, a base launch record, or one given with no
agent or with ``--reference-script``, is a usage error. ``--reference-script FILE`` is the session's base launch, a
local file: a shell launch script, or a base launch record (``hyperloom-base-launch/1``) frozen elsewhere,
which the session freezes without reading any recipe source. A file that cannot serve as a base of the session's
framework is a usage error, and one on another topology than the workload's is refused when the session freezes it. ``--inferencex-commit SHA`` resolves a fresh
session's base launch from InferenceX at that commit instead of the head of its ``main``; one that is not 7 to 40 hex
digits is a usage error. Each ``--specialist-prompt`` file holds a direction the user
wrote for one specialist: its branch opens at PRELUDE's root ahead of the opening batch, counted within
``--max-branches``, its specialist sees the text in every launch prompt, and the judge neither stops it nor lowers its K
for its first judged tests; an empty or unreadable file, or more files than ``--max-branches``, is a usage error.
Each ``--reference NAME=DIR`` names a directory the specialists read as reference, such as an InferenceX checkout's
reference launches: it is copied to ``MB-reference/NAME`` before PRELUDE and the commit its checkout is on is recorded in the
manifest, so every branch reads one fixed copy and the session says which. Only an InferenceX checkout named
:data:`~hyperloom.blackboard.knowledge.reference_leads.INFERENCEX_REFERENCE` briefs the specialists on its
reference launches for the workload. A ``DIR`` that is no readable directory
in a git checkout, and a ``NAME`` given twice, are usage errors. A session never refreshes its copy; knowledge that
lands after it starts is what the next session takes. A session whose toolbox has fewer
usable cards left than one test needs ends EXPLORE with ``no_measurement_cards`` and skips FINAL. Exit codes: 0 when
the session ran its course, its wall-clock, GPU-hour or LLM budget spent included, 1 when it failed or was stopped,
``no_measurement_cards`` included, 2 on a usage error, 3 when another process holds the session a command was to run
over, 75 when a leg handed the session over or its sweep left points for the leg's time: the session, or its sweep,
has not ended, and the next leg's ``run --resume`` goes on with it. Once the session directory is in place, and for a command over an existing session once it holds the session's
lock, stdout carries the directory on one line and the ``HYPERLOOM_LAUNCH`` line a launcher harvests
(:func:`announce_session`); ``--launch-info-file PATH``, which ``run``, ``final-only`` and ``conc-sweep`` take, writes
the line's keys to PATH as JSON. Every command but ``hosted run``, ``review`` and ``inspect`` first fills what
its environment leaves unset from the checkout's ``.env`` and the kernel-agent env file install.sh wrote, if there is
one (:func:`~hyperloom.session.environment.load_operator_env`). The environment and the peers a
session needs are checked before the session directory is created (a session on this machine's cards may by then have
made the two workspace directories it takes by default, named below, and they stay), so a missing one fails the command
without leaving a session directory behind: LLM credentials that pair one provider's key with the other's endpoint or
leave no usable endpoint and key, and for roles that run on Claude a gateway whose model
catalog cannot be read or does not list their model, are refused, except by ``conc-sweep``, which calls no LLM; the
Recipe KB that PRELUDE reads warm-start leads from and CLOSE writes the final recipe back to is the KB Store's when
``KB_STORE_URL`` and ``KB_STORE_TOKEN`` are both set, one alone being refused, and without them the local one in
``multibranch`` under the local knowledge root (``KNOWLEDGE_LOCAL_ROOT``, else ``$USER_DATA_PATH/knowledge``), which
must be writable, or none for a hosted session; ``--degraded-kb``, which ``run`` and ``final-only`` take, gives the
session none and reads none of these, and ``conc-sweep`` reads none at all; the RSI archive ``HYPERLOOM_RSI_ARCHIVE``
names must be a writable directory, which a session measured on this machine's cards takes, when it is unset, as
``rsi-archive`` in its workspace, made when missing, and one measured in hosted sandboxes must set (a deployment names
its shared folder), and a command over an existing session, run with it unset, takes the one that session's manifest
records; a session's runners read the inference_suite staging from ``HYPERLOOM_RUNNER_CACHE``, this host's
directory of the runner cache, which must be writable, which a session measured in hosted sandboxes must set and one on
this machine's cards takes as ``runner-cache`` in its workspace when unset, made when missing, and publishes the
staging into once the session directory exists; the image the session runs on is named
by both ``HYPERLOOM_ACTIVE_IMAGE_REF`` and ``HYPERLOOM_ACTIVE_IMAGE_DIGEST``, one of them alone is refused, and a
session on this machine's cards given neither runs on the identity of its software stack, which must be probed in full
(:mod:`~hyperloom.session.image`), while a hosted one is refused; the application's
inference_suite tool cache must hold a staging of the InferenceX client that verifies; the framework's package must be installed in the image;
and the agent CLI the specialists run must be installed. A canonical measurement that cannot be taken fails the command
the same way once the session directory exists. ``HYPERLOOM_KB_URL`` is no longer read: a session that finds it set
says so once, as a warning in its log.
``run --measurement hosted`` measures every test in the sandboxes of a grant handed to the session in the environment
(:data:`HANDED_GRANT`, read by :mod:`hyperloom.hosted.host_info`) instead of this machine's cards: as many tests run at
once as the grant has cards and sandboxes for, and the session stops before the grant ends as ``hosted run`` does. Its
run id is ``HYPERLOOM_RUN_ID`` when set, the session's id otherwise. A missing or malformed grant variable is a usage
error naming it. Its ``--dev-leases`` and ``--autonomous-agent`` run in ``dev`` sandboxes of the grant, so they also
need the ``dev`` key (``HYPERLOOM_SANDBOX_KEY_DEV``), ``USER_DATA_PATH``, the storage the ``dev`` template mounts at
the same path, a ``dev`` template of the session's TP in ``HYPERLOOM_SANDBOX_TEMPLATES``, and a grant that fits one
lease beside a test (at least twice the TP in GPUs and two sandboxes); a usage error names what is missing or short.
``hosted run`` takes no arguments: it runs the session of the campaign spec a host injected, as
:mod:`~hyperloom.scheduling.hosted_run` maps it onto the options of ``run``, measured in the runner
sandboxes of the host's sandbox service (:mod:`~hyperloom.scheduling.hosted_peers`) or on this container's
cards, as the spec says. Started again over a run whose ``session.json`` names a session, it takes it over
(``hosted_restart_leg``): resumed to its first deadline while its baseline holds, else finished as ``final-only`` does
(a FINAL that chooses ends it ``finished_after_restart``, exit 0), or, before its baseline, closed and started again.
It tells the host the run is over -- ``final: true`` in ``exit.json`` -- once CLOSE ran, or when the spec, the
environment, agents it cannot isolate, a missing ``hosted`` package, the runner cache or an unreadable file keeps a
session from running (exit 2 for a refused spec or session, else 1); a crash leaves no ``exit.json`` and is restarted.

``--apply-gpu-power-settings``, which ``run``, ``final-only`` and ``conc-sweep`` take, lets a command that measures
on this machine's cards set the power cap and the performance level its session declares on the cards of its
visible-device mask, before it holds them to the declaration
(:func:`~hyperloom.cli.power_options.establish_declared_power`), and puts back what they were at as it
leaves, on a refusal or a stop signal too. Cards it may not set fail the command, exit 1, with nothing set, as does a
session that declares neither setting, or a fractional cap, when a command over it is given the option; ``run`` given
it with ``--measurement hosted`` is a usage error. No session keeps it: each command over a session takes it again.

``final-only SESSION_DIR`` is the emergency recovery of a session that ended before FINAL ran, and takes nothing but
that directory, ``-v``, ``--launch-info-file``, ``--degraded-kb`` and ``--apply-gpu-power-settings``: it runs FINAL
and CLOSE over what the session persisted -- the
settings and the frontier policy its manifest holds, the branches its roster and blackboard hold -- and rewrites its report, breakdown and
manifest. It
creates no session directory, so it cannot start one. It carries the stop reason that session ended with, which is
also what its exit code says: a session that did not run its course stays a failed session however FINAL goes. A
session that was killed with its machine wrote no report at all; it ends for ``killed``, and so fails too. The
search tree the session's own CLOSE archived is left as it was. It is refused with exit code 2, having written
nothing, when the directory is no session that ran, was written by another tree than this one, committed no
root or already chose in FINAL, and with exit code 3, having written nothing in it, when the session is still
running -- any process ``MB-pids.jsonl`` records, the scheduler included, still alive in this environment -- or
another run over it holds its lock file.
``run --resume SESSION_DIR`` continues such a session on its manifest's settings and no option but ``-v``,
``--launch-info-file``, ``--degraded-kb``, ``--apply-gpu-power-settings`` and ``--extend-hours N``: no PRELUDE, new
branches on the integration head,
the deadline moved by the time it was down and by those N hours. It logs the deadline it resumes up to, with a warning when that leaves
EXPLORE no time. It is refused, holds the lock and archives as ``final-only`` does, and is refused too as
:func:`resumable_run` says. Either, and ``conc-sweep SESSION_DIR``, is refused, exit 1, before it tests anything, when
the image pinned now is not the one the session's root was committed on, or when a session of the operator's own
checkout lacks the snapshot of it it took as it started.

``enablement`` runs no session: it takes ``run``'s workload and base launch options, ``--max-hours`` and ``--out DIR``,
tries the combo's baseline on this machine's cards, repairs it one round at a time when it does not pass
(:mod:`~hyperloom.enablement`), and leaves ``DIR/handover``. It exits 0 when the combo is enabled and
:data:`EXIT_FAILED` when it is not; any other option of ``run`` is a usage error, and a ``DIR`` another run holds is
:data:`EXIT_BUSY`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import logging
import math
import os
import shutil
import sys
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, TypedDict

from hyperloom_common.llm.llm_config import expand_custom_header_env_refs
from hyperloom.common.launch_info import LaunchInfo, emit_launch_info
from hyperloom_common.shared_storage import open_shared_append
from hyperloom.hosted.campaign import FLOW_CONC_SWEEP, MEASUREMENT_HOSTED, MEASUREMENT_LOCAL, CampaignSpec
from hyperloom.hosted.host_info import HostGroup, HostInfo, take_host_info
from hyperloom.common.workspace import workspace_root
from hyperloom.measure.pins import PinnedImage
from hyperloom.measure.runner.cache_build_lock import CacheBuildError
from hyperloom.recipe_kb.client import RemoteRecipeClient
from hyperloom.cli.options import (
    CONC_SWEEP_COMMAND,
    ENABLEMENT_COMMAND,
    ENCODING,
    FINAL_ONLY_COMMAND,
    HOSTED_COMMAND,
    PROG,
    build_parser,
    enablement_settings,
    refuse_options_beside_resume,
    settings_from,
)
from hyperloom.cli.power_options import establish_declared_power
from hyperloom.cli.gpu_power_apply import restore_applied_settings
from hyperloom.scheduling.close import SessionBusy, reported_status
from hyperloom.rulegate.critic import CRITIC_MAX_TOKENS, CRITIC_TIMEOUT_SECONDS, LlmCritic
from hyperloom.session.clock import Clock
from hyperloom.scheduling.conc_sweep.report import SETTLED
from hyperloom.scheduling.final import FrozenBaseUnusable, points_left_for_time, sweep_plan, write_skipped
from hyperloom.scheduling.hosted_peers import (
    PinnedToolboxInputs,
    ToolboxInputsError,
    load_hosted_peers,
    local_grant_peers,
)
from hyperloom.scheduling.hosted_run import (
    GrantDeadline,
    GrantEnd,
    HostedExit,
    arm_grant_stop,
    campaign_spec,
    close_then_start,
    grant_deadline,
    grant_end,
    grant_tests_end_by,
    grant_tests_that_fit,
    hosted_restart_leg,
    hosted_storage,
    recorded_session,
    refuse_unhosted_branches,
    reported_stop_reason,
    require_hosted_isolation,
    require_local_image,
    require_spec_matches,
    run_argv,
    share_with_the_group,
    started_session,
    sweep_stop_reason,
    swept_session,
    take_over_earlier_session,
    take_over_swept_session,
    write_final_exit,
)
from hyperloom.inspector import cli as inspector_cli
from hyperloom.scheduling import review
from hyperloom.session.layout import SessionLayout, create_session
from hyperloom.scheduling.lifecycle import Session
from hyperloom.session.llm import (
    RESOLVER_MAX_TOKENS,
    RESOLVER_READ_TIMEOUT_SECONDS,
    completion,
)
from hyperloom.session.manifest import read_manifest
from hyperloom.session.local_peers import (
    load_peers,
    machine_parallel_tests,
)
from hyperloom.session.peers import PeerFactory, PeersUnavailable
from hyperloom.session.processes import ProcessRegistry, adopting_orphans
from hyperloom.scheduling.resumption import (
    PersistedRun,
    ResumeDeadline,
    ResumeRefused,
    held_lock,
    manifest_of_run,
    only_sweep_left,
    persisted_run,
    resumable_run,
    resume_deadline,
)
from hyperloom.session.image import (
    hold_user_tree,
    pin_local_image,
    record_stack,
    take_user_tree,
)
from hyperloom.session.environment import (
    EnvironmentIncomplete,
    hosted_runner_cache,
    load_operator_env,
    name_local_storage,
    recipe_kb_from_env,
    recipe_kb_or_local,
    require_llm_access,
    require_session_environment,
    require_writable_storage,
    single_call,
)
from hyperloom.scheduling.session_types import SessionHost, SessionOutcome, SessionServices
from hyperloom.session.specialist_reach import require_specialist_reach
from hyperloom.scheduling import leg_lock, session_flow
from hyperloom.scheduling.budget import LEG_UNTIL_ENV, leg_hand_off, leg_work_end
from hyperloom.scheduling.stops import EXIT_HANDED_OVER, HANDED_OVER_REASONS, SessionStatus, SessionStopReason
from hyperloom.workflow import driver, steps
from hyperloom.workflow.awaited import Awaited
from hyperloom.session.settings import (
    RunSettings,
    Workload,
)

EXIT_FAILED = 1
EXIT_USAGE = 2
#: The stop reasons after which a session's conc sweep does not run.
_NO_SWEEP_AFTER = (SessionStopReason.SIGNAL, *HANDED_OVER_REASONS)
#: The status of a sweep's report when a stop signal cut the sweep.
_SWEEP_CANCELLED = "cancelled"
#: Another process holds the session: its lock file is taken, or a process the session recorded still runs here.
EXIT_BUSY = 3
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
log = logging.getLogger(__name__)
#: A variable a workspace may still set, which a session no longer reads.
UNREAD_KB_URL_ENV = "HYPERLOOM_KB_URL"
#: What a grant handed to ``run --measurement hosted`` must give: the sandbox service, the measurement key and
#: templates, the grant's limits and creation time, and the source the runner cache is built from.
HANDED_GRANT = (HostGroup.SANDBOX, HostGroup.MEASUREMENT_KEY, HostGroup.GRANT, HostGroup.SOURCE)


def session_services(recipe_kb: RemoteRecipeClient | None) -> SessionServices:
    """The judge, the patch resolver, the fix critic and CLOSE's playbook author and curator, each asked where the
    backend the session runs on sends its single questions, and ``recipe_kb``."""

    call = single_call(os.environ)
    judge = completion(call, component=PROG, operation="judge")
    resolver = completion(
        call,
        component=PROG,
        operation="patch_resolve",
        read_seconds=RESOLVER_READ_TIMEOUT_SECONDS,
        max_tokens=RESOLVER_MAX_TOKENS,
    )
    critic = completion(
        call,
        component=PROG,
        operation="fix_critic",
        read_seconds=CRITIC_TIMEOUT_SECONDS,
        max_tokens=CRITIC_MAX_TOKENS,
    )
    author = completion(call, component=PROG, operation="rsi_authoring")
    return SessionServices(judge, resolver, recipe_kb, partial(LlmCritic, critic), author, call.model, call.model)


#: What a run calls with the session it serves and that session's workload, once it may tell its launcher of it.
SessionAnnouncer = Callable[[SessionLayout, Workload], None]


def announce_session(layout: SessionLayout, workload: Workload, launch_info_file: Path | None = None) -> None:
    """Tell the launcher that started this process detached which session it serves: the session directory on one
    stdout line, then the ``HYPERLOOM_LAUNCH`` line, its keys written to ``launch_info_file`` when
    one is given. ``run_log`` names the scheduler's own log, and ``manifest`` a file a new session has yet to write."""

    print(layout.root, flush=True)
    info = LaunchInfo(
        pid=os.getpid(),
        session_dir=layout.root,
        session_id=layout.session_id,
        run_log=str(layout.scheduler_log),
        manifest=layout.manifest,
        gpu_type=workload.gpu_type,
        framework=workload.framework,
        model=workload.model,
    )
    emit_launch_info(info, launch_info_file=launch_info_file)


def run_session(
    settings: RunSettings,
    peer_factory: PeerFactory,
    services: SessionServices,
    announce: SessionAnnouncer,
    grant: GrantEnd | None = None,
) -> int:
    """Create the session directory, ``announce`` it before anything else is built in it, run the session
    (:meth:`Session.run`, given ``grant``'s explore cap) and, when the settings ask for one and no signal stopped the
    session, its conc sweep under the session's lock file
    (:func:`sweep_closed`, which starts no test that would end past ``grant``'s tests end), and return the session's
    exit code.
    A session whose specialists run as an account that cannot reach its directory is refused before it runs
    (:func:`~hyperloom.session.specialist_reach.require_specialist_reach`, raising
    :class:`EnvironmentIncomplete`), unless it stops once its map is made: that session starts no specialist.

    The session and its peers are built on the event loop they run on, which the specialist tools of the MCP service
    hand every toolbox call to. Whatever the session's processes orphan is reparented to this process, so the session
    stop kills it and reports it while it runs."""

    with adopting_orphans():
        return asyncio.run(_run_session(settings, peer_factory, services, announce, grant))


def _require_reach(settings: RunSettings, layout: SessionLayout) -> None:
    """Refuse a session whose specialists run as an account that cannot reach its directory
    (:func:`~hyperloom.session.specialist_reach.require_specialist_reach`), as it starts and as a leg takes it up.
    A session that stops once its map is made starts no specialist, and is asked for no reach either time."""

    if not settings.stop_after_map:
        require_specialist_reach(layout.branches)


async def _run_session(
    settings: RunSettings,
    peer_factory: PeerFactory,
    services: SessionServices,
    announce: SessionAnnouncer,
    grant: GrantEnd | None = None,
) -> int:
    clock = Clock()
    layout = create_session(workspace_root(), settings.workload.model_basename, clock)
    announce(layout, settings.workload)
    logging.getLogger().addHandler(_file_handler(layout.scheduler_log))
    _require_reach(settings, layout)
    # A hosted run does not run in legs: its grant bounds it, and its host restarts it.
    hand_off = leg_hand_off(os.environ) if grant is None else math.inf
    host = SessionHost(layout, ProcessRegistry(layout.pids, clock), clock, hand_off)
    session = Session(settings, peer_factory, host, services)
    # A session's first leg holds the session's lock while it runs, as every later leg does: a leg on another node
    # cannot see this one's processes. A session that is not run in legs holds none, as before.
    in_leg = grant is None and bool(leg_lock.leg(os.environ))
    with _lock_file(layout.final_only_lock) if in_leg else contextlib.nullcontext(False) as held:
        outcome = await session.run(None if grant is None else grant.explore_cap)
        if not _sweeps_after(settings, outcome):
            return outcome.exit_code
        with contextlib.nullcontext(True) if held else _lock_file(layout.final_only_lock) as free:
            if not free:
                return outcome.exit_code
            end = leg_work_end(hand_off, settings.max_hours) if grant is None else grant.tests_end_by
            sweep = partial(sweep_closed, layout, settings, peer_factory, services)
            left = await _sweep_block(layout, sweep, end)
    return _exit_after_sweep(outcome.exit_code, left, hand_off)


def _with_sweep_options(settings: RunSettings, concs: tuple[int, ...] | None, parallel: int | None) -> RunSettings:
    """The closed session's settings with the sweep's points and tests at once, where given, in place of its own."""

    given = {"conc_sweep_concs": concs, "conc_sweep_parallel": parallel}
    return replace(settings, **{name: value for name, value in given.items() if value is not None})


def _sweeps_after(settings: RunSettings, outcome: SessionOutcome) -> bool:
    """Whether the session's conc sweep runs once it closed: asked for, and the session was not stopped by a signal
    nor handed over by its leg, which has no time left for a sweep and whose session has not ended."""

    return settings.conc_sweep and outcome.stop_reason not in _NO_SWEEP_AFTER


#: A closed session's conc sweep, given the time by which its points must have ended (``None`` for no bound).
SweepRun = Callable[["float | None"], Awaitable[dict[str, Any]]]


async def _sweep_block(layout: SessionLayout, sweep: SweepRun, end: float | None) -> str:
    """Run the conc sweep of the closed session in ``layout`` as the sweep's block of the session's flow, where the
    flow stands at one; with no record in the flow where it does not (a session an earlier tree wrote, or one
    that a ``final-only`` finished before its EXPLORE was over). What it left: ``""`` when no point is left for
    want of time, so the block is booked; else the report's status, the block being pending again: the session's
    next run goes on with the sweep alone, which carries on from its own report."""

    if not only_sweep_left(layout):
        await sweep(end)
        return ""
    left: list[str] = []

    async def swept(out: Path) -> int:
        report = await sweep(end)
        points, status = points_left_for_time(report), str(report["status"])
        session_flow.leave_swept(out, status, points)
        left.extend([status] if points else [])
        return steps.HANDED_OVER if points else 0

    flow = session_flow.open_flow(layout.flow)
    jobs = Awaited({session_flow.SWEEP: swept})
    await jobs.drive(partial(driver.more, driver.passes(flow, jobs)))
    return "".join(left)


def _exit_after_sweep(own: int, left: str, hand_off: float) -> int:
    """The exit code of a run once the session's conc sweep ran: the session's ``own`` (its outcome's; for a run of
    the sweep alone the one its report gives, :func:`_reported_code`), unless the session ran its course and the
    sweep left points for want of the leg's time, which is a hand-over (75): the session has ended, its sweep has
    not, and the next leg goes on with it. A session that failed keeps its code whatever its sweep left: 75 would
    have the next leg end the sweep, and a chain of legs would end with how the sweep went, a failed session read
    as one that ran its course. A sweep a stop signal cut hands nothing over, though its block is pending too: the
    operator stopped it."""

    if not own and left and left != _SWEEP_CANCELLED and math.isfinite(hand_off):
        return EXIT_HANDED_OVER
    return own


def _reported_code(layout: SessionLayout) -> int:
    """The exit code the closed session in ``layout`` ended with, read back from its report: 0 when it completed,
    :data:`EXIT_FAILED` when it did not (:func:`~hyperloom.scheduling.close.reported_status`). Blocks."""

    return 0 if reported_status(layout) is SessionStatus.COMPLETED else EXIT_FAILED


async def sweep_closed(
    layout: SessionLayout,
    settings: RunSettings,
    peer_factory: PeerFactory,
    services: SessionServices,
    deadline_unix: float | None = None,
) -> dict[str, Any]:
    """The concurrency sweep of the closed session in ``layout``, on a session built over it whose tests may run as
    long as its plan's points need; returns the report it wrote."""

    plan = await asyncio.to_thread(sweep_plan, layout, settings)
    if isinstance(plan, str):
        return write_skipped(layout, settings.workload, plan)
    clock = Clock()
    host = SessionHost(layout, ProcessRegistry(layout.pids, clock), clock)
    session = Session(settings, peer_factory, host, services, test_points=plan.test_points(settings.workload))
    return await session.conc_sweep(plan, deadline_unix)


def conc_sweep(
    layout: SessionLayout,
    settings: RunSettings,
    ready: ReadySession,
    deadline_unix: float | None = None,
    announce: SessionAnnouncer = announce_session,
) -> int:
    """``conc-sweep SESSION_DIR``: :func:`sweep_closed` under the session's lock file, with ``announce`` called once
    it is held; 0 once the sweep settled, :data:`EXIT_BUSY` when another run holds the lock."""

    with _lock_file(layout.final_only_lock) as held:
        if not held:
            return EXIT_BUSY
        announce(layout, settings.workload)
        with adopting_orphans():
            payload = asyncio.run(sweep_closed(layout, settings, ready.peer_factory, ready.services, deadline_unix))
    print(f"{PROG}: conc sweep {payload['status']} {payload.get('skip_reason', '')}".rstrip(), flush=True)
    return 0 if payload["status"] in SETTLED else EXIT_FAILED


def final_only(
    persisted: PersistedRun,
    ready: ReadySession,
    *,
    restart: bool = False,
    grant: GrantEnd | None = None,
    announce: SessionAnnouncer = announce_session,
) -> int:
    """Run FINAL and CLOSE over the session directory ``persisted`` was read from, ``announce`` it once its lock is
    held and return the session's exit code, :data:`EXIT_BUSY` when another run holds the lock. No session directory
    is created, which is why this cannot start one. For
    ``restart``, a hosted run's, see :meth:`Session.finish`; its conc sweep starts no test that would end past ``grant``'s tests end."""

    end = None if grant is None else grant.tests_end_by
    return _over_session(persisted, ready, partial(Session.finish, restart=restart), announce, end)


def resume(
    persisted: PersistedRun,
    ready: ReadySession,
    until: ResumeDeadline,
    grant: GrantEnd | None,
    announce: SessionAnnouncer = announce_session,
) -> int:
    """:func:`final_only` running :meth:`Session.resume` up to the deadline ``until`` with EXPLORE capped by ``grant``'s
    explore cap, and its conc sweep starting no test that would end past ``grant``'s tests end. A session whose
    phases are over and whose conc sweep is still to run is not resumed: its sweep is run alone
    (:func:`_sweep_leg`), unless the run was given more time for it to go on."""

    if grant is None and not until.extended_seconds and only_sweep_left(persisted.layout):
        return _sweep_leg(persisted, ready, announce)
    cap, end = (None, None) if grant is None else (grant.explore_cap, grant.tests_end_by)
    return _over_session(persisted, ready, lambda session, ended: session.resume(ended, until, cap), announce, end)


def _sweep_leg(persisted: PersistedRun, ready: ReadySession, announce: SessionAnnouncer) -> int:
    """The conc sweep alone, over a closed session whose sweep is still to run, under the session's lock file: it
    carries on from its own report and starts no point that would end past the leg's time. The session's own exit
    code, as its report gives it (:func:`_reported_code`): 0 for a session that ran its course once the sweep left
    no point for want of time, and 75 when it did again; 1 for a session that failed, whatever the sweep left.
    :data:`EXIT_BUSY` when another run holds the lock."""

    layout, settings = persisted.layout, persisted.settings
    with _lock_file(layout.final_only_lock) as held:
        if not held:
            return EXIT_BUSY
        announce(layout, settings.workload)
        own = _reported_code(layout)  # read before the sweep: a report that does not say it starts no test
        hand_off = leg_hand_off(os.environ)
        sweep = partial(sweep_closed, layout, settings, ready.peer_factory, ready.services)
        with adopting_orphans():
            left = asyncio.run(_sweep_block(layout, sweep, leg_work_end(hand_off, settings.max_hours)))
    return _exit_after_sweep(own, left, hand_off)


#: What a run over a session directory runs on the session it builds there, given how that session ended.
SessionLeg = Callable[[Session, SessionStopReason], Awaitable[SessionOutcome]]


def _over_session(
    persisted: PersistedRun,
    ready: ReadySession,
    leg: SessionLeg,
    announce: SessionAnnouncer,
    deadline_unix: float | None = None,
) -> int:
    """Run ``leg`` over the session directory ``persisted`` was read from, holding the session's lock file while it
    works; a second run over the same directory is refused rather than left to write over the first one's report."""

    with _lock_file(persisted.layout.final_only_lock) as held:
        if not held:
            return EXIT_BUSY
        announce(persisted.layout, persisted.settings.workload)
        with adopting_orphans():
            return asyncio.run(_run_leg(persisted, ready, leg, deadline_unix))


@contextlib.contextmanager
def _lock_file(lock: Path) -> Iterator[bool]:
    """Hold the lock file ``lock`` for the block, yielding whether it was free; a held one is named on stderr. The
    lock names the leg this run is, when it is one, and a lock the leg before it left is taken over first
    (:mod:`~hyperloom.scheduling.leg_lock`). That holds for every lock taken here: a session's, and the one an
    ``enablement`` holds on its ``--out`` directory, which a later job of the same chain may so run again."""

    if leg_lock.take_over(lock, os.environ):
        log.warning("took over %s, which the leg %s left", lock, leg_lock.leg_before(os.environ))
    try:
        holder = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print(f"{PROG}: {held_lock(lock)}", file=sys.stderr)
        yield False
        return
    os.write(holder, leg_lock.lock_text(os.environ).encode())
    os.close(holder)
    try:
        yield True
    finally:
        lock.unlink()


async def _run_leg(
    persisted: PersistedRun, ready: ReadySession, leg: SessionLeg, deadline_unix: float | None = None
) -> int:
    clock = Clock()
    layout = persisted.layout
    handler = _file_handler(layout.scheduler_log)
    logging.getLogger().addHandler(handler)
    try:  # a hosted run that closes this session goes on to start another, which logs to its own directory
        hand_off = leg_hand_off(os.environ) if deadline_unix is None else math.inf
        host = SessionHost(layout, ProcessRegistry(layout.pids, clock), clock, hand_off)
        session = Session(persisted.settings, ready.peer_factory, host, ready.services)
        outcome = await leg(session, persisted.ended)
        if not _sweeps_after(persisted.settings, outcome):
            return outcome.exit_code
        end = leg_work_end(hand_off, persisted.settings.max_hours) if deadline_unix is None else deadline_unix
        sweep = partial(sweep_closed, layout, persisted.settings, ready.peer_factory, ready.services)
        return _exit_after_sweep(outcome.exit_code, await _sweep_block(layout, sweep, end), hand_off)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def _file_handler(path: Path) -> logging.Handler:
    os.close(open_shared_append(path))  # 664: final-only of a later leg, maybe another account, appends to it
    handler = logging.FileHandler(path, encoding=ENCODING)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    return handler


@dataclass(frozen=True)
class ReadySession:
    """The peers a session is built on and the services it calls out to."""

    peer_factory: PeerFactory
    services: SessionServices


#: What makes the Recipe KB a session runs on, ``None`` for none.
RecipeKbSource = Callable[[], RemoteRecipeClient | None]


class _RecipeKbOverride(TypedDict, total=False):
    """The Recipe KB a command line sets in place of the default of the builder it is passed to."""

    recipe_kb: RecipeKbSource


def _no_recipe_kb() -> None:
    """No Recipe KB, as ``--degraded-kb`` asks: the KB Store's variables and the local knowledge root go unread."""

    log.info("Recipe KB: disabled (--degraded-kb)")


def _swept_recipe_kb() -> None:
    """The Recipe KB of a conc sweep: none, as it runs no PRELUDE or CLOSE to read or write one."""


def _warn_of_unread_kb_url() -> None:
    """One warning for a workspace that still sets :data:`UNREAD_KB_URL_ENV`: it is set and no longer read."""

    if (os.environ.get(UNREAD_KB_URL_ENV) or "").strip():
        log.warning("%s is set and is no longer read", UNREAD_KB_URL_ENV)


def hosted_ready_session(
    host: HostInfo, workload: Workload, *, local: bool = False, recipe_kb: RecipeKbSource = recipe_kb_from_env
) -> ReadySession:
    """:func:`ready_session` measured in the sandboxes of ``host``'s grant, or this container's cards with ``local``:
    the one builder of the peers of ``hosted run`` and ``run --measurement hosted``. Either way the tests end by the
    stop of the grant (:func:`local_grant_peers`)."""

    cache = hosted_runner_cache(os.environ)
    load = local_grant_peers(host) if local else partial(load_hosted_peers, inputs=PinnedToolboxInputs(host, cache))
    return ready_session(workload, load, recipe_kb=recipe_kb, **hosted_storage(cache))


def ready_session(
    workload: Workload,
    load: Callable[[Workload], PeerFactory],
    *,
    recipe_kb: RecipeKbSource = recipe_kb_or_local,
    **storage: Path,
) -> ReadySession:
    """The peers ``load`` has for ``workload`` and the services, the Recipe KB ``recipe_kb`` makes (on this machine the
    KB Store's or the local one; a hosted session has none without the KB Store), the RSI archive and the directories
    of ``storage`` checked first, and a warning logged when ``HYPERLOOM_KB_URL`` is still set; raises
    :class:`EnvironmentIncomplete` or :class:`PeersUnavailable` naming the problem."""

    client = recipe_kb()
    require_writable_storage(os.environ, storage)
    _warn_of_unread_kb_url()
    return ReadySession(load(workload), session_services(client))


@dataclass(frozen=True)
class HostedStart:
    """What ``hosted run`` runs, and the stop reason its ``exit.json`` carries when not the session's own."""

    run: Callable[[], int]
    stop_reason: Callable[[], str | None] | None = None


#: What tells a run that it is a leg of a session: when the leg is over, its name, and the name of the leg before it.
_LEG_VARIABLES = (LEG_UNTIL_ENV, leg_lock.LEG_ENV, leg_lock.LEG_BEFORE_ENV)


def _take_no_leg() -> None:
    """Drop from the environment what would tell this run that it is a leg (:data:`_LEG_VARIABLES`). A hosted run
    is none: its host starts it again, and no later job runs ``run --resume`` over a session it handed over, so
    one that took a leg's time would end for good with exit 75 and its session handed over to nobody. A grant's
    runtime is not what keeps a hosted run from them: a host may state none."""

    for name in _LEG_VARIABLES:
        if os.environ.pop(name, None) is not None:
            log.warning("hosted run: %s is set and ignored, a hosted run does not run in legs", name)


def hosted_run() -> int:
    """``hosted run``: the session of the injected campaign spec, or the resume or finish of the one an earlier start
    of the run began; writes ``exit.json`` with ``final: true`` once CLOSE ran or when the run cannot be served."""

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    # The specialists' agent CLI sends the gateway headers it inherits as written; a local run expands them as it
    # loads the operator's environment (load_operator_env).
    expand_custom_header_env_refs()
    host = take_host_info(os.environ, require=())
    _take_no_leg()
    try:
        start = _hosted_start(host)
    except ValueError as exc:
        return _not_run(host.state_dir, EXIT_USAGE, exc)
    except (EnvironmentIncomplete, PeersUnavailable, PermissionError) as exc:
        return _not_run(host.state_dir, EXIT_FAILED, exc)
    except ImportError as exc:
        log.exception("hosted run: a module the session needs is not installed")
        return _not_run(host.state_dir, EXIT_FAILED, exc)
    _stop_before_grant_ends(host)
    try:
        returncode = start.run()
    except (EnvironmentIncomplete, PeersUnavailable, CacheBuildError, ToolboxInputsError, PermissionError) as exc:
        return _not_run(host.state_dir, EXIT_FAILED, exc)
    except FrozenBaseUnusable as exc:  # a frozen base that does not load stays so on a restart
        return _not_run(host.state_dir, EXIT_USAGE, exc)
    root = recorded_session(host.state_dir)
    if start.stop_reason is not None:
        stop_reason = start.stop_reason()
    else:
        stop_reason = None if root is None else reported_stop_reason(root)
    write_final_exit(host.state_dir, HostedExit(returncode, stop_reason=stop_reason))
    return returncode


def _hosted_start(host: HostInfo) -> HostedStart:
    """A new session of the spec, or the close, resume or finish of the one ``session.json`` names, which the restart
    takes over (:func:`take_over_earlier_session`), measured where the spec says; raises ValueError on a refused spec or
    session, ImportError when a ``hosted`` package is missing, and what :func:`require_hosted_isolation` and
    :func:`ready_session` raise."""

    deadline = grant_deadline(host, datetime.now(timezone.utc))
    spec = campaign_spec(host)
    require_hosted_isolation(spec, os.environ)
    require_local_image(spec, os.environ)
    if spec.flow == FLOW_CONC_SWEEP:
        return _hosted_sweep(host, spec)
    earlier = take_over_earlier_session(host.state_dir)
    if earlier.closed is not None:  # it closed with no baseline, which ended the run, and was killed before exit.json
        return HostedStart(lambda: EXIT_FAILED)
    if earlier.sweep is not None:  # it closed and was killed during its conc sweep: the exit code is the sweep's
        settings = read_manifest(earlier.sweep.manifest).settings
        local = spec.measurement == MEASUREMENT_LOCAL
        ready = hosted_ready_session(host, settings.workload, local=local, recipe_kb=_swept_recipe_kb)
        return HostedStart(partial(conc_sweep, earlier.sweep, settings, ready, grant_tests_end_by(host)))
    persisted = earlier.finish
    if (taken := persisted or earlier.left) is not None:
        share_with_the_group(taken.layout.root)
    settings = _hosted_settings(host, spec, deadline.session_hours) if persisted is None else persisted.settings
    require_session_environment(settings, os.environ)
    ready = hosted_ready_session(host, settings.workload, local=spec.measurement == MEASUREMENT_LOCAL)
    if persisted is not None:
        grant = grant_end(host)
        leg = hosted_restart_leg(persisted, partial(final_only, restart=True, grant=grant), resume, grant)
        return HostedStart(partial(leg, persisted, ready))
    close = partial(final_only, ready=ready)

    def started(layout: SessionLayout, workload: Workload) -> None:
        started_session(host.state_dir, layout.root)
        announce_session(layout, workload)

    start = partial(run_session, settings, ready.peer_factory, ready.services, started, grant_end(host))
    return HostedStart(partial(close_then_start, earlier.left, close, start))


def _hosted_sweep(host: HostInfo, spec: CampaignSpec) -> HostedStart:
    """The conc sweep of the closed session ``conc_sweep.session_dir`` names, over the spec's points and as many tests
    at once as it asks, measured where it says and written back into the session, taken over from an earlier start of
    the run; raises ValueError when the spec does not name a closed multi-branch session it describes
    (:func:`swept_session`, :func:`require_spec_matches`)."""

    layout = swept_session(spec)
    settings = _with_sweep_options(read_manifest(layout.manifest).settings, spec.sweep_concs, spec.sweep_parallel)
    require_spec_matches(spec, settings.workload)
    local = spec.measurement == MEASUREMENT_LOCAL
    fit = machine_parallel_tests if local else grant_tests_that_fit(host)
    tests = min(spec.max_parallel_tests, fit(settings.workload.tp))
    settings = replace(settings, caps=replace(settings.caps, max_parallel_tests=tests))
    ready = hosted_ready_session(host, settings.workload, local=local, recipe_kb=_swept_recipe_kb)
    take_over_swept_session(host.state_dir, layout)
    sweep = partial(conc_sweep, layout, settings, ready, grant_tests_end_by(host))
    return HostedStart(sweep, partial(sweep_stop_reason, layout))


def _stop_before_grant_ends(host: HostInfo) -> None:
    """Arm this process's stop one CLOSE grace before ``host``'s grant ends (at once if passed; never untimed). What is
    left of the grant is read now, as the timer starts, not when the start was prepared: that took time of its own."""

    stop_after_sec = grant_deadline(host, datetime.now(timezone.utc)).stop_after_sec
    if stop_after_sec is not None:
        arm_grant_stop(max(0.0, stop_after_sec))


def _hosted_settings(host: HostInfo, spec: CampaignSpec, session_hours: Callable[[float], float]) -> RunSettings:
    local = spec.measurement == MEASUREMENT_LOCAL
    tests_that_fit = machine_parallel_tests if local else grant_tests_that_fit(host)
    argv = run_argv(spec, session_hours(spec.max_hours), tests_that_fit(spec.tp))
    settings = settings_from(_parsed_run(argv), tests_that_fit)
    if not local:
        refuse_unhosted_branches(settings, host, os.environ)
    return settings


def _parsed_run(argv: list[str]) -> argparse.Namespace:
    """``argv`` parsed as the command line it is; raises ValueError with argparse's message where it would exit."""

    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            return build_parser().parse_args(argv)
    except SystemExit as exc:
        message = errors.getvalue().strip().splitlines()[-1]
        raise ValueError(f"the spec does not map onto the options of run: {message}") from exc


def _not_run(state_dir: Path, returncode: int, exc: Exception) -> int:
    """End a run no session ran in for good: a start of it again would meet what kept this one from running."""

    log.error("hosted run: not served", exc_info=exc)
    print(f"{PROG}: hosted run: {exc}", file=sys.stderr)
    write_final_exit(state_dir, HostedExit(returncode, error=str(exc)))
    return returncode


@dataclass(frozen=True)
class HandedGrant:
    """The grant ``run --measurement hosted`` measures in, how much of it is left, and the session's ``--max-hours``
    cut to what it leaves."""

    host: HostInfo
    deadline: GrantDeadline
    max_hours: float


def _handed_grant(args: argparse.Namespace) -> HandedGrant:
    """The grant handed to ``run --measurement hosted``, taken out of the environment. Raises ValueError naming what
    is missing or refused, never a value."""

    host = take_host_info(os.environ, require=HANDED_GRANT, require_run=False)
    deadline = grant_deadline(host, datetime.now(timezone.utc))
    return HandedGrant(host, deadline, deadline.session_hours(args.max_hours))


def _run_settings(args: argparse.Namespace, grant: HandedGrant | None) -> RunSettings:
    if grant is None:
        return settings_from(args)
    fits = grant_tests_that_fit(grant.host)
    settings = replace(settings_from(args, fits, machine=None), max_hours=grant.max_hours)
    refuse_unhosted_branches(settings, grant.host, os.environ)
    return settings


def _start(
    settings: RunSettings,
    grant: HandedGrant | None,
    announce: SessionAnnouncer,
    pinned: PinnedImage | None,
    kb: _RecipeKbOverride,
) -> int:
    if grant is None:
        ready = ready_session(settings.workload, load_peers, **kb)
    else:
        ready = hosted_ready_session(grant.host, settings.workload, **kb)
        _stop_before_grant_ends(grant.host)
    end = None if grant is None else grant_end(grant.host)
    return run_session(settings, ready.peer_factory, ready.services, partial(_announce_new, announce, pinned), end)


def _announce_new(
    announce: SessionAnnouncer, pinned: PinnedImage | None, layout: SessionLayout, workload: Workload
) -> None:
    """``announce`` a new session, once the stack a session measured on this machine's cards runs on is recorded in
    it: for the operator's own checkout, a stack pinned only now, on the snapshot of the checkout taken first. A new
    session whose snapshot or pin fails leaves no directory behind."""

    if workload.operator is not None:
        try:
            take_user_tree(layout, workload.operator, workload.framework)
            pinned = pin_local_image(workload.framework, None)
        except BaseException:
            shutil.rmtree(layout.root, ignore_errors=True)
            raise
    if pinned is not None:
        record_stack(layout, pinned)
    announce(layout, workload)


def _local_image(workload: Workload, taken_up: SessionLayout | None) -> PinnedImage | None:
    """The image a session measured on this machine's cards runs on, pinned now (``taken_up`` is the session taken up
    again, ``None`` for a new one); ``None`` for a new session of the operator's own checkout, whose stack is pinned
    once its snapshot is taken (:func:`_announce_new`). One taken up again first names the snapshot it took."""

    if workload.operator is not None:
        if taken_up is None:
            return None
        hold_user_tree(taken_up.toolbox)
    return pin_local_image(workload.framework, taken_up)


def _enablement(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Run ``enablement`` on ``args``: exit code 2 for a usage error, :data:`EXIT_FAILED` when this machine cannot run
    it or the combo is left not enabled, :data:`EXIT_BUSY` when another run holds its directory."""

    from hyperloom.enablement import command

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format=LOG_FORMAT)
    try:
        load_operator_env()
        ready = command.prepared(enablement_settings(args))
    except ValueError as exc:
        parser.error(str(exc))
    except (EnvironmentIncomplete, PeersUnavailable) as exc:
        return _no_enablement(exc)
    ready.out.mkdir(parents=True, exist_ok=True)
    with _lock_file(ready.out / command.LOCK_FILE) as held:
        if not held:
            return EXIT_BUSY
        try:
            return command.run(ready, args.launch_info_file)
        except (EnvironmentIncomplete, PeersUnavailable) as exc:
            return _no_enablement(exc)


def _no_enablement(exc: Exception) -> int:
    print(f"{PROG}: cannot run an enablement, {exc}", file=sys.stderr)
    return EXIT_FAILED


#: The commands that run no session on the options of ``run``, each on the parsed command line and its parser.
_OTHER_COMMANDS: dict[str, Callable[[argparse.Namespace, argparse.ArgumentParser], int]] = {
    HOSTED_COMMAND: lambda args, parser: hosted_run(),
    "review": lambda args, parser: review.main(args),
    inspector_cli.COMMAND: lambda args, parser: inspector_cli.main(args),
    ENABLEMENT_COMMAND: _enablement,
}


def _operator_environment() -> None:
    """Load the operator's environment file, then read what the environment says of the leg this run is, before
    anything is built: a time that is no time and a name that is no name are usage errors (``ValueError``)."""

    load_operator_env()
    leg_hand_off(os.environ)
    leg_lock.leg(os.environ)
    leg_lock.leg_before(os.environ)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in _OTHER_COMMANDS:
        return _OTHER_COMMANDS[args.command](args, parser)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format=LOG_FORMAT)
    persisted = grant = swept = pinned = None
    try:
        _operator_environment()
        if args.command == CONC_SWEEP_COMMAND:
            swept = SessionLayout(args.session_dir)
            settings = _with_sweep_options(
                manifest_of_run(swept).settings, args.conc_sweep_concs, args.conc_sweep_parallel
            )
        elif args.command == FINAL_ONLY_COMMAND:
            persisted = persisted_run(args.session_dir)
            settings = persisted.settings
        elif args.resume is not None:
            refuse_options_beside_resume(args)
            persisted = resumable_run(args.resume, args.extend_hours)
            settings = persisted.settings
        else:
            grant = _handed_grant(args) if args.measurement == MEASUREMENT_HOSTED else None
            settings = _run_settings(args, grant)
        require_session_environment(settings, os.environ)
        if swept is None:
            require_llm_access(os.environ)
    except SessionBusy as exc:
        print(f"{PROG}: {exc}", file=sys.stderr)
        return EXIT_BUSY
    except ValueError as exc:
        parser.print_usage(sys.stderr)
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_USAGE) from exc
    except EnvironmentIncomplete as exc:
        print(f"{PROG}: cannot run a session, {exc}", file=sys.stderr)
        return EXIT_FAILED
    announce = partial(announce_session, launch_info_file=args.launch_info_file)
    kb: _RecipeKbOverride = {"recipe_kb": _no_recipe_kb} if args.degraded_kb else {}
    try:
        taken_up = swept if persisted is None else persisted.layout
        if grant is None:
            pinned = _local_image(settings.workload, taken_up)
            name_local_storage(os.environ, workspace_root(), taken_up)
            establish_declared_power(args, settings.workload.declared.power)
        if swept is not None:
            ready = ready_session(settings.workload, load_peers, recipe_kb=_swept_recipe_kb)
            return conc_sweep(swept, settings, ready, announce=announce)
        if persisted is not None:
            ready = ready_session(settings.workload, load_peers, **kb)
            if args.command == FINAL_ONLY_COMMAND:
                return final_only(persisted, ready, announce=announce)
            deadline = resume_deadline(persisted.layout, Clock().now(), args.extend_hours)
            _require_reach(settings, persisted.layout)
            return resume(persisted, ready, deadline, None, announce)
        return _start(settings, grant, announce, pinned, kb)
    except (EnvironmentIncomplete, PeersUnavailable, CacheBuildError, ToolboxInputsError, ResumeRefused) as exc:
        print(f"{PROG}: cannot run a session, {exc}", file=sys.stderr)
        return EXIT_FAILED
    finally:
        restore_applied_settings()  # what --apply-gpu-power-settings set, however the command leaves


__all__ = [
    "HANDED_GRANT",
    "HandedGrant",
    "HostedStart",
    "ReadySession",
    "final_only",
    "grant_tests_that_fit",
    "hosted_ready_session",
    "hosted_run",
    "main",
    "ready_session",
    "resume",
    "run_session",
    "session_services",
]


if __name__ == "__main__":
    raise SystemExit(main())
