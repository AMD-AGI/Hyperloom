# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session that ended before FINAL as read back from its directory (:func:`persisted_run`), whether it can be
resumed (:meth:`~hyperloom.scheduling.lifecycle.Session.resume`), and the deadline ``run --resume`` resumes
it up to.

``run --resume`` admits it with :func:`resumable_run` and gives back the time it was down, and what ``--extend-hours``
adds (:func:`resume_deadline`); it refuses with :class:`ResumeRefused`, which leaves the session to be finished
instead.

A session whose tests run on this machine's cards is held to one thing more, which only the resumed session itself can
name: what its baseline was measured on (:func:`baseline_is_here`). On another node of the same kind it measures the
baseline again before it explores; in another image, or on another count of cards, it is refused.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from hyperloom_common.jsonio import read_jsonl
from hyperloom_common.timeutil import SECONDS_PER_HOUR
from hyperloom.blackboard import LocalBlackboard
from hyperloom.contracts.blackboard import Role, Writer
from hyperloom.contracts.blackboard.interfaces import NotRecorded
from hyperloom.contracts.blackboard.records import BaselineRecord
from hyperloom.scheduling import leg_lock, session_flow
from hyperloom.scheduling.budget import SessionBudget, explore_gpu_seconds
from hyperloom.scheduling.close import SessionBusy, ended_before_final, reported_end
from hyperloom.scheduling.decisions import downtime_until
from hyperloom.scheduling.explore import spent_gpu_seconds
from hyperloom.session.layout import SessionLayout
from hyperloom.session.manifest import SessionManifest, code_version, read_manifest
from hyperloom.scheduling.prelude import baseline_decision
from hyperloom.session.settings import RunSettings
from hyperloom.scheduling.stops import HANDED_OVER_REASONS, SessionStopReason
from hyperloom.toolbox.resume_guard import BaselineNotReusable, MeasuredOn, check_local_baseline

logger = logging.getLogger(__name__)

#: The writer name a resume check reads a session's blackboard as; it writes nothing.
RESUME_READER = "resume-check"
#: What the log says of a resume over a session that has ended and has only its conc sweep left.
SWEEP_ALONE = "this run goes on with the sweep alone"
#: And of a resume over a session whose EXPLORE had ended and whose FINAL was cut.
FINAL_ALONE = "this run goes on with FINAL alone"


@dataclass(frozen=True)
class PersistedRun:
    """A session directory that ended without FINAL, as
    :meth:`~hyperloom.scheduling.lifecycle.Session.finish` takes it again; ``ended`` is the stop reason
    that session reported, or :data:`SessionStopReason.KILLED` when it was killed before it could report one, and the
    second report carries it."""

    layout: SessionLayout
    settings: RunSettings
    ended: SessionStopReason


async def recorded_baseline(blackboard: LocalBlackboard) -> BaselineRecord | None:
    """The baseline the rule gate wrote on ``blackboard``, ``None`` while it has written none."""

    try:
        return await blackboard.baseline()
    except NotRecorded:
        return None


def persisted_run(root: Path) -> PersistedRun:
    """The session in ``root``, read back from what the session manifest and CLOSE left there, or from what
    a session that was killed left without a CLOSE; raises ValueError naming what keeps FINAL from running over it,
    another tree having written it included (:func:`refuse_other_tree`). ``root`` may name it through a link or by a
    relative path: the layout holds its real path, which the processes of the runs before are marked with. Creates
    nothing. Blocks."""

    if not root.is_dir():
        raise ValueError(f"{root} is not a directory")
    root = root.resolve()
    layout = SessionLayout(root)
    manifest = manifest_of_run(layout)
    refuse_other_tree(root, manifest)
    if not layout.root_recipe.is_file():
        raise ValueError(f"the session in {root} committed no root, so FINAL has nothing to validate")
    return PersistedRun(layout, manifest.settings, ended_before_final(layout))


def held_lock(lock: Path) -> str:
    """What a run over a session says of its lock file ``lock`` when another run holds it: by the pid it names, and
    by the leg it names when a leg holds it (:mod:`~hyperloom.scheduling.leg_lock`)."""

    name = leg_lock.holder(lock)
    if not name:
        return f"{lock} is held, by the pid it names; delete it if that run is gone"
    return (
        f"{lock} is held, by the leg {name} and the pid it names: a leg that is told {name} is the leg before it"
        f" ({leg_lock.LEG_BEFORE_ENV}) takes it over; delete it if that run is gone"
    )


def refuse_held(layout: SessionLayout) -> None:
    """Raise :class:`SessionBusy` while another run over the session in ``layout`` holds its lock file. A lock the
    leg before this one left is no such lock: this leg takes it over when it takes the lock itself."""

    # Not Path.exists: it raises where this account cannot search the session directory, and the manifest read after
    # this check has to be the one that refuses such a directory, as a usage error.
    lock = layout.final_only_lock
    if os.path.exists(lock) and not leg_lock.left_by_the_leg_before(lock, os.environ):
        raise SessionBusy(held_lock(lock))


def manifest_of_run(layout: SessionLayout) -> SessionManifest:
    """The manifest of the session in ``layout`` for a run over it; raises ValueError where no multi-branch session ran
    there, and :class:`SessionBusy` while another run over it holds its lock file (:func:`refuse_held`), so that run is
    refused before it changes anything, the cards it would set included."""

    refuse_held(layout)
    try:
        return read_manifest(layout.manifest)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{layout.root} is no multi-branch session that ran: {exc}") from exc


def refuse_other_tree(root: Path, manifest: SessionManifest) -> None:
    """Raise ValueError when the session in ``root`` was written by another tree than this one: the package version or
    the commit ``manifest`` records is not this process's. Blocks on git."""

    wrote, here = manifest.code_version, code_version()
    if wrote != here:
        raise ValueError(
            f"the session in {root} was written by Hyperloom {wrote.package} at commit {wrote.git_sha!r} and this is"
            f" {here.package} at commit {here.git_sha!r}. A session is resumed only by the tree that wrote it: finish"
            " it under that tree, or start a new session."
        )


class ResumeRefused(ValueError):
    """Why a session that ended before FINAL cannot be resumed; it can still be finished."""


def baseline_decided(layout: SessionLayout) -> bool:
    """Whether PRELUDE recorded the decision that names the baseline of the session in ``layout``: what a resume
    takes a session up from (:func:`require_resumable`), and so what a leg must have before it hands its session
    over. Reads only. Blocks."""

    return baseline_decision(read_jsonl(layout.decisions)) is not None


def require_resumable(persisted: PersistedRun, *, explores: bool = True) -> None:
    """Raise ResumeRefused when a resume has nothing to continue ``persisted`` from: PRELUDE recorded no baseline or
    not the decision that names it, the session was to stop once its map was made, or it already spent the GPU hours
    EXPLORE has under ``--max-gpu-hours``, which would send the resume straight to FINAL.

    A session that was to stop once its map was made is not refused where a leg handed it over
    (:data:`~hyperloom.scheduling.stops.HANDED_OVER_REASONS`): its map is not made yet, and the next leg makes it. The
    GPU hours are asked only of a resume that is held to having an EXPLORE to run (``explores``); ``run --resume`` is
    not, over a session it takes up as it stands (:func:`needs_no_explore_hours`). Blocks."""

    root = persisted.layout.root
    if not baseline_decided(persisted.layout):
        raise ResumeRefused(f"the session in {root} recorded no baseline to resume from; start a new session")
    if persisted.settings.stop_after_map and persisted.ended not in HANDED_OVER_REASONS:
        raise ResumeRefused(f"the session in {root} was to stop once its map was made, so it has no EXPLORE to resume")
    explore_gpu = explore_gpu_seconds(persisted.settings.max_gpu_hours)
    if explores and explore_gpu != math.inf:
        reader = LocalBlackboard(persisted.layout.blackboard, Writer(Role.OBSERVER, RESUME_READER))
        spent = spent_gpu_seconds(asyncio.run(reader.progress()))
        if spent >= explore_gpu:
            raise ResumeRefused(
                f"the session in {root} spent {spent / SECONDS_PER_HOUR:.2f} GPU hours, all EXPLORE has under --max-gpu-hours"
                f" {persisted.settings.max_gpu_hours:g}, so it has no EXPLORE to resume"
            )


def needs_no_explore_hours(persisted: PersistedRun) -> bool:
    """Whether ``run --resume`` takes ``persisted`` up whatever is left of the GPU hours EXPLORE has under
    ``--max-gpu-hours``. Two sessions are such:

    - one a leg handed over (:data:`~hyperloom.scheduling.stops.HANDED_OVER_REASONS`). It has not ended, and its
      exit code told what runs the legs to resume it: the next leg takes it up as it stands. An EXPLORE with no
      hours left ends at its first look for them, and FINAL runs;
    - one whose flow stands at FINAL with its EXPLORE over, however it was cut there. Its resume enters at FINAL
      alone and runs no EXPLORE.

    Reads only. Blocks."""

    return persisted.ended in HANDED_OVER_REASONS or session_flow.final_is_next(persisted.layout.flow)


def only_sweep_left(layout: SessionLayout) -> bool:
    """Whether all the session in ``layout`` has left to run is its conc sweep: it closed, its flow's phases are over,
    and the sweep the command runs once a session closed is still to run, or left points for want of time.

    That it closed is read from the close CLOSE books in the flow once it has written its report
    (:func:`~hyperloom.scheduling.session_flow.closed`), and not from a report being there. A run that goes on from a
    close withdraws it, and FINAL's block is booked in the flow before CLOSE writes the report: a run killed inside
    CLOSE leaves the flow at its sweep beside the report of whatever run closed before it, or beside none. Such a
    session did not close as it stands, and a run over it takes it up (:func:`persisted_run`). A close that handed the
    session over with nothing chosen in FINAL is no end either: the session goes on. Reads only."""

    if not (layout.flow / session_flow.SPEC_FILE).is_file() or not layout.report.is_file():
        return False
    flow = session_flow.open_flow(layout.flow)
    close = session_flow.closed(flow) if session_flow.sweep_is_next(flow) else None
    return close is not None and (close.chose or close.ended not in {reason.value for reason in HANDED_OVER_REASONS})


def sweep_left(root: Path) -> PersistedRun | None:
    """The session in ``root`` when all it has left to run is its conc sweep (:func:`only_sweep_left`), for a
    ``run --resume`` that carries the sweep on; ``None`` for any other session. Such a session ended, and FINAL may
    have chosen in it, which keeps nothing from sweeping it. Raises what a run over a session raises of its lock, its
    manifest and the tree that wrote it. Creates nothing. Blocks."""

    layout = SessionLayout(root)
    if not root.is_dir() or not only_sweep_left(layout):
        return None
    manifest = manifest_of_run(layout)
    refuse_other_tree(root, manifest)
    return PersistedRun(layout, manifest.settings, reported_end(layout))


def resumable_run(root: Path, extend_hours: float | None = None) -> PersistedRun:
    """:func:`persisted_run` for ``run --resume``, given ``--extend-hours`` or not; raises what
    :func:`require_resumable` raises, and ResumeRefused too when ``extend_hours`` is given to a session
    ``--max-hours 0`` set no time limit. A session whose phases are over and whose conc sweep is still to run is
    admitted as it is, with no more time asked for (:func:`sweep_left`): the resume runs the sweep alone. The GPU hours
    EXPLORE has do not refuse a session a leg handed over, nor one that is taken up at FINAL alone
    (:func:`needs_no_explore_hours`). Writes nothing."""

    swept = None if extend_hours is not None else sweep_left(root)
    if swept is not None:
        return swept
    persisted = persisted_run(root)
    require_resumable(persisted, explores=not needs_no_explore_hours(persisted))
    if extend_hours is not None and not persisted.settings.max_hours:
        raise ResumeRefused(
            f"the session in {root} has no time limit (--max-hours 0), so --extend-hours has nothing to extend"
        )
    return persisted


def baseline_is_here(layout: SessionLayout, measured_on: MeasuredOn | None) -> bool:
    """Whether a resume of the session in ``layout`` may judge its next tests against the baseline as it is recorded;
    ``False`` when the session must first measure it again on this node
    (:class:`~hyperloom.scheduling.node_baseline.NodeBaseline`).

    ``measured_on`` is what the resumed session's own toolbox knows of where its tests run, with the image it was
    built on and the cards it holds, which :func:`resumable_run` cannot name: it admits the resume before the image is
    pinned and the peers are built. So this is asked by the session, before it writes anything. A session measured in
    a grant's sandboxes is not held to it, and a toolbox that records nothing has nothing to hold the
    baseline to: both go on as they are. Reads only. Blocks.

    Raises:
        ResumeRefused: The baseline was measured in another image, on another count of cards or from another base
            launch than this run's, or the record that says so cannot be read: no test measured here could be judged
            against it.
    """

    if measured_on is None or layout.runner_source.exists():
        return True
    try:
        return check_local_baseline(layout.toolbox, measured_on.node, measured_on.cards)
    except BaselineNotReusable as exc:
        raise ResumeRefused(
            f"the session in {layout.root} cannot be resumed on this machine: {exc.reason}. Finish it with"
            " final-only, or start a new session"
        ) from exc


def final_baseline_is_here(layout: SessionLayout, measured_on: MeasuredOn | None) -> bool:
    """Whether a ``final-only`` over the session in ``layout`` may read its candidates' gains over the baseline as it
    is recorded; ``False`` when it must first measure the baseline again on this node, as a resume there does
    (:func:`baseline_is_here`): the latest baseline is another node's, or nothing says whose it is.

    A ``final-only`` is what finishes a session that cannot be resumed, so what refuses a resume does not refuse it:
    on another count of cards, from another base launch or over a record that cannot be read, FINAL goes on against
    the baseline as it is recorded, as it did before a session kept that record, and a WARNING says so. Another image
    refuses the command before the session is built. Reads only. Blocks.
    """

    if measured_on is None or layout.runner_source.exists():
        return True
    try:
        return check_local_baseline(layout.toolbox, measured_on.node, measured_on.cards)
    except BaselineNotReusable as exc:
        logger.warning("FINAL reads its candidates against the baseline as the session recorded it: %s", exc.reason)
        return True


@dataclass(frozen=True)
class ResumeDeadline:
    """The deadline a resume runs a session up to, and the seconds of it ``--extend-hours`` added."""

    until: float
    extended_seconds: float = 0.0


def resume_deadline(layout: SessionLayout, now: float, extend_hours: float | None = None) -> ResumeDeadline:
    """The deadline ``run --resume`` resumes the session in ``layout`` up to at ``now``: the one its manifest holds,
    moved by the time the session was down and by ``extend_hours``, its ``--extend-hours``. Logs it with the time it
    leaves, and a warning when that leaves EXPLORE none. A session whose EXPLORE had ended and whose FINAL was cut
    is not warned of the time it has left: its run enters at FINAL, which the deadline does not cut, and the log says
    that the run goes on with FINAL alone. Hours added to such a run buy it nothing, and a warning says so. GPU hours
    are not given back: the session reads what it spent from its blackboard. A session that has only its conc sweep
    left (:func:`only_sweep_left`), resumed with no more time asked for, has no deadline to move: the log says that the
    run goes on with the sweep alone, and the deadline is the session's own."""

    manifest = read_manifest(layout.manifest)
    if extend_hours is None and only_sweep_left(layout):
        logger.info("the session in %s has ended, and its conc sweep is still to run: %s", layout.root, SWEEP_ALONE)
        return ResumeDeadline(manifest.deadline)
    downtime = downtime_until(layout.decisions, now)
    extended = (extend_hours or 0.0) * SECONDS_PER_HOUR
    until = manifest.deadline + downtime + extended
    logger.info(
        "the session in %s resumes up to %s: its deadline, %s, moved %s for the time it was down and %s by"
        " --extend-hours, which leaves it %s",
        layout.root,
        _utc(until),
        _utc(manifest.deadline),
        _hours(downtime),
        _hours(extended),
        _hours(max(until - now, 0.0)),
    )
    baseline = baseline_decision(read_jsonl(layout.decisions))
    assert baseline is not None, "resumable_run admits a session only once PRELUDE recorded its baseline decision"
    budget = SessionBudget(manifest.started_at, until - manifest.started_at)
    if session_flow.final_is_next(layout.flow):
        logger.info(
            "the session's EXPLORE had ended and its FINAL was cut: %s, which the deadline does not cut", FINAL_ALONE
        )
        if extended:
            logger.warning(
                "this run explores nothing, so it uses none of the %s that --extend-hours adds", _hours(extended)
            )
    elif until <= now:
        logger.warning(
            "the session's deadline has passed, so this leg ends at once as time_exhausted, with no EXPLORE and no"
            " FINAL: give --extend-hours to explore further, or finish the session with final-only"
        )
    elif budget.explore_end(now, float(baseline["detail"]["longest_test_seconds"])) <= now:
        logger.warning(
            "the time the session has left is what FINAL keeps for its validation, so this leg has no EXPLORE and"
            " goes straight to FINAL: give --extend-hours to explore further"
        )
    return ResumeDeadline(until, extended)


def _utc(at: float) -> str:
    return datetime.fromtimestamp(at, timezone.utc).isoformat(timespec="seconds")


def _hours(seconds: float) -> str:
    return f"{seconds / SECONDS_PER_HOUR:.2f} h"


__all__ = [
    "RESUME_READER",
    "FINAL_ALONE",
    "PersistedRun",
    "ResumeDeadline",
    "ResumeRefused",
    "SWEEP_ALONE",
    "baseline_decided",
    "baseline_is_here",
    "final_baseline_is_here",
    "held_lock",
    "manifest_of_run",
    "needs_no_explore_hours",
    "only_sweep_left",
    "persisted_run",
    "recorded_baseline",
    "refuse_held",
    "refuse_other_tree",
    "require_resumable",
    "resumable_run",
    "resume_deadline",
    "sweep_left",
]
