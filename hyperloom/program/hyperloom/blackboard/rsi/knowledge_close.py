# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What CLOSE calls on the blackboard's knowledge.

:func:`close_knowledge` is CLOSE's one call after the Recipe KB write-back: the session's search tree goes to the
  archive. The specialists' learnings go to the RSI lesson pool beside the archive, revising and retiring the past
  sessions' lessons they name, and the pooled lessons the session showed get their standing from what its branches
  did next (:mod:`rsi.lesson_close`).
  Beside the receipts goes the stop audit of this session's stops and probations against the stall odds the judge
  read (:mod:`rsi.stops`). A session that
  played a scheduling playbook is kept as its trial beside the playbook pool, which may crown or retire a playbook
  (:mod:`rsi.ladder`); then the scheduling replay reruns over the archive with this session's tree in it, against the
  champion, and says which of its readings moved since the last CLOSE. Then the specialists' outcomes, the menu's
  branches beside its control, go beside the receipts and the archive (:mod:`rsi.outcomes`), and, given the judge's
  transcript, its exchanges beside the archive for R2 to ask again (:mod:`rsi.decisions`). The regression cases the
  session registered go to the case pool beside the archive, for the sessions after it on the same image and model
  (:mod:`rsi.cases`). A step that cannot be done says why and never stops CLOSE; :meth:`KnowledgeClose.steps` are
  what the breakdown records (``CloseOutcome.knowledge`` of ``build_breakdown``).

The archive is the one ``HYPERLOOM_RSI_ARCHIVE`` names. The steps ``experiences``, ``learnings`` and
``multibranch_experiences`` write nothing: the report keeps their names, and each says ``disabled``, or ``skipped``
for a session without a profile.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from hyperloom_common.io import WriteOptions, atomic_write_text
from hyperloom_common.jsonio import read_jsonl
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.contracts.blackboard import NotRecorded
from hyperloom.contracts.blackboard.records import BlackboardSnapshot
from hyperloom.blackboard.codec import encode
from hyperloom.blackboard.learning_search import LEARNINGS_LOG
from hyperloom.blackboard.rsi.archive import (
    archived_history,
    NO_ARCHIVE,
    SKIPPED,
    TreeArchive,
    archive_session,
    tree_from_snapshot,
)
from hyperloom.blackboard.rsi.cases import NO_PROFILE, CasePool, image_digest_from_env, pool_cases
from hyperloom.blackboard.rsi.decisions import archive_decisions
from hyperloom.blackboard.rsi.history import stall_odds
from hyperloom.blackboard.rsi.lesson_close import publish_lessons, session_standings
from hyperloom.blackboard.rsi.lessons import LessonPool
from hyperloom.blackboard.rsi.menu import MENU_LOG, MenuLog
from hyperloom.blackboard.rsi.ladder import (
    moved,
    record_standing,
    record_trial,
    replay_standing,
    settle,
    standing_report,
    standings,
    trial_of,
)
from hyperloom.blackboard.rsi.outcomes import OUTCOMES_REPORT, OutcomePool, specialist_outcomes
from hyperloom.blackboard.rsi.playbook import (
    CHAMPION_KEY,
    FALLBACK_KEY,
    PLAYBOOK_KEY,
    PlaybookPool,
)
from hyperloom.blackboard.rsi.similarity import task_conditions, workload_kind
from hyperloom.blackboard.rsi.stops import stop_audit

log = logging.getLogger(__name__)

WRITTEN = "written"
DISABLED = "disabled"
FAILED = "failed"
NO_KB = "no_experience_kb_configured"
#: The stop audit, written beside the receipts at every CLOSE.
STOP_AUDIT_REPORT = "stop-audit.md"
#: The scheduling replay rerun over the archive, written beside the receipts at every CLOSE.
SCHEDULING_REPLAY_REPORT = "scheduling-replay.md"
NO_REPORTS = "no_reports_folder"
NO_RETRIEVAL_LOG = "no_retrieval_log"
NO_LESSON_SHOWN = "no_pooled_lesson_shown"
ALREADY_RECORDED = "already_recorded"
NO_PLAYBOOK_PLAYED = "no_playbook_played"
NO_TREES = "no_archived_tree"
NO_TRANSCRIPT = "no_judge_transcript"
NO_CASE = "no_case_registered"
NO_BLOBS = "no_blob_store"
#: The steps of :class:`KnowledgeClose` that write beside the archive, which a session the archive holds no search tree
#: of skips.
_BESIDE_THE_ARCHIVE = (
    "lessons",
    "lesson_standings",
    "playbook_trial",
    "scheduling_replay",
    "specialist_outcomes",
    "judge_decisions",
    "regression_cases",
)
#: The steps of :class:`KnowledgeClose` that write nothing, which the report keeps by name.
_UNWRITTEN = ("experiences", "learnings", "multibranch_experiences")
#: What a step raises when its target or its input lets it down; CLOSE records it and goes on.
STEP_ERRORS = (LookupError, OSError, RuntimeError, ValueError)


@dataclass(frozen=True)
class CloseStep:
    """What one knowledge step of CLOSE did: ``status``, why when it wrote nothing or not all, and how many by status
    (``counts``)."""

    status: str
    reason: str = ""
    counts: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class KnowledgeClose:
    """CLOSE's knowledge steps: the archived search tree, the learnings into the RSI lesson pool
    (``lessons``), the standing of the pooled lessons the session showed, the stop audit,
    whose counts are the stops and probations by what came of them, the playbook trial, the scheduling replay rerun,
    the specialists' outcomes, the judge's decisions, and the regression cases into the case pool. ``experiences``,
    ``learnings`` and ``multibranch_experiences`` are names the report keeps for steps that write nothing."""

    experiences: CloseStep
    learnings: CloseStep
    archive: CloseStep
    multibranch_experiences: CloseStep = CloseStep(DISABLED, NO_KB)
    lessons: CloseStep = CloseStep(SKIPPED, NO_ARCHIVE)
    lesson_standings: CloseStep = CloseStep(SKIPPED, NO_ARCHIVE)
    stop_audit: CloseStep = CloseStep(SKIPPED, NO_REPORTS)
    playbook_trial: CloseStep = CloseStep(SKIPPED, NO_PLAYBOOK_PLAYED)
    scheduling_replay: CloseStep = CloseStep(SKIPPED, NO_REPORTS)
    specialist_outcomes: CloseStep = CloseStep(SKIPPED, NO_REPORTS)
    judge_decisions: CloseStep = CloseStep(SKIPPED, NO_TRANSCRIPT)
    regression_cases: CloseStep = CloseStep(SKIPPED, NO_CASE)

    def steps(self) -> dict[str, CloseStep]:
        """The steps by their names in the breakdown's ``close.knowledge``."""

        return {
            "experiences": self.experiences,
            "multibranch_experiences": self.multibranch_experiences,
            "learnings": self.learnings,
            "archive": self.archive,
            "lessons": self.lessons,
            "lesson_standings": self.lesson_standings,
            "stop_audit": self.stop_audit,
            "playbook_trial": self.playbook_trial,
            "scheduling_replay": self.scheduling_replay,
            "specialist_outcomes": self.specialist_outcomes,
            "judge_decisions": self.judge_decisions,
            "regression_cases": self.regression_cases,
        }


def _failed(what: str, exc: Exception) -> CloseStep:
    log.warning("CLOSE could not %s: %s", what, exc)
    return CloseStep(FAILED, f"{type(exc).__name__}: {exc}")


def _archived(
    snapshot: BlackboardSnapshot,
    metric: str,
    archive: TreeArchive | None,
    *,
    budget_seconds: float | None,
    cross_image: Collection[str] = (),
) -> CloseStep:
    try:
        result = archive_session(snapshot, metric, archive, budget_seconds=budget_seconds, cross_image=cross_image)
    except STEP_ERRORS as exc:
        return _failed("archive the search tree", exc)
    return CloseStep(result.status, result.reason)


def _trialled(
    snapshot: BlackboardSnapshot,
    metric: str,
    archive: TreeArchive | None,
    *,
    budget_seconds: float | None,
) -> CloseStep:
    """The session kept as a trial of the playbook it played, beside the pool, and what that settles: a playbook
    crowned or retired (:func:`~hyperloom.blackboard.rsi.ladder.settle`). Its task names the configured
    ``budget_seconds``, as the archived tree does: the time a blackboard spans differs from session to session, and
    R3 pairs and bands only sessions of one task. Its champion is the one its policy versions name beside the playbook,
    and the pool's at CLOSE for a session recorded before they named one."""

    versions = snapshot.fingerprints[-1].policy_versions if snapshot.fingerprints else {}
    played = versions.get(PLAYBOOK_KEY)
    if not played:
        return CloseStep(SKIPPED, NO_PLAYBOOK_PLAYED)
    if archive is None:
        return CloseStep(SKIPPED, NO_ARCHIVE)
    try:
        tree = tree_from_snapshot(snapshot, metric, budget_seconds=budget_seconds)
        pool = PlaybookPool.beside(archive)
        champion = versions.get(CHAMPION_KEY) or pool.champion().label
        audit = stop_audit(tree, stall_odds(archived_history(archive), tree.task, session=tree))
        trial = trial_of(tree, audit, played, champion, fell_back=bool(versions.get(FALLBACK_KEY)))
        written = record_trial(pool, trial)
        settled = settle(pool, snapshot.taken_at, trial.task)
    except NotRecorded:
        return CloseStep(SKIPPED, NO_PROFILE)
    except STEP_ERRORS as exc:
        return _failed("keep the playbook trial", exc)
    reason = "; ".join(settled) or ("" if written else ALREADY_RECORDED)
    return CloseStep(WRITTEN if written else SKIPPED, reason, {"trials": int(written), "settled": len(settled)})


def _audited(snapshot: BlackboardSnapshot, metric: str, path: Path | None) -> CloseStep:
    """The stop audit of the session, read against the stall odds of the archive a running session reads and of the
    session, written to ``path``."""

    if path is None:
        return CloseStep(SKIPPED, NO_REPORTS)
    try:
        tree = tree_from_snapshot(snapshot, metric)
        audit = stop_audit(tree, stall_odds(archived_history(), tree.task, session=tree))
        atomic_write_text(path, audit.render() + "\n", options=WriteOptions(make_parents=True))
    except NotRecorded:
        return CloseStep(SKIPPED, NO_PROFILE)
    except STEP_ERRORS as exc:
        return _failed("write the stop audit", exc)
    return CloseStep(WRITTEN, audit.note(), audit.counts())


def _decided(snapshot: BlackboardSnapshot, archive: TreeArchive | None, transcript: Path | None) -> CloseStep:
    """The judge's exchanges of the session's ``transcript``, kept beside the archive for R2 and the offline
    generations (:mod:`rsi.decisions`)."""

    if transcript is None or not transcript.is_file():
        return CloseStep(SKIPPED, NO_TRANSCRIPT)
    if archive is None:
        return CloseStep(SKIPPED, NO_ARCHIVE)
    if snapshot.profile is None:
        return CloseStep(SKIPPED, NO_PROFILE)
    try:
        kept = archive_decisions(transcript, archive, snapshot.profile.session_id)
    except STEP_ERRORS as exc:
        return _failed("keep the judge's decisions", exc)
    if kept is None:
        return CloseStep(SKIPPED, ALREADY_RECORDED)
    return CloseStep(WRITTEN, counts={"calls": kept})


def _pooled_cases(snapshot: BlackboardSnapshot, archive: TreeArchive | None, blobs: Path | None) -> CloseStep:
    """The regression cases the session registered, read from its blob store, into the case pool beside the archive
    as cases of the image the environment names (:mod:`rsi.cases`)."""

    if not snapshot.regressions:
        return CloseStep(SKIPPED, NO_CASE)
    if archive is None:
        return CloseStep(SKIPPED, NO_ARCHIVE)
    if blobs is None:
        return CloseStep(SKIPPED, NO_BLOBS)
    try:
        pool = CasePool.beside(archive)
        pooled = pool_cases(snapshot, LocalBlobStore(blobs), pool, image_digest_from_env())
    except STEP_ERRORS as exc:
        return _failed("pool the regression cases", exc)
    counts = {"written": pooled.written, "skipped": pooled.skipped}
    reason = "; ".join(pooled.reasons)
    if pooled.written:
        return CloseStep(WRITTEN, reason, counts)
    return CloseStep(FAILED if pooled.skipped else SKIPPED, reason or ALREADY_RECORDED, counts)


def _outcomes(snapshot: BlackboardSnapshot, archive: TreeArchive | None, receipts: Path | None) -> CloseStep:
    """The specialists' outcomes, the menu's branches beside its control, read against the menus the session's log
    kept beside the receipts; written there, and kept beside the archive for the studies to add up."""

    if receipts is None:
        return CloseStep(SKIPPED, NO_REPORTS)
    if snapshot.profile is None:
        return CloseStep(SKIPPED, NO_PROFILE)
    try:
        found = specialist_outcomes(snapshot, MenuLog(receipts / MENU_LOG).menus(), archived_history(archive))
        report = receipts / OUTCOMES_REPORT
        atomic_write_text(report, found.render() + "\n", options=WriteOptions(make_parents=True))
        kept = OutcomePool.beside(archive).record(found) if archive is not None else False
    except STEP_ERRORS as exc:
        return _failed("count the specialists' outcomes", exc)
    tests = {f"{name}_tests": group.tests for name, group in found.groups.items()}
    return CloseStep(WRITTEN, found.note(), {"kept": int(kept), **tests})


def _replayed(snapshot: BlackboardSnapshot, archive: TreeArchive | None, path: Path | None) -> CloseStep:
    """The scheduling replay rerun over the archived sessions of this session's workload kind, its own tree among
    them, against the champion, written to ``path``; its standing kept beside the playbook pool for the next CLOSE to
    read what moved against. A gain in interactivity and one in throughput do not average."""

    if path is None:
        return CloseStep(SKIPPED, NO_REPORTS)
    if archive is None:
        return CloseStep(SKIPPED, NO_ARCHIVE)
    if snapshot.profile is None:
        return CloseStep(SKIPPED, NO_PROFILE)
    kind = workload_kind(task_conditions(snapshot.profile))
    trees = tuple(tree for tree in archived_history(archive) if workload_kind(tree.task) == kind)
    if not trees:
        return CloseStep(SKIPPED, NO_TREES)
    try:
        pool = PlaybookPool.beside(archive)
        previous = next((item for item in reversed(standings(pool)) if item.at < snapshot.taken_at), None)
        standing, comparisons = replay_standing(
            trees, pool, session_id=snapshot.profile.session_id, at=snapshot.taken_at
        )
        record_standing(pool, standing)
        atomic_write_text(
            path, standing_report(standing, comparisons, previous) + "\n", options=WriteOptions(make_parents=True)
        )
    except STEP_ERRORS as exc:
        return _failed("rerun the scheduling replay", exc)
    shifted = moved(previous, standing)
    return CloseStep(WRITTEN, "; ".join(shifted), {"sessions": standing.sessions, "moved": len(shifted)})


@dataclass(frozen=True)
class CloseTargets:
    """Where CLOSE's knowledge goes besides the archive the environment names: ``receipts`` is the folder
    for the reports its steps write, none without it, where the session's retrieval log lies too. ``judge_transcript``
    is the judge's transcript of the session, whose exchanges go beside the archive (:mod:`rsi.decisions`), none
    without it. ``blobs`` is the session's blob store, which holds the cases of its regression set, none without it."""

    receipts: Path | None = None
    judge_transcript: Path | None = None
    blobs: Path | None = None

    def receipt(self, name: str) -> Path | None:
        return self.receipts / name if self.receipts is not None else None


def close_knowledge(
    snapshot: BlackboardSnapshot,
    metric: str,
    *,
    budget_seconds: float | None = None,
    targets: CloseTargets = CloseTargets(),
    cross_image: Collection[str] = (),
) -> KnowledgeClose:
    """CLOSE, after the Recipe KB write-back: what the session leaves the sessions after it.

    ``metric`` is the recorded-value throughput metric. ``budget_seconds`` is the session's configured budget, which
    later sessions compare the archived tree at shares of; without it the archive uses the time the blackboard spans.
    ``targets`` names the folder of the steps' reports, the judge's transcript and the blob store; the archive steps
    write to the archive the environment names, the lessons to the pool beside it, which CLOSE writes to even when the
    session read nothing from it. ``cross_image`` names, by canonical id, the Recipe KB champions PRELUDE prepared from
    another image than the session's, whose replays the archived tree marks. The scheduling replay runs before the
    playbook trial is settled, so a CLOSE settles its trials on the standing it wrote itself, not on an earlier one.
    A session the configured archive holds no search tree of, one stopped before its baseline among them, writes nothing
    beside the archive: each of those steps is skipped for the archive step's reason. The steps that write nothing
    (:data:`_UNWRITTEN`) say ``disabled``, and ``skipped`` for a session without a profile.
    """

    archive = TreeArchive.from_env()
    profile = snapshot.profile
    nothing = CloseStep(SKIPPED, NO_PROFILE) if profile is None else CloseStep(DISABLED, NO_KB)
    unwritten = dict.fromkeys(_UNWRITTEN, nothing)
    archived = _archived(snapshot, metric, archive, budget_seconds=budget_seconds, cross_image=cross_image)
    stop_audit = _audited(snapshot, metric, targets.receipt(STOP_AUDIT_REPORT))
    if archive is not None and profile is not None and not archive.holds(profile.session_id):
        beside = dict.fromkeys(_BESIDE_THE_ARCHIVE, CloseStep(SKIPPED, archived.reason))
        return KnowledgeClose(**unwritten, archive=archived, stop_audit=stop_audit, **beside)
    lesson_pool = LessonPool.beside(archive) if archive is not None else None
    return KnowledgeClose(
        **unwritten,
        archive=archived,
        lessons=_lessons(snapshot, lesson_pool),
        lesson_standings=_standings(snapshot, lesson_pool, targets.receipt(LEARNINGS_LOG)),
        stop_audit=stop_audit,
        scheduling_replay=_replayed(snapshot, archive, targets.receipt(SCHEDULING_REPLAY_REPORT)),
        playbook_trial=_trialled(snapshot, metric, archive, budget_seconds=budget_seconds),
        specialist_outcomes=_outcomes(snapshot, archive, targets.receipts),
        judge_decisions=_decided(snapshot, archive, targets.judge_transcript),
        regression_cases=_pooled_cases(snapshot, archive, targets.blobs),
    )


def _lessons(snapshot: BlackboardSnapshot, pool: LessonPool | None) -> CloseStep:
    """The session's learnings into ``pool``."""

    if pool is None:
        return CloseStep(SKIPPED, NO_ARCHIVE)
    try:
        published = publish_lessons(snapshot, pool)
    except NotRecorded:
        return CloseStep(SKIPPED, NO_PROFILE)
    except STEP_ERRORS as exc:
        return _failed("publish the lessons", exc)
    if published.written:
        status = WRITTEN
    else:
        status = FAILED if published.reasons else SKIPPED
    return CloseStep(status, "; ".join(published.reasons), published.counts)


def _standings(snapshot: BlackboardSnapshot, pool: LessonPool | None, log_path: Path | None) -> CloseStep:
    """The standing of each pooled lesson the session's retrieval log at ``log_path`` says it showed."""

    if pool is None:
        return CloseStep(SKIPPED, NO_ARCHIVE)
    if log_path is None or not log_path.is_file():
        return CloseStep(SKIPPED, NO_RETRIEVAL_LOG)
    try:
        standings = session_standings(snapshot, pool, read_jsonl(log_path))
        if not standings.lessons:
            return CloseStep(SKIPPED, NO_LESSON_SHOWN)
        written = pool.record_standings(standings)
    except NotRecorded:
        return CloseStep(SKIPPED, NO_PROFILE)
    except STEP_ERRORS as exc:
        return _failed("record the lessons' standings", exc)
    totals: Counter[str] = Counter()
    for standing in standings.lessons.values():
        totals.update(encode(standing))
    counts = {"lessons": len(standings.lessons), **totals}
    return CloseStep(WRITTEN if written else SKIPPED, "" if written else ALREADY_RECORDED, counts)


__all__ = [
    "DISABLED",
    "FAILED",
    "NO_KB",
    "ALREADY_RECORDED",
    "NO_BLOBS",
    "NO_CASE",
    "NO_LESSON_SHOWN",
    "NO_PLAYBOOK_PLAYED",
    "NO_PROFILE",
    "NO_REPORTS",
    "NO_RETRIEVAL_LOG",
    "NO_TRANSCRIPT",
    "NO_TREES",
    "SCHEDULING_REPLAY_REPORT",
    "STEP_ERRORS",
    "STOP_AUDIT_REPORT",
    "WRITTEN",
    "CloseStep",
    "CloseTargets",
    "KnowledgeClose",
    "close_knowledge",
]
