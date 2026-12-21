# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What CLOSE calls on the blackboard's knowledge.

:func:`close_knowledge` is CLOSE's one call after the Recipe KB write-back: the session's search tree goes to the
  archive. The specialists' learnings go to the RSI lesson pool beside the archive, revising and retiring the past
  sessions' lessons they name, and the pooled lessons the session showed get their standing from what its branches
  did next (:mod:`rsi.lesson_close`).
  The stop audit of this session's stops and probations against the stall odds the judge read goes to the session's
  reports folder (:mod:`rsi.stops`). The regression cases the session registered go to the case pool beside the archive, for the sessions after it on the same image and model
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
from hyperloom.blackboard.rsi.history import stall_odds
from hyperloom.blackboard.rsi.lesson_close import publish_lessons, session_standings
from hyperloom.blackboard.rsi.lessons import LessonPool
from hyperloom.blackboard.rsi.stops import stop_audit

log = logging.getLogger(__name__)

WRITTEN = "written"
DISABLED = "disabled"
FAILED = "failed"
NO_KB = "no_experience_kb_configured"
#: The stop audit, written to the session's reports folder at every CLOSE.
STOP_AUDIT_REPORT = "stop-audit.md"
NO_REPORTS = "no_reports_folder"
NO_RETRIEVAL_LOG = "no_retrieval_log"
NO_LESSON_SHOWN = "no_pooled_lesson_shown"
ALREADY_RECORDED = "already_recorded"
NO_CASE = "no_case_registered"
NO_BLOBS = "no_blob_store"
#: The steps of :class:`KnowledgeClose` that write beside the archive, which a session the archive holds no search tree
#: of skips.
_BESIDE_THE_ARCHIVE = (
    "lessons",
    "lesson_standings",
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
    whose counts are the stops and probations by what came of them, and the regression cases into the case pool. ``experiences``,
    ``learnings`` and ``multibranch_experiences`` are names the report keeps for steps that write nothing."""

    experiences: CloseStep
    learnings: CloseStep
    archive: CloseStep
    multibranch_experiences: CloseStep = CloseStep(DISABLED, NO_KB)
    lessons: CloseStep = CloseStep(SKIPPED, NO_ARCHIVE)
    lesson_standings: CloseStep = CloseStep(SKIPPED, NO_ARCHIVE)
    stop_audit: CloseStep = CloseStep(SKIPPED, NO_REPORTS)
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


def _audited(snapshot: BlackboardSnapshot, metric: str, path: Path | None) -> CloseStep:
    """The stop audit of the session, read against the stall odds of the archive a running session reads and of the
    session, written to ``path``."""

    if path is None:
        return CloseStep(SKIPPED, NO_REPORTS)
    try:
        tree = tree_from_snapshot(snapshot, metric)
        audit = stop_audit(tree, stall_odds(archived_history(), tree))
        atomic_write_text(path, audit.render() + "\n", options=WriteOptions(make_parents=True))
    except NotRecorded:
        return CloseStep(SKIPPED, NO_PROFILE)
    except STEP_ERRORS as exc:
        return _failed("write the stop audit", exc)
    return CloseStep(WRITTEN, audit.note(), audit.counts())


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


@dataclass(frozen=True)
class CloseTargets:
    """Where CLOSE's knowledge goes besides the archive the environment names: ``receipts`` is the folder
    for the reports its steps write, none without it, where the session's retrieval log lies too. ``blobs`` is the
    session's blob store, which holds the cases of its regression set, none without it."""

    receipts: Path | None = None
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
    ``targets`` names the folder of the steps' reports and the blob store; the archive steps
    write to the archive the environment names, the lessons to the pool beside it, which CLOSE writes to even when the
    session read nothing from it. ``cross_image`` names, by canonical id, the Recipe KB champions PRELUDE prepared from
    another image than the session's, whose replays the archived tree marks. A session the configured archive holds no search tree of, one stopped before its baseline among them, writes nothing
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
    "NO_PROFILE",
    "NO_REPORTS",
    "NO_RETRIEVAL_LOG",
    "STEP_ERRORS",
    "STOP_AUDIT_REPORT",
    "WRITTEN",
    "CloseStep",
    "CloseTargets",
    "KnowledgeClose",
    "close_knowledge",
]
