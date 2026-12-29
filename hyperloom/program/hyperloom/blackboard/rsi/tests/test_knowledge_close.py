# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLOSE's knowledge in one call, and one session's frontier scoring and history digest for the judge."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from hyperloom.measure.compile import LocalBlobStore
from hyperloom.common.image_names import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.contracts.intent import IntentLayer
from hyperloom.contracts.blackboard.records import Learning, LearningRecord, BlackboardSnapshot
from hyperloom.contracts.blackboard.vocab import LearningKind
from hyperloom.blackboard.codec import encode
from hyperloom.blackboard.knowledge.breakdown import CloseOutcome, build_breakdown
from hyperloom.blackboard.rsi import archive, history, knowledge_close
from hyperloom.blackboard.rsi.archive import (
    ARCHIVE_ENV,
    ARCHIVED,
    NO_ARCHIVE,
    SKIPPED,
    STARTED_WITH_NO_SOURCE_CHANGES,
    TreeArchive,
    archive_session,
)
from hyperloom.blackboard.rsi.cases import CasePool
from hyperloom.blackboard.rsi.frontier import FrontierPolicy, FrontierScoring
from hyperloom.blackboard.learning_search import LEARNINGS_LOG, Retrieval, RetrievalLog, RetrievalSource
from hyperloom.blackboard.rsi.history import MAX_CHARS, session_stall_odds
from hyperloom.blackboard.rsi.lessons import (
    LessonPool,
    LessonRevision,
    LessonStanding,
    lesson_id_for,
    revision_id_for,
)
from hyperloom.blackboard.rsi.history import judge_history
from hyperloom.blackboard.rsi.menu import session_menus
from hyperloom.blackboard.rsi.knowledge_close import (
    ALREADY_RECORDED,
    DISABLED,
    FAILED,
    NO_CASE,
    NO_KB,
    NO_PROFILE,
    NO_REPORTS,
    NO_RETRIEVAL_LOG,
    STOP_AUDIT_REPORT,
    WRITTEN,
    CloseStep,
    CloseTargets,
    KnowledgeClose,
    close_knowledge,
)
from hyperloom.blackboard.rsi.similarity import task_conditions
from hyperloom.blackboard.rsi.tests.test_cases import IMAGE, _registered
from hyperloom.blackboard.rsi.tests.trees import HOUR, branch, tree
from hyperloom.blackboard.tests.factories import START, FakeClock, profile
from hyperloom.blackboard.tests.sessions import METRIC, scripted_session

#: The variables of a workspace set up for an Experience KB, which CLOSE no longer reads.
KB_URL = "HYPERLOOM_KB_URL"
KB_TOKEN = "HYPERLOOM_KB_TOKEN"
#: The steps CLOSE's report keeps by name and that write nothing.
UNWRITTEN = ("experiences", "learnings", "multibranch_experiences")
BUDGET = 2 * 3600.0
PAST = tree("past", branch("s1", [(1800.0, 3.0)], test_times=(0.0, 900.0, 1800.0)), task=task_conditions(profile()))
LEARNT = (
    LearningRecord(
        "s1:1",
        START + 10,
        Learning("s1", LearningKind.INSIGHT, "max-num-seqs 256 lifts decode at conc 64", "scheduler", "max num seqs"),
    ),
    LearningRecord(
        "s2:1", START + 20, Learning("s2", LearningKind.PITFALL, "split kv regresses here", layer=IntentLayer.CONFIG)
    ),
)


@pytest.fixture
def unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ARCHIVE_ENV, raising=False)


@pytest.fixture
def archived(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], TreeArchive]:
    """Names ``root`` as the archive the environment gives CLOSE, as an operator names a session's."""

    def name(root: Path) -> TreeArchive:
        monkeypatch.setenv(ARCHIVE_ENV, str(root))
        return TreeArchive(root)

    return name


@pytest.mark.usefixtures("unconfigured")
def test_without_an_archive_each_step_says_why_and_close_goes_on(snapshot: BlackboardSnapshot) -> None:
    done = close_knowledge(snapshot, METRIC)

    assert done == KnowledgeClose(
        experiences=CloseStep(DISABLED, NO_KB),
        learnings=CloseStep(DISABLED, NO_KB),
        archive=CloseStep(SKIPPED, "no_archive_configured"),
        multibranch_experiences=CloseStep(DISABLED, NO_KB),
    )


def test_an_archive_takes_the_tree_with_the_sessions_budget(
    snapshot: BlackboardSnapshot, tmp_path: Path, archived: Callable[[Path], TreeArchive]
) -> None:
    learnt = dataclasses.replace(snapshot, learnings=LEARNT)
    reports, archive = tmp_path / "reports", archived(tmp_path / "archive")

    done = close_knowledge(learnt, METRIC, budget_seconds=BUDGET, targets=CloseTargets(receipts=reports))

    assert done.archive == CloseStep(ARCHIVED)
    assert [(item.session_id, item.budget_seconds) for item in archive.load()] == [("sess-1", BUDGET)]
    assert done.multibranch_experiences == CloseStep(DISABLED, NO_KB)


@pytest.mark.usefixtures("unconfigured")
def test_the_report_keeps_the_three_steps_that_write_nothing_whatever_the_workspace_still_sets(
    snapshot: BlackboardSnapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(KB_URL, "http://127.0.0.1:24680")
    monkeypatch.setenv(KB_TOKEN, "workspace-token")
    reports = tmp_path / "reports"

    done = close_knowledge(snapshot, METRIC, targets=CloseTargets(receipts=reports)).steps()
    unprofiled = close_knowledge(dataclasses.replace(snapshot, profile=None), METRIC).steps()

    assert [done[name] for name in UNWRITTEN] == [CloseStep(DISABLED, NO_KB)] * 3
    assert [unprofiled[name] for name in UNWRITTEN] == [CloseStep(SKIPPED, NO_PROFILE)] * 3
    assert reports.is_dir() and not list(reports.glob("experience_kb_*"))


@pytest.mark.usefixtures("unconfigured")
def test_a_session_stopped_before_its_baseline_writes_nothing_beside_the_archive(
    snapshot: BlackboardSnapshot, tmp_path: Path, archived: Callable[[Path], TreeArchive]
) -> None:
    archive, reports = archived(tmp_path / "archive"), tmp_path / "reports"
    assert snapshot.profile is not None
    close_knowledge(snapshot, METRIC, targets=CloseTargets(receipts=reports / "1"))
    stopped = dataclasses.replace(
        snapshot,
        profile=dataclasses.replace(snapshot.profile, session_id="sess-2"),
        baselines=(),
        learnings=LEARNT,
        taken_at=snapshot.taken_at + HOUR,
    )
    before = {path: path.read_bytes() for path in archive.root.rglob("*") if path.is_file()}

    done = close_knowledge(stopped, METRIC, targets=CloseTargets(receipts=reports / "2"))

    assert {path: path.read_bytes() for path in archive.root.rglob("*") if path.is_file()} == before
    unarchived = CloseStep(SKIPPED, "no_profile_or_baseline")
    assert done.archive == unarchived
    beside = ("lessons", "lesson_standings", "regression_cases")
    assert [done.steps()[name] for name in beside] == [unarchived] * 3


@pytest.mark.usefixtures("unconfigured")
def test_a_session_held_to_launch_configuration_leaves_no_tree_or_lesson_in_the_archive(
    snapshot: BlackboardSnapshot, tmp_path: Path, archived: Callable[[Path], TreeArchive]
) -> None:
    """``run --no-source-changes``: a later session reads nothing of it as a peer's."""
    archive = archived(tmp_path / "archive")
    assert snapshot.profile is not None
    held = dataclasses.replace(
        snapshot, profile=dataclasses.replace(snapshot.profile, source_changes=False), learnings=LEARNT
    )

    done = close_knowledge(held, METRIC, targets=CloseTargets(receipts=tmp_path / "reports"))

    assert not [path for path in archive.root.rglob("*") if path.is_file()]
    unarchived = CloseStep(SKIPPED, STARTED_WITH_NO_SOURCE_CHANGES)
    assert done.archive == unarchived
    beside = ("lessons", "lesson_standings", "regression_cases")
    assert [done.steps()[name] for name in beside] == [unarchived] * 3
    assert done.stop_audit.status == WRITTEN


@pytest.mark.usefixtures("unconfigured")
def test_each_rsi_step_of_close_says_why_it_kept_nothing_and_close_goes_on(
    snapshot: BlackboardSnapshot, tmp_path: Path, archived: Callable[[Path], TreeArchive]
) -> None:
    session = dataclasses.replace(snapshot, learnings=LEARNT)
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where a folder should be\n")

    def closed(state: BlackboardSnapshot, targets: CloseTargets) -> KnowledgeClose:
        return close_knowledge(state, METRIC, targets=targets)

    bare = closed(session, CloseTargets())
    archived(tmp_path / "archive")
    unprofiled = closed(dataclasses.replace(session, profile=None), CloseTargets(receipts=tmp_path / "reports"))
    archived(blocked)
    no_archive = closed(session, CloseTargets(receipts=tmp_path / "reports"))
    archived(tmp_path / "written")
    no_receipts = closed(session, CloseTargets(receipts=blocked))

    assert bare.lessons == CloseStep(SKIPPED, NO_ARCHIVE)
    assert unprofiled.lessons == CloseStep(SKIPPED, NO_PROFILE)
    unwritable = CloseStep(SKIPPED, "archive_unwritable")
    assert (no_archive.archive, no_archive.lessons) == (unwritable,) * 2
    assert no_receipts.stop_audit.status == FAILED
    assert (no_receipts.archive.status, no_receipts.lessons.status) == (ARCHIVED, WRITTEN)


@pytest.mark.usefixtures("unconfigured")
def test_the_sessions_menus_read_the_archive(
    snapshot: BlackboardSnapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = TreeArchive(tmp_path / "archive")
    assert archive_session(snapshot, METRIC, archive).status == ARCHIVED
    monkeypatch.setenv(ARCHIVE_ENV, str(tmp_path / "archive"))

    menus = session_menus(METRIC)
    held = session_menus(METRIC, False)
    monkeypatch.delenv(ARCHIVE_ENV)

    assert menus is not None and [tree.session_id for tree in menus.trees] == ["sess-1"]
    assert (menus.source_changes, held is not None and held.source_changes) == (True, False)
    assert session_menus(METRIC) is None


@pytest.mark.usefixtures("unconfigured")
def test_close_writes_the_stop_audit_of_the_sessions_stops_beside_the_receipts(
    snapshot: BlackboardSnapshot, tmp_path: Path, archived: Callable[[Path], TreeArchive]
) -> None:
    reports = tmp_path / "reports"
    archived(tmp_path)

    done = close_knowledge(snapshot, METRIC, targets=CloseTargets(receipts=reports))

    counts = {
        "stops": 1,
        "judge_stops": 0,
        "early_stops": 0,
        "below_bar": 0,
        "probations": 0,
        "probations_committed": 0,
    }
    assert done.stop_audit == CloseStep(WRITTEN, "the judge stopped no branch", counts)
    assert (reports / STOP_AUDIT_REPORT).read_text(encoding="utf-8").startswith("# Stop audit of sess-1\n")
    assert close_knowledge(snapshot, METRIC).stop_audit == CloseStep(SKIPPED, NO_REPORTS)


@pytest.mark.usefixtures("unconfigured")
def test_close_writes_the_registered_cases_beside_the_archive(
    snapshot: BlackboardSnapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(IMAGE_REF_VAR, "rocm/vllm:v0.11")
    monkeypatch.setenv(IMAGE_DIGEST_VAR, IMAGE)
    monkeypatch.setenv(ARCHIVE_ENV, str(tmp_path / "archive"))
    blobs = LocalBlobStore(tmp_path / "blobs")
    targets = CloseTargets(blobs=blobs.root)

    registered = _registered(snapshot, blobs, "p1")
    done = close_knowledge(registered, METRIC, targets=targets)
    again = close_knowledge(registered, METRIC, targets=targets)
    without = close_knowledge(snapshot, METRIC, targets=targets)

    assert done.regression_cases == CloseStep(WRITTEN, "", {"written": 1, "skipped": 0})
    assert len(CasePool.beside(TreeArchive(tmp_path / "archive")).entries()) == 1
    assert again.regression_cases == CloseStep(SKIPPED, ALREADY_RECORDED, {"written": 0, "skipped": 0})
    assert without.regression_cases.reason == NO_CASE


@pytest.mark.usefixtures("unconfigured")
def test_close_pools_the_learnings_beside_the_archive_and_records_the_shown_lessons_standing_once(
    snapshot: BlackboardSnapshot, tmp_path: Path, archived: Callable[[Path], TreeArchive]
) -> None:
    pool, reports = LessonPool(tmp_path), tmp_path / "reports"
    earlier = LessonRevision(
        revision_id_for("past-1", "b02:1"),
        lesson_id_for("past-1", "b02:1"),
        LearningKind.PITFALL,
        "attention split kv regresses when attention is not the bottleneck",
        task_conditions(profile()),
        "specialist:past-1/b02",
        START - HOUR,
        session_id="past-1",
        target="attention",
        mechanism="split kv",
    )
    pool.write(earlier)
    before_its_tests = dataclasses.replace(snapshot, taken_at=START - 1.0)
    RetrievalLog(reports / LEARNINGS_LOG).record(
        before_its_tests, Retrieval("s2", RetrievalSource.BRIEF, "attention"), (), past=[earlier.lesson_id]
    )
    learnt = dataclasses.replace(snapshot, learnings=LEARNT)
    archived(tmp_path)
    targets = CloseTargets(receipts=reports)

    done = close_knowledge(learnt, METRIC, targets=targets)
    again = close_knowledge(learnt, METRIC, targets=targets)

    assert done.lessons == CloseStep(WRITTEN, counts={"new": 2})
    assert done.lesson_standings.status == WRITTEN and done.lesson_standings.counts["lessons"] == 1
    assert [standing.lessons for standing in pool.standings()] == [{earlier.lesson_id: LessonStanding(1, borne_out=1)}]
    assert again.lessons == CloseStep(SKIPPED, counts={"duplicate": 2})
    assert again.lesson_standings.status == SKIPPED and again.lesson_standings.reason == ALREADY_RECORDED


@pytest.mark.usefixtures("unconfigured")
def test_a_step_that_raises_is_recorded_and_the_steps_after_it_still_run(
    snapshot: BlackboardSnapshot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    archived: Callable[[Path], TreeArchive],
) -> None:
    def broken(*_args: object, **_kwargs: object) -> object:
        raise ValueError("the pool does not load")

    monkeypatch.setattr(knowledge_close, "publish_lessons", broken)

    archived(tmp_path / "archive")
    done = close_knowledge(snapshot, METRIC, targets=CloseTargets(receipts=tmp_path / "reports"))

    assert done.lessons == CloseStep(FAILED, "ValueError: the pool does not load")
    assert (done.archive.status, done.stop_audit.status) == (ARCHIVED, WRITTEN)
    assert done.regression_cases == CloseStep(SKIPPED, NO_CASE)


def test_without_a_profile_nothing_is_published_or_archived(
    snapshot: BlackboardSnapshot, tmp_path: Path, archived: Callable[[Path], TreeArchive]
) -> None:
    archived(tmp_path)
    done = close_knowledge(dataclasses.replace(snapshot, profile=None), METRIC)

    assert done == KnowledgeClose(
        experiences=CloseStep(SKIPPED, NO_PROFILE),
        learnings=CloseStep(SKIPPED, NO_PROFILE),
        archive=CloseStep(SKIPPED, "no_profile_or_baseline"),
        multibranch_experiences=CloseStep(SKIPPED, NO_PROFILE),
        lessons=CloseStep(SKIPPED, NO_PROFILE),
        lesson_standings=CloseStep(SKIPPED, NO_RETRIEVAL_LOG),
    )


def test_the_breakdown_records_the_knowledge_steps_only_when_given(snapshot: BlackboardSnapshot) -> None:
    counts = {"created": 2, "skipped": 0, "errors": 0}
    done = KnowledgeClose(CloseStep(WRITTEN, counts=counts), CloseStep(DISABLED, NO_KB), CloseStep(ARCHIVED))

    stepped = {name: encode(step) for name, step in done.steps().items()}

    close = build_breakdown(snapshot, CloseOutcome(knowledge=stepped))["close"]

    assert close["knowledge"] == {
        "experiences": {"status": WRITTEN, "reason": "", "counts": counts},
        "multibranch_experiences": {"status": DISABLED, "reason": NO_KB, "counts": {}},
        "learnings": {"status": DISABLED, "reason": NO_KB, "counts": {}},
        "archive": {"status": ARCHIVED, "reason": "", "counts": {}},
        "lessons": {"status": SKIPPED, "reason": NO_ARCHIVE, "counts": {}},
        "lesson_standings": {"status": SKIPPED, "reason": NO_ARCHIVE, "counts": {}},
        "stop_audit": {"status": SKIPPED, "reason": NO_REPORTS, "counts": {}},
        "regression_cases": {"status": SKIPPED, "reason": NO_CASE, "counts": {}},
    }
    assert json.loads(json.dumps(close["knowledge"])) == close["knowledge"]
    assert "knowledge" not in build_breakdown(snapshot)["close"]


async def test_frontier_scoring_sizes_its_windows_to_the_budget_and_reads_the_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blackboard = await scripted_session(tmp_path / "blackboard", FakeClock())
    TreeArchive(tmp_path / "archive").put(PAST)
    monkeypatch.setenv(ARCHIVE_ENV, str(tmp_path / "archive"))
    history = archive.archived_history()
    policy = FrontierPolicy.for_budget(METRIC, BUDGET)

    scoring = FrontierScoring(blackboard, policy, history)
    await scoring.progress()

    assert scoring.policy == policy
    assert [item.session_id for item in scoring.history] == ["past"]


def test_the_judge_reads_the_stall_odds_of_the_archive_and_of_the_session_itself(
    snapshot: BlackboardSnapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    odds = session_stall_odds(snapshot, (PAST,), METRIC)
    alone = session_stall_odds(snapshot, (), METRIC)

    assert odds is not None and alone is not None
    assert (odds.sessions, alone.sessions) == (1, 0)
    assert judge_history(snapshot, (PAST,), METRIC) == odds.render(MAX_CHARS)
    assert judge_history(snapshot, (), METRIC) == ""
    assert judge_history(dataclasses.replace(snapshot, profile=None), (PAST,), METRIC) == ""
    monkeypatch.setattr(history, "MAX_CHARS", 80)
    assert len(judge_history(snapshot, (PAST,), METRIC)) <= 80
