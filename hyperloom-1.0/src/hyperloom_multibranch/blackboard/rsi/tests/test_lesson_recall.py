# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Past sessions' lessons for a branch's next decision: matched by words, weighed by how alike the sessions are and by
the lesson's standing, and never one this session already revised or retired."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from hyperloom_multibranch.contracts.blackboard.peers import IntentLayer
from hyperloom_multibranch.contracts.blackboard.records import Learning, LearningRecord, BlackboardSnapshot
from hyperloom_multibranch.contracts.blackboard.vocab import LearningKind
from hyperloom_multibranch.blackboard.families import Family, Mechanism
from hyperloom_multibranch.blackboard.knowledge.experience import experience_identity
from hyperloom_multibranch.blackboard.knowledge.tests.fakes import FakeExperienceReader, completed_read
from hyperloom_multibranch.blackboard.learning_search import LEARNINGS_LOG, NOTES_HEADING, RetrievalLog
from hyperloom_multibranch.blackboard.rsi.briefing import CrossSessionBriefing, RecallCache
from hyperloom_multibranch.blackboard.rsi.lesson_recall import GIST_CHARS, SHOWN_BEFORE, LessonRecall, edited_lessons
from hyperloom_multibranch.blackboard.rsi.lessons import (
    LessonEvidence,
    LessonPool,
    LessonRetirement,
    LessonRevision,
    LessonStanding,
    SessionStandings,
    human_author,
    lesson_id_for,
    revision_id_for,
)
from hyperloom_multibranch.blackboard.rsi.similarity import TaskConditions, task_conditions
from hyperloom_multibranch.blackboard.tests.factories import START, FakeClock, profile
from hyperloom_multibranch.blackboard.tests.sessions import scripted_session

SAME = task_conditions(profile())
CORRECTION = "the bare --cuda-graph-max-bs is ambiguous; --cuda-graph-max-bs-decode sets the decode graph size"
MEASURED = (LessonEvidence("past-1", "42cc8632", "the candidate failed (no_known_signature)", measured=True),)
FP8_KV = Family("KV cache", Mechanism.PRECISION, IntentLayer.CONFIG)
#: Room enough for every note a claim lists.
ROOM = 4000


def lesson(
    pool: LessonPool,
    name: str,
    text: str,
    conditions: TaskConditions = SAME,
    session: str = "past-1",
    evidence: tuple[LessonEvidence, ...] = (),
    direction: tuple[str, str, IntentLayer | None] = ("", "", None),
) -> str:
    target, mechanism, layer = direction
    revision = LessonRevision(
        revision_id_for(name),
        lesson_id_for(name),
        LearningKind.PITFALL,
        text,
        conditions,
        "x",
        START - 60.0,
        session_id=session,
        target=target,
        mechanism=mechanism,
        layer=layer,
        evidence=evidence,
    )
    pool.write(revision)
    return revision.lesson_id


@pytest.fixture
def pool(tmp_path: Path) -> LessonPool:
    return LessonPool(tmp_path / "pool")


def test_a_lesson_bears_on_a_query_by_its_words_from_a_session_alike_enough_to_teach_this_one(
    snapshot: BlackboardSnapshot, pool: LessonPool
) -> None:
    graph = lesson(pool, "graph", CORRECTION, evidence=MEASURED)
    split = lesson(pool, "split", "attention split kv pays only past conc 128", task_conditions(profile(tp=4)))
    lesson(pool, "agentx", "cuda graph capture fails on agentx traces", task_conditions(profile(isl=None, osl=None)))
    lesson(pool, "mine", "cuda graph padding is free at conc 64", session="sess-1")
    gone = lesson(pool, "gone", "cuda graph capture needs eager prefill here")
    pool.retire(LessonRetirement(gone, human_author("curator"), START, "fixed upstream"))
    recall = LessonRecall(pool=pool)

    found = recall.notes(snapshot, "cuda graph padding", limit=5)
    split_kv = recall.notes(snapshot, "attention split kv", limit=5)

    assert [item.render() for item in found.past] == [f"- [past-1, same conditions, measured] {CORRECTION} [{graph}]"]
    assert [item.render() for item in split_kv.past] == [
        f"- [past-1, tp differ, unmeasured] attention split kv pays only past conc 128 [{split}]"
    ]
    assert (recall.knows(graph), recall.knows(gone), recall.knows(lesson_id_for("nowhere"))) == (True, False, False)
    read = recall.past_revision()
    lesson(pool, "later", "written after this session read the pool")
    assert recall.past_revision() == read != pool.digest() == LessonRecall(pool=pool).past_revision()
    assert LessonRecall().past_revision() == ""
    assert LessonRecall().notes(snapshot, "cuda graph", limit=5).past == ()
    assert recall.notes(dataclasses.replace(snapshot, profile=None), "cuda graph", limit=5).past == ()


def test_a_lesson_measured_on_a_prompt_dataset_reaches_a_session_on_random_prompts_naming_the_dataset(
    snapshot: BlackboardSnapshot, pool: LessonPool
) -> None:
    on_a_dataset = task_conditions(profile(dataset="/data/prompts.jsonl"))
    graph = lesson(pool, "graph", CORRECTION, on_a_dataset, evidence=MEASURED)

    found = LessonRecall(pool=pool).notes(snapshot, "cuda graph padding", limit=5)

    assert [item.render() for item in found.past] == [f"- [past-1, dataset differ, measured] {CORRECTION} [{graph}]"]


def test_a_lesson_this_session_revised_or_retired_is_shown_no_more_and_the_standing_weighs_the_rest(
    snapshot: BlackboardSnapshot, pool: LessonPool
) -> None:
    revised = lesson(pool, "revised", "cuda graph padding costs two percent at conc 64")
    retired = lesson(pool, "retired", "cuda graph capture fails with chunked prefill")
    doubted = lesson(pool, "doubted", "cuda graph capture fails above batch size 64")
    trusted = lesson(pool, "trusted", "cuda graph capture fails below batch size 8")
    pool.record_standings(SessionStandings("past-2", START, {doubted: LessonStanding(shown=2, contradicted=2)}))
    edits = (
        Learning(
            "s1", LearningKind.PITFALL, "padding costs nothing at conc 64", request_ids=("r1",), supersedes=revised
        ),
        Learning(
            "s1", LearningKind.OTHER, "it captures fine with chunked prefill", request_ids=("r1",), retires=retired
        ),
    )
    edited = dataclasses.replace(
        snapshot, learnings=tuple(LearningRecord(f"s1:{n}", START, item) for n, item in enumerate(edits, 1))
    )

    found = LessonRecall(pool=pool).notes(edited, "cuda graph capture fails batch size", limit=5)

    assert edited_lessons(edited) == {revised, retired}
    assert [item.experience_id for item in found.past] == [trusted, doubted]


def test_one_list_puts_the_familys_notes_first_and_this_sessions_first_among_equals(
    snapshot: BlackboardSnapshot, pool: LessonPool
) -> None:
    kv = "fp8 kv cache needs a matching attention backend here"
    same = lesson(pool, "kv", kv, direction=("kv cache", "fp8 kv cache", IntentLayer.CONFIG))
    other = lesson(pool, "split", "kv cache splits hurt at conc 64", direction=("attention", "split kv", None))
    mine = Learning(
        "s2",
        LearningKind.PITFALL,
        "fp8 kv cache costs accuracy on this model",
        "kv cache",
        "fp8 kv cache",
        IntentLayer.CONFIG,
        request_ids=("r5",),
    )
    learnt = dataclasses.replace(snapshot, learnings=(LearningRecord("s2:1", START, mine),))
    recall = LessonRecall(pool=pool)

    found = recall.notes(learnt, "kv cache", limit=5, family=FP8_KV)
    noted = recall.family_note(learnt, FP8_KV)

    assert found.mine == (True, False, False) and [item.experience_id for item in found.past] == [same, other]
    assert found.lines[0].startswith("- [s2, pitfall about kv cache / fp8 kv cache] fp8 kv cache costs accuracy")
    assert noted.lines == found.lines[:1]
    assert recall.family_note(snapshot, FP8_KV).past[0].experience_id == same


async def test_a_claim_lists_this_sessions_learnings_then_past_lessons_and_logs_both_at_once(
    tmp_path: Path, pool: LessonPool
) -> None:
    blackboard = await scripted_session(tmp_path / "blackboard", FakeClock())
    snapshot = await blackboard.snapshot()
    graph = lesson(pool, "graph", CORRECTION, evidence=MEASURED)
    log = tmp_path / LEARNINGS_LOG
    recall = LessonRecall(pool=pool, log=RetrievalLog(log))

    listed = await recall.about(snapshot, "cuda graph max batch size", branch="s1", room=ROOM)
    told = await recall.lines(snapshot, "cuda graph", limit=5, branch="s1")
    (claimed, asked) = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

    assert listed == [NOTES_HEADING, f"- [past-1, same conditions, measured] {CORRECTION} [{graph}]"]
    assert told == [NOTES_HEADING, f"- [past-1, same conditions, measured] {CORRECTION} [{graph}]"]
    assert (claimed["source"], claimed["here"], claimed["past"], claimed["past_status"]) == (
        "claim",
        [],
        [graph],
        "completed",
    )
    assert (asked["source"], asked["past"]) == ("tool", [graph])


async def test_a_claim_names_a_lesson_its_launch_was_shown_already_by_its_gist_alone(
    tmp_path: Path, pool: LessonPool
) -> None:
    blackboard = await scripted_session(tmp_path / "blackboard", FakeClock())
    snapshot = await blackboard.snapshot()
    graph = lesson(pool, "graph", CORRECTION, evidence=MEASURED)
    recall = LessonRecall(pool=pool)
    whole = f"- [past-1, same conditions, measured] {CORRECTION} [{graph}]"
    query = "cuda graph max batch size"

    await CrossSessionBriefing(
        blackboard, recalls=RecallCache(), champions={}, refused={}, focus="cuda graph", branch="s1", learnings=recall
    ).startup_brief("c0")
    again = await recall.about(snapshot, query, branch="s1", room=ROOM)
    elsewhere = await recall.about(snapshot, query, branch="s2", room=ROOM)
    asked = await recall.lines(snapshot, "cuda graph", limit=5, branch="s1")
    await CrossSessionBriefing(
        blackboard, recalls=RecallCache(), champions={}, refused={}, focus="moe", branch="s1", learnings=recall
    ).startup_brief("c0")
    relaunched = await recall.about(snapshot, query, branch="s1", room=ROOM)

    assert again == [NOTES_HEADING, f"- {SHOWN_BEFORE} {CORRECTION[: GIST_CHARS - 3]}... [{graph}]"]
    assert elsewhere == asked == relaunched == [NOTES_HEADING, whole]


async def test_a_lesson_a_claim_had_no_room_for_is_neither_logged_nor_named_again_later(
    tmp_path: Path, pool: LessonPool
) -> None:
    blackboard = await scripted_session(tmp_path / "blackboard", FakeClock())
    snapshot = await blackboard.snapshot()
    graph = lesson(pool, "graph", CORRECTION, evidence=MEASURED)
    eager = lesson(pool, "eager", "cuda graph capture needs eager prefill on this model")
    log = tmp_path / LEARNINGS_LOG
    recall = LessonRecall(pool=pool, log=RetrievalLog(log))
    whole = f"- [past-1, same conditions, measured] {CORRECTION} [{graph}]"
    query = "cuda graph max batch size"
    await CrossSessionBriefing(
        blackboard, recalls=RecallCache(), champions={}, refused={}, focus="moe", branch="s1", learnings=recall
    ).startup_brief("c0")

    tight = await recall.about(snapshot, query, branch="s1", room=len(NOTES_HEADING) + len(whole) + 2)
    roomy = await recall.about(snapshot, query, branch="s1", room=ROOM)
    claims = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()][-2:]

    assert tight == [NOTES_HEADING, whole]
    assert [claim["past"] for claim in claims] == [[graph], [graph, eager]]
    assert roomy[1].startswith(f"- {SHOWN_BEFORE} ") and roomy[1].endswith(f"[{graph}]")
    assert SHOWN_BEFORE not in roomy[2] and roomy[2].endswith(f"[{eager}]")


async def test_the_brief_shows_past_lessons_as_learnt_before(tmp_path: Path, pool: LessonPool) -> None:
    blackboard = await scripted_session(tmp_path / "blackboard", FakeClock())
    graph = lesson(pool, "graph", CORRECTION, evidence=MEASURED)

    briefing = CrossSessionBriefing(
        blackboard,
        recalls=RecallCache(),
        champions={},
        refused={},
        focus="cuda graph",
        branch="s3",
        learnings=LessonRecall(pool=pool),
    )
    brief = await briefing.startup_brief("c0")

    assert f"learnt before: [past-1, same conditions, measured] {CORRECTION} [{graph}]" in brief.lessons


def _kb_item(text: str, experience_id: str = "exp-kb", session: str = "sess-0") -> dict[str, object]:
    return {
        "experience_id": experience_id,
        "source_run_id": session,
        "identity": experience_identity(profile()),
        "change_summary": text,
        "decision": "measured",
    }


def _kb_learning(text: str) -> FakeExperienceReader:
    return FakeExperienceReader(completed_read(_kb_item(text)))


async def test_the_brief_and_the_learnings_tool_fill_the_slots_left_with_the_kbs_learnings_and_a_claim_reads_none(
    tmp_path: Path, pool: LessonPool
) -> None:
    blackboard = await scripted_session(tmp_path / "blackboard", FakeClock())
    snapshot = await blackboard.snapshot()
    graph = lesson(pool, "graph", CORRECTION, evidence=MEASURED)
    reader = _kb_learning("cuda graph capture needs eager prefill on this model")
    log = tmp_path / LEARNINGS_LOG
    recall = LessonRecall(reader, pool=pool, log=RetrievalLog(log))
    kb = "[sess-0, same conditions, measured] cuda graph capture needs eager prefill on this model [exp-kb]"

    told = await recall.lines(snapshot, "cuda graph", limit=5, branch="s1")
    await recall.about(snapshot, "cuda graph max batch size", branch="s1", room=ROOM)
    brief = await CrossSessionBriefing(
        blackboard, recalls=RecallCache(), champions={}, refused={}, focus="cuda graph", branch="s2", learnings=recall
    ).startup_brief("c0")
    (asked, claim, _) = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

    assert told == [NOTES_HEADING, f"- [past-1, same conditions, measured] {CORRECTION} [{graph}]", f"- {kb}"]
    assert f"learnt before: {kb}" in brief.lessons
    assert (asked["past"], claim["past"]) == ([graph, "exp-kb"], [graph])
    assert [context["observations"]["query"] for _, context, _ in reader.calls] == ["cuda graph"]


def test_a_kb_learning_that_says_what_a_pool_lesson_says_or_said_is_left_to_the_pool(
    snapshot: BlackboardSnapshot, pool: LessonPool
) -> None:
    """CLOSE writes a session's learnings to the pool and the KB alike: the KB's copy of a live lesson would list it
    twice, and its copy of a retired one would bring back what the pool retired."""
    graph = lesson(pool, "graph", CORRECTION, evidence=MEASURED)
    gone = lesson(pool, "gone", "cuda graph capture needs eager prefill here")
    pool.retire(LessonRetirement(gone, human_author("curator"), START, "fixed upstream"))
    copies = (
        _kb_item(f"  {CORRECTION.upper()} ", "exp-live", "past-1"),
        _kb_item("cuda graph capture needs eager prefill here", "exp-gone", "past-1"),
    )
    reader = FakeExperienceReader(completed_read(*copies, _kb_item("cuda graph warmup needs two batches", "exp-new")))

    found = LessonRecall(reader, pool=pool).notes(snapshot, "cuda graph", limit=5)

    assert [item.experience_id for item in found.past] == [graph, "exp-new"]


def test_no_kb_read_once_this_session_and_the_pool_fill_the_list(
    snapshot: BlackboardSnapshot, pool: LessonPool
) -> None:
    graph = lesson(pool, "graph", CORRECTION, evidence=MEASURED)
    reader = _kb_learning("cuda graph capture needs eager prefill on this model")

    found = LessonRecall(reader, pool=pool).notes(snapshot, "cuda graph", limit=1)

    assert [item.experience_id for item in found.past] == [graph] and reader.calls == []
