# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Past sessions' lessons, from the RSI lesson pool, for a branch's next decision (RSI).

:class:`LessonRecall` is the session's one learnings finder with a lesson pool. This session's learnings and the
pool's live lessons that bear on a query come in one list (:meth:`LessonRecall.notes`): the family asked about first,
the same family before the same target (:func:`~hyperloom.blackboard.learning_search.kinship`), then by the
words they share, a word of the direction counting double, a lesson's weighed by how similar the session it was
learnt in is to this one (none below :data:`~hyperloom.blackboard.rsi.similarity.MIN_SIMILARITY`) and by its
standing (:func:`~hyperloom.blackboard.rsi.lessons.standing_factor`); among equals this session's comes
first, then the newer. A lesson's family is that of the direction it names, else of its words. A lesson this session
revised or retired is no longer shown; the learning that did it is, among this session's. Each lesson shows its id,
which a learning of this session may revise or retire it by, the conditions it differs in, whether a test measured it
and how often sessions bore it out. The learnings tool and a brief fill the slots left with the Experience KB's past
learnings (:func:`~hyperloom.blackboard.knowledge.learning_recall.read_past_learnings`), which name no family; each
query is read once a session, since a read plans with an LLM. Given a ``RetrievalLog``, each retrieval is one line of
it.
A granted claim, the learnings tool and a brief list :data:`~hyperloom.blackboard.learning_search.NOTES` of
them; a menu line of a brief, its family's best note (:meth:`LessonRecall.family_note`). The pool is read once, when
first asked.

A brief starts each launch of a branch's specialist. From it on, a claim's reply names a lesson the launch was shown
already by its gist and id alone: the same lessons came back with claim after claim, half the lessons a claim showed.
The learnings tool, asked for them, still shows them whole.
"""

from __future__ import annotations

import asyncio
import dataclasses
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

from hyperloom.contracts.blackboard.records import LearningRecord, BlackboardSnapshot, is_lesson_id
from hyperloom.blackboard.families import Family, note_family
from hyperloom.blackboard.knowledge.learning_recall import (
    CACHE_SIZE,
    Notes,
    PastLearning,
    PastLearnings,
    read_past_learnings,
)
from hyperloom.blackboard.knowledge.recall import ExperienceReader, IdentityIndex
from hyperloom.blackboard.learning_search import (
    NOTES,
    SAME_FAMILY,
    Match,
    Retrieval,
    RetrievalLog,
    RetrievalSource,
    SessionLearnings,
    kinship,
    note_lines,
    note_score,
    notes_within,
    query_family,
    render_session_learning,
    session_scored,
    words,
)
from hyperloom.blackboard.rsi.lessons import (
    Lesson,
    LessonPool,
    LessonRevision,
    normal_content,
    standing_factor,
    standing_of,
)
from hyperloom.blackboard.rsi.similarity import (
    MIN_SIMILARITY,
    TaskConditions,
    differing_conditions,
    task_conditions,
    task_similarity,
)

#: A family's notes a menu line of a brief shows.
FAMILY_NOTES = 1
#: The longest gist of a lesson a claim's reply names again.
GIST_CHARS = 80
SHOWN_BEFORE = "(shown before; the learnings tool shows it whole)"


@dataclass(frozen=True)
class _Loaded:
    lessons: dict[str, Lesson]
    heads: tuple[LessonRevision, ...]
    factors: dict[str, float]
    confirmations: dict[str, int]
    revision: str = ""
    #: What every revision of every lesson says, a retired one's too (:func:`normal_content`).
    said: frozenset[str] = frozenset()


def edited_lessons(snapshot: BlackboardSnapshot) -> frozenset[str]:
    """The past sessions' lessons a learning of this session revised or retired."""

    named = (record.learning.retires or record.learning.supersedes for record in snapshot.learnings)
    return frozenset(lesson for lesson in named if is_lesson_id(lesson))


def _item(head: LessonRevision, task: TaskConditions, confirmations: int) -> PastLearning:
    source = head.session_id or head.author
    differing = differing_conditions(task, head.conditions)
    return PastLearning(head.lesson_id, head.content, head.measured, source, differing, confirmations=confirmations)


def _ranked(
    here: list[tuple[Match, LearningRecord]], past: list[tuple[Match, PastLearning]], limit: int
) -> list[LearningRecord | PastLearning]:
    """``here`` and ``past`` in one list, best first, this session's first among equals."""

    merged: list[tuple[Match, int, LearningRecord | PastLearning]] = [(match, 0, item) for match, item in here]
    merged += [(match, 1, item) for match, item in past]
    merged.sort(key=lambda entry: (-entry[0].kin, -entry[0].score, entry[1], -entry[0].at))
    return [item for _, _, item in merged[:limit]]


def _notes(chosen: list[LearningRecord | PastLearning], snapshot: BlackboardSnapshot) -> Notes:
    lines = tuple(
        render_session_learning(item, snapshot) if isinstance(item, LearningRecord) else item.render()
        for item in chosen
    )
    here = tuple(item for item in chosen if isinstance(item, LearningRecord))
    past = tuple(item for item in chosen if isinstance(item, PastLearning))
    return Notes(lines, here, past, tuple(isinstance(item, LearningRecord) for item in chosen))


def _gist(text: str) -> str:
    first = text.strip().split(". ")[0]
    return first if len(first) <= GIST_CHARS else first[: GIST_CHARS - 3] + "..."


def _named_again(found: Notes, seen: frozenset[str]) -> Notes:
    """``found`` with each lesson of ``seen`` named by its gist and id in place of its whole line."""

    if not seen:
        return found
    past = iter(found.past)
    lines = []
    for line, mine in zip(found.lines, found.mine):
        item = None if mine else next(past)
        named = line
        if item is not None and item.experience_id in seen:
            named = f"- {SHOWN_BEFORE} {_gist(item.content)} [{item.experience_id}]"
        lines.append(named)
    return dataclasses.replace(found, lines=tuple(lines))


def _within(found: Notes, room: int) -> Notes:
    """The notes of ``found`` that fit ``room`` characters (:func:`notes_within`)."""

    here, past = iter(found.here), iter(found.past)
    items = [next(here) if mine else next(past) for mine in found.mine]
    kept = notes_within(found.lines, room)
    chosen = [items[index] for index in kept]
    return Notes(
        tuple(found.lines[index] for index in kept),
        tuple(item for item in chosen if isinstance(item, LearningRecord)),
        tuple(item for item in chosen if isinstance(item, PastLearning)),
        tuple(found.mine[index] for index in kept),
    )


class LessonRecall(SessionLearnings):
    """One session's retrieval over its learnings, the lesson pool ``pool`` and the Experience KB, shared by every
    branch's tools and briefs.

    ``reader`` reads the learning schema of the Experience KB, ``None`` without one, and the conditions the read
    summaries leave out are looked up on its service. ``log`` keeps what each retrieval showed, this session's and past
    sessions' learnings on one line.
    """

    def __init__(
        self, reader: ExperienceReader | None = None, *, pool: LessonPool | None = None, log: RetrievalLog | None = None
    ) -> None:
        super().__init__(log)
        self._reader = reader
        self._identities = IdentityIndex.of(reader)
        self._read: OrderedDict[tuple[str, int], PastLearnings] = OrderedDict()
        self._lock = threading.Lock()
        self._pool = pool
        self._loaded: _Loaded | None = None
        self._shown: dict[str, set[str]] = {}

    def _load(self) -> _Loaded:
        with self._lock:
            if self._loaded is None:
                lessons = self._pool.lessons() if self._pool is not None else {}
                standings = self._pool.standings() if self._pool is not None else ()
                heads = tuple(head for lesson in lessons.values() if lesson.retired is None for head in lesson.heads)
                found = {key: standing_of(standings, key) for key in lessons}
                factors = {key: standing_factor(standing) for key, standing in found.items()}
                confirmations = {key: standing.confirmations for key, standing in found.items()}
                revision = self._pool.digest() if self._pool is not None else ""
                said = frozenset(normal_content(rev.content) for lesson in lessons.values() for rev in lesson.revisions)
                self._loaded = _Loaded(lessons, heads, factors, confirmations, revision, said)
            return self._loaded

    def past_revision(self) -> str:
        """The pool's digest as this recall read it, the one read a session works on; empty without a pool."""

        return self._load().revision

    def past_for(self, snapshot: BlackboardSnapshot, query: str, *, limit: int) -> PastLearnings | None:
        """Past sessions' learnings in the Experience KB for ``query`` as the session of ``snapshot`` reads them;
        ``None`` before its profile, or without a knowledge base to read."""

        if snapshot.profile is None or self._reader is None:
            return None
        key = (" ".join(sorted(words(query))), limit)
        with self._lock:
            if key in self._read:
                self._read.move_to_end(key)
                return self._read[key]
        found = read_past_learnings(self._reader, snapshot.profile, query, limit=limit, identities=self._identities)
        if found.available:
            with self._lock:
                self._read[key] = found
                while len(self._read) > CACHE_SIZE:
                    self._read.popitem(last=False)
        return found

    def knows(self, lesson_id: str) -> bool:
        """Whether ``lesson_id`` names a live lesson of the pool."""

        lesson = self._load().lessons.get(lesson_id)
        return lesson is not None and lesson.retired is None

    def _scored(
        self, snapshot: BlackboardSnapshot, query: str, family: Family | None
    ) -> list[tuple[Match, PastLearning]]:
        """The pool's live lessons that bear on ``query`` or are about ``family``, each with its match; none before
        the session's profile."""

        if snapshot.profile is None or self._pool is None:
            return []
        loaded = self._load()
        task = task_conditions(snapshot.profile)
        hidden = edited_lessons(snapshot)
        wanted = words(query)
        found = []
        for head in loaded.heads:
            if head.lesson_id in hidden or head.session_id == snapshot.profile.session_id:
                continue
            similarity = task_similarity(task, head.conditions)
            if similarity < MIN_SIMILARITY:
                continue
            kin = kinship(family, note_family(head.target, head.mechanism, head.layer, head.content))
            overlap = note_score(wanted, head.content, head.target, head.mechanism)
            if kin or overlap:
                weight = similarity * loaded.factors.get(head.lesson_id, 1.0)
                item = _item(head, task, loaded.confirmations.get(head.lesson_id, 0))
                found.append((Match(kin, overlap * weight, head.written_at), item))
        return found

    def _pooled(self, snapshot: BlackboardSnapshot, query: str, limit: int, family: Family | None) -> Notes:
        chosen = _ranked(session_scored(snapshot, query, family), self._scored(snapshot, query, family), limit)
        return _notes(chosen, snapshot)

    def notes(self, snapshot: BlackboardSnapshot, query: str, *, limit: int, family: Family | None = None) -> Notes:
        """This session's learnings and the pool's lessons that bear on ``query``, then the Experience KB's past
        learnings in the slots left, in one list of ``limit``. It reads the KB, so call it off the event loop. CLOSE
        writes a session's learnings to the pool and the KB alike, so a KB learning that says what a lesson of the pool
        says, or once said, is the pool's to show or to have retired, and is left out."""

        found = self._pooled(snapshot, query, limit, family)
        left = limit - len(found.lines)
        read = self.past_for(snapshot, query, limit=limit) if left > 0 else None
        said = self._load().said
        fresh = [item for item in read.items if normal_content(item.content) not in said] if read is not None else []
        kb = tuple(fresh[:left]) if read is not None and read.available else ()
        return found + Notes(tuple(item.render() for item in kb), (), kb, (False,) * len(kb))

    def family_note(self, snapshot: BlackboardSnapshot, family: Family) -> Notes:
        """The best of this session's learnings and the pool's lessons about ``family`` itself, for its menu line."""

        same = [(match, record) for match, record in session_scored(snapshot, "", family) if match.kin == SAME_FAMILY]
        pooled = [(match, item) for match, item in self._scored(snapshot, "", family) if match.kin == SAME_FAMILY]
        return _notes(_ranked(same, pooled, FAMILY_NOTES), snapshot)

    def record(
        self,
        snapshot: BlackboardSnapshot,
        retrieval: Retrieval,
        here: Sequence[LearningRecord],
        past: PastLearnings | None,
    ) -> None:
        """Log one retrieval, this session's learnings ``here`` and the past ones ``past`` showed, and keep the lessons
        it showed the branch's launch: a brief starts the launch afresh."""

        found = past.items if past is not None else ()
        if self.log is not None:
            self.log.record(
                snapshot,
                retrieval,
                here,
                past=[item.experience_id for item in found],
                past_status=past.status if past is not None else "",
            )
        shown = {
            item.experience_id for item in (past.items if past is not None else ()) if is_lesson_id(item.experience_id)
        }
        with self._lock:
            if retrieval.source is RetrievalSource.BRIEF:
                self._shown[retrieval.branch] = shown
            elif retrieval.branch in self._shown:
                self._shown[retrieval.branch] |= shown

    def _logged(self, snapshot: BlackboardSnapshot, retrieval: Retrieval, found: Notes) -> list[str]:
        self.record(snapshot, retrieval, found.here, found.logged())
        return note_lines(found.lines)

    async def about(
        self, snapshot: BlackboardSnapshot, query: str, *, branch: str, room: int, family: Family | None = None
    ) -> list[str]:
        """The :data:`~hyperloom.blackboard.learning_search.NOTES` notes about a claimed direction, in one
        list, those that fit ``room``, as one retrieval of the log; a lesson this launch of the branch was shown
        already by its gist alone, and one left out for room is neither logged nor shown. A claim reads no Experience
        KB: each read is planned by an LLM."""

        found = await asyncio.to_thread(self._pooled, snapshot, query, NOTES, family)
        with self._lock:
            seen = frozenset(self._shown.get(branch, ()))
        fitted = _within(_named_again(found, seen), room)
        return self._logged(snapshot, Retrieval(branch, RetrievalSource.CLAIM, query), fitted)

    async def lines(self, snapshot: BlackboardSnapshot, query: str, *, limit: int, branch: str = "") -> list[str]:
        """The ``limit`` notes that bear on ``query``, the family it names first, in one list."""

        found = await asyncio.to_thread(self.notes, snapshot, query, limit=limit, family=query_family(query))
        return self._logged(snapshot, Retrieval(branch, RetrievalSource.TOOL, query), found)


__all__ = ["FAMILY_NOTES", "GIST_CHARS", "SHOWN_BEFORE", "LessonRecall", "edited_lessons"]
