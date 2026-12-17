# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The lesson pool: specialists' learnings kept for the sessions after theirs, revised and retired, never edited (RSI).

A lesson is a learning a session left the sessions after it. ``<archive>/lessons/``, beside the archive's ``trees/``
and ``playbooks/``, holds files each written once:

* ``revisions/<revision_id>.json``: a :class:`LessonRevision`, one version of a lesson. A revision ``supersedes`` the
  revisions of its lesson it replaces; those nothing supersedes are the lesson's heads, one as a rule, two when two
  sessions revised the lesson at once, until the curator merges them.
* ``retired/<lesson_id>.json``: a :class:`LessonRetirement`. A retired lesson is shown to no session again; its
  revisions stay, for the record.
* ``purged/<lesson_id>.json``: a :class:`LessonPurge`, a person's step for a text that must not exist: the lesson's
  revisions and retirement are deleted, and only its id and why remain.
* ``standings/<session_id>.json``: what one session's branches did after its lessons were shown to them
  (:class:`SessionStandings`); retrieval weighs a lesson by its record (:func:`standing_factor`), and a lesson the
  sessions keep contradicting is proposed for retirement (:func:`retirement_proposals`).

Three kinds of editor write here, each named in what it writes (:func:`specialist_author`, :func:`curator_author`,
:func:`human_author`): a session's specialists, whose learnings CLOSE publishes (:mod:`rsi.lesson_close`); the
scheduler's LLM, curating at CLOSE (:mod:`rsi.lesson_curation`); and a person, through
``python -m hyperloom.blackboard.rsi.lessons list|show|revise|merge|retire|purge``, where ``merge`` gives
live lessons that say the same one text and retires the others into the first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

from hyperloom.contracts.intent import IntentLayer
from hyperloom.contracts.blackboard.records import LESSON_ID, is_lesson_id
from hyperloom.contracts.blackboard.vocab import LearningKind
from hyperloom.blackboard.codec import decode, encode
from hyperloom.blackboard.learning_search import words
from hyperloom_common.shared_storage import ownership
from hyperloom.blackboard.local.files import encode_json, publish_once
from hyperloom.blackboard.local.blackboard import LEARNING_MAX_CHARS, LEARNING_MIN_CHARS
from hyperloom.blackboard.rsi.archive import ARCHIVE_ENV, LOCAL_ARCHIVE_DIR, SESSION_FILE, TreeArchive, written_by
from hyperloom.blackboard.rsi.similarity import TaskConditions

log = logging.getLogger(__name__)

REVISION_FORMAT = "multibranch.rsi.lesson-revision.v1"
RETIREMENT_FORMAT = "multibranch.rsi.lesson-retirement.v1"
PURGE_FORMAT = "multibranch.rsi.lesson-purge.v1"
STANDINGS_FORMAT = "multibranch.rsi.lesson-standings.v1"
LESSONS = "lessons"
REVISION_ID = re.compile(r"rev-[0-9a-f]{16}")
#: A lesson contradicted in this many sessions, and borne out in none, is proposed for retirement.
CONTRADICTING_SESSIONS = 2
_REVISIONS, _RETIRED, _PURGED, _STANDINGS = "revisions", "retired", "purged", "standings"
_JSON, _SUFFIX, _ENCODING, _FORMAT, _RECORD = "*.json", ".json", "utf-8", "format", "record"
#: The command line's argument naming the lesson a command acts on.
_LESSON_ARGUMENT = "lesson"
#: What the warning for a record of the pool that cannot be read calls it.
_LESSON_RECORD = "lesson"
#: Fixed, so the lessons a session leaves get the same ids however often its CLOSE runs.
_NAMESPACE = uuid.UUID("6f1d3a52-9c4e-4b8a-a7d2-0e5c9b1f3a64")
Kept = TypeVar("Kept")


def lesson_id_for(*parts: str) -> str:
    """The id of a lesson first written from ``parts``, such as the session and the blackboard entry it came from."""

    return "lsn-" + uuid.uuid5(_NAMESPACE, "/".join(parts)).hex[:12]


def revision_id_for(*parts: str) -> str:
    """The id of a revision written from ``parts``."""

    return "rev-" + uuid.uuid5(_NAMESPACE, "/".join(("revision", *parts))).hex[:16]


def normal_content(text: str) -> str:
    """``text`` as the pool compares what lessons say: lower case, its whitespace runs one space."""

    return " ".join(text.lower().split())


def specialist_author(session_id: str, branch: str) -> str:
    return f"specialist:{session_id}/{branch}"


def curator_author(session_id: str, model: str) -> str:
    return f"curator:{session_id}/{model}"


def human_author(name: str) -> str:
    return f"human:{name}"


@dataclass(frozen=True)
class LessonEvidence:
    """A test behind a lesson: the session and the request that ran it, how it came out, and whether it measured."""

    session_id: str
    request_id: str
    outcome: str
    measured: bool = False


@dataclass(frozen=True)
class LessonRevision:
    """One version of lesson ``lesson_id``: what it says (``kind``, ``content``, and the direction it is about), the
    conditions of the session it was learnt in, the tests behind it, who wrote it and when, and the revisions of the
    same lesson it ``supersedes``. ``session_id`` is the session it came from, empty for a person's."""

    revision_id: str
    lesson_id: str
    kind: LearningKind
    content: str
    conditions: TaskConditions
    author: str
    written_at: float
    session_id: str = ""
    target: str = ""
    mechanism: str = ""
    layer: IntentLayer | None = None
    supersedes: tuple[str, ...] = ()
    evidence: tuple[LessonEvidence, ...] = ()

    @property
    def measured(self) -> bool:
        """Whether a test behind it measured: a judgement, or a candidate that failed."""

        return any(item.measured for item in self.evidence)


@dataclass(frozen=True)
class LessonRetirement:
    """Lesson ``lesson_id`` shown to no session again, by ``author`` at ``retired_at``, for ``reason``."""

    lesson_id: str
    author: str
    retired_at: float
    reason: str
    evidence: tuple[LessonEvidence, ...] = ()


@dataclass(frozen=True)
class LessonPurge:
    """Lesson ``lesson_id`` deleted by ``author`` at ``purged_at``, for ``reason``; nothing else of it remains."""

    lesson_id: str
    author: str
    purged_at: float
    reason: str


@dataclass(frozen=True)
class LessonStanding:
    """What the branches of a session did after a lesson was shown to them.

    ``shown`` counts the branches it was shown to. A branch that then tested the lesson's direction family bore it out
    when its tests came out as the lesson says, none committing after a pitfall and one after an insight or a
    hypothesis, and ``contradicted`` it when they came out the other way; a branch that tested none of the family says
    nothing of it. ``rediscovered`` counts the branches that wrote it again without having been shown it.
    """

    shown: int = 0
    borne_out: int = 0
    contradicted: int = 0
    rediscovered: int = 0

    @property
    def confirmations(self) -> int:
        """How often the lesson held: the tests that bore it out, and the branches that found it again unshown."""

        return self.borne_out + self.rediscovered


@dataclass(frozen=True)
class SessionStandings:
    """The standing of each pooled lesson one session showed, by lesson id."""

    session_id: str
    written_at: float
    lessons: Mapping[str, LessonStanding] = field(default_factory=dict)


@dataclass(frozen=True)
class Lesson:
    """A lesson as the pool holds it: every revision, the earliest written first; its heads, the revisions nothing
    supersedes; and its retirement, when it has one."""

    lesson_id: str
    revisions: tuple[LessonRevision, ...]
    heads: tuple[LessonRevision, ...]
    retired: LessonRetirement | None = None

    @property
    def latest(self) -> LessonRevision:
        """The newest of the lesson's heads."""

        return max(self.heads, key=lambda head: head.written_at)


def read_record(path: Path, kind: type[Kept], name: str) -> Kept:
    """The ``kind`` record of format ``name`` that :func:`publish_record` published at ``path``; raises ``OSError`` or
    ``ValueError`` (``AttributeError``, ``KeyError``, ``TypeError`` for a malformed record) when it cannot be read as
    one."""

    document = json.loads(path.read_text(encoding=_ENCODING))
    if document.get(_FORMAT) != name:
        raise ValueError(f"unsupported format {document.get(_FORMAT)!r}")
    return decode(kind, document.get(_RECORD))


def _document(path: Path, kind: type[Kept], name: str, what: str) -> Kept | None:
    """The ``kind`` record ``path`` holds; ``None``, with a warning naming it a ``what`` record, when it cannot be
    read as one."""

    try:
        return read_record(path, kind, name)
    except OSError as exc:
        log.warning("skipping unreadable %s record %s%s: %s", what, path, ownership(path), exc.strerror or exc)
        return None
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        log.warning("skipping unreadable %s record %s: %s", what, path, exc)
        return None


def published_records(folder: Path, kind: type[Kept], name: str, what: str) -> list[Kept]:
    """Each ``kind`` record of format ``name`` published in ``folder``, in path order; one that cannot be read is
    skipped with a warning naming it a ``what`` record."""

    found = (_document(path, kind, name, what) for path in sorted(folder.glob(_JSON)))
    return [item for item in found if item is not None]


def publish_record(path: Path, name: str, record: object) -> bool:
    """``record`` published once at ``path`` as a record of format ``name``; ``False`` when ``path`` is there already."""

    return publish_once(path, encode_json({_FORMAT: name, _RECORD: encode(record)}))


def _check_lesson_id(lesson_id: str) -> None:
    if not is_lesson_id(lesson_id):
        raise ValueError(f"{lesson_id!r} is no lesson id: {LESSON_ID.pattern}")


def _check_revision(revision: LessonRevision) -> None:
    _check_lesson_id(revision.lesson_id)
    if not REVISION_ID.fullmatch(revision.revision_id):
        raise ValueError(f"{revision.revision_id!r} is no revision id: {REVISION_ID.pattern}")
    if not LEARNING_MIN_CHARS <= len(revision.content) <= LEARNING_MAX_CHARS:
        raise ValueError(
            f"a lesson says what was learnt in {LEARNING_MIN_CHARS} to {LEARNING_MAX_CHARS} characters, "
            f"not {len(revision.content)}"
        )


def _lesson(lesson_id: str, revisions: Sequence[LessonRevision], retired: LessonRetirement | None) -> Lesson:
    superseded = {item for revision in revisions for item in revision.supersedes}
    heads = tuple(revision for revision in revisions if revision.revision_id not in superseded)
    return Lesson(lesson_id, tuple(revisions), heads, retired)


class LessonPool:
    """The lesson pool: ``<root>/lessons``, beside an archive's trees under ``<root>/trees``; with ``as_of``, read as
    it stood then, the revisions, retirements and standings written by then."""

    def __init__(self, root: Path, as_of: float | None = None) -> None:
        self.root = root / LESSONS
        self.as_of = as_of

    @classmethod
    def beside(cls, archive: TreeArchive) -> LessonPool:
        """The pool beside ``archive``, read as of the time it is."""

        return cls(archive.base, archive.as_of)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LessonPool | None:
        """The pool a running session recalls past lessons from unless it is given one: beside the archive
        :data:`~hyperloom.blackboard.rsi.archive.ARCHIVE_ENV` names, ``None`` when it names none or the
        session reads nothing from it (:meth:`TreeArchive.read_from_env`)."""

        archive = TreeArchive.read_from_env(env)
        return None if archive is None else cls.beside(archive)

    def revisions(self) -> tuple[LessonRevision, ...]:
        """Every readable revision, the earliest written first."""

        found = published_records(self.root / _REVISIONS, LessonRevision, REVISION_FORMAT, _LESSON_RECORD)
        held = (item for item in found if written_by(self.as_of, item.written_at))
        return tuple(sorted(held, key=lambda item: (item.written_at, item.revision_id)))

    def revision(self, revision_id: str) -> LessonRevision | None:
        path = self.root / _REVISIONS / f"{revision_id}{_SUFFIX}"
        return _document(path, LessonRevision, REVISION_FORMAT, _LESSON_RECORD) if path.is_file() else None

    def retirements(self) -> tuple[LessonRetirement, ...]:
        found = published_records(self.root / _RETIRED, LessonRetirement, RETIREMENT_FORMAT, _LESSON_RECORD)
        held = (item for item in found if written_by(self.as_of, item.retired_at))
        return tuple(sorted(held, key=lambda item: item.retired_at))

    def purges(self) -> tuple[LessonPurge, ...]:
        found = published_records(self.root / _PURGED, LessonPurge, PURGE_FORMAT, _LESSON_RECORD)
        return tuple(sorted(found, key=lambda item: item.purged_at))

    def lessons(self) -> dict[str, Lesson]:
        """Every lesson not purged, by id, with its revisions, its heads and its retirement."""

        purged = {item.lesson_id for item in self.purges()}
        retired = {item.lesson_id: item for item in self.retirements()}
        grouped: dict[str, list[LessonRevision]] = defaultdict(list)
        for revision in self.revisions():
            if revision.lesson_id not in purged:
                grouped[revision.lesson_id].append(revision)
        return {lesson_id: _lesson(lesson_id, found, retired.get(lesson_id)) for lesson_id, found in grouped.items()}

    def live(self) -> tuple[LessonRevision, ...]:
        """The heads of every lesson neither retired nor purged, the earliest written first."""

        heads = [head for lesson in self.lessons().values() if lesson.retired is None for head in lesson.heads]
        return tuple(sorted(heads, key=lambda item: (item.written_at, item.revision_id)))

    def write(self, revision: LessonRevision) -> bool:
        """``revision``, written once; ``False`` when it is there already. Raises ``ValueError`` for a malformed id, a
        text the blackboard would refuse as a learning, a purged lesson, or a superseded revision of another lesson."""

        _check_revision(revision)
        if (self.root / _PURGED / f"{revision.lesson_id}{_SUFFIX}").exists():
            raise ValueError(f"lesson {revision.lesson_id} was purged")
        for superseded in revision.supersedes:
            held = self.revision(superseded)
            if held is None or held.lesson_id != revision.lesson_id:
                raise ValueError(f"{superseded} is no revision of lesson {revision.lesson_id}")
        return publish_record(self.root / _REVISIONS / f"{revision.revision_id}{_SUFFIX}", REVISION_FORMAT, revision)

    def retire(self, retirement: LessonRetirement) -> bool:
        """``retirement``, written once; ``False`` when the lesson was retired already."""

        _check_lesson_id(retirement.lesson_id)
        path = self.root / _RETIRED / f"{retirement.lesson_id}{_SUFFIX}"
        return publish_record(path, RETIREMENT_FORMAT, retirement)

    def purge(self, purge: LessonPurge) -> int:
        """Record ``purge``, then delete its lesson's revisions and retirement; how many revisions it deleted. The
        record comes first, so a reader in between already finds the lesson gone."""

        _check_lesson_id(purge.lesson_id)
        publish_record(self.root / _PURGED / f"{purge.lesson_id}{_SUFFIX}", PURGE_FORMAT, purge)
        doomed = [
            path
            for path in sorted((self.root / _REVISIONS).glob(_JSON))
            if (found := _document(path, LessonRevision, REVISION_FORMAT, _LESSON_RECORD)) is not None
            and found.lesson_id == purge.lesson_id
        ]
        for path in doomed:
            path.unlink(missing_ok=True)
        (self.root / _RETIRED / f"{purge.lesson_id}{_SUFFIX}").unlink(missing_ok=True)
        return len(doomed)

    def record_standings(self, standings: SessionStandings) -> bool:
        """``standings``, written once a session; ``False`` when that session's are there already."""

        if not SESSION_FILE.fullmatch(standings.session_id):
            raise ValueError(f"session id {standings.session_id!r} cannot name a standings file")
        path = self.root / _STANDINGS / f"{standings.session_id}{_SUFFIX}"
        return publish_record(path, STANDINGS_FORMAT, standings)

    def standings(self) -> tuple[SessionStandings, ...]:
        """Every session's standings, the earliest written first."""

        found = published_records(self.root / _STANDINGS, SessionStandings, STANDINGS_FORMAT, _LESSON_RECORD)
        held = (item for item in found if written_by(self.as_of, item.written_at))
        return tuple(sorted(held, key=lambda item: item.written_at))

    def digest(self) -> str:
        """A digest of every record the pool holds: each is written once under its own name and only a purge deletes,
        so the names alone say what a reader of the pool read, and any write changes them."""

        names = sorted(
            path.relative_to(self.root).as_posix()
            for folder in (_REVISIONS, _RETIRED, _PURGED, _STANDINGS)
            for path in (self.root / folder).glob(_JSON)
        )
        return hashlib.sha256("\n".join(names).encode(_ENCODING)).hexdigest()[:16]


def standing_of(standings: Iterable[SessionStandings], lesson_id: str) -> LessonStanding:
    """``lesson_id``'s standing summed over the sessions of ``standings``."""

    found = [item.lessons[lesson_id] for item in standings if lesson_id in item.lessons]
    return LessonStanding(
        **{item.name: sum(getattr(one, item.name) for one in found) for item in fields(LessonStanding)}
    )


def standing_factor(standing: LessonStanding) -> float:
    """How a lesson's record weighs it in retrieval: one more than its confirmations, over one more than twice what
    contradicted it; 1 for a lesson no session has tried."""

    return (1 + standing.confirmations) / (1 + 2 * standing.contradicted)


def retirement_proposals(lessons: Mapping[str, Lesson], standings: Sequence[SessionStandings]) -> tuple[str, ...]:
    """The live lessons contradicted in :data:`CONTRADICTING_SESSIONS` sessions or more and borne out in none."""

    proposed = []
    for lesson_id, lesson in lessons.items():
        mine = [item.lessons[lesson_id] for item in standings if lesson_id in item.lessons]
        contradicting = sum(1 for item in mine if item.contradicted)
        if (
            lesson.retired is None
            and contradicting >= CONTRADICTING_SESSIONS
            and not any(item.confirmations for item in mine)
        ):
            proposed.append(lesson_id)
    return tuple(sorted(proposed))


def _when(at: float) -> str:
    return datetime.fromtimestamp(at, timezone.utc).isoformat(timespec="seconds")


def _clean(text: str) -> str:
    return " ".join(text.split())


def _live(pool: LessonPool, lesson_id: str) -> Lesson | None:
    lesson = pool.lessons().get(lesson_id)
    if lesson is None or lesson.retired is not None:
        print(f"error: no live lesson {lesson_id}", file=sys.stderr)
        return None
    return lesson


def _list(pool: LessonPool, args: argparse.Namespace) -> int:
    wanted = words(args.query)
    for lesson in pool.lessons().values():
        if lesson.retired is not None and not args.all:
            continue
        state = "retired" if lesson.retired is not None else "live"
        for head in lesson.heads:
            if not wanted or wanted & words(head.content):
                print(
                    f"{lesson.lesson_id} {state} [{head.kind.value}] {head.session_id or head.author}: {head.content}"
                )
    return 0


def _show(pool: LessonPool, args: argparse.Namespace) -> int:
    lesson = pool.lessons().get(args.lesson)
    if lesson is None:
        print(f"error: no lesson {args.lesson}", file=sys.stderr)
        return 1
    for revision in lesson.revisions:
        replaced = ", ".join(revision.supersedes) or "nothing"
        print(f"{revision.revision_id} {_when(revision.written_at)} {revision.author}, replaces {replaced}")
        print(f"  {revision.content}")
    if lesson.retired is not None:
        retired = lesson.retired
        print(f"retired {_when(retired.retired_at)} by {retired.author}: {retired.reason}")
    print(f"standing: {encode(standing_of(pool.standings(), lesson.lesson_id))}")
    return 0


def _human_revision(lesson: Lesson, author: str, content: str, merged: Sequence[Lesson] = ()) -> LessonRevision:
    """A person's new text for ``lesson``, replacing its heads, with the evidence of the lessons ``merged`` into it."""

    head, now = lesson.latest, time.time()
    evidence = tuple(dict.fromkeys(item for one in (lesson, *merged) for kept in one.heads for item in kept.evidence))
    return LessonRevision(
        revision_id_for("human", author, lesson.lesson_id, f"{now:.6f}"),
        lesson.lesson_id,
        head.kind,
        _clean(content),
        head.conditions,
        human_author(author),
        now,
        target=head.target,
        mechanism=head.mechanism,
        layer=head.layer,
        supersedes=tuple(item.revision_id for item in lesson.heads),
        evidence=evidence,
    )


def _revise(pool: LessonPool, args: argparse.Namespace) -> int:
    lesson = _live(pool, args.lesson)
    if lesson is None:
        return 1
    revision = _human_revision(lesson, args.author, args.content)
    pool.write(revision)
    print(f"revised {lesson.lesson_id} as {revision.revision_id}")
    return 0


def _merge(pool: LessonPool, args: argparse.Namespace) -> int:
    kept = _live(pool, args.lesson)
    others = [_live(pool, other) for other in args.others]
    merged = [other for other in others if other is not None and other.lesson_id != args.lesson]
    if kept is None or len(merged) != len(args.others):
        return 1
    revision = _human_revision(kept, args.author, args.content, merged)
    pool.write(revision)
    for other in merged:
        pool.retire(
            LessonRetirement(
                other.lesson_id, human_author(args.author), revision.written_at, f"merged into {kept.lesson_id}"
            )
        )
    print(f"merged {', '.join(args.others)} into {kept.lesson_id} as {revision.revision_id}")
    return 0


def _retire(pool: LessonPool, args: argparse.Namespace) -> int:
    if _live(pool, args.lesson) is None:
        return 1
    pool.retire(LessonRetirement(args.lesson, human_author(args.author), time.time(), _clean(args.reason)))
    print(f"retired {args.lesson}")
    return 0


def _purge(pool: LessonPool, args: argparse.Namespace) -> int:
    if not args.yes:
        print("error: a purge deletes the lesson's revisions for good; give --yes", file=sys.stderr)
        return 2
    purged = {item.lesson_id for item in pool.purges()}
    if args.lesson not in pool.lessons() and args.lesson not in purged:
        print(f"error: no lesson {args.lesson}", file=sys.stderr)
        return 1
    deleted = pool.purge(LessonPurge(args.lesson, human_author(args.author), time.time(), _clean(args.reason)))
    print(f"purged {args.lesson}: {deleted} revisions deleted, its id and why kept")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m hyperloom.blackboard.rsi.lessons", description=__doc__)
    parser.add_argument("--archive", type=Path, default=None, help=f"the archive beside the pool; else {ARCHIVE_ENV}'s")
    commands = parser.add_subparsers(dest="command", required=True)
    listed = commands.add_parser("list", help="the live lessons, or every lesson with --all")
    listed.add_argument("--all", action="store_true")
    listed.add_argument("--query", default="", help="only those sharing a word with it")
    listed.set_defaults(run=_list)
    shown = commands.add_parser("show", help="one lesson's revisions, retirement and standing")
    shown.add_argument(_LESSON_ARGUMENT)
    shown.set_defaults(run=_show)
    for name, run, text, says in (
        ("revise", _revise, "a new text for a live lesson, replacing its heads", "--content"),
        ("retire", _retire, "show a live lesson to no session again", "--reason"),
        ("purge", _purge, "delete a lesson's revisions, for a text that must not exist", "--reason"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument(_LESSON_ARGUMENT)
        command.add_argument("--author", required=True, help="who you are, named in what is written")
        command.add_argument(says, required=True)
        command.set_defaults(run=run)
    purge = commands.choices["purge"]
    purge.add_argument("--yes", action="store_true", help="confirm the deletion")
    merge = commands.add_parser("merge", help="one text for live lessons that say the same, the others retired into it")
    merge.add_argument(_LESSON_ARGUMENT, help="the lesson that keeps the text")
    merge.add_argument("others", nargs="+", help="the lessons retired into it")
    merge.add_argument("--author", required=True, help="who you are, named in what is written")
    merge.add_argument("--content", required=True)
    merge.set_defaults(run=_merge)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """A person's look at the pool and change to it; 2 when no pool is named, 1 when the lesson is not there."""

    args = _parser().parse_args(argv)
    pool = LessonPool.beside(TreeArchive(args.archive)) if args.archive is not None else LessonPool.from_env()
    if pool is None:
        print(
            f"error: no lesson pool: give --archive or set {ARCHIVE_ENV}; a session started with {ARCHIVE_ENV} unset"
            f" used {LOCAL_ARCHIVE_DIR} in its workspace (USER_DATA_PATH)",
            file=sys.stderr,
        )
        return 2
    try:
        return int(args.run(pool, args))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


__all__ = [
    "CONTRADICTING_SESSIONS",
    "LESSONS",
    "PURGE_FORMAT",
    "RETIREMENT_FORMAT",
    "REVISION_FORMAT",
    "REVISION_ID",
    "STANDINGS_FORMAT",
    "Lesson",
    "LessonEvidence",
    "LessonPool",
    "LessonPurge",
    "LessonRetirement",
    "LessonRevision",
    "LessonStanding",
    "SessionStandings",
    "curator_author",
    "human_author",
    "lesson_id_for",
    "main",
    "normal_content",
    "publish_record",
    "read_record",
    "published_records",
    "retirement_proposals",
    "revision_id_for",
    "specialist_author",
    "standing_factor",
    "standing_of",
]

if __name__ == "__main__":
    raise SystemExit(main())
