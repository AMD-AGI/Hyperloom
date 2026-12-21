# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The narrator: a short LLM-written summary of the run at the clock, and answers to questions about it.

It asks the model a ``hyperloom run`` session asks its single questions of (:func:`single_call` on the environment
:func:`~hyperloom.session.environment.load_operator_env` filled), through the scheduler's own
:func:`~hyperloom.session.llm.completion`, which records nothing. Each call runs on its own event loop
in the request's thread. Narrations are kept in memory with the clock they describe; in replay only those at or before
the clock are shown or fed back to the model.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from hyperloom.blackboard.codec import encode
from hyperloom.contracts.llm import STOPPED_AT_MAX_TOKENS
from hyperloom.inspector import digest, explain
from hyperloom.inspector.redact import redact_text
from hyperloom.inspector.session import INSPECTOR
from hyperloom.session.llm import completion

if TYPE_CHECKING:
    from hyperloom.inspector.watcher import Watcher
    from hyperloom.specialist.backends import SingleCall

MAX_QUESTION = 500
MAX_FOCUS = 300
MIN_NARRATION_GAP_SEC = 20.0
_MAX_ENTRIES = 200
_SHOWN_ENTRIES = 50
_EARLIER = 5
_REPLAY_BUCKET_SEC = 300.0
_REUSE_SEC = 60.0

_RUN = """\
A Hyperloom run optimizes LLM inference on AMD GPUs with several branches at once. The scheduler opens branches; on \
each a specialist agent changes the inference stack and asks for tests; the gate judges each measured test against its \
parent commit and commits a gain on the session's metric; the integrator merges committed changes into the integration \
branch. The scheduler's decision log says what it did and why, and a judge LLM call sets how many tests each branch may \
run and which to stop or hold. You get a digest of the session as of one moment ("now" is the digest's clock)."""

SYSTEM_NARRATE = f"""\
You narrate a Hyperloom run session for an engineer watching it in the Hyperloom Inspector. {_RUN}

Write a short status. First a one-line headline. Then at most six bullets, each starting with "- ", covering what is
running now, what just happened, anything that looks wrong (failed tests, stalled or crashed branches, errors) and
what is likely next. Use the branch names, test and commit ids and phases from the digest, and relative times. If an
earlier narration is given, say what changed since. State only what the digest shows; when something isn't visible,
say so instead of guessing. Plain text only, no preamble, no Markdown headings."""

SYSTEM_ASK = f"""\
You answer questions about a Hyperloom run session for an engineer watching it in the Hyperloom Inspector. {_RUN}
Earlier narrations and answers may follow it.

Answer the question from the digest in at most eight short lines; bullets start with "- ". Name the branches, tests,
commits, decisions and times you rely on. If the digest doesn't contain the answer, say so and say what would show it
(a log, a file, a tab of the Inspector). Plain text only, no preamble."""

SYSTEM_EXPLAIN = f"""\
You explain one item of a Hyperloom run session (a test, a branch, a commit, a decision or a judge call) to an
engineer watching it in the Hyperloom Inspector. {_RUN} You also get the item's own facts and a question about it.

Answer in at most eight short lines; bullets start with "- ". Cover what the item is, what it did, how it went
against the run so far (the baseline, the gains committed, the other branches) and why. Name the branches, tests,
commits and times you rely on. When the facts don't show something, say so, and say what would show it (a log, a
file, a tab of the Inspector). Plain text only, no preamble."""


class Operation(str, Enum):
    """What a call does, as the LLM's attribution names it."""

    NARRATE = "narrate"
    ASK = "ask"
    EXPLAIN = "explain"


_SYSTEM = {Operation.NARRATE: SYSTEM_NARRATE, Operation.ASK: SYSTEM_ASK, Operation.EXPLAIN: SYSTEM_EXPLAIN}


class EntryKind(str, Enum):
    NARRATION = "narration"
    ANSWER = "answer"


class NarratorBusy(Exception):
    """A call is in flight, a narration was written less than the minimum gap ago, or in replay no poll since the
    latest seek has read the blackboard at or after the clock asked within two poll periods; the message says which,
    and *retry_after_sec* how long to wait before asking again."""

    def __init__(self, message: str, retry_after_sec: float) -> None:
        super().__init__(message)
        self.retry_after_sec = retry_after_sec


@dataclass(frozen=True)
class NarratorEntry:
    """A narration or an answer; ``clock`` is the session time it describes, ``written_at`` the wall time."""

    id: str
    kind: EntryKind
    clock: float
    written_at: float
    duration_sec: float
    model: str
    text: str
    focus: str
    question: str
    item: explain.ItemRef | None
    label: str
    fingerprint: str = field(compare=False)


@dataclass(frozen=True)
class NarratorReply:
    """An entry, and whether it is an earlier one handed back because nothing it answers has changed."""

    entry: NarratorEntry
    reused: bool


@dataclass(frozen=True)
class NarratorStatus:
    """Whether the narrator may call an LLM, why not, and the entries at or before the clock."""

    available: bool
    reason: str | None
    model: str | None
    entries: tuple[NarratorEntry, ...]

    @classmethod
    def off(cls, reason: str) -> NarratorStatus:
        return cls(False, reason, None, ())


@dataclass(frozen=True)
class _Call:
    """One model call: the operation and its prompt, and what its entry records about it."""

    operation: Operation
    user: str
    clock: float
    focus: str
    question: str = ""
    item: explain.ItemRef | None = None
    label: str = ""
    fingerprint: str = ""


class Narrator:
    """Narrations and answers for one watcher; thread-safe. One LLM call at a time, and at least
    :data:`MIN_NARRATION_GAP_SEC` between narrations written (a failed call starts no gap)."""

    def __init__(self, watcher: Watcher, call: SingleCall) -> None:
        self.watcher = watcher
        self.model = call.model
        self._complete = {op: completion(call, component=INSPECTOR, operation=op.value) for op in Operation}
        self._lock = threading.Lock()
        self._busy = False
        self._last_narration = -float("inf")
        self._entries: list[NarratorEntry] = []

    def _visible(self, clock: float) -> list[NarratorEntry]:
        """Entries at or before *clock* (all of them live), by the session time they describe: a replay sought back
        writes entries out of that order."""
        replay = self.watcher.clock.replay
        return sorted((e for e in self._entries if not replay or e.clock <= clock), key=lambda e: e.clock)

    def status(self) -> NarratorStatus:
        clock = self.watcher.clock.now()
        with self._lock:
            entries = tuple(self._visible(clock)[-_SHOWN_ENTRIES:])
            return NarratorStatus(True, None, self.model, entries)

    def narrate(self, force: bool, focus: str) -> NarratorReply:
        """A narration at the clock: the latest one when nothing it describes changed (unless *force*), else a new
        one. Raises :class:`NarratorBusy`, and ``CompletionFailed`` when the model gave no reply."""
        focus = _clean(focus, MAX_FOCUS)
        view = self._view()
        clock = digest.clock_of(view)
        fingerprint = _fingerprint(view, focus, self.watcher.clock.replay)
        with self._lock:
            earlier = self._visible(clock)
            latest = next((e for e in reversed(earlier) if e.kind is EntryKind.NARRATION), None)
            if latest is not None and latest.fingerprint == fingerprint and not force:
                return NarratorReply(latest, reused=True)
            self._claim(narration=True)
        user = self._digest(view, earlier)
        if focus:
            user += f"\n\n## The user's focus\nPay particular attention to: {focus}"
        return self._call(_Call(Operation.NARRATE, user, clock, focus, fingerprint=fingerprint))

    def ask(self, question: str, focus: str, item: explain.ItemRef | None) -> NarratorReply:
        """An answer to *question* from the digest at the clock and the earlier entries, about *item* when given (its
        facts go into the prompt, and the same question about it within a minute of the clock reuses the answer).
        Raises ``ValueError`` for an empty question, ``ItemNotFound`` for an item the view does not hold,
        :class:`NarratorBusy`, and ``CompletionFailed``."""
        question, focus = _clean(question, MAX_QUESTION), _clean(focus, MAX_FOCUS)
        if not question:
            raise ValueError("empty question")
        view = self._view()
        clock = digest.clock_of(view)
        facts = explain.facts(self.watcher, view, item) if item is not None else None
        with self._lock:
            earlier = self._visible(clock)
            same = _reusable(earlier, item, question, clock) if item is not None else None
            if same is not None:
                return NarratorReply(same, reused=True)
            self._claim(narration=False)
        user = self._digest(view, earlier)
        if focus:
            user += f"\n\n## The user's focus\n{focus}"
        if facts is not None:
            user += f"\n\n## The item to explain\n{facts.text}"
        user += f"\n\n## Question\n{question}"
        if facts is None:
            return self._call(_Call(Operation.ASK, user, clock, focus, question))
        return self._call(_Call(Operation.EXPLAIN, user, clock, focus, question, item, facts.label))

    def _view(self) -> Mapping:
        """The watcher's view as of its last blackboard read, or :class:`NarratorBusy` in replay when no poll since the
        latest seek has read the blackboard at or after the clock asked within two poll periods."""
        view = self.watcher.board_snapshot()
        if view is None:
            raise NarratorBusy("the replay is still loading this moment; try again", self.watcher.poll_sec)
        return view

    @staticmethod
    def _digest(view: Mapping, earlier: list[NarratorEntry]) -> str:
        return digest.build(view, [encode(e) for e in earlier[-_EARLIER:]])

    def _claim(self, narration: bool) -> None:
        """Take the one call slot (the lock held), or raise :class:`NarratorBusy` saying why not."""
        if self._busy:
            raise NarratorBusy("the narrator is already writing; try again in a moment", MIN_NARRATION_GAP_SEC)
        since = time.monotonic() - self._last_narration
        if narration and since < MIN_NARRATION_GAP_SEC:
            raise NarratorBusy(
                f"a narration was written {since:.0f}s ago; the minimum gap is {MIN_NARRATION_GAP_SEC:.0f}s",
                MIN_NARRATION_GAP_SEC - since,
            )
        self._busy = True

    def _call(self, call: _Call) -> NarratorReply:
        """Ask the model, the call slot taken; the slot is given back however the call ends."""
        started = time.time()
        try:
            reply = asyncio.run(self._complete[call.operation](_SYSTEM[call.operation], call.user))
        finally:
            with self._lock:
                self._busy = False
        text = redact_text(reply.text.strip()) or "(the model returned no text)"
        if reply.stop_reason == STOPPED_AT_MAX_TOKENS:
            text += "\n[cut off at the token limit]"
        entry = NarratorEntry(
            id=uuid.uuid4().hex[:12],
            kind=EntryKind.NARRATION if call.operation is Operation.NARRATE else EntryKind.ANSWER,
            clock=call.clock,
            written_at=started,
            duration_sec=round(time.time() - started, 1),
            model=self.model,
            text=text,
            focus=call.focus,
            question=call.question,
            item=call.item,
            label=call.label,
            fingerprint=call.fingerprint,
        )
        with self._lock:
            self._entries.append(entry)
            del self._entries[:-_MAX_ENTRIES]
            if entry.kind is EntryKind.NARRATION:
                self._last_narration = time.monotonic()
        return NarratorReply(entry, reused=False)


def _reusable(entries: list[NarratorEntry], item: explain.ItemRef, question: str, clock: float) -> NarratorEntry | None:
    """The newest answer to *question* about *item* written within a minute of *clock*, if any."""
    for e in reversed(entries):
        if (
            e.kind is EntryKind.ANSWER
            and e.item == item
            and e.question == question
            and abs(e.clock - clock) <= _REUSE_SEC
        ):
            return e
    return None


def _clean(text: str, limit: int) -> str:
    """The viewer's *text*, whitespace collapsed and masked before it is cut, so a secret the cut runs through is still
    recognised: it goes to the LLM and is served back."""
    return redact_text(" ".join(text.split()))[:limit]


def _fingerprint(view: Mapping, focus: str, replay: bool) -> str:
    """What makes a new narration worth writing: the phase, the decisions and judge calls released, each test's and
    branch's state, the commits, the focus and, in replay, the clock to the nearest few minutes (so a paused scrub to
    a new spot is narrated anew)."""
    tests = sorted((t["request_id"], t["state"], t["health"]) for t in view["tests"])
    branches = sorted((b["branch"], b["stopped_at"]) for b in view["graph"]["branches"])
    commits = sorted((c["commit_id"], c["merged_into"]) for c in view["summary"]["commits"] or [])
    parts: list[object] = [view["summary"]["phase"], view["released"]["decision"], len(view["judge_calls"])]
    parts += [tests, branches, commits, focus]
    if replay:
        parts.append(int(digest.clock_of(view) // _REPLAY_BUCKET_SEC))
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:16]
