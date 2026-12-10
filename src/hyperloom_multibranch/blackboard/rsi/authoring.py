# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLOSE: the scheduler's LLM improves the scheduling playbook, one change a session.

:func:`author_playbook` is the whole step: it shows the LLM how this session's decisions turned out (the stop audit
of :mod:`rsi.stops` and how each new branch opened), the playbook the session played, and the evidence ledger, every
playbook the pool holds with the change it made, its hypothesis and what came of it (:func:`playbook_prompt`). The
LLM answers with at most one change to the champion, a number or a rule, its hypothesis and the decision measure of
:data:`MEASURES` it should improve (:func:`read_change`), one the champion's sessions of the task varied in, so that R3
can read it (:func:`~hyperloom_multibranch.blackboard.rsi.ladder.measured`). What passes the static check
(:func:`~hyperloom_multibranch.blackboard.rsi.playbook.problems`) and repeats no retired playbook goes to the pool, on
trial in the challenger sessions after it, unless the scheduling replay of the archive reads it worse both ways
beyond the data: then it goes to the pool retired, with that evidence for the ledger.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import typing
from collections.abc import Mapping, Sequence

from hyperloom_common.jsonio import extract_last_json_with_key
from hyperloom_multibranch.contracts.blackboard.records import BlackboardSnapshot
from hyperloom_multibranch.contracts.blackboard.vocab import CommitOrigin, LineageKind
from hyperloom_multibranch.contracts.llm import CompletionFailed
from hyperloom_multibranch.blackboard.rsi.archive import NO_ARCHIVE, SKIPPED, SearchTree, TreeArchive
from hyperloom_multibranch.blackboard.rsi.history import first_commit_minutes, stall_odds
from hyperloom_multibranch.blackboard.rsi.ladder import WORSE, Complete, measured, r1_reading, session_task, trials
from hyperloom_multibranch.blackboard.rsi.playbook import (
    BOUNDS,
    MAX_RULES,
    PLAYBOOK_KEY,
    Governs,
    Playbook,
    PlaybookNumbers,
    PlaybookPool,
    PlaybookRule,
    Retired,
    changes,
    playbook_label,
    problems,
)
from hyperloom_multibranch.blackboard.rsi.replay import REPLAYED_NUMBERS
from hyperloom_multibranch.blackboard.rsi.session import (
    ALREADY_RECORDED,
    FAILED,
    NO_PROFILE,
    WRITTEN,
    CloseStep,
    archived_history,
)
from hyperloom_multibranch.blackboard.rsi.similarity import workload_kind
from hyperloom_multibranch.blackboard.rsi.stops import StopAudit, stop_audit

log = logging.getLogger(__name__)

MAX_RATIONALE_CHARS = 600
NOT_ARCHIVED = "the session's search tree is not in the archive"
_MINUTE = 60.0

#: The decision measures a playbook change may aim at: the judge's early stops, the probations that committed, the
#: stops' worth by the stall odds, a new branch's minutes to its first commit, the share of new branches that
#: committed.
MEASURES = ("early_stops", "probation_commits", "stop_value", "first_commit_minutes", "opened_committed")
NO_CHANGE = "the LLM proposed no change"
NO_MEASURE = "no decision measure varied in the champion's sessions of this task, so R3 could read none"
#: The numbers that are whole though their default is ``None``.
_WHOLE = frozenset({"stall_tests", "max_open"})
#: Each number's type as :class:`PlaybookNumbers` declares it: a change may set a number to null, its default, only
#: where that type admits ``None``.
_NUMBER_TYPES = typing.get_type_hints(PlaybookNumbers)
#: What a change names, one of them: a number, a rule to add, or the number of a rule to remove.
_CHANGES = ("number", "add_rule", "remove_rule")

PLAYBOOK_SYSTEM_PROMPT = f"""You improve the scheduling playbook of a multi-branch LLM inference optimization session.
Specialist branches run in parallel, each testing changes to a serving recipe. Every round a judge decides which
branches to stop, how many tests (K) each may run at once, and whether to open new ones. It follows the playbook:
numbers applied by code, within their bounds, and at most {MAX_RULES} text rules for what numbers cannot say.
You read how this session's decisions turned out, the playbook it played, and the evidence ledger: every change tried
before, its hypothesis and what came of it. Propose at most one change to the champion: one number, or one rule added
or removed. Prefer a number the replay of the archived sessions plays, {", ".join(sorted(REPLAYED_NUMBERS))}: a
change to one of them is evaluated before any session runs it, any other change only by sessions run under it. Do not
try again a change the ledger shows retired. A rule must hold for sessions you have not seen, so it
names no branch, session or model. The safety envelope stands whatever the playbook says.
Answer with one JSON object and nothing else, either
{{"label": "...", "change": {{"number": "<name>", "value": <number or null>}}, "hypothesis": "...", "measure": "..."}},
with "change" instead {{"add_rule": {{"governs": "stop" | "k" | "open", "text": "..."}}}} or {{"remove_rule": <its
number>}}, and "measure" one of {", ".join(MEASURES)}; or {{"none": "<why nothing is worth trying>"}}. The label is a
short name in lower case, such as stall-5 or probation-share-0.5."""


def _number_line(name: str, champion: Playbook) -> str:
    low, high = BOUNDS[name]
    value = getattr(champion.numbers, name)
    return f"- {name}: {'default' if value is None else f'{value:g}'} (bounds {low:g} to {high:g})"


def _opening_lines(tree: SearchTree) -> list[str]:
    """Each steered branch opened after the root: when, how long to its first commit, its commits, how it ended."""

    lines = []
    for branch in tree.branches:
        if not branch.steered or branch.origin is LineageKind.ROOT:
            continue
        minutes = first_commit_minutes(branch)
        first = "no commit" if minutes is None else f"first commit after {minutes:.0f} min"
        made = sum(1 for commit in branch.commits if commit.origin is CommitOrigin.COMMIT)
        ended = branch.stop_reason or "running at the end"
        lines.append(
            f"- {branch.name}: opened at {branch.opened_s / _MINUTE:.0f} min, {first}, {made} commits; {ended}"
        )
    return lines


def _ledger_lines(pool: PlaybookPool) -> list[str]:
    """Each playbook of ``pool``: what it changed of its parent, why, and whether it was crowned, retired or is on
    trial."""

    crowned = {item.label: item for item in pool.crowned()}
    retired = {item.label: item for item in pool.retired()}
    lines = []
    for item in pool.playbooks():
        parent = pool.named(item.parent) if item.parent else None
        changed = ", ".join(changes(parent, item)) if parent is not None else "everything"
        if item.label in crowned:
            status = f"crowned: {crowned[item.label].evidence}"
        elif item.label in retired:
            status = f"retired: {retired[item.label].evidence}"
        else:
            status = "on trial"
        lines.append(
            f"- {item.label} (of {item.parent or 'none'}, changing {changed}): {item.hypothesis}; aims at "
            f"{item.measure or 'n/a'}; {status}"
        )
    return lines or ["- nothing tried yet: the champion is the first playbook"]


def playbook_prompt(tree: SearchTree, audit: StopAudit, champion: Playbook, played: str, pool: PlaybookPool) -> str:
    """What the playbook's author reads: the numbers and their bounds, the champion, the playbook this session
    played, its decision audit, how its new branches opened, and the evidence ledger."""

    lines = [
        "The numbers, the champion's value of each and its bounds:",
        *(_number_line(name, champion) for name in BOUNDS),
        "",
        "The champion:",
        champion.render(),
        "",
        f"This session, {tree.session_id}, played {played}.",
        "",
        audit.render(),
        "",
        "How its new branches opened:",
        *(_opening_lines(tree) or ["- none opened after the root"]),
        "",
        "The evidence ledger:",
        *_ledger_lines(pool),
    ]
    return "\n".join(lines)


def measures_line(measures: Sequence[str]) -> str:
    """What the author reads after :func:`playbook_prompt`: the decision measures a change may aim at."""

    return f"The decision measures R3 can read on this task, one of which a change aims at: {', '.join(measures)}."


def _finite(value: float) -> bool:
    """Whether ``value`` is a finite number a float can hold: no infinity, no NaN, no integer too large for a float."""

    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _changed_numbers(champion: Playbook, change: Mapping[str, object]) -> PlaybookNumbers:
    name, value = change.get("number"), change.get("value")
    if not isinstance(name, str) or name not in BOUNDS:
        raise ValueError(f"{name!r} is no number of the playbook")
    if value is None and type(None) not in typing.get_args(_NUMBER_TYPES[name]):
        raise ValueError(f"{name} takes a number, not null")
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise ValueError(f"{name} takes a number, not {value!r}")
    if value is not None and not _finite(value):
        raise ValueError(f"{name} takes a finite number")
    whole = isinstance(getattr(champion.numbers, name), int) or name in _WHOLE
    if whole and value is not None and value != int(value):
        raise ValueError(f"{name} takes a whole number, not {value!r}")
    return dataclasses.replace(champion.numbers, **{name: int(value) if whole and value is not None else value})


def _changed_rules(champion: Playbook, change: Mapping[str, object]) -> tuple[PlaybookRule, ...]:
    added, removed = change.get("add_rule"), change.get("remove_rule")
    if isinstance(added, Mapping):
        governs, text = added.get("governs"), added.get("text")
        if governs not in {item.value for item in Governs} or not isinstance(text, str):
            raise ValueError("a rule names what it governs, stop, k or open, and its text")
        return (*champion.rules, PlaybookRule(Governs(governs), text.strip()))
    if isinstance(removed, int) and not isinstance(removed, bool) and 1 <= removed <= len(champion.rules):
        return tuple(rule for index, rule in enumerate(champion.rules, start=1) if index != removed)
    raise ValueError("a change is a number, an added rule or the number of a rule to remove")


def read_change(
    answer: str, champion: Playbook, provenance: Mapping[str, str], now: float, measures: Sequence[str] = MEASURES
) -> tuple[Playbook | None, str]:
    """The playbook ``answer`` proposes in its last JSON object with a change, one change to ``champion`` aimed at one
    of ``measures``, registered ``now`` with ``provenance``, and ``""``; or ``None`` and why there is none, which an
    object of it with ``none`` gives where it holds one."""

    if not answer.strip():
        return None, "the answer is empty"
    declined = extract_last_json_with_key(answer, "none")
    if declined is not None:
        return None, f"{NO_CHANGE}: {declined['none']}"
    document = extract_last_json_with_key(answer, "change")
    if document is None:
        return None, "the answer holds no JSON object"
    change, measure = document.get("change"), document.get("measure")
    label, hypothesis = document.get("label"), document.get("hypothesis")
    if not isinstance(change, Mapping) or not isinstance(label, str) or not isinstance(hypothesis, str):
        return None, "a change names its label, the change and its hypothesis"
    named = playbook_label(label)
    if not named:
        return None, f"{label!r} gives no label a playbook may take"
    if measure not in measures:
        return None, f"{measure!r} is no decision measure R3 can read here; one of {', '.join(measures)}"
    kinds = [key for key in _CHANGES if key in change]
    if len(kinds) > 1:
        return None, f"a change is one number or one rule added or removed, not {' and '.join(kinds)}"
    try:
        numbers = _changed_numbers(champion, change) if "number" in change else champion.numbers
        rules = champion.rules if "number" in change else _changed_rules(champion, change)
    except (TypeError, ValueError, OverflowError) as exc:
        return None, str(exc)
    proposed = Playbook(
        named,
        numbers,
        rules,
        parent=champion.label,
        hypothesis=hypothesis.strip()[:MAX_RATIONALE_CHARS],
        measure=str(measure),
        registered_at=now,
        provenance=dict(provenance),
    )
    found = problems(proposed, champion)
    return (None, "; ".join(found)) if found else (proposed, "")


def _repeats(pool: PlaybookPool, proposed: Playbook) -> str:
    """The label and evidence of a retired playbook with ``proposed``'s numbers and rules; ``""`` when none is."""

    retired = {item.label: item for item in pool.retired()}
    for item in pool.playbooks():
        if item.label in retired and (item.numbers, item.rules) == (proposed.numbers, proposed.rules):
            return f"it repeats {item.label}, retired: {retired[item.label].evidence}"
    return ""


async def author_playbook(
    snapshot: BlackboardSnapshot,
    complete: Complete,
    *,
    model: str,
) -> CloseStep:
    """CLOSE, after the search tree is archived: one change to the scheduling playbook. Ask the LLM, through
    ``complete``, with this session's decision audit, the playbook it played and the evidence ledger, and write the
    change to the playbook pool beside the environment's archive when it passes the static check and repeats no
    retired playbook. ``model`` names the LLM in its provenance. A step that cannot be
    done says why and never stops CLOSE."""

    profile = snapshot.profile
    if profile is None:
        return CloseStep(SKIPPED, NO_PROFILE)
    target = TreeArchive.from_env()
    if target is None:
        return CloseStep(SKIPPED, NO_ARCHIVE)
    writable = PlaybookPool.beside(target)
    asked = await asyncio.to_thread(_question, snapshot, profile.session_id, target, writable)
    if isinstance(asked, CloseStep):
        return asked
    try:
        answer = await complete(PLAYBOOK_SYSTEM_PROMPT, asked.prompt)
    except CompletionFailed as exc:
        log.warning("CLOSE could not ask the LLM for a playbook change: %s", exc, exc_info=True)
        return CloseStep(FAILED, f"{type(exc).__name__}: {exc}")
    who = {"model": model, "session_id": profile.session_id}
    proposed, why = read_change(answer, asked.champion, who, snapshot.taken_at, asked.aims)
    if proposed is None:
        return CloseStep(SKIPPED, why, {"written": 0, "refused": 0 if why.startswith(NO_CHANGE) else 1})
    return await asyncio.to_thread(_pooled, writable, proposed, asked, snapshot.taken_at)


@dataclasses.dataclass(frozen=True)
class _Asked:
    """What CLOSE asks the author about: the archived trees of the session's workload kind, the champion, the
    measures a change may aim at, and the prompt."""

    alike: tuple[SearchTree, ...]
    champion: Playbook
    aims: tuple[str, ...]
    prompt: str


def _question(
    snapshot: BlackboardSnapshot, session_id: str, archive: TreeArchive, pool: PlaybookPool
) -> _Asked | CloseStep:
    """What to ask the author of a change after ``session_id``, read from ``archive`` and ``pool``; or the skipped
    step when there is nothing to ask."""

    history = archived_history(archive)
    own = next((tree for tree in history if tree.session_id == session_id), None)
    if own is None:
        return CloseStep(SKIPPED, NOT_ARCHIVED)
    champion = pool.champion()
    aims = _aims(pool, champion, own)
    if not aims:
        return CloseStep(SKIPPED, NO_MEASURE, {"written": 0, "refused": 0})
    versions = snapshot.fingerprints[-1].policy_versions if snapshot.fingerprints else {}
    audit = stop_audit(own, stall_odds(history, own.task, session=own))
    played = versions.get(PLAYBOOK_KEY, champion.label)
    prompt = "\n\n".join([playbook_prompt(own, audit, champion, played, pool), measures_line(aims)])
    alike = tuple(tree for tree in history if workload_kind(tree.task) == workload_kind(own.task))
    return _Asked(alike, champion, aims, prompt)


def _aims(pool: PlaybookPool, champion: Playbook, own: SearchTree) -> tuple[str, ...]:
    """The measures a change may aim at: those the champion's sessions of ``own``'s task varied in, every one while
    too few of them were kept to tell."""

    readable = measured(trials(pool), champion.label, session_task(own))
    return MEASURES if readable is None else tuple(measure for measure in MEASURES if measure in readable)


def _pooled(pool: PlaybookPool, proposed: Playbook, asked: _Asked, now: float) -> CloseStep:
    """``proposed`` written to ``pool``: refused when it repeats a retired playbook, on trial, or retired at once with
    its evidence when the scheduling replay of the trees ``asked`` read reads it worse both ways beyond the data."""

    repeats = _repeats(pool, proposed)
    if repeats:
        return CloseStep(SKIPPED, repeats, {"written": 0, "refused": 1})
    champion = asked.champion
    reading = r1_reading(proposed, champion, asked.alike)
    try:
        written = pool.register(proposed)
        if written is not proposed:
            return CloseStep(SKIPPED, ALREADY_RECORDED, {"written": 0, "refused": 0})
        if reading is not None and reading.reading == WORSE:
            evidence = f"the scheduling replay of the archive reads it worse both ways: {reading.spans()}"
            pool.retire(Retired(written.label, now, evidence))
            return CloseStep(SKIPPED, f"{written.label}: {evidence}", {"written": 0, "refused": 1})
    except (OSError, ValueError) as exc:
        return CloseStep(SKIPPED, f"{proposed.label}: {exc}", {"written": 0, "refused": 1})
    changed = ", ".join(changes(champion, written))
    return CloseStep(WRITTEN, f"{written.label}: {changed} of {champion.label}", {"written": 1, "refused": 0})


__all__ = [
    "MAX_RATIONALE_CHARS",
    "MEASURES",
    "NOT_ARCHIVED",
    "NO_ARCHIVE",
    "NO_CHANGE",
    "NO_MEASURE",
    "PLAYBOOK_SYSTEM_PROMPT",
    "author_playbook",
    "measures_line",
    "playbook_prompt",
    "read_change",
]
