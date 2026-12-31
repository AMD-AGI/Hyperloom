# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One item's own facts as plain text, for "Explain this" in the narrator.

The page names an item by its kind and id (:class:`ItemRef`): a test by its request id, a branch by its name, a commit
by its id, a decision by its place in the decision stream and a judge call by its number. The facts come from the
view at the clock and from the files the page relates to the item (those with a path segment named by the request id
or the branch), so an item later than the clock is unknown (:class:`ItemNotFound`). The text is masked and capped, since it
goes into a prompt; the newest log's tail comes last and gets what the cap leaves, its newest lines first.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from hyperloom.inspector import artifacts
from hyperloom.inspector.digest import (
    ago,
    branch_line,
    clip,
    clock_of,
    commit_lines,
    compact,
    decision_line,
    metric_of,
    short,
    test_line,
    ymd_hms,
)
from hyperloom.inspector.redact import redact_text

if TYPE_CHECKING:
    from hyperloom.inspector.watcher import Watcher

MAX_CHARS = 6_000
MAX_ID = 200
_QUOTED_INPUT = 40
_TRUNCATED = "\n[section truncated]"
_RELATED_FILES = 15
_LOG_LINES = 40
_LOG_LINE = 300
_EXCHANGE = 1_500
_NEARBY = 10
_ROUND = 400
#: The figures of a round told first, with the session's metric, by the start of their names.
_FIRST_FIGURES = ("completed_requests", "failed_requests", "request_error_rate", "ttft_", "tpot_")


class ItemKind(str, Enum):
    TEST = "test"
    BRANCH = "branch"
    COMMIT = "commit"
    DECISION = "decision"
    JUDGE_CALL = "judge_call"


@dataclass(frozen=True)
class ItemRef:
    """What the page asks to explain: ``id`` is a request id, a branch, a commit id, or, for a decision and a judge
    call, its number in the decision stream or the judge's log."""

    kind: ItemKind
    id: str

    @classmethod
    def parse(cls, obj: Any) -> ItemRef:
        """The reference *obj* from a request body; ``ValueError`` says what is wrong with it."""
        if not isinstance(obj, dict) or set(obj) != {"kind", "id"}:
            raise ValueError('item must be a JSON object {"kind": ..., "id": ...}')
        kind, item_id, kinds = obj["kind"], obj["id"], [k.value for k in ItemKind]
        if kind not in kinds:
            raise ValueError(f"unknown item kind {clip(str(kind), _QUOTED_INPUT)!r}; expected one of {kinds}")
        if not isinstance(item_id, str) or not 0 < len(item_id) <= MAX_ID:
            raise ValueError(f"item.id must be a string of 1 to {MAX_ID} characters")
        if kind in (ItemKind.DECISION, ItemKind.JUDGE_CALL) and not item_id.isdigit():
            raise ValueError(f"item.id of a {kind} is its number, got {clip(item_id, _QUOTED_INPUT)!r}")
        return cls(ItemKind(kind), item_id)


class ItemNotFound(Exception):
    """The view at the clock holds no such item: it never existed, or not yet."""


@dataclass(frozen=True)
class ItemFacts:
    """An item's display name and its facts, masked and capped at :data:`MAX_CHARS`."""

    label: str
    text: str


@dataclass(frozen=True)
class _Found:
    """A builder's facts, not masked yet, and the newest log among the item's files, if any."""

    label: str
    text: str
    log: str | None = None


def facts(watcher: Watcher, view: Mapping, ref: ItemRef) -> ItemFacts:
    """The facts of *ref* in *view*, the watcher's snapshot with its streams; :class:`ItemNotFound` when the view has
    no such item."""
    found = _BUILDERS[ref.kind](watcher, view, ref.id)
    text = redact_text(found.text)
    if found.log is not None:
        text += "\n" + redact_text(_log_tail(watcher, found.log, MAX_CHARS - len(text) - 1))
    if len(text) > MAX_CHARS:
        text = text[: MAX_CHARS - len(_TRUNCATED)] + _TRUNCATED
    return ItemFacts(redact_text(found.label), text)


def _one(rows: list, matches: Callable[[Mapping], bool], what: str) -> Mapping:
    found = next((row for row in rows if matches(row)), None)
    if found is None:
        raise ItemNotFound(f"no {what} at the clock")
    return found


def _holds(value: Any, wanted: str) -> bool:
    """Whether *value*, or any value inside it, is the string *wanted*: how the page relates a decision to an id."""
    if isinstance(value, dict):
        return any(_holds(v, wanted) for v in value.values())
    if isinstance(value, list):
        return any(_holds(v, wanted) for v in value)
    return value == wanted


def _decisions_naming(view: Mapping, wanted: str) -> list[str]:
    rows = [d for d in view["streams"]["decision"] if _holds(d["detail"], wanted)][-_NEARBY:]
    clock = clock_of(view)
    return [f"Decisions naming it ({len(rows)}):", *("  " + decision_line(d, clock) for d in rows)] if rows else []


def _files_naming(watcher: Watcher, view: Mapping, segment: str) -> list[dict]:
    """The files with a path segment named *segment*, newest first."""
    files = [a for a in watcher.artifacts_at(clock_of(view)) if segment in a["path"].split("/")]
    return sorted(files, key=lambda a: a["mtime"], reverse=True)


def _listing(files: list[dict], clock: float) -> list[str]:
    lines = [f"Files ({len(files)}, newest first, with when each was written):"] if files else []
    return lines + [f"  {a['path']} ({a['type'].value}, {ago(a['mtime'], clock)})" for a in files[:_RELATED_FILES]]


def _newest_log(files: list[dict]) -> str | None:
    return next((a["path"] for a in files if a["type"] == artifacts.Kind.LOG), None)


def _log_tail(watcher: Watcher, path: str, room: int) -> str:
    """Up to the last :data:`_LOG_LINES` lines of the log at *path*, masked, each clipped, as many as fit in *room*
    characters from the newest back."""
    try:
        text = artifacts.view(watcher.session_dir, path, artifacts.Mode.TEXT)["text"]
    except OSError as exc:  # the file went or may not be read: the prompt says so instead of its lines
        return f"{path} cannot be read: {exc.strerror or exc}"
    room -= len(f"Last {_LOG_LINES} lines of {path}:")
    kept: list[str] = []
    for raw in reversed(redact_text("\n".join(text.splitlines()[-_LOG_LINES:])).splitlines()):
        line = "  " + clip(raw, _LOG_LINE)
        room -= len(line) + 1
        if room < 0:
            break
        kept.append(line)
    return "\n".join([f"Last {len(kept)} lines of {path}:", *reversed(kept)])


def _round(point: Mapping, metric: str, room: int) -> str:
    """One measured round, its telling figures first, so that a cut drops the others."""
    names = sorted(point["metrics"], key=lambda name: (not name.startswith((metric, *_FIRST_FIGURES)), name))
    figures = {name: point["metrics"][name] for name in names}
    return f"Measured round at concurrency {point['concurrency']}: {clip(figures, room)}"


def _test(watcher: Watcher, view: Mapping, request_id: str) -> _Found:
    test = _one(view["tests"], lambda t: t["request_id"] == request_id, f"test {request_id!r}")
    clock = clock_of(view)
    lines = [
        f"Test {request_id}: " + test_line(test, clock, _EXCHANGE),
        f"Parent commit {test['parent_commit']}; validity {test['validity']}, failure class {test['failure_class']}",
    ]
    lines += ["It repeats " + test_line(t, clock) for t in view["tests"] if t["request_id"] == test["retest_of"]]
    rounds = [p for p in view["points"] if p["request_id"] == request_id]
    lines += [_round(p, metric_of(view), _ROUND if len(rounds) > 1 else MAX_CHARS) for p in rounds]
    lines += ["It made " + line for line in commit_lines(view, lambda c: c["request_id"] == request_id)]
    files = _files_naming(watcher, view, request_id)
    lines += _decisions_naming(view, request_id) + _listing(files, clock)
    return _Found(f"test {short(request_id)}", "\n".join(lines), _newest_log(files))


def _opened_for(decisions: list[Mapping]) -> list[str]:
    """What a branch was opened to try, from the one of its *decisions* that started it, which alone gives its K."""
    started = next((d["detail"] for d in decisions if "k" in d["detail"]), {})
    return [f"Its {key}: {clip(started[key], _EXCHANGE)}" for key in ("focus", "direction") if started.get(key)]


def _branch(watcher: Watcher, view: Mapping, name: str) -> _Found:
    branch = _one(view["graph"]["branches"], lambda b: b["branch"] == name, f"branch {name!r}")
    clock = clock_of(view)
    decisions = [d for d in view["streams"]["decision"] if d["branch"] == name]
    lines = [branch_line(branch, clock, _EXCHANGE), *_opened_for(decisions)]
    lines += [
        f"{edge['kind']} {edge['source']} -> {edge['target']} at {short(edge['commit'])}, {ago(edge['at'], clock)}"
        for edge in view["graph"]["edges"]
        if name in (edge["source"], edge["target"])
    ]
    tests = [t for t in view["tests"] if t["branch"] == name]
    lines += [f"Its tests ({len(tests)}, the last {min(len(tests), _NEARBY)}, newest first):"] if tests else []
    lines += ["  " + test_line(t, clock) for t in reversed(tests[-_NEARBY:])]
    lines += commit_lines(view, lambda c: c["branch"] == name)
    lines += ["Its decisions:", *("  " + decision_line(d, clock) for d in decisions[-_NEARBY:])] if decisions else []
    lines += [
        f"LLM {u['source']}: ${u['cost_usd']:.2f}, {u['rows']} usage rows" for u in view["usage"] if u["branch"] == name
    ]
    files = _files_naming(watcher, view, name)
    return _Found(f"branch {name}", "\n".join(lines + _listing(files, clock)), _newest_log(files))


def _commit(watcher: Watcher, view: Mapping, commit_id: str) -> _Found:
    commit = _one(view["summary"]["commits"] or [], lambda c: c["commit_id"] == commit_id, f"commit {commit_id!r}")
    lines = [f"Commit {commit_id}: " + line for line in commit_lines(view, lambda c: c is commit)]
    lines.append(
        f"Merge attempts {commit['merge_attempts']}, not stackable {commit['not_stackable']}; fixes correctness "
        f"{commit['fixes_correctness']}, foundation fix {commit['foundation_fix']}"
    )
    if commit["last_merge"] is not None:
        lines.append("Last merge: " + clip(commit["last_merge"], _EXCHANGE))
    clock, merge = clock_of(view), commit["last_merge"] or {}
    for what, wanted in (("Its test", commit["request_id"]), ("Its last merge's test", merge.get("request_id"))):
        lines += [f"{what}: {test_line(t, clock)}" for t in view["tests"] if t["request_id"] == wanted]
    return _Found(f"commit {short(commit_id)}", "\n".join(lines + _decisions_naming(view, commit_id)))


def _decision(watcher: Watcher, view: Mapping, number: str) -> _Found:
    decisions, index = view["streams"]["decision"], int(number)
    if index >= len(decisions):
        raise ItemNotFound(f"no decision {index} at the clock")
    decision, clock = decisions[index], clock_of(view)
    lines = [f"Decision at {ymd_hms(decision['at'])} UTC: " + decision_line(decision, clock, _EXCHANGE)]
    lines.append("Detail: " + clip(decision["detail"], _EXCHANGE))
    same = [d for d in decisions[:index] if d["branch"] == decision["branch"]][-_NEARBY:]
    lines += ["Decisions before it, same branch:", *("  " + decision_line(d, clock) for d in same)] if same else []
    named = [t for t in view["tests"] if _holds(decision["detail"], t["request_id"])]
    lines += ["A test it names: " + test_line(t, clock) for t in named]
    return _Found(f"{decision['kind']}: {clip(decision['reason'], 60)}", "\n".join(lines))


def _judge_call(watcher: Watcher, view: Mapping, number: str) -> _Found:
    call = _one(view["judge_calls"], lambda c: c["call_id"] == int(number), f"judge call {number}")
    exchange = watcher.conversation(number)
    if exchange is None:
        raise ItemNotFound(f"no judge call {number} at the clock")
    clock = clock_of(view)
    lines = [f"Judge call {number} at {ymd_hms(call['at'])} UTC ({ago(call['at'], clock)})"]
    lines[0] += ", failed" if call["failed"] else ""
    for key in ("prompt", "reply", "error"):
        if exchange[key]:
            lines += [f"{key.capitalize()}:", _head_and_tail(compact(exchange[key]))]
    # The judge's row and the decisions it led to are stamped by separate readings of the clock, so they are related
    # by range: from this call up to the next one (the clock, for the last call).
    until = next((c["at"] for c in view["judge_calls"] if c["call_id"] > call["call_id"]), float("inf"))
    followed = [d for d in view["streams"]["decision"] if call["at"] <= d["at"] < until]
    lines += ["Decisions that followed, up to the next judge call:"] if followed else []
    lines += ["  " + decision_line(d, clock) for d in followed]
    return _Found(f"judge call {number}", "\n".join(lines))


def _head_and_tail(text: str) -> str:
    if len(text) <= _EXCHANGE:
        return text
    head = _EXCHANGE // 3
    return f"{text[:head]}\n[… {len(text) - _EXCHANGE} characters cut …]\n{text[len(text) - (_EXCHANGE - head) :]}"


_BUILDERS: dict[ItemKind, Callable[[Watcher, Mapping, str], _Found]] = {
    ItemKind.TEST: _test,
    ItemKind.BRANCH: _branch,
    ItemKind.COMMIT: _commit,
    ItemKind.DECISION: _decision,
    ItemKind.JUDGE_CALL: _judge_call,
}
