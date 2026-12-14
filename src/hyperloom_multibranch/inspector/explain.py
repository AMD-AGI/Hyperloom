# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One item's own facts as plain text, for "Explain this" in the narrator.

The page names an item by its kind and id (:class:`ItemRef`): a test by its request id, a branch by its name, a commit
by its id, a decision by its place in the decision stream and a judge call by its number. The facts come from the
view at the clock and from the files the page relates to the item (those with a path segment named by the request id
or the branch), so an item later than the clock is unknown (:class:`ItemNotFound`). The text is masked and capped, since it
goes into a prompt.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from hyperloom_multibranch.inspector import artifacts
from hyperloom_multibranch.inspector.digest import (
    ago,
    branch_line,
    clip,
    clock_of,
    commit_line,
    compact,
    decision_line,
    hms,
    short,
    test_line,
)
from hyperloom_multibranch.inspector.redact import redact_text

if TYPE_CHECKING:
    from hyperloom_multibranch.inspector.watcher import Watcher

MAX_CHARS = 6_000
MAX_ID = 200
_QUOTED_INPUT = 40
_TRUNCATED = "\n[section truncated]"
_RELATED_FILES = 15
_LOG_LINES = 40
_LOG_LINE = 300
_EXCHANGE = 1_500
_NEARBY = 10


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
        kind, item_id = obj["kind"], obj["id"]
        if kind not in {k.value for k in ItemKind}:
            raise ValueError(
                f"unknown item kind {clip(str(kind), _QUOTED_INPUT)!r}; expected one of {[k.value for k in ItemKind]}"
            )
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


def facts(watcher: Watcher, view: Mapping, ref: ItemRef) -> ItemFacts:
    """The facts of *ref* in *view*, the watcher's snapshot with its streams; :class:`ItemNotFound` when the view has
    no such item."""
    found = _BUILDERS[ref.kind](watcher, view, ref.id)
    text = redact_text(found.text)
    if len(text) > MAX_CHARS:
        text = text[: MAX_CHARS - len(_TRUNCATED)] + _TRUNCATED
    return ItemFacts(redact_text(found.label), text)


def _metric(view: Mapping) -> str:
    return view["gain"]["metric"] if view["gain"] is not None else "the session's metric"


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


def _files_naming(watcher: Watcher, view: Mapping, segment: str) -> list[str]:
    """The files with a path segment named *segment*, newest first, and the last lines of the newest log among them."""
    clock = clock_of(view)
    files = [a for a in watcher.artifacts_at(clock) if segment in a["path"].split("/")]
    files.sort(key=lambda a: a["mtime"], reverse=True)
    if not files:
        return []
    lines = [f"Files ({len(files)}, newest first):"]
    lines += [f"  {a['path']} ({a['type']}, written {ago(a['mtime'], clock)})" for a in files[:_RELATED_FILES]]
    log = next((a for a in files if a["type"] == artifacts.Kind.LOG), None)
    return lines + (_log_tail(watcher, log["path"]) if log is not None else [])


def _log_tail(watcher: Watcher, path: str) -> list[str]:
    try:
        tail = artifacts.view(watcher.session_dir, path, artifacts.Mode.TEXT)["text"].splitlines()[-_LOG_LINES:]
    except OSError as exc:  # the file went or may not be read: the prompt says so instead of its lines
        return [f"{path} cannot be read: {exc.strerror or exc}"]
    return [f"Last {len(tail)} lines of {path}:", *("  " + clip(line, _LOG_LINE) for line in tail)]


def _test(watcher: Watcher, view: Mapping, request_id: str) -> ItemFacts:
    test = _one(view["tests"], lambda t: t["request_id"] == request_id, f"test {request_id!r}")
    clock = clock_of(view)
    lines = [
        f"Test {request_id}: " + test_line(test, clock),
        f"Parent commit {test['parent_commit']}; validity {test['validity']}, failure class {test['failure_class']}",
    ]
    rounds = [p for p in view["points"] if p["request_id"] == request_id]
    lines += [f"Measured round at concurrency {p['concurrency']}: {clip(p['metrics'], 400)}" for p in rounds]
    commits = view["summary"]["commits"] or []
    lines += ["It made " + commit_line(c, _metric(view)) for c in commits if c["request_id"] == request_id]
    lines += _decisions_naming(view, request_id) + _files_naming(watcher, view, request_id)
    return ItemFacts(f"test {short(request_id)}", "\n".join(lines))


def _branch(watcher: Watcher, view: Mapping, name: str) -> ItemFacts:
    branch = _one(view["graph"]["branches"], lambda b: b["branch"] == name, f"branch {name!r}")
    clock = clock_of(view)
    lines = [branch_line(branch, clock)]
    lines += [
        f"{edge['kind']} {edge['source']} -> {edge['target']} at {short(edge['commit'])}, {ago(edge['at'], clock)}"
        for edge in view["graph"]["edges"]
        if name in (edge["source"], edge["target"])
    ]
    tests = [t for t in view["tests"] if t["branch"] == name]
    lines += [f"Its tests ({len(tests)}, newest {min(len(tests), _NEARBY)}):"] if tests else []
    lines += ["  " + test_line(t, clock) for t in tests[-_NEARBY:]]
    lines += [commit_line(c, _metric(view)) for c in view["summary"]["commits"] or [] if c["branch"] == name]
    decisions = [d for d in view["streams"]["decision"] if d["branch"] == name][-_NEARBY:]
    lines += ["Decisions about it:", *("  " + decision_line(d, clock) for d in decisions)] if decisions else []
    lines += [
        f"LLM {u['source']}: ${u['cost_usd']:.2f} over {u['rows']} calls" for u in view["usage"] if u["branch"] == name
    ]
    return ItemFacts(f"branch {name}", "\n".join(lines + _files_naming(watcher, view, name)))


def _commit(watcher: Watcher, view: Mapping, commit_id: str) -> ItemFacts:
    commit = _one(view["summary"]["commits"] or [], lambda c: c["commit_id"] == commit_id, f"commit {commit_id!r}")
    lines = [f"Commit {commit_id}: " + commit_line(commit, _metric(view))]
    lines.append(
        f"Merge attempts {commit['merge_attempts']}, not stackable {commit['not_stackable']}; fixes correctness "
        f"{commit['fixes_correctness']}, foundation fix {commit['foundation_fix']}"
    )
    if commit["last_merge"] is not None:
        lines.append("Last merge: " + clip(commit["last_merge"], 400))
    clock = clock_of(view)
    lines += ["Its test: " + test_line(t, clock) for t in view["tests"] if t["request_id"] == commit["request_id"]]
    return ItemFacts(f"commit {short(commit_id)}", "\n".join(lines + _decisions_naming(view, commit_id)))


def _decision(watcher: Watcher, view: Mapping, number: str) -> ItemFacts:
    decisions, index = view["streams"]["decision"], int(number)
    if index >= len(decisions):
        raise ItemNotFound(f"no decision {index} at the clock")
    decision, clock = decisions[index], clock_of(view)
    lines = [f"Decision at {hms(decision['at'])} UTC: " + decision_line(decision, clock)]
    lines.append("Detail: " + clip(decision["detail"], _EXCHANGE))
    same = [d for d in decisions[max(0, index - _NEARBY) : index] if d["branch"] == decision["branch"]]
    lines += ["Decisions before it, same branch:", *("  " + decision_line(d, clock) for d in same)] if same else []
    named = [t for t in view["tests"] if _holds(decision["detail"], t["request_id"])]
    lines += ["A test it names: " + test_line(t, clock) for t in named]
    return ItemFacts(f"{decision['kind']}: {clip(decision['reason'], 60)}", "\n".join(lines))


def _judge_call(watcher: Watcher, view: Mapping, number: str) -> ItemFacts:
    call = _one(view["judge_calls"], lambda c: c["call_id"] == int(number), f"judge call {number}")
    exchange = watcher.conversation(number)
    if exchange is None:
        raise ItemNotFound(f"no judge call {number} at the clock")
    clock = clock_of(view)
    lines = [f"Judge call {number} at {hms(call['at'])} UTC ({ago(call['at'], clock)})"]
    lines[0] += ", failed" if call["failed"] else ""
    for key in ("prompt", "reply", "error"):
        if exchange[key]:
            lines += [f"{key.capitalize()}:", _head_and_tail(compact(exchange[key]))]
    same = [d for d in view["streams"]["decision"] if d["at"] == call["at"]]
    lines += ["Decisions at its time:", *("  " + decision_line(d, clock) for d in same)] if same else []
    return ItemFacts(f"judge call {number}", "\n".join(lines))


def _head_and_tail(text: str, n: int = _EXCHANGE) -> str:
    if len(text) <= n:
        return text
    head = n // 3
    return f"{text[:head]}\n[… {len(text) - n} characters cut …]\n{text[len(text) - (n - head) :]}"


_BUILDERS: dict[ItemKind, Callable[[Watcher, Mapping, str], ItemFacts]] = {
    ItemKind.TEST: _test,
    ItemKind.BRANCH: _branch,
    ItemKind.COMMIT: _commit,
    ItemKind.DECISION: _decision,
    ItemKind.JUDGE_CALL: _judge_call,
}
