# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The campaign log's lines that Arbor's own readers match: each line a reader looks for is a line the code prints.

Two readers parse the log by pattern: the dashboard's phase of a running campaign (arbor/collect/realtime.py,
``PHASE_RULES``) and the KB export's reading of a session (arbor/collect/kb/session.py). A print reworded on one side
leaves the other matching nothing, and nothing fails: the dashboard shows a stale phase, the export loses its gates.
So for each pattern, the text it starts with must begin a string the code prints (a literal, or an f-string's first
part); a pack's bench prints the replay's lines, so those are looked for in the packs.

This file holds the check itself and the KB export's lines, which every copy of Arbor carries. The dashboard's phases
are held with their reader, the realtime collector (test_collect.py), by the same functions.

A script that drives a run by reading these lines (a smoke's kill trigger, a detector) has the same contract; its own
test runs its trigger line in bash on a synthetic log (see test_dev_checks.py for scripts read by path)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from arbor.collect.kb import session as kb_session

ROOT = Path(__file__).resolve().parents[2]


def literal_prefix(pattern: str) -> str:
    """The text every match of ``pattern`` starts with: its literal head, up to the first construct that is not one
    character (``^\\[arbor\\] Gate: (\\w+)`` -> ``[arbor] Gate: ``)."""
    out, i = [], 1 if pattern.startswith("^") else 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern) and not pattern[i + 1].isalnum():
            out.append(pattern[i + 1])
            i += 2
            continue
        if ch in ".^$*+?{}[]|()\\":
            break
        out.append(ch)
        i += 1
    return "".join(out)


def _heads(tree: ast.AST) -> set[str]:
    """Each string's head in a module: a literal whole, an f-string up to its first value."""
    heads = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            heads.add(node.value.lstrip())
        elif isinstance(node, ast.JoinedStr):
            text = ""
            for part in node.values:
                if not (isinstance(part, ast.Constant) and isinstance(part.value, str)):
                    break
                text += part.value
            heads.add(text.lstrip())
    return heads


@pytest.fixture(scope="module")
def printed() -> set[str]:
    heads: set[str] = set()
    for path in (ROOT / "arbor").rglob("*.py"):
        parts = path.relative_to(ROOT / "arbor").parts
        if parts[0] in ("tests", "collect"):  # the readers' own strings are not prints
            continue
        heads |= _heads(ast.parse(path.read_text(encoding="utf-8")))
    return heads


@pytest.fixture(scope="module")
def packs_text() -> str:
    return "\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in (ROOT / "packs").rglob("*")
        if p.is_file() and p.suffix in (".sh", ".py")
    )


def _printed_by_arbor(prefix: str, printed: set[str]) -> bool:
    """A string starts with ``prefix``, or an f-string's head that names more than the tag starts it (``f"[arbor]
    Running {label}"`` prints ``[arbor] Running agent``)."""
    return any(
        head.startswith(prefix) or (len(head) >= len("[arbor] ") + 4 and prefix.startswith(head)) for head in printed
    )


@pytest.mark.parametrize("name", sorted(n for n in vars(kb_session) if n.startswith("_LOG_")))
def test_each_line_the_kb_export_reads_is_a_line_that_is_printed(name, printed):
    prefix = literal_prefix(getattr(kb_session, name).pattern)
    assert prefix.startswith("[arbor] ") and _printed_by_arbor(prefix, printed), (
        f"kb session {name}: no code prints a line starting {prefix!r}"
    )


@pytest.mark.parametrize(
    "pattern,want",
    [
        (r"^\[arbor\] === Iteration (\d+) ===", "[arbor] === Iteration "),
        (r"^\[arbor\] Gate: (\w+)(?: \(([^)]*)\))? — (.*)$", "[arbor] Gate: "),
        (r"^\[warmed\] warmup pass", "[warmed] warmup pass"),
        (r"^\[(?!arbor\])[\w.-]+\] .*driver", "["),
    ],
)
def test_the_literal_head_of_a_pattern(pattern, want):
    assert literal_prefix(pattern) == want


def test_a_reworded_print_is_seen(printed):
    """The check's own check: a line no code prints is not found, and the iteration header, which is, is."""
    assert _printed_by_arbor("[arbor] === Iteration ", printed)
    assert not _printed_by_arbor("[arbor] === Round ", printed)
    assert re.match(kb_session._LOG_ITERATION, "[arbor] === Iteration 12 ===").group(1) == "12"
