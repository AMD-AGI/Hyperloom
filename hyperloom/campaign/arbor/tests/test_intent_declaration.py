# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Reading the agent's declaration, and the record a REVERT owes.

Two things step 4 and step 5 of the intent migration added to the loop:
the parser accepting both vocabularies, and the DEAD_END written for a
rejected iteration that recorded nothing.
"""

from __future__ import annotations

import json

import pytest

from arbor.policy.claude_loop import _extract_class, _Rejected, _synthesize_dead_end


# ── Parsing the declaration ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "declared,expected",
    [
        # New vocabulary, new keyword.
        ("INTENT: WIN", "B"),
        ("INTENT: FIX", "A"),
        ("INTENT: FIX-CORRECTNESS", "A-CORRECTNESS"),
        ("INTENT: LEARN", "PROBE"),
        # Old vocabulary, old keyword — a resumed campaign's agent still writes it.
        ("CLASS: B", "B"),
        ("CLASS: A", "A"),
        ("CLASS: A-CORRECTNESS", "A-CORRECTNESS"),
        ("CLASS: PROBE", "PROBE"),
        # And every crossing of the two, because nothing stops an agent mixing them.
        ("CLASS: LEARN", "PROBE"),
        ("INTENT: A", "A"),
    ],
)
def test_both_vocabularies_and_both_keywords(declared, expected):
    assert _extract_class(f"DONE: did a thing\n{declared}") == expected


def test_normalises_to_the_legacy_spelling():
    """`claim_class` is what lands in session.json, and readers of
    session.json count those strings. The rename changes what the agent
    WRITES, not what is RECORDED.
    """
    assert _extract_class("INTENT: LEARN") == "PROBE"
    assert _extract_class("INTENT: LEARN") not in ("LEARN",)


def test_fix_correctness_is_matched_before_fix():
    """Regex alternation is first-match-wins and `FIX` is a prefix of
    `FIX-CORRECTNESS`. Without the longest-first ordering in ALL_NAMES a
    correctness fix would parse as a plain FIX and silently lose its
    catastrophe cap — it would be held to the 1% noise band instead of 5%.
    """
    assert _extract_class("INTENT: FIX-CORRECTNESS") == "A-CORRECTNESS"


@pytest.mark.parametrize(
    "line",
    [
        "**INTENT: LEARN**",
        "- INTENT: LEARN",
        "some prose ran into INTENT: LEARN at a block boundary",
    ],
)
def test_decorated_declarations_still_parse(line):
    """The fallback pass. Falling back because of formatting applies the
    STRICTEST bar to work that declared an evidence-gated intent — a probe
    would lose its probe path and a knowledge-producing iteration would be
    recorded as a REVERT."""
    assert _extract_class(f"DONE: x\n{line}") == "PROBE"


@pytest.mark.parametrize("output", ["", "DONE: I forgot to declare", "INTENT: NONSENSE"])
def test_undeclared_gets_the_strictest_bar(output):
    assert _extract_class(output) == "B"


def test_last_declaration_wins():
    """The parser reads from the end: an agent that reconsiders mid-report
    should be held to what it finally declared."""
    assert _extract_class("INTENT: WIN\nthinking...\nINTENT: LEARN") == "PROBE"


# ── A REVERT owes a record ──────────────────────────────────────────────────


class _Gate:
    delta_pct = -2.5
    secondary_delta_pct = -4.3
    correctness_passed = True


class _Pack:
    objective = {
        "metric": "p50_interactivity",
        "measurement": {"secondary_metric": "p90_interactivity"},
    }


class _Campaign:
    pack = _Pack()

    def __init__(self, root):
        self.session_root = root


def _ledger_records(root):
    path = root / "ledger.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def test_revert_without_a_ledger_line_gets_a_dead_end(tmp_path):
    ids = _synthesize_dead_end(
        _Campaign(tmp_path),
        _Rejected(
            7,
            "honour chunk.skip_kv_gather",
            "-0.5%, p90_interactivity -4.3% — regressed beyond the noise band",
            _Gate(),
            "A",
        ),
    )

    assert ids == ["iter-7-reverted"]
    rec = _ledger_records(tmp_path)[0]
    assert rec["type"] == "DEAD_END"
    assert rec["iteration"] == 7
    # The change, the intent it was declared under, and the gate's reason.
    assert "honour chunk.skip_kv_gather" in rec["claim"]
    assert "[A]" in rec["claim"]
    assert "regressed beyond the noise band" in rec["claim"]
    # Both axes, so a later reader can tell a trade from a plain regression.
    assert "p50_interactivity -2.50%" in rec["evidence"]
    assert "p90_interactivity -4.30%" in rec["evidence"]
    # And it must not read as settled: a campaign's iterations were reverted
    # and later shown to be null, because the bar was the maximum of its own
    # cohort.
    assert rec["revisit_if"]


def test_a_missing_second_axis_is_said_not_shown_as_zero(tmp_path):
    class _NoSecond(_Gate):
        secondary_delta_pct = None

    _synthesize_dead_end(_Campaign(tmp_path), _Rejected(7, "x", "y", _NoSecond(), "B"))
    assert "not measured" in _ledger_records(tmp_path)[0]["evidence"]


def test_no_session_root_is_a_no_op(tmp_path):
    """Bookkeeping must never raise into the verdict path."""
    c = _Campaign(tmp_path)
    c.session_root = None
    assert _synthesize_dead_end(c, _Rejected(1, "x", "y", _Gate(), "B")) == []


def test_a_correctness_failure_does_not_claim_a_measured_null(tmp_path):
    """delta_pct is 0.0 by default on an unscored REVERT. Saying "+0.00%"
    there would read as evidence the change is inert, and a later iteration
    would act on it."""

    class _Unscored(_Gate):
        delta_pct = 0.0
        secondary_delta_pct = None
        correctness_passed = False

    _synthesize_dead_end(_Campaign(tmp_path), _Rejected(9, "x", "correctness failed: got 5", _Unscored(), "A"))
    ev = _ledger_records(tmp_path)[0]["evidence"]
    assert "correctness failed" in ev
    assert "+0.00%" not in ev
