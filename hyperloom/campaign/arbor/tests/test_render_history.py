# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""F4: history is distilled, not dumped — and the ledger outranks it."""

from __future__ import annotations

import pytest

from arbor.pack.render import HISTORY_WINDOW, _lesson_label, _render_history
from arbor.tests.test_iterate import _one_debug_record


def lesson(i, decision, change="c", metric=100.0, **kw):
    return dict(iteration=i, decision=decision, change=change,
                metric=metric, tier="config", ts=float(i), **kw)


def test_all_keeps_are_retained():
    """KEEPs describe the tree the agent is looking at — never elide them."""
    lessons = [lesson(0, "BASELINE")]
    lessons += [lesson(i, "REVERT", f"revert-{i}") for i in range(1, 40)]
    lessons += [lesson(40, "KEEP", "the-one-keep")]
    doc = _render_history(lessons)
    assert "the-one-keep" in doc


def test_old_reverts_are_elided():
    lessons = [lesson(i, "REVERT", f"revert-{i}") for i in range(30)]
    doc = _render_history(lessons)
    assert "revert-0" not in doc
    assert "revert-29" in doc
    assert "elided" in doc


def test_short_history_elides_nothing():
    lessons = [lesson(i, "REVERT", f"r-{i}") for i in range(3)]
    doc = _render_history(lessons)
    assert "elided" not in doc
    for i in range(3):
        assert f"r-{i}" in doc


def test_window_size_respected():
    lessons = [lesson(i, "REVERT", f"r-{i}") for i in range(HISTORY_WINDOW + 5)]
    doc = _render_history(lessons)
    # Match the rendered token, not a prefix — "r-1" is a substring of "r-10".
    kept = [i for i in range(HISTORY_WINDOW + 5) if f"r-{i} →" in doc]
    assert len(kept) == HISTORY_WINDOW
    assert kept == list(range(5, HISTORY_WINDOW + 5))


def test_summary_counts_every_iteration_in_the_row_vocabulary():
    """The header tally and the rows must speak the SAME language.

    It used to count raw `decision` strings, so a document could say "26 PROBE"
    above rows labelled "LEARN → KEEP" and leave the reader reconciling two
    vocabularies — the exact cost the intent split exists to remove.
    """
    lessons = [
        lesson(0, "BASELINE"), lesson(1, "KEEP", claim_class="A"),
        lesson(2, "REVERT"), lesson(3, "REVERT"), lesson(4, "PROBE",
                                                        claim_class="PROBE"),
    ]
    doc = _render_history(lessons)
    header = doc.splitlines()[0]
    assert "5 iterations" in header
    assert "2 WIN → REVERT" in header
    assert "1 LEARN → KEEP" in header
    assert "1 FIX → KEEP" in header
    assert "1 BASELINE" in header
    # Every label in the header is a label some row actually carries.
    for l in lessons:
        assert f"**{_lesson_label(l)}**" in doc


def test_probe_findings_are_visible():
    lessons = [lesson(1, "PROBE", "wrote evaluator",
                      claim_class="PROBE", findings=["dsa-row-cap"])]
    doc = _render_history(lessons)
    assert "LEARN → KEEP" in doc
    assert "dsa-row-cap" in doc


@pytest.mark.parametrize("claim_class,decision,expected", [
    ("B", "KEEP", "**WIN → KEEP**"),
    ("A", "KEEP", "**FIX → KEEP**"),
    ("A-CORRECTNESS", "KEEP", "**FIX-CORRECTNESS → KEEP**"),
    ("PROBE", "PROBE", "**LEARN → KEEP**"),
    ("A", "REVERT", "**FIX → REVERT**"),
    ("B", "INVALID", "**WIN → NOT_MEASURED**"),
])
def test_history_prints_intent_then_verdict(claim_class, decision, expected):
    """Both axes, always.

    These two used to be one test each for "B is the default so annotating it
    is noise" and "A is annotated" — a conditional that existed only because
    one word did both jobs, so the decision sometimes named the class and
    sometimes did not. With the axes split there is nothing to decide: an
    iteration is `intent → verdict` and always prints as both.
    """
    doc = _render_history([lesson(1, decision, "x", claim_class=claim_class)])
    assert expected in doc


@pytest.mark.parametrize("decision", ["BASELINE", "ESCALATE", "NOTE"])
def test_annotation_rows_print_their_own_word(decision):
    """No gate produced these and no intent was declared for them. Re-deriving
    one would print every hand-written NOTE as a plain KEEP."""
    doc = _render_history([lesson(1, decision, "x")])
    assert f"**{decision}**" in doc
    assert "→" not in doc.split("- iter 1:")[1].split("[")[0]


def test_shown_lessons_stay_in_iteration_order():
    lessons = [lesson(0, "BASELINE")]
    lessons += [lesson(i, "REVERT", f"r-{i}") for i in range(1, 20)]
    lessons += [lesson(20, "KEEP", "k-20")]
    doc = _render_history(lessons)
    body = doc.split("\n- ")
    iters = [int(seg.split("iter ")[1].split(":")[0]) for seg in body if "iter " in seg]
    assert iters == sorted(iters)


def test_a_ledger_that_does_not_read_leaves_the_drought_s_notice_without_its_list(tmp_path, monkeypatch, caplog):
    import logging
    from types import SimpleNamespace

    from arbor.knowledge import ledger
    from arbor.pack import render

    def broken(*args, **kwargs):
        raise RuntimeError("the ledger does not read")

    monkeypatch.setattr(ledger, "open_probes", broken)
    state = SimpleNamespace(barren_stage=lambda: "notice", barren_streak=9, iteration=12, lessons=[],
                            metric_name="tok_s", best_metric=1.0, secondary_name=None, best_secondary=None,
                            learn_budget=lambda: 3)
    with caplog.at_level(logging.DEBUG, logger="arbor"):
        text = render._render_barren(SimpleNamespace(session_root=tmp_path), state)
    assert text.startswith("## No booked advance in 9 iterations") and "open findings" not in text
    _one_debug_record(caplog, "arbor.pack.render", "the ledger's open findings were not read")
