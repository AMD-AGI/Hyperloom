# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The intent registry: resolution, tolerances, and the legacy round trip."""

from __future__ import annotations

import pathlib

import pytest

from arbor.measure import intents
from arbor.measure.intents import (
    KEEP,
    NOT_MEASURED,
    REGISTRY,
    REVERT,
    VERDICTS,
    from_legacy,
    legacy_decision,
    resolve,
    tolerance,
)


# ── Resolution ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["WIN", "FIX", "FIX-CORRECTNESS", "LEARN"])
def test_resolves_by_new_name(name):
    assert resolve(name).name == name


@pytest.mark.parametrize(
    "alias,expected",
    [
        ("B", "WIN"),
        ("A", "FIX"),
        ("A-CORRECTNESS", "FIX-CORRECTNESS"),
        ("PROBE", "LEARN"),
    ],
)
def test_resolves_by_legacy_alias(alias, expected):
    assert resolve(alias).name == expected


def test_resolution_is_case_and_space_insensitive():
    assert resolve("  probe ").name == "LEARN"
    assert resolve("fix-correctness").name == "FIX-CORRECTNESS"


@pytest.mark.parametrize("bad", [None, "", "Z", "nonsense", "   "])
def test_unknown_resolves_to_the_strictest_intent(bad):
    """An undeclared intent must get the hardest bar, never the easiest.

    Erring toward WIN holds undeclared work to the metric threshold. Erring the
    other way would silently apply the evidence-gated path to work nobody
    vouched for.
    """
    i = resolve(bad)
    assert i.name == "WIN"
    assert i.requires_bar is True


def test_resolve_accepts_an_intent_unchanged():
    """So callers mid-migration may pass either without branching."""
    assert resolve(resolve("A")) is resolve("FIX")


# ── The rows themselves ─────────────────────────────────────────────────────


def test_only_a_metric_claim_requires_the_bar():
    assert [i.name for i in REGISTRY if i.requires_bar] == ["WIN"]


def test_only_a_probe_cannot_book():
    """`booked` resets the escalation counter, so a probe must never set it —
    otherwise a campaign escapes escalation pressure by surveying."""
    assert [i.name for i in REGISTRY if not i.books] == ["LEARN"]


def test_only_a_probe_may_skip_the_server():
    assert [i.name for i in REGISTRY if i.skips_server_when_readonly] == ["LEARN"]


def test_correctness_fix_is_the_only_one_with_a_wider_tolerance():
    """It is the ONE thing that distinguishes it from a plain FIX."""
    fix, fix_c = resolve("FIX"), resolve("FIX-CORRECTNESS")
    assert fix.tolerance_key == "noise_band_pct"
    assert fix_c.tolerance_key == "correctness_regression_cap_pct"
    assert fix_c.tolerance_default > fix.tolerance_default
    # Identical in every other respect.
    assert (fix.requires_bar, fix.books, fix.server) == (fix_c.requires_bar, fix_c.books, fix_c.server)


def test_names_and_aliases_are_unique():
    seen = set()
    for i in REGISTRY:
        for n in (i.name, *i.aliases):
            assert n not in seen, f"{n} declared twice"
            seen.add(n)


def test_every_intent_states_its_deliverable():
    """The deliverable is rendered into both prompts and the pack, so an empty
    one silently removes an intent's description from the agent's program."""
    for i in REGISTRY:
        assert len(i.deliverable) > 40


def test_all_names_puts_longer_prefixes_first():
    """The loop builds a regex alternation from this; first match wins, so
    FIX-CORRECTNESS must precede FIX or it parses as FIX with a stray suffix."""
    order = list(intents.ALL_NAMES)
    assert order.index("FIX-CORRECTNESS") < order.index("FIX")
    assert order.index("A-CORRECTNESS") < order.index("A")


# ── Tolerance lookup ────────────────────────────────────────────────────────


def test_tolerance_reads_the_packs_measurement():
    assert tolerance(resolve("FIX"), {"noise_band_pct": 3.0}) == 3.0
    assert tolerance(resolve("FIX-CORRECTNESS"), {"correctness_regression_cap_pct": 7.5}) == 7.5


def test_tolerance_falls_back_to_the_default():
    assert tolerance(resolve("FIX"), {}) == 1.0
    assert tolerance(resolve("FIX-CORRECTNESS"), {}) == 5.0


def test_tolerance_ignores_a_non_numeric_setting():
    """A pack typo must not take down the gate, and must not silently read as
    zero tolerance — which would revert everything."""
    assert tolerance(resolve("FIX"), {"noise_band_pct": "wide"}) == 1.0
    assert tolerance(resolve("FIX"), {"noise_band_pct": True}) == 1.0


def test_a_zero_tolerance_is_honoured():
    """0.0 is falsy but legitimate: a pack demanding no regression at all."""
    assert tolerance(resolve("FIX"), {"noise_band_pct": 0.0}) == 0.0


# ── Legacy compatibility ────────────────────────────────────────────────────


def test_a_passing_probe_is_still_written_as_PROBE():
    """Readers of session.json count l["decision"] == "KEEP" straight out
    of it. Promoting a probe to KEEP would silently change the KEEP
    count of every archived campaign."""
    assert legacy_decision(resolve("LEARN"), KEEP) == "PROBE"


@pytest.mark.parametrize("name", ["WIN", "FIX", "FIX-CORRECTNESS"])
def test_a_passing_change_is_written_as_KEEP(name):
    assert legacy_decision(resolve(name), KEEP) == "KEEP"


@pytest.mark.parametrize("name", ["WIN", "FIX", "FIX-CORRECTNESS", "LEARN"])
def test_not_measured_is_written_as_INVALID(name):
    assert legacy_decision(resolve(name), NOT_MEASURED) == "INVALID"


@pytest.mark.parametrize("name", ["WIN", "FIX", "FIX-CORRECTNESS", "LEARN"])
def test_revert_is_written_as_REVERT(name):
    assert legacy_decision(resolve(name), REVERT) == "REVERT"


@pytest.mark.parametrize("intent_name", ["WIN", "FIX", "FIX-CORRECTNESS", "LEARN"])
@pytest.mark.parametrize("verdict", VERDICTS)
def test_legacy_round_trip_is_lossless(intent_name, verdict):
    """(intent, verdict) -> legacy pair -> (intent, verdict) must be identity.

    This is the property the whole compatibility story rests on: a resumed
    campaign reads its own session.json back unchanged.
    """
    intent = resolve(intent_name)
    decision = legacy_decision(intent, verdict)
    back_intent, back_verdict = from_legacy(decision, intent.name)
    assert back_verdict == verdict
    assert back_intent.name == intent_name


def test_reading_a_real_archived_vocabulary():
    """The four legacy decision strings a session records."""
    assert from_legacy("KEEP", "B") == (resolve("WIN"), KEEP)
    assert from_legacy("PROBE", "PROBE") == (resolve("LEARN"), KEEP)
    assert from_legacy("REVERT", "A") == (resolve("FIX"), REVERT)
    assert from_legacy("INVALID", "B") == (resolve("WIN"), NOT_MEASURED)


def test_history_rows_leave_the_tree_standing():
    """Annotation rows are not judgements and must not read as a REVERT."""
    for decision in intents.HISTORY_ROWS:
        _, verdict = from_legacy(decision, "")
        assert verdict == KEEP


@pytest.mark.parametrize("decision", ["BASELINE", "ESCALATE", "NOTE", "note", "REBASELINE", "MAP_ROUND"])
def test_history_rows_are_recognised_as_such(decision):
    """NOTE is written BY HAND by the campaign owner to correct the record —
    for example, a REVERT that was a harness failure, not a verdict. No code
    emits it.

    It matters that these are distinguishable: they round-trip to KEEP, so any
    code that re-derives `decision` from (intent, verdict) would turn every one
    of them into a KEEP and inflate the campaign's KEEP count — the same
    failure mode legacy_decision exists to prevent for probes.
    """
    assert intents.is_history_row(decision)


@pytest.mark.parametrize("decision", ["KEEP", "REVERT", "PROBE", "INVALID"])
def test_judgement_rows_are_not_history_rows(decision):
    assert not intents.is_history_row(decision)


# ── Rendering: the prompts interpolate the registry, they do not restate it ──


def test_shared_doc_in_sync():
    """`packs/_shared/intents.md` is generated. If this fails, run
    `python3 scripts/pack/render_intents.py`.

    The file exists so a pack can `include:` the intent rules instead of
    carrying ~20 hand-written constraint lines that drift. A checked-in copy
    that no longer matches the registry is worse than no copy at all: it reads
    authoritative and is wrong.
    """
    root = pathlib.Path(__file__).resolve().parents[2]
    doc = root / intents.SHARED_DOC_RELPATH
    assert doc.exists(), f"{intents.SHARED_DOC_RELPATH} missing — run scripts/pack/render_intents.py"
    assert doc.read_text() == intents.render_shared_doc()


def test_every_intent_reaches_the_rendered_table():
    """A fifth row must reach the agent and the critic without a markdown edit."""
    table = intents.render_deliverables()
    for i in intents.REGISTRY:
        assert f"`{i.name}`" in table
        assert i.deliverable in table
        for alias in i.aliases:
            assert f"`{alias}`" in table


def test_fill_substitutes_and_is_a_noop_without_the_placeholder():
    filled = intents.fill(f"before\n{intents.INTENTS_PLACEHOLDER}\nafter")
    assert "WIN" in filled and intents.INTENTS_PLACEHOLDER not in filled
    assert intents.fill("no placeholder here") == "no placeholder here"


@pytest.mark.parametrize("template", ["claude_loop_prompt.md", "critic_prompt.md"])
def test_prompts_use_the_placeholder_rather_than_a_copy(template):
    """The whole point of step 4: one source, not three.

    Both prompts previously carried a hand-written copy of the intent table, so
    changing an intent meant editing the registry and two markdown files and
    keeping them consistent by attention.
    """
    root = pathlib.Path(__file__).resolve().parents[1]
    text = (root / "policy" / template).read_text()
    assert intents.INTENTS_PLACEHOLDER in text
