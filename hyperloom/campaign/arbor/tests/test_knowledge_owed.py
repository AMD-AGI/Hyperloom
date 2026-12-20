# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Lookups a lane owes (arbor/knowledge/owed.py): a lane seeded with ``--lookups owed`` refuses a declaration that
builds a design, or follows two fails, without a search of the knowledge packages cited in its evidence."""

from __future__ import annotations

import json

import pytest

from arbor import directions as d
from arbor import stages
from arbor.knowledge import owed
from arbor.state import CampaignState
from arbor.tests.test_stages import PLAN, _artifact, _attempts, _campaign, _item, _iterate, _pass_s1, _row

CITE = "kernelforge@951ff6706fad:src/kernelforge/knowledge/wiki/gemm.md#L40-72"
OTHER = "kernelwiki@b6b4301f15e8:wiki/split-k.md#L1-20"
S2 = "m-x.c.s2"
GOOD = {"snr_db": 32.7, "correct": True, "negative_control_fired": True}


@pytest.fixture
def lane(tmp_path):
    cfg = tmp_path / "campaign.json"
    cfg.write_text(json.dumps({"session_root": str(tmp_path / "session")}))
    plan = tmp_path / "11.u1-plan-x.md"
    plan.write_text(PLAN)
    root = stages.seed(cfg, "m-x", plan, how=stages.Seeding(lookups=True))
    return root, _campaign(root), CampaignState(iteration=0)


def _call(root, iteration, verb="find", **rec):
    """One line of the session's knowledge log, as arbor/knowledge/search.py writes it."""
    log = root / "knowledge" / "queries.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps({"ts": "t", "iteration": iteration, "verb": verb, **rec}) + "\n")


def _stage(item, result, measured, artifacts=(), knowledge=None):
    ev = {"artifacts": list(artifacts)}
    if knowledge is not None:
        ev["knowledge"] = knowledge
    return "STAGE: " + json.dumps({"item": item, "result": result, "measured": measured, "evidence": ev})


def _declare(lane, it, measured=GOOD, result="pass", knowledge=None):
    root = lane[0]
    out = _stage(S2, result, measured, [_artifact(root, it)], knowledge)
    _iterate(lane, it, out, _row(it, "PROBE", "LEARN", S2))
    return _attempts(root, S2)[-1]


# ── seeding ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_lane_owes_nothing_unless_it_is_seeded_to(tmp_path):
    cfg = tmp_path / "campaign.json"
    cfg.write_text(json.dumps({"session_root": str(tmp_path / "session")}))
    plan = tmp_path / "plan.md"
    plan.write_text(PLAN)
    root = stages.seed(cfg, "m-x", plan)
    lane = (root, _campaign(root), CampaignState(iteration=0))

    assert not owed.on(stages.load(root))
    _pass_s1(lane)
    assert _declare(lane, 2)["harness"] == "pass", "no lookup is owed: the gate alone decides"


def test_the_configs_knowledge_block_seeds_it_too(tmp_path):
    cfg = tmp_path / "campaign.json"
    cfg.write_text(json.dumps({"session_root": str(tmp_path / "session"), "knowledge": {"lookups": "owed"}}))
    plan = tmp_path / "plan.md"
    plan.write_text(PLAN)

    root = stages.seed(cfg, "m-x", plan)

    assert owed.on(stages.load(root)) and "knowledge lookups owed" in stages.show(root)


# ── before a design is built ────────────────────────────────────────────────────────────────────────────────────────

def test_the_reference_stage_owes_no_lookup(lane):
    _pass_s1(lane)
    assert _item(lane[0], "m-x.s1")["status"] == "done"


def test_a_build_without_a_search_is_refused_and_is_not_an_attempt_at_the_gate(lane):
    root = lane[0]
    _pass_s1(lane)

    attempt = _declare(lane, 2)

    assert attempt["harness"] == "refused" and _item(root, S2)["status"] == "open"
    assert "a lookup is owed (m-x.c.s2 builds a design)" in attempt["why"][0]
    assert "no call since iteration 1" in attempt["why"][0] and "arbor.knowledge find" in attempt["why"][0]


def test_a_search_that_is_not_cited_is_refused(lane):
    _pass_s1(lane)
    _call(lane[0], 2, hits=[CITE])

    attempt = _declare(lane, 2)

    assert attempt["harness"] == "refused" and '"knowledge": ["<citation>"' in attempt["why"][0]


def test_a_cited_search_pays_and_the_gate_judges(lane):
    root = lane[0]
    _pass_s1(lane)
    _call(root, 2, hits=[CITE])

    attempt = _declare(lane, 2, knowledge=[CITE])

    assert attempt["harness"] == "pass" and _item(root, S2)["status"] == "done"
    assert attempt["evidence"]["knowledge"] == [CITE]
    assert _item(root, S2)["evidence"]["knowledge"] == [CITE], "the map keeps what the stage was built on"


def test_a_citation_no_call_returned_is_refused(lane):
    _pass_s1(lane)
    _call(lane[0], 2, hits=[CITE])

    attempt = _declare(lane, 2, knowledge=[OTHER])

    assert attempt["harness"] == "refused" and "was not returned by a knowledge call" in attempt["why"][0]


def test_another_line_range_of_a_page_a_call_returned_pays(lane):
    _pass_s1(lane)
    _call(lane[0], 2, verb="get", query=CITE)

    assert _declare(lane, 2, knowledge=[CITE.replace("#L40-72", "#L44-50")])["harness"] == "pass"


def test_a_search_that_found_nothing_is_said_so(lane):
    _pass_s1(lane)
    _call(lane[0], 2, hits=[])

    assert _declare(lane, 2, knowledge=["none:"])["harness"] == "refused"
    assert _declare(lane, 3, knowledge=["none: a packed-weight gated GEMM on gfx950"])["harness"] == "pass"


def test_a_refused_call_and_one_before_the_lane_do_not_pay(lane):
    _pass_s1(lane)
    _call(lane[0], 0, hits=[CITE])                    # before the lane's first iteration
    _call(lane[0], 2, hits=[CITE], refused=True)      # past the budget

    assert _declare(lane, 2, knowledge=[CITE])["harness"] == "refused"


def test_a_call_that_failed_does_not_pay_and_the_page_it_asked_for_was_not_read(lane):
    _pass_s1(lane)
    _call(lane[0], 2, verb="get", query=CITE, failed=True, error="no source named kernelforge is synced")
    _call(lane[0], 2, verb="find", query="split-k", failed=True, error="the index could not be read", hits=[CITE])

    assert _declare(lane, 2, knowledge=[CITE])["harness"] == "refused", "a call that failed is no lookup"


def test_once_paid_a_later_declaration_on_the_item_owes_nothing(lane):
    _pass_s1(lane)
    _call(lane[0], 2, hits=[CITE])
    assert _declare(lane, 2, {**GOOD, "snr_db": 28.0}, knowledge=[CITE])["harness"] == "fail"

    assert _declare(lane, 3)["harness"] == "pass", "one fail: the build's lookup is paid, and none is owed yet"


# ── after two fails ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_after_two_fails_every_declaration_owes_a_search_made_since_the_last(lane):
    root = lane[0]
    _pass_s1(lane)
    _call(root, 2, hits=[CITE])
    low = {**GOOD, "snr_db": 28.0}
    assert _declare(lane, 2, low, knowledge=[CITE])["harness"] == "fail"
    assert _declare(lane, 3, low)["harness"] == "fail"

    stale = _declare(lane, 4, knowledge=[CITE])           # the search of iteration 2, from before the fails
    assert stale["harness"] == "refused" and "has failed 2 times" in stale["why"][0]
    assert "no call since iteration 4" in stale["why"][0]

    _call(root, 5, verb="ask", claims=[OTHER])
    assert _declare(lane, 5, knowledge=[OTHER])["harness"] == "pass"


# ── what the agent is told ──────────────────────────────────────────────────────────────────────────────────────────

def test_the_program_says_a_lookup_is_owed_and_how_to_pay(lane):
    root, c, s = lane
    doc, _ = d.load(root)
    assert "A lookup is owed" not in d.render(doc, s, c), "the reference stage owes none"

    _pass_s1(lane)
    doc, _ = d.load(root)
    text = d.render(doc, s, c)

    assert "**A lookup is owed before you declare this stage** (m-x.c.s2 builds a design)" in text
    assert "python3 -m arbor.knowledge find" in text and '"knowledge": ["<citation>"' in text


def test_a_refusal_is_shown_as_rejected_in_the_next_program(lane):
    root, c, s = lane
    _pass_s1(lane)
    _declare(lane, 2)

    doc, _ = d.load(root)
    assert "a lookup is owed (m-x.c.s2 builds a design)" in d.render(doc, s, c)


def test_the_kinds_that_build():
    assert [k.name for k in stages.REGISTRY if k.lookup] == ["S2", "PORT"]
