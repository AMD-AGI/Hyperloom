# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The review of a session that runs in legs. A leg does not wait for a person: told when its time is over, a
session that reaches the review of its agent map asks for it and is handed over at once, holding nothing. Its next
leg reads the decision and goes on. In any run that takes a session up, a decision stands while the map is what
the session read when it first took the decision."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.scheduling import lifecycle, review, session_flow
from hyperloom.scheduling.review import REVIEW_APPROVED, REVIEW_AWAITED, REVIEW_PAGE, REVIEW_REJECTED, REVIEW_REQUESTED
from hyperloom.scheduling.session_types import SessionOutcome
from hyperloom.scheduling.stops import EXIT_HANDED_OVER, SessionStatus, SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import ScriptedCompletion
from hyperloom.session.peers import Peers
from hyperloom.specialist.warm_start import WarmStart
from hyperloom.tests import test_skeleton
from hyperloom.tests.test_session_in_legs import BUDGET, GRACE, _flow, _leg, _phase_rows
from hyperloom.tests.test_skeleton import SETTINGS, Stage, _review_steps, _stage, _two_component_agents
from hyperloom.tests.test_warm_take_up import LEFT, Asked, _agent_branches

PRELUDE, MAP, EXPLORE, FINAL = session_flow.PHASES
CLOSE, RESUME = "close", "resume"
#: When the leg of these tests is over: long after the session reaches its review.
LEG_END = BUDGET.deadline - GRACE
REVIEWER = "reviewer"


def _reviewed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split_maps: list[str]) -> tuple[Stage, Path]:
    """A session of two component agents given a map, with the review on; ``split_maps`` gets each map the session
    splits among them."""

    given = tmp_path / "maps" / "d.json"
    given.parent.mkdir()
    given.write_text(json.dumps({"directions": [{"id": "m-attn"}, {"id": "m-gemm"}]}))

    async def split(agents: tuple[str, ...], map_file: str, work_dir: Path, *_more: object) -> tuple[str, ...]:
        split_maps.append(map_file)
        return ("/shares/share-1.json", "/shares/share-2.json")

    monkeypatch.setattr(lifecycle, "agent_plans", split)
    monkeypatch.setattr(lifecycle, "component_agents", _two_component_agents)
    stage = _stage(tmp_path)
    agents = ("/agents/component", "/agents/component")
    stage.settings = replace(SETTINGS, agents=agents, agent_directions=str(given), review_gate=True)
    stage.judge = ScriptedCompletion([])
    return stage, given


def _awaits_review(outcome: SessionOutcome) -> bool:
    """Whether ``outcome`` is a session handed over at its review: not ended, clean, and exit code 75."""

    said = (outcome.stop_reason, outcome.error, outcome.final, outcome.status, outcome.exit_code)
    clean = outcome.close is not None and outcome.close.stop.clean
    return clean and said == (SessionStopReason.REVIEW_AWAITED, "", None, SessionStatus.HANDED_OVER, EXIT_HANDED_OVER)


def _decide(stage: Stage, approve: bool) -> None:
    assert review.decide(stage.layout.review, approve, REVIEWER, "read it", stage.time.now()) == []


async def test_a_leg_does_not_wait_at_the_review_and_the_next_leg_reads_the_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split_maps: list[str] = []
    stage, given = _reviewed(tmp_path, monkeypatch, split_maps)

    _, outcome = await _leg(stage, LEG_END)

    assert _awaits_review(outcome)
    assert stage.time.now() < LEG_END - GRACE, "handed over at once, not at the leg's end"
    assert split_maps == [] and _review_steps(stage) == [REVIEW_REQUESTED, REVIEW_AWAITED]
    assert _phase_rows(stage) == [PRELUDE, CLOSE], "no EXPLORE: no branch opened"
    assert session_flow.standing(_flow(stage)) == (MAP, None), "the map handed itself over: it is pending again"
    page = (stage.layout.review / REVIEW_PAGE).read_text()
    assert SessionStopReason.REVIEW_AWAITED.value in page and "hyperloom run --resume" in page
    report = json.loads(stage.layout.report.read_text())
    assert report["stop_reason"] == SessionStopReason.REVIEW_AWAITED.value

    _decide(stage, approve=True)
    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0 and finished.final is not None
    assert split_maps == [str(given)], "the approved map was split, once"
    assert _review_steps(stage) == [REVIEW_REQUESTED, REVIEW_AWAITED, REVIEW_APPROVED]
    assert _phase_rows(stage) == [PRELUDE, CLOSE, RESUME, EXPLORE, FINAL, CLOSE]


async def test_a_leg_that_finds_the_review_still_pending_hands_over_again_and_asks_nothing_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, _given = _reviewed(tmp_path, monkeypatch, [])
    assert _awaits_review((await _leg(stage, LEG_END))[1])
    asked = review.load(stage.layout.review)

    resumed, again = await _leg(stage, LEG_END + 3600.0, taken_up=True)

    assert _awaits_review(again) and resumed.time.now() < LEG_END + 3600.0 - GRACE
    assert review.load(stage.layout.review) == asked, "the request is the first leg's"
    assert _review_steps(stage) == [REVIEW_REQUESTED, REVIEW_AWAITED, REVIEW_AWAITED]

    _decide(stage, approve=False)
    _, ended = await _leg(stage, LEG_END + 7200.0, taken_up=True)

    assert (ended.stop_reason, ended.exit_code) == (SessionStopReason.REVIEW_REJECTED, 0)
    assert _review_steps(stage)[-1] == REVIEW_REJECTED


async def test_a_decision_stands_at_every_take_up_until_the_map_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split_maps: list[str] = []
    stage, given = _reviewed(tmp_path, monkeypatch, split_maps)
    assert _awaits_review((await _leg(stage, LEG_END))[1])
    _decide(stage, approve=True)
    hand_off = stage.time.now() + 900.0

    _, first = await _leg(stage, hand_off, taken_up=True)  # reads the decision, explores, hands over
    assert first.stop_reason is SessionStopReason.LEG_TIME_EXHAUSTED
    _, second = await _leg(stage, None, taken_up=True)  # the same decision: not asked again

    assert second.exit_code == 0 and split_maps == [str(given), str(given)]
    assert _review_steps(stage) == [REVIEW_REQUESTED, REVIEW_AWAITED, REVIEW_APPROVED, REVIEW_APPROVED]

    # A third run, after the map was edited: the decision was about another map, so the review is asked again.
    other = _stage(tmp_path / "edited")
    other.settings, other.judge = stage.settings, ScriptedCompletion([])
    assert _awaits_review((await _leg(other, LEG_END))[1])
    _decide(other, approve=True)
    _, read = await _leg(other, other.time.now() + 900.0, taken_up=True)
    assert read.stop_reason is SessionStopReason.LEG_TIME_EXHAUSTED
    given.write_text(json.dumps({"directions": [{"id": "m-attn"}]}))

    _, asked_again = await _leg(other, LEG_END + 7200.0, taken_up=True)

    assert _awaits_review(asked_again)
    assert _review_steps(other)[-2:] == [REVIEW_REQUESTED, REVIEW_AWAITED]


async def _one_agent_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split_maps: list[str]
) -> tuple[Stage, Path]:
    """A session of two component agents on a given map that a person approved, stopped in EXPLORE after both
    agents' branches opened, and about to be taken up by a run in which the second agent goes on from its branch
    and the first has nothing to go on from, so it opens anew on its share of the map."""

    warm = Asked(None)
    monkeypatch.setattr(test_skeleton, "Peers", functools.partial(Peers, warm_start=warm))
    stage, given = _reviewed(tmp_path, monkeypatch, split_maps)
    assert _awaits_review((await _leg(stage, LEG_END))[1])
    _decide(stage, approve=True)
    _, first = await _leg(stage, stage.time.now() + 900.0, taken_up=True)  # reads the decision, opens both, hands over
    assert first.stop_reason is SessionStopReason.LEG_TIME_EXHAUSTED and split_maps == [str(given)]
    warm.gives = [WarmStart((None, LEFT), (None, None), ("", "b02"))]
    return stage, given


async def test_a_given_map_edited_after_its_review_is_asked_about_again_before_an_agent_opens_anew_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split_maps: list[str] = []
    stage, given = await _one_agent_goes_on(tmp_path, monkeypatch, split_maps)
    given.write_text(json.dumps({"directions": [{"id": "m-attn"}, {"id": "m-unseen"}]}))

    resumed, again = await _leg(stage, LEG_END + 7200.0, taken_up=True)

    assert _awaits_review(again), "the map is not the one that was approved: a person is asked before it is split"
    assert _review_steps(stage)[-2:] == [REVIEW_REQUESTED, REVIEW_AWAITED]
    assert split_maps == [str(given)], "nothing was split from the edited map"
    assert _agent_branches(resumed) == ["b01", "b02"], "and no agent opened on a share of it"


async def test_a_given_map_left_as_it_was_reviewed_is_split_for_an_agent_opened_anew_with_no_second_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split_maps: list[str] = []
    stage, given = await _one_agent_goes_on(tmp_path, monkeypatch, split_maps)

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0 and split_maps == [str(given), str(given)]
    assert _review_steps(stage).count(REVIEW_REQUESTED) == 1, "the decision stands: it is read, and nothing is asked"
    assert sorted(resumed.sessions.plans.values()) == ["/shares/share-1.json", LEFT]
