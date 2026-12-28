# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session taken up again asks its peers what its component agents go on with, naming for each agent the
branches its work went through, and opens each agent by the answer: on the plan it is given, with no branch when
its work is done, or as at the session's start when it has nothing to go on from. With no answer at all, every
agent opens as at the session's start."""

from __future__ import annotations

import asyncio
import functools
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.contracts.blackboard import Role
from hyperloom.scheduling import agent_lines, lifecycle, review
from hyperloom.scheduling.phases import WARM_START
from hyperloom.scheduling.review import REVIEW_APPROVED, REVIEW_AWAITED, REVIEW_REQUESTED
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import ScriptedCompletion
from hyperloom.session.peers import Peers
from hyperloom.specialist.model_sessions import SESSION_DIR
from hyperloom.specialist.warm_start import WarmStart
from hyperloom.tests import test_skeleton
from hyperloom.tests.test_session_as_a_flow import FailingRegressionSet
from hyperloom.tests.test_session_in_legs import _handed_over, _leg
from hyperloom.tests.test_skeleton import (
    SETTINGS,
    START,
    Stage,
    _decide,
    _decisions,
    _origins,
    _resumed,
    _review_steps,
    _shares,
    _stage,
    _two_component_agents,
    _two_component_agents_reviewed,
)

AGENTS = ("/agents/component", "/agents/component")
GIVEN_MAP = "/maps/d.json"
FIRST_PLANS = ("/shares/share-1.json", "/shares/share-2.json")
LEFT = "/warm/b01/left.json"
#: How long a leg that takes the session up has, in these tests: it ends inside EXPLORE.
LEG_SECONDS = 300.0
#: When the first leg is over: inside EXPLORE too.
FIRST_LEG_END = START + 700.0


class Asked:
    """A stand-in for the peers' warm start: it keeps what the session asked with, and answers with ``gives`` in
    turn (the last one again once they are used up)."""

    def __init__(self, *gives: WarmStart | None) -> None:
        self.gives = list(gives)
        self.calls: list[tuple[list[list[Path]], Path]] = []

    async def __call__(self, lines: Sequence[Sequence[Path]], out: Path) -> WarmStart | None:
        self.calls.append(([list(line) for line in lines], out))
        return self.gives.pop(0) if len(self.gives) > 1 else self.gives[0]


def _two_agents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warm: Asked, split_maps: list[str]) -> Stage:
    """A session of two component agents given a map, with no review, whose peers answer a warm start with
    ``warm``; ``split_maps`` gets each map the session splits among the agents."""

    async def split(agents: tuple[str, ...], map_file: str, work_dir: Path, *_more: object) -> tuple[str, ...]:
        split_maps.append(map_file)
        return FIRST_PLANS

    monkeypatch.setattr(lifecycle, "agent_plans", split)
    monkeypatch.setattr(lifecycle, "component_agents", _two_component_agents)
    monkeypatch.setattr(test_skeleton, "Peers", functools.partial(Peers, warm_start=warm))
    stage = _stage(tmp_path)
    stage.settings = replace(SETTINGS, agents=AGENTS, agent_directions=GIVEN_MAP, review_gate=False)
    stage.judge = ScriptedCompletion([])
    return stage


async def _written_shares(agents: tuple[str, ...], _map_file: str, work_dir: Path, *_more: object) -> tuple[str, ...]:
    """A split that writes a plan for each agent."""

    written = [work_dir / "shares" / f"share-{place + 1}.json" for place in range(len(agents))]
    for share in written:
        share.parent.mkdir(parents=True, exist_ok=True)
        share.write_text("{}", encoding="utf-8")
    return tuple(str(share) for share in written)


def _next_leg_end(stage: Stage) -> float:
    """When the leg that takes the session of ``stage`` up is over: :data:`LEG_SECONDS` after it starts, on the
    clock a run that takes it up has."""

    return _resumed(stage, stage.settings).time.now() + LEG_SECONDS


def _agent_branches(stage: Stage) -> list[str]:
    return sorted(branch for branch, origin in _origins(stage).items() if origin == "agent")


def _workspace(stage: Stage, branch: str) -> Path:
    return stage.layout.branch_dir(branch) / SESSION_DIR


def _warm_rows(stage: Stage) -> list[dict[str, object]]:
    return [row["detail"] for row in _decisions(stage) if row["reason"] == WARM_START]  # type: ignore[misc]


async def test_a_session_taken_up_opens_each_component_agent_by_what_its_line_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first agent goes on with what b01 left open; the second's work is done, so it gets no branch.
    gives = WarmStart((LEFT, None), (None, None), ("b01", "b02"))
    warm, split_maps = Asked(gives), []
    stage = _two_agents(tmp_path, monkeypatch, warm, split_maps)

    assert _handed_over((await _leg(stage, FIRST_LEG_END))[1])

    assert warm.calls == [], "a session's first run asks for nothing"
    assert stage.sessions.plans == dict(zip(("b01", "b02"), FIRST_PLANS, strict=True))

    resumed, again = await _leg(stage, _next_leg_end(stage), taken_up=True)

    assert _handed_over(again)
    [(lines, out)] = warm.calls
    assert lines == [[_workspace(stage, "b01")], [_workspace(stage, "b02")]], "each agent's line: its branch"
    assert out == stage.layout.agent_plans / agent_lines.WARM_DIR
    assert split_maps == [GIVEN_MAP], "the map is not split again"
    [opened] = [branch for branch in _agent_branches(resumed) if branch not in ("b01", "b02")]
    assert resumed.sessions.plans[opened] == LEFT, "the plan is handed on as it was given"
    assert _warm_rows(stage) == [{"branches": ["b01", "b02"], "plans": [LEFT, None], "opened_as_at_the_start": []}]

    # The next take-up names the new branch first in the first agent's line; the second agent's line is as it was.
    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0
    lines, _out = warm.calls[1]
    assert lines == [[_workspace(stage, opened), _workspace(stage, "b01")], [_workspace(stage, "b02")]]


async def test_an_agent_with_nothing_to_go_on_from_opens_as_at_the_session_s_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first agent's line holds nothing to go on from (no plan, no branch named); the second maps again ("").
    gives = WarmStart((None, ""), (None, None), ("", "b02"))
    warm, split_maps = Asked(gives), []
    stage = _two_agents(tmp_path, monkeypatch, warm, split_maps)
    assert _handed_over((await _leg(stage, FIRST_LEG_END))[1])

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0
    assert split_maps == [GIVEN_MAP, GIVEN_MAP], "the first split is made again for the agent that starts anew"
    opened = [branch for branch in _agent_branches(resumed) if branch not in ("b01", "b02")]
    assert [resumed.sessions.plans[branch] for branch in opened] == [FIRST_PLANS[0], ""]
    assert _warm_rows(stage) == [{"branches": ["", "b02"], "plans": [None, ""], "opened_as_at_the_start": [0]}]


async def test_when_every_agent_s_work_is_done_no_agent_branch_opens_and_nothing_is_mapped_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm, split_maps = Asked(WarmStart((None, None), (None, None), ("b01", "b02"))), []
    stage = _two_agents(tmp_path, monkeypatch, warm, split_maps)
    assert _handed_over((await _leg(stage, FIRST_LEG_END))[1])

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0 and split_maps == [GIVEN_MAP]
    assert _agent_branches(resumed) == ["b01", "b02"], "no agent's branch was opened by the run that took it up"


async def test_with_no_answer_every_agent_opens_as_at_the_session_s_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm, split_maps = Asked(None), []
    stage = _two_agents(tmp_path, monkeypatch, warm, split_maps)
    assert _handed_over((await _leg(stage, FIRST_LEG_END))[1])

    resumed, again = await _leg(stage, _next_leg_end(stage), taken_up=True)

    assert _handed_over(again) and len(warm.calls) == 1
    assert split_maps == [GIVEN_MAP, GIVEN_MAP], "the given map is split again, whole"
    opened = [branch for branch in _agent_branches(resumed) if branch not in ("b01", "b02")]
    assert [resumed.sessions.plans[branch] for branch in opened] == list(FIRST_PLANS)
    assert _warm_rows(stage) == []

    # The branches opened anew are recorded too: the next take-up names them first in each agent's line.
    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0
    lines, _out = warm.calls[1]
    first, second = (
        [_workspace(stage, branch) for branch in line] for line in ((opened[0], "b01"), (opened[1], "b02"))
    )
    assert lines == [first, second]


async def test_a_session_with_no_component_agent_asks_for_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm = Asked(WarmStart((LEFT,), (None,), ("b01",)))
    monkeypatch.setattr(test_skeleton, "Peers", functools.partial(Peers, warm_start=warm))
    stage = _stage(tmp_path)
    assert _handed_over((await _leg(stage, FIRST_LEG_END))[1])

    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0 and warm.calls == []
    assert not (stage.layout.agent_plans / agent_lines.WARM_DIR / agent_lines.OPENINGS).exists()


async def test_the_shares_of_a_mapping_branch_are_their_agents_lines_and_the_mapping_branch_is_nobody_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two component agents and no map given: a mapping branch makes the map, and each agent's branch is a share.
    warm = Asked(WarmStart((None, None), (None, None), ("b02", "b03")))
    monkeypatch.setattr(test_skeleton, "Peers", functools.partial(Peers, warm_start=warm))
    stage, _map, _dossier = _two_component_agents_reviewed(tmp_path, monkeypatch, [])
    stage.settings = replace(stage.settings, review_gate=False)
    assert _handed_over((await _leg(stage, FIRST_LEG_END))[1])
    shares = sorted(_shares(stage))
    assert len(shares) == len(AGENTS), "a share for each component agent opened in the first leg"

    await _leg(stage, None, taken_up=True)

    [(lines, _out)] = warm.calls
    assert sorted(lines) == sorted([_workspace(stage, share)] for share in shares)
    mapping = [branch for branch in _agent_branches(stage) if branch not in shares]
    assert mapping and not [line for line in lines if _workspace(stage, mapping[0]) in line]


async def test_an_agent_whose_share_never_started_opens_on_the_share_the_split_wrote_for_its_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A mapping branch made the map and its split wrote a plan for each agent. The second agent's share went on
    # and left directions open; the first agent's left nothing to go on from.
    warm = Asked(None)
    monkeypatch.setattr(test_skeleton, "Peers", functools.partial(Peers, warm_start=warm))
    stage, _map, _dossier = _two_component_agents_reviewed(tmp_path, monkeypatch, [])

    monkeypatch.setattr(lifecycle, "agent_plans", _written_shares)
    stage.settings = replace(stage.settings, review_gate=False)
    assert _handed_over((await _leg(stage, FIRST_LEG_END))[1])
    shares = _shares(stage)
    first, second = sorted(shares, key=lambda branch: shares[branch])  # each place's share branch, by its plan
    before = _agent_branches(stage)
    warm.gives = [WarmStart((None, LEFT), (None, None), ("", second))]

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0
    opened = [branch for branch in _agent_branches(resumed) if branch not in before]
    assert [resumed.sessions.plans[branch] for branch in opened] == [shares[first], LEFT], (
        "the first agent opens on its own share of the reviewed map, and maps nothing again"
    )
    assert _origins(resumed) == {**_origins(stage)}, "the roster is the session's, read from its directory"
    assert len(_agent_branches(resumed)) == len(before) + len(AGENTS), "no mapping branch opened again"
    assert _warm_rows(stage) == [{"branches": ["", second], "plans": [None, LEFT], "opened_as_at_the_start": [0]}]


async def test_shares_that_were_handed_out_and_left_nothing_are_opened_again_with_no_second_pass_or_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A person approved the map of a mapping branch, its shares opened, and no agent got as far as its checkout.
    warm = Asked(None)
    monkeypatch.setattr(test_skeleton, "Peers", functools.partial(Peers, warm_start=warm))
    stage, _map, _dossier = _two_component_agents_reviewed(tmp_path, monkeypatch, [])
    monkeypatch.setattr(lifecycle, "agent_plans", _written_shares)
    (_, first), _ = await asyncio.gather(_leg(stage, FIRST_LEG_END), _decide(stage, True))
    assert _handed_over(first)
    shares, before, reviews = _shares(stage), _agent_branches(stage), _review_steps(stage)
    assert len(shares) == len(AGENTS)

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0 and len(warm.calls) == 1
    assert resumed.sessions.mapping == {}, "no mapping branch opened, so no dossier pass ran"
    assert _review_steps(stage) == reviews, "and nobody was asked again"
    opened = [branch for branch in _agent_branches(resumed) if branch not in before]
    assert sorted(resumed.sessions.plans[branch] for branch in opened) == sorted(shares.values())
    assert _warm_rows(stage) == [{"branches": ["", ""], "plans": [None, None], "opened_as_at_the_start": [0, 1]}]


async def test_a_second_round_that_was_cut_goes_on_from_its_own_branches_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm, split_maps = Asked(WarmStart((LEFT, None), (None, None), ("b01", "b02"))), []
    stage = _two_agents(tmp_path, monkeypatch, warm, split_maps)
    stage.regression = FailingRegressionSet()
    _, first = await _leg(stage, None)
    assert first.final is not None and first.final.chosen is None, "the first round is over, with nothing chosen"

    _, cut = await _leg(stage, _next_leg_end(stage), taken_up=True, extend_hours=1.0)

    assert _handed_over(cut) and warm.calls == [], "a new round opens its agents as at the session's start"
    assert split_maps == [GIVEN_MAP, GIVEN_MAP]
    second = [branch for branch in _agent_branches(stage) if branch not in ("b01", "b02")]
    assert len(second) == len(AGENTS)

    _, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0 and split_maps == [GIVEN_MAP, GIVEN_MAP]
    [(lines, _out)] = warm.calls
    assert lines == [[_workspace(stage, branch)] for branch in second], "no branch of the first round is in a line"


@pytest.mark.parametrize("edited", ["map", "dossier", ""], ids=["map edited", "dossier edited", "as reviewed"])
async def test_a_given_map_or_dossier_edited_since_its_review_is_asked_about_before_an_agent_is_opened_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: str
) -> None:
    # Only the first agent has a plan to go on from when the session is taken up.
    left = tmp_path / "left.json"
    left.write_text(json.dumps({"directions": [{"id": "m-attn"}]}))
    warm, split_maps = Asked(WarmStart((str(left), None), (None, None), ("b01", ""))), []
    stage, given = _two_agents(tmp_path, monkeypatch, warm, split_maps), tmp_path / "maps" / "d.json"
    given.parent.mkdir()
    given.write_text(json.dumps({"directions": [{"id": "m-attn"}, {"id": "m-gemm"}]}), encoding="utf-8")
    dossier = tmp_path / "dossier"
    dossier.mkdir()
    (dossier / "index.md").write_text("as reviewed", encoding="utf-8")
    stage.settings = replace(stage.settings, agent_directions=str(given), agent_dossier=str(dossier), review_gate=True)

    async def split(agents: tuple[str, ...], path: str, work: Path) -> tuple[str, ...]:
        split_maps.append(path)
        plans = await _written_shares(agents, path, work)
        for plan, direction in zip(plans, review.directions(Path(path)), strict=True):
            Path(plan).write_text(json.dumps({"directions": [direction]}))
        return plans

    monkeypatch.setattr(lifecycle, "agent_plans", split)

    def approve() -> None:
        assert review.decide(stage.layout.review, True, "reviewer", "read it", stage.time.now()) == []

    assert (await _leg(stage, FIRST_LEG_END))[1].stop_reason is SessionStopReason.REVIEW_AWAITED
    approve()
    assert _handed_over((await _leg(stage, _next_leg_end(stage), taken_up=True))[1])
    assert _agent_branches(stage) == ["b01", "b02"] and warm.calls == []
    reviews = [REVIEW_REQUESTED, REVIEW_AWAITED, REVIEW_APPROVED]
    assert _review_steps(stage) == reviews and split_maps == [str(given)]

    if edited:
        if edited == "map":
            given.write_text(json.dumps({"directions": [{"id": "m-moe"}, {"id": "m-attn"}]}), encoding="utf-8")
        else:
            (dossier / "index.md").write_text("edited", encoding="utf-8")
        _, asked = await _leg(stage, _next_leg_end(stage), taken_up=True)

        assert asked.stop_reason is SessionStopReason.REVIEW_AWAITED
        assert _agent_branches(stage) == ["b01", "b02"], "no agent opens on a map nobody reviewed"
        assert split_maps == [str(given)]
        reviews += [REVIEW_REQUESTED, REVIEW_AWAITED]
        assert _review_steps(stage) == reviews
        approve()

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0
    assert _review_steps(stage) == [*reviews, REVIEW_APPROVED], (
        "the decision that stands is read, and none is asked for"
    )
    opened = [branch for branch in _agent_branches(resumed) if branch not in ("b01", "b02")]
    plans = [resumed.sessions.plans[branch] for branch in opened]
    expected = ["m-moe", "m-attn"] if edited == "map" else ["m-attn", "m-gemm"]
    assert [item["id"] for plan in plans for item in review.directions(Path(plan))] == expected
    assert (str(left) in plans) is (not edited)
    snapshot = await resumed.handle(Role.OBSERVER).snapshot()
    assert {item.id: item.holder for item in snapshot.agent_map} == dict(zip(expected, opened, strict=True))
