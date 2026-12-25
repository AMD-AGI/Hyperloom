# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A component agent's own branch is held to ``--agent-share-minutes`` at EXPLORE's start, as a mapping branch's
shares are: with less time than that before its cutoff the agent would end before its first iteration, so no
branch opens for it in that run of EXPLORE, one decision says why, and the next run that takes the session up
asks again."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.scheduling import agent_lines, lifecycle
from hyperloom.scheduling.phases import AGENT_START_SECONDS, AGENTS_TOO_LATE, SHARE_OPTION
from hyperloom.scheduling.tests.peer_fakes import ScriptedCompletion
from hyperloom.specialist.warm_start import WarmStart
from hyperloom.tests.test_session_in_legs import _handed_over, _leg
from hyperloom.tests.test_skeleton import (
    SETTINGS,
    Stage,
    _decisions,
    _origins,
    _shares,
    _stage,
    _two_component_agents,
    _two_component_agents_reviewed,
)
from hyperloom.tests.test_warm_take_up import (
    AGENTS,
    FIRST_LEG_END,
    FIRST_PLANS,
    LEFT,
    Asked,
    _agent_branches,
    _next_leg_end,
    _two_agents,
    _workspace,
)

#: A floor no session of these tests has the time for, in minutes.
TOO_LONG = 600.0
#: A floor that the first leg and a leg told no time have room for in a session of an hour, and a leg of
#: ``LEG_SECONDS`` has not.
SHORT_FLOOR = 3.0
#: A floor the shares of a session of half an hour are over by less than an agent's start: its EXPLORE has a little more
#: than 19 minutes, less than two of its tests, so an agent may run to its end.
NEAR_FLOOR = 18.0


def _held(stage: Stage) -> list[dict[str, object]]:
    """The detail of each decision that EXPLORE opened no branch for component agents."""

    rows = [row for row in _decisions(stage) if row["reason"] == AGENTS_TOO_LATE]
    assert all((row["kind"], row["branch"]) == ("share", "integration") for row in rows)
    return [row["detail"] for row in rows]  # type: ignore[misc]


def _openings(stage: Stage) -> list[dict[str, object]]:
    record = stage.layout.agent_plans / agent_lines.WARM_DIR / agent_lines.OPENINGS
    rows = [json.loads(line) for line in record.read_text().splitlines()] if record.exists() else []
    return [row for row in rows if "map_digest" not in row]


async def test_component_agents_with_less_time_than_one_iteration_needs_get_no_branch_and_the_judge_has_the_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _two_agents(tmp_path, monkeypatch, Asked(None), [])
    stage.settings = replace(stage.settings, agent_share_minutes=TOO_LONG)

    _, finished = await _leg(stage, None)

    assert finished.exit_code == 0
    assert _agent_branches(stage) == [], "no branch opens for an agent that would end before its first iteration"
    assert "first_batch" in _origins(stage).values(), "the judge's batch has the slots"
    [detail] = _held(stage)
    assert (detail["agents"], detail["floor"], detail["option"]) == ([0, 1], TOO_LONG, SHARE_OPTION)
    assert float(str(detail["minutes"])) < SETTINGS.max_hours * 60 - AGENT_START_SECONDS / 60
    assert _openings(stage) == [], "an agent that got no branch is in no line of the record"


async def test_an_agent_that_is_no_component_agent_opens_as_before_and_the_record_names_it_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def first_alone(agents: tuple[str, ...], work_dir: Path) -> dict[int, Path]:
        return {0: (await _two_component_agents(agents, work_dir))[0]}

    stage = _two_agents(tmp_path, monkeypatch, Asked(None), [])
    monkeypatch.setattr(lifecycle, "component_agents", first_alone)
    stage.settings = replace(stage.settings, agent_share_minutes=TOO_LONG)

    _, finished = await _leg(stage, None)

    assert finished.exit_code == 0
    [opened] = _agent_branches(stage)
    assert stage.sessions.plans[opened] == FIRST_PLANS[1], "the second agent opens on its own share"
    assert [detail["agents"] for detail in _held(stage)] == [[0]]
    assert _openings(stage) == [{"before": 0, "agents": [1]}], "so the held agent's line stays empty"


async def test_a_mapping_branch_whose_shares_would_have_too_little_time_is_not_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passes: list[object] = []
    lookups = 0

    async def identify(agents: tuple[str, ...], work_dir: Path) -> dict[int, Path]:
        nonlocal lookups
        lookups += 1
        if lookups > 1:
            raise OSError("source temporarily unavailable")
        return await _two_component_agents(agents, work_dir)

    async def mapping(start: object) -> None:
        passes.append(start)

    monkeypatch.setattr(lifecycle, "component_agents", identify)
    stage = _stage(tmp_path)
    stage.settings = replace(SETTINGS, agents=AGENTS, review_gate=False, agent_share_minutes=TOO_LONG)
    stage.dossier_pass, stage.judge = mapping, ScriptedCompletion([])

    _, finished = await _leg(stage, None)

    assert finished.exit_code == 0
    assert _agent_branches(stage) == [] and passes == [], "no mapping branch, so no dossier pass on a card"
    assert [detail["agents"] for detail in _held(stage)] == [[0, 1]]
    assert lookups == 1


async def test_a_take_up_with_too_little_time_uses_no_warm_plan_and_the_next_one_asks_with_the_same_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm = Asked(WarmStart((LEFT, None), (None, None), ("b01", "b02")))
    stage = _two_agents(tmp_path, monkeypatch, warm, [])
    stage.settings = replace(stage.settings, max_hours=1.0, agent_share_minutes=SHORT_FLOOR)
    assert _handed_over((await _leg(stage, FIRST_LEG_END))[1])
    first = _openings(stage)
    assert first == [{"before": 0, "agents": [0, 1]}] and _held(stage) == [], "the first leg has the time"

    resumed, again = await _leg(stage, _next_leg_end(stage), taken_up=True)

    assert _handed_over(again)
    assert _agent_branches(resumed) == ["b01", "b02"], "the short leg opens no agent's branch"
    assert [detail["agents"] for detail in _held(stage)] == [[0]], "the one agent the warm start would have opened"
    assert _openings(stage) == first, "and records none"

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0
    lines = [[_workspace(stage, "b01")], [_workspace(stage, "b02")]]
    assert [asked for asked, _out in warm.calls] == [lines, lines], "the same lines, asked again"
    [opened] = [branch for branch in _agent_branches(resumed) if branch not in ("b01", "b02")]
    assert resumed.sessions.plans[opened] == LEFT


async def test_the_shares_of_a_mapping_branch_open_until_the_floor_with_no_time_taken_off_for_a_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, _map, _dossier = _two_component_agents_reviewed(tmp_path, monkeypatch, [])
    stage.settings = replace(stage.settings, review_gate=False, agent_share_minutes=NEAR_FLOOR)

    _, finished = await _leg(stage, None)

    assert finished.exit_code == 0
    assert _held(stage) == [] and len(_shares(stage)) == len(AGENTS)
