# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a session hands EXPLORE of its map rounds (``RunSettings.map_rounds``): nothing for a session of one round,
and for one given more, the component agents a further round maps for and the times such a round takes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.scheduling.map_rounds import MapRounds
from hyperloom.scheduling.phases import AGENT_START_SECONDS
from hyperloom.tests.test_skeleton import SETTINGS, _stage

AGENTS = ("/agents/first", "/agents/second", "/agents/third")


async def test_a_session_of_one_map_round_hands_explore_the_default_and_asks_for_no_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _stage(tmp_path)
    stage.settings = replace(SETTINGS, agents=AGENTS)
    session = stage._session()
    asked: list[bool] = []

    async def component_agents() -> dict[int, Path]:
        asked.append(True)
        return {}

    monkeypatch.setattr(session, "_component_agents", component_agents)

    assert await session._map_rounds() == MapRounds()
    assert not asked, "one round is every session that is not given more: its agents' sources are not read for this"


async def test_a_session_given_more_rounds_hands_explore_its_component_agents_and_what_a_round_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _stage(tmp_path)
    stage.settings = replace(
        SETTINGS, agents=AGENTS, map_rounds=3, agent_dossier_minutes=20.0, agent_share_minutes=45.0
    )
    session = stage._session()

    async def component_agents() -> dict[int, Path]:
        return {2: tmp_path / "third", 0: tmp_path / "first"}  # the second is no component agent

    monkeypatch.setattr(session, "_component_agents", component_agents)

    # A share's least is the option's 45 minutes and its agent's start-up before them; none when the option is 0.
    least = 2700.0 + AGENT_START_SECONDS
    assert await session._map_rounds() == MapRounds(3, ("/agents/first", "/agents/third"), 1200.0, least)
    session._settings = replace(session._settings, agent_share_minutes=0.0)
    assert (await session._map_rounds()).share_seconds == 0.0
