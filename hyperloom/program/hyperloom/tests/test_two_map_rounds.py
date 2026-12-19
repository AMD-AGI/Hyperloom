# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session given two map rounds, whole, on the specialist runtime: once the agents of its first round have ended it
maps again from the integration head and opens the new shares, inside its one EXPLORE; given one round, the same
session maps once and its roster says nothing of rounds."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import OpShares
from hyperloom.scheduling import lifecycle
from hyperloom.scheduling.map_rounds import ROUND_OPENED
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import ScriptedCompletion
from hyperloom.specialist.runtime import SessionFinished
from hyperloom.tests.test_skeleton import SETTINGS, Stage, _decisions, _origins, _stage, _two_component_agents

AGENTS = ("/agents/component", "/agents/component")
#: How long each agent of the first round runs before its run ends of itself, in virtual seconds.
AGENT_RUNS_SECONDS = 120.0


async def _split(
    agents: tuple[str, ...], map_file: str, work_dir: Path, root_shares: OpShares | None = None, *_source: str
) -> tuple[str, ...]:
    return ("/shares/share-1.json", "/shares/share-2.json")


def _session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rounds: int) -> Stage:
    """A session of two component agents given ``rounds`` map rounds, whose first mapping branch is ``b01`` and whose
    first shares, ``b02`` and ``b03``, each end their run two minutes after they start. A dossier pass has a minute,
    so a further round fits the half hour the session has."""

    monkeypatch.setattr(lifecycle, "agent_plans", _split)
    monkeypatch.setattr(lifecycle, "component_agents", _two_component_agents)
    stage = _stage(tmp_path)
    stage.settings = replace(SETTINGS, agents=AGENTS, map_rounds=rounds, agent_dossier_minutes=1.0)
    stage.judge = ScriptedCompletion([])

    async def ends(branch: str) -> None:
        await stage.time.sleep(AGENT_RUNS_SECONDS)
        raise SessionFinished(f"the agent of {branch} ended its run")

    stage.steps = {"b02": ends, "b03": ends}
    return stage


def _shares(stage: Stage) -> list[str]:
    return sorted(branch for branch, origin in _origins(stage).items() if origin == "share")


async def test_a_session_given_two_map_rounds_maps_again_once_the_agents_of_its_first_round_have_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _session(tmp_path, monkeypatch, rounds=2)

    outcome = await stage.run()

    assert outcome.stop_reason is SessionStopReason.TIME_EXHAUSTED
    first, second = sorted(stage.sessions.mapping)
    assert first == "b01" and stage.sessions.mapping[second] == AGENTS
    shares = _shares(stage)
    assert shares[:2] == ["b02", "b03"] and len(shares) == 4, "two shares a round"
    later = shares[2:]
    assert second < later[0], "the second round's shares open after its mapping branch"
    head = await stage.repo.head(INTEGRATION_BRANCH)
    assert {stage.sessions.started[branch] for branch in (second, *later)} == {head}
    opened = [row for row in _decisions(stage) if row["reason"] == ROUND_OPENED]
    assert [(row["branch"], row["detail"]["round"], row["detail"]["of"]) for row in opened] == [(second, 2, 2)]
    assert json.loads(stage.layout.roster.read_text())["map_rounds"] == {"held": 0, "opened": 1}


async def test_the_same_session_given_one_map_round_maps_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _session(tmp_path, monkeypatch, rounds=1)

    outcome = await stage.run()

    assert outcome.stop_reason is SessionStopReason.TIME_EXHAUSTED
    assert sorted(stage.sessions.mapping) == ["b01"] and _shares(stage) == ["b02", "b03"]
    assert not [row for row in _decisions(stage) if row["reason"] == ROUND_OPENED]
    assert "map_rounds" not in json.loads(stage.layout.roster.read_text())
