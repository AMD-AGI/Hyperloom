# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session given two map rounds, whole, on the specialist runtime: once the agents of its first round have ended it
maps again from the integration head and opens the new shares, inside its one EXPLORE; given one round, the same
session maps once and its roster says nothing of rounds. Each round's map is reviewed for itself, and a session taken
up in its second round goes on with that round."""

from __future__ import annotations

import asyncio
import functools
import json
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import OpShares
from hyperloom.scheduling import agent_lines, lifecycle, review
from hyperloom.scheduling.agent_plans import GENERATED_MAP, round_dir
from hyperloom.scheduling.map_rounds import ROUND_OPENED
from hyperloom.scheduling.resumption import resumable_run
from hyperloom.scheduling.review import REVIEW_APPROVED, REVIEW_REJECTED, REVIEW_REQUESTED
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import ScriptedCompletion
from hyperloom.session.peers import Peers
from hyperloom.specialist.component_agent import SplitFailed
from hyperloom.specialist.model_sessions import SESSION_DIR
from hyperloom.specialist.runtime import SessionFinished
from hyperloom.specialist.warm_start import WarmStart
from hyperloom.tests import test_skeleton
from hyperloom.tests.test_review_stands import _approve_once_pending
from hyperloom.tests.test_session_in_legs import _handed_over, _leg
from hyperloom.tests.test_skeleton import (
    SETTINGS,
    START,
    DossierOutcome,
    DossierStart,
    Stage,
    _decide,
    _decisions,
    _origins,
    _resumed,
    _review_steps,
    _signalling,
    _stage,
    _two_component_agents,
)
from hyperloom.tests.test_warm_take_up import Asked

AGENTS = ("/agents/component", "/agents/component")
#: How long each agent of the first round runs before its run ends of itself, in virtual seconds.
AGENT_RUNS_SECONDS = 120.0


async def _split(
    agents: tuple[str, ...],
    map_file: str,
    work_dir: Path,
    root_shares: OpShares | None = None,
    *_source: str,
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


@pytest.mark.parametrize("approved", [True, False], ids=["first-approved", "first-rejected"])
async def test_the_map_of_a_further_round_waits_for_a_decision_of_its_own_and_leaves_the_first_one_s_map_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, approved: bool
) -> None:
    made: list[Path] = []

    async def generated(_checkout: Path, _shares: object, _source: str, work_dir: Path) -> Path:
        made.append(work_dir / GENERATED_MAP)
        made[-1].parent.mkdir(parents=True, exist_ok=True)
        made[-1].write_text(json.dumps({"directions": [{"id": f"m-{len(made)}"}]}))
        return made[-1]

    stage = _session(tmp_path, monkeypatch, rounds=2)
    stage.settings = replace(stage.settings, review_gate=True, agent_dossier_minutes=0.0)
    # The first batch's branch takes b02 while the first map waits for its review, so its shares are b03 and b04.
    stage.steps["b04"] = stage.steps["b03"]
    monkeypatch.setattr(lifecycle, "generated_map", generated)

    async def decides() -> None:
        await _decide(stage, approved)
        await _approve_once_pending(stage)

    await asyncio.gather(stage.run(), decides())

    first = REVIEW_APPROVED if approved else REVIEW_REJECTED
    assert _review_steps(stage) == [REVIEW_REQUESTED, first, REVIEW_REQUESTED, REVIEW_APPROVED]
    assert [review.directions(path)[0]["id"] for path in made] == ["m-1", "m-2"], "the first round's map is as it was"
    asked = review.load(stage.layout.review)
    assert asked is not None and asked["map"] == str(made[1])
    assert len(_shares(stage)) == (4 if approved else 2), "a rejected map opens no share, and the next round's does"


async def test_a_further_round_with_no_map_to_show_is_asked_about_for_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def none_made(*_given: object) -> Path:
        raise SplitFailed("the root has no shares to generate a map from")

    stage = _session(tmp_path, monkeypatch, rounds=2)
    stage.settings = replace(stage.settings, review_gate=True, agent_dossier_minutes=0.0)
    monkeypatch.setattr(lifecycle, "generated_map", none_made)

    async def decides() -> None:
        await _decide(stage, False)
        await _approve_once_pending(stage)

    await asyncio.gather(stage.run(), decides())

    assert _review_steps(stage) == [REVIEW_REQUESTED, REVIEW_REJECTED, REVIEW_REQUESTED, REVIEW_APPROVED]


async def test_a_further_round_runs_a_dossier_pass_of_its_own_though_the_first_one_s_map_was_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected map was not handed out, so the record of its pass still holds it, for its own round."""
    made: list[DossierOutcome] = []

    async def mapping(_start: DossierStart) -> DossierOutcome:
        dossier = tmp_path / f"dossier-{1 + len(made)}"
        dossier.mkdir()
        map_file = dossier / "directions.json"
        map_file.write_text(json.dumps({"directions": [{"id": f"m-{1 + len(made)}"}]}))
        made.append(DossierOutcome(map_file, dossier, "it set its map"))
        return made[-1]

    stage = _session(tmp_path, monkeypatch, rounds=2)
    stage.settings = replace(stage.settings, review_gate=True)
    stage.dossier_pass = mapping

    async def decides() -> None:
        await _decide(stage, False)
        await _approve_once_pending(stage)

    await asyncio.gather(stage.run(), decides())

    assert len(made) == 2
    assert _review_steps(stage) == [REVIEW_REQUESTED, REVIEW_REJECTED, REVIEW_REQUESTED, REVIEW_APPROVED]
    asked = review.load(stage.layout.review)
    assert asked is not None and asked["map"] == str(made[1].map) and len(_shares(stage)) == 2
    assert stage.sessions.maps is not None and stage.sessions.maps.dossier() == made[1].dossier


async def test_a_session_taken_up_in_its_second_round_goes_on_from_the_branches_of_that_round_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = tmp_path / "directions.json"
    given.write_text(json.dumps({"directions": [{"id": "m-attn"}, {"id": "m-gemm"}]}))
    dossier = str(tmp_path / "given-dossier")
    left = ("/warm/b05/left.json", "/warm/b06/left.json")
    warm = Asked(WarmStart(left, (None, None), ("b05", "b06")))
    monkeypatch.setattr(test_skeleton, "Peers", functools.partial(Peers, warm_start=warm))
    stage = _session(tmp_path, monkeypatch, rounds=2)
    stage.settings = replace(stage.settings, agent_directions=str(given), agent_dossier=dossier)
    stage.steps = {"b01": stage.steps["b02"], "b02": stage.steps["b02"], "b05": _signalling(stage)["b01"]}
    given_to_agents: list[str] = []

    def noting(stage: Stage) -> None:
        made = stage.factory
        stage.factory = lambda setup: (given_to_agents.append(setup.agent_dossier), made(setup))[1]  # type: ignore[method-assign,func-returns-value]

    noting(stage)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL

    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.judge = ScriptedCompletion([])
    noting(resumed)
    outcome = await resumed.resume(persisted.ended)

    assert (outcome.stop_reason, outcome.error) == (SessionStopReason.TIME_EXHAUSTED, "")
    assert given_to_agents == [dossier, ""], "the user's dossier goes with the first round's map"
    [(lines, out)] = warm.calls
    assert lines == [[stage.layout.branch_dir(branch) / SESSION_DIR] for branch in ("b05", "b06")]
    assert out == round_dir(stage.layout.agent_plans, 1) / agent_lines.WARM_DIR
    assert not resumed.sessions.mapping and set(left) <= set(resumed.sessions.plans.values())


async def test_a_session_whose_first_round_is_done_as_it_is_taken_up_opens_the_second_and_not_the_first_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warm = Asked(WarmStart((None, None), (None, None), ("b02", "b03")))
    monkeypatch.setattr(test_skeleton, "Peers", functools.partial(Peers, warm_start=warm))
    stage = _session(tmp_path, monkeypatch, rounds=2)
    # The first leg has no time for a pass of twenty minutes once the first round has ended.
    stage.settings = replace(stage.settings, agent_dossier_minutes=20.0, max_hours=2.0)
    assert _handed_over((await _leg(stage, START + 1000.0))[1])
    assert len(_shares(stage)) == 2 and not [row for row in _decisions(stage) if row["reason"] == ROUND_OPENED]

    resumed, finished = await _leg(stage, None, taken_up=True)

    assert finished.exit_code == 0
    [opened] = [row for row in _decisions(stage) if row["reason"] == ROUND_OPENED]
    assert list(resumed.sessions.mapping) == [opened["branch"]], "the second round's mapping branch and no other"


async def test_a_session_taken_up_in_its_second_round_maps_for_that_round_and_not_from_the_map_it_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = tmp_path / "directions.json"
    given.write_text(json.dumps({"directions": [{"id": "m-attn"}, {"id": "m-gemm"}]}))
    stage = _session(tmp_path, monkeypatch, rounds=2)
    stage.settings = replace(stage.settings, agent_directions=str(given))
    stage.steps = {"b01": stage.steps["b02"], "b02": stage.steps["b02"], "b05": _signalling(stage)["b01"]}
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    assert list(stage.sessions.mapping) == ["b04"], "the first round opened on the map given, the second maps"

    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.judge = ScriptedCompletion([])
    outcome = await resumed.resume(persisted.ended)

    assert (outcome.stop_reason, outcome.error) == (SessionStopReason.TIME_EXHAUSTED, "")
    assert list(resumed.sessions.mapping.values()) == [AGENTS]
    assert len([row for row in _decisions(stage) if row["reason"] == ROUND_OPENED]) == 1, "and no third round"
    assert json.loads(stage.layout.roster.read_text())["map_rounds"] == {"held": 0, "opened": 1}
