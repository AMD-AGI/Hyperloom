# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session given two map rounds, whole, on the specialist runtime: once the agents of its first round have ended it
maps again from the integration head and opens the new shares, inside its one EXPLORE; given one round, the same
session maps once and its roster says nothing of rounds."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import OpShares
from hyperloom.scheduling import lifecycle, review
from hyperloom.scheduling.agent_plans import DOSSIER_KEPT, GENERATED_MAP
from hyperloom.scheduling.map_rounds import ROUND_OPENED
from hyperloom.scheduling.review import REVIEW_APPROVED, REVIEW_REJECTED, REVIEW_REQUESTED
from hyperloom.scheduling.session_types import SessionOutcome
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import ScriptedCompletion
from hyperloom.specialist.runtime import SessionFinished
from hyperloom.tests.test_skeleton import (
    MAPPED,
    SETTINGS,
    DossierOutcome,
    DossierStart,
    Stage,
    _decisions,
    _origins,
    _review_steps,
    _stage,
    _two_component_agents,
)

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


async def _decides(stage: Stage, run: asyncio.Future[SessionOutcome], answers: tuple[bool, ...]) -> int:
    """Decide as a person on each review the session asks for while ``run`` goes on, with ``answers`` in turn, an
    approval for ``True``; how many reviews were decided."""

    decided, seen = 0, None
    while not run.done() and decided < len(answers):
        state = review.load(stage.layout.review)
        asked = None if state is None else (state["map"], state["requested_at_iso"])
        if state is not None and state["status"] == review.PENDING and asked != seen:
            assert review.decide(stage.layout.review, answers[decided], "reviewer", "read it", stage.time.now()) == []
            decided, seen = decided + 1, asked
        await stage.time.sleep(5.0)
    return decided


def _asked_about(stage: Stage) -> list[str]:
    """The map of each review the session asked for, in order."""

    return [str(row["detail"]["map"]) for row in _decisions(stage) if row["reason"] == REVIEW_REQUESTED]


async def test_a_round_whose_map_was_rejected_leaves_the_next_round_a_pass_and_a_review_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _session(tmp_path, monkeypatch, rounds=2)
    stage.settings = replace(stage.settings, review_gate=True)
    made: list[Path] = []

    async def a_pass(_start: DossierStart) -> DossierOutcome:
        home = tmp_path / f"pass-{len(made) + 1}"
        (home / "dossier").mkdir(parents=True)
        made.append(home / "directions.json")
        made[-1].write_text(json.dumps({"directions": [{"id": f"m-{len(made)}"}]}))
        return DossierOutcome(made[-1], home / "dossier", MAPPED)

    stage.dossier_pass = a_pass
    run = asyncio.ensure_future(stage.run())

    decided = await _decides(stage, run, (False, True))

    assert (await run).stop_reason is SessionStopReason.TIME_EXHAUSTED
    assert len(made) == 2, "the second round runs a pass of its own: it reads no other round's record"
    assert not [row for row in _decisions(stage) if row["reason"] == DOSSIER_KEPT]
    assert decided == 2 and _asked_about(stage) == [str(path) for path in made]
    assert _review_steps(stage) == [REVIEW_REQUESTED, REVIEW_REJECTED, REVIEW_REQUESTED, REVIEW_APPROVED]
    assert len(_shares(stage)) == 2, "the second round's shares open on the map a person approved for it"


async def test_each_round_generates_its_map_at_a_place_of_its_own_and_asks_for_its_own_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _session(tmp_path, monkeypatch, rounds=2)
    stage.settings = replace(stage.settings, review_gate=True, agent_dossier_minutes=0.0)
    written: list[Path] = []

    async def generate(_checkout: Path, _shares: OpShares | None, _source: str, work_dir: Path) -> Path:
        work_dir.mkdir(parents=True, exist_ok=True)
        written.append(work_dir / GENERATED_MAP)
        written[-1].write_text(json.dumps({"directions": [{"id": "m-attn"}, {"id": "m-gemm"}]}))
        return written[-1]

    monkeypatch.setattr(lifecycle, "generated_map", generate)
    run = asyncio.ensure_future(stage.run())

    decided = await _decides(stage, run, (False, True))

    assert (await run).stop_reason is SessionStopReason.TIME_EXHAUSTED
    assert len(set(written)) == 2, "one round's map is not written over another's"
    assert decided == 2 and _asked_about(stage) == [str(path) for path in dict.fromkeys(written)]
    assert _review_steps(stage) == [REVIEW_REQUESTED, REVIEW_REJECTED, REVIEW_REQUESTED, REVIEW_APPROVED]
    assert len(_shares(stage)) == 2
