# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session taken up again does not ask again for the review of a map that a person decided, until the map
changes."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from pathlib import Path

import pytest

from hyperloom.scheduling import review
from hyperloom.scheduling.resumption import PersistedRun, resumable_run
from hyperloom.scheduling.review import REVIEW_APPROVED, REVIEW_PAGE, REVIEW_REJECTED, REVIEW_REQUESTED
from hyperloom.scheduling.stops import COMPLETED_REASONS, SessionStopReason
from hyperloom.tests.test_sign_of_life import _kill, _reviewing_a_given_map
from hyperloom.tests.test_skeleton import (
    MAPPED,
    DossierOutcome,
    DossierStart,
    Stage,
    _decide,
    _decisions,
    _resumed,
    _review_steps,
    _signalling,
    _two_component_agents_reviewed,
)


async def _stopped_after_its_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Stage, PersistedRun]:
    """A session whose given map was approved, stopped by a signal in EXPLORE, and what a resume reads of it."""

    stage = _reviewing_a_given_map(tmp_path, monkeypatch)
    stage.steps = _signalling(stage)
    outcome, _decided = await asyncio.gather(stage.run(), _decide(stage, True))
    assert outcome.stop_reason is SessionStopReason.SIGNAL
    assert _review_steps(stage) == [REVIEW_REQUESTED, REVIEW_APPROVED]
    return stage, await asyncio.to_thread(resumable_run, stage.layout.root)


async def _killed_while_it_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Stage, PersistedRun]:
    """A session killed while it waits for the review of its given map, and what a resume reads of it."""

    stage = _reviewing_a_given_map(tmp_path, monkeypatch)
    running = asyncio.ensure_future(stage.run())
    while review.load(stage.layout.review) is None:
        await stage.time.sleep(5.0)
    await _kill(stage, running)
    assert _review_steps(stage) == [REVIEW_REQUESTED]
    return stage, await asyncio.to_thread(resumable_run, stage.layout.root)


async def _approve_once_pending(stage: Stage) -> None:
    for _ in range(2000):
        if (review.load(stage.layout.review) or {}).get("status") == review.PENDING:
            break
        await stage.time.sleep(5.0)
    else:
        raise AssertionError("the session never asked for the review again")
    assert review.decide(stage.layout.review, True, "reviewer", "read it again", stage.time.now()) == []


async def test_a_resume_takes_the_decision_of_an_earlier_run_and_does_not_pause_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, persisted = await _stopped_after_its_review(tmp_path, monkeypatch)
    decided = review.load(stage.layout.review)

    resumed = _resumed(stage, persisted.settings)
    outcome = await resumed.resume(persisted.ended)

    assert outcome.stop_reason in COMPLETED_REASONS and outcome.exit_code == 0
    assert _review_steps(resumed) == [REVIEW_REQUESTED, REVIEW_APPROVED, REVIEW_APPROVED], "asked for once"
    assert review.load(stage.layout.review) == decided
    approved = [row for row in _decisions(resumed) if row["reason"] == REVIEW_APPROVED][-1]
    assert approved["detail"]["paused_seconds"] == 0.0


async def test_a_resume_asks_again_for_the_review_of_a_map_edited_since_the_decision_was_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, persisted = await _stopped_after_its_review(tmp_path, monkeypatch)
    Path(persisted.settings.agent_directions).write_text(json.dumps({"directions": [{"id": "m-attn"}]}))

    resumed = _resumed(stage, persisted.settings)
    outcome, _ = await asyncio.gather(resumed.resume(persisted.ended), _approve_once_pending(resumed))

    assert outcome.stop_reason in COMPLETED_REASONS and outcome.exit_code == 0
    assert _review_steps(resumed) == [REVIEW_REQUESTED, REVIEW_APPROVED, REVIEW_REQUESTED, REVIEW_APPROVED]


async def test_a_rejection_stands_too_and_ends_the_resumed_session_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _reviewing_a_given_map(tmp_path, monkeypatch)
    rejected, _decided = await asyncio.gather(stage.run(), _decide(stage, False))
    assert rejected.stop_reason is SessionStopReason.REVIEW_REJECTED
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)

    resumed = _resumed(stage, persisted.settings)
    outcome = await resumed.resume(persisted.ended)

    assert (outcome.stop_reason, outcome.exit_code) == (SessionStopReason.REVIEW_REJECTED, 0)
    assert _review_steps(resumed) == [REVIEW_REQUESTED, REVIEW_REJECTED, REVIEW_REJECTED], "asked for once"


@pytest.mark.parametrize("approve", [True, False])
async def test_a_map_edited_after_a_decision_given_while_the_session_was_down_is_asked_about_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, approve: bool
) -> None:
    stage, persisted = await _killed_while_it_waits(tmp_path, monkeypatch)
    assert review.decide(stage.layout.review, approve, "reviewer", "", stage.time.now()) == []
    Path(persisted.settings.agent_directions).write_text(json.dumps({"directions": [{"id": "m-attn"}]}))

    resumed = _resumed(stage, persisted.settings)
    outcome, _ = await asyncio.gather(resumed.resume(persisted.ended), _approve_once_pending(resumed))

    assert outcome.stop_reason in COMPLETED_REASONS and outcome.exit_code == 0
    assert _review_steps(resumed) == [REVIEW_REQUESTED, REVIEW_REQUESTED, REVIEW_APPROVED]


async def test_a_map_replaced_under_a_pending_review_is_asked_about_with_a_page_that_lists_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, persisted = await _killed_while_it_waits(tmp_path, monkeypatch)
    assert "`m-gemm`" in (stage.layout.review / REVIEW_PAGE).read_text()
    Path(persisted.settings.agent_directions).write_text(json.dumps({"directions": [{"id": "m-new"}]}))

    resumed = _resumed(stage, persisted.settings)
    outcome, _ = await asyncio.gather(resumed.resume(persisted.ended), _decide(resumed, True, after=60.0))

    assert outcome.stop_reason in COMPLETED_REASONS and outcome.exit_code == 0
    assert _review_steps(resumed) == [REVIEW_REQUESTED, REVIEW_REQUESTED, REVIEW_APPROVED]
    page = (stage.layout.review / REVIEW_PAGE).read_text()
    assert "`m-new`" in page and "`m-gemm`" not in page


async def test_a_mapping_branch_that_maps_again_asks_for_a_review_of_its_new_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, map_file, dossier = _two_component_agents_reviewed(tmp_path, monkeypatch, [])

    async def approved_then_stopped() -> None:
        await _decide(stage, True)
        await stage.time.sleep(60.0)
        os.kill(os.getpid(), signal.SIGTERM)

    stopped, _ = await asyncio.gather(stage.run(), approved_then_stopped())
    assert stopped.stop_reason is SessionStopReason.SIGNAL
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)

    resumed = _resumed(stage, persisted.settings)

    async def maps_again(start: DossierStart) -> DossierOutcome:
        map_file.write_text(json.dumps({"directions": [{"id": "m-new"}]}))
        return DossierOutcome(map_file, dossier, MAPPED)

    resumed.dossier_pass = maps_again
    outcome, _ = await asyncio.gather(resumed.resume(persisted.ended), _approve_once_pending(resumed))

    assert outcome.stop_reason in COMPLETED_REASONS and outcome.exit_code == 0
    assert _review_steps(resumed) == [REVIEW_REQUESTED, REVIEW_APPROVED, REVIEW_REQUESTED, REVIEW_APPROVED]
