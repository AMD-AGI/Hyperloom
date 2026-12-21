# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A map a mapping branch's dossier pass made outlives the leg that made it.

A session in legs whose map a mapping branch makes: two component agents, no map given, the options' defaults for the
pass (90 minutes) and a share (63). A leg that holds the pass and not a share after it leaves the map to the next
leg, which hands it out with no second pass; and a review of that map decided between two legs is the one the next
leg reads. Each case runs on the session stage (:mod:`hyperloom.tests.test_skeleton`), with the peers' real warm
start, which finds no agent's branch to go on from where no share ran.
"""

from __future__ import annotations

import asyncio
import functools
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pytest

from hyperloom.scheduling import lifecycle, review
from hyperloom.scheduling.agent_plans import DOSSIER_KEPT, DOSSIER_STARTED, SHARES_TOO_LATE
from hyperloom.scheduling.resumption import resumable_run
from hyperloom.scheduling.review import REVIEW_APPROVED, REVIEW_REJECTED, REVIEW_REQUESTED
from hyperloom.scheduling.session_types import SessionHost
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import ScriptedCompletion
from hyperloom.specialist.warm_start import warm_start
from hyperloom.tests import test_skeleton
from hyperloom.tests.test_skeleton import (
    MAPPED,
    SETTINGS,
    DossierOutcome,
    DossierStart,
    _decisions,
    _origins,
    _pass_wrote,
    _resumed,
    _stage,
    _two_component_agents,
)

AGENTS = ("/agents/component", "/agents/component")
PLANS = ("/shares/share-1.json", "/shares/share-2.json")
MINUTE = 60.0
#: A leg that holds the 90 minutes of the pass and, after it, less than the 63 of a share; and one that holds both.
SHORT_LEG, LONG_LEG = 150.0, 190.0
#: A leg whose EXPLORE ends before the pass's 90 minutes do: the pass is given a little less than its allowance.
CUT_LEG = 90.0
PASS_MINUTES = 90.0
#: How long the stand-in pass takes to set its map; given less, it is stopped at its deadline with none.
PASS_NEEDS = 89.5
NO_MAP = "it set no map by its deadline and was stopped"
HANDED_OVER = 75


class Leg(NamedTuple):
    """What one leg did: how it ended, how many dossier passes it started, which decisions on the map and on its
    review it recorded, and the share branches the session holds after it."""

    exit_code: int
    stop: SessionStopReason
    passes: int
    mapped: tuple[str, ...]
    reviews: tuple[str, ...]
    shares: tuple[str, ...]


class Session:
    """A session of two component agents and no given map, run a leg at a time on the stage."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, review_on: bool) -> None:
        async def split(agents: tuple[str, ...], map_file: str, work_dir: Path, *_more: object) -> tuple[str, ...]:
            return PLANS

        monkeypatch.setattr(lifecycle, "agent_plans", split)
        monkeypatch.setattr(lifecycle, "component_agents", _two_component_agents)
        monkeypatch.setattr(test_skeleton, "Peers", functools.partial(test_skeleton.Peers, warm_start=warm_start))
        self.files = _pass_wrote(tmp_path)
        self.stage = _stage(tmp_path)
        self.stage.settings = replace(
            SETTINGS,
            agents=AGENTS,
            review_gate=review_on,
            max_hours=24.0,
            agent_share_minutes=63.0,
            agent_dossier_minutes=PASS_MINUTES,
        )
        self.stage.judge = ScriptedCompletion([])
        self.review = self.stage.layout.review
        self._legs = 0
        self.now = 0.0

    async def leg(self, minutes: float, pass_needs: float = PASS_NEEDS) -> Leg:
        """Run the session's next leg, of ``minutes``, with a dossier pass that sets its map after ``pass_needs``
        minutes, and is stopped at its deadline with no map when it is given less."""

        first = self.stage
        before = len(_decisions(first)) if first.layout.decisions.exists() else 0
        persisted = await asyncio.to_thread(resumable_run, first.layout.root) if self._legs else None
        leg = _resumed(first, persisted.settings) if persisted is not None else first
        self._legs += 1

        async def a_pass(start: DossierStart) -> DossierOutcome:
            given = max(0.0, start.deadline - leg.time.now())
            if given < pass_needs * MINUTE:
                await leg.time.sleep(given)
                return DossierOutcome(None, self.files[1], NO_MAP)
            await leg.time.sleep(pass_needs * MINUTE)
            return DossierOutcome(self.files[0], self.files[1], MAPPED)

        leg.dossier_pass, leg.judge = a_pass, ScriptedCompletion([])
        hand_off = leg.time.now() + minutes * MINUTE
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(test_skeleton, "SessionHost", functools.partial(SessionHost, hand_off=hand_off))
            outcome = await (leg.resume(persisted.ended) if persisted is not None else leg.run())
        self.now = leg.time.now()
        rows = [str(row["reason"]) for row in _decisions(leg)[before:]]
        return Leg(
            outcome.exit_code,
            outcome.stop_reason,
            rows.count(DOSSIER_STARTED),
            tuple(reason for reason in rows if reason.startswith("agent map:")),
            tuple(reason for reason in rows if reason.startswith("review ") and "skipped" not in reason),
            tuple(sorted(branch for branch, origin in _origins(leg).items() if origin == "share")),
        )


async def test_a_leg_that_holds_a_share_and_not_the_pass_hands_out_the_map_the_leg_before_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=False)

    first = await session.leg(SHORT_LEG)

    assert (first.exit_code, first.passes, first.shares) == (HANDED_OVER, 1, ())
    assert first.mapped.count(SHARES_TOO_LATE) == 1  # the pass took its 90 minutes, and a share has 35 left of 63

    second = await session.leg(SHORT_LEG)

    assert second.passes == 0, "the pass is the session's: the next leg does not run it again"
    assert second.mapped.count(DOSSIER_KEPT) == 1 and SHARES_TOO_LATE not in second.mapped
    assert len(second.shares) == 2, "and each component agent's share opens in the leg that holds one"
    assert second.exit_code == HANDED_OVER

    third = await session.leg(LONG_LEG)

    # The map was handed out: the record says nothing more, and a mapping branch that opens now maps again, as
    # before (on this stage the shares leave nothing for the warm start to read, so one opens).
    assert DOSSIER_KEPT not in third.mapped and third.passes == 1


async def test_a_pass_the_leg_cut_before_it_set_a_map_is_run_again_by_the_next_leg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=False)

    first = await session.leg(CUT_LEG)

    # EXPLORE ends with the leg, before the pass's 90 minutes: it is stopped with no map, and no share fits.
    assert (first.exit_code, first.passes, first.shares) == (HANDED_OVER, 1, ())
    assert first.mapped.count(SHARES_TOO_LATE) == 1

    second = await session.leg(LONG_LEG)

    assert second.passes == 1 and DOSSIER_KEPT not in second.mapped, "a pass that was cut short made nothing to keep"
    assert len(second.shares) == 2, "with its whole allowance the pass sets its map, and the shares open on it"


async def test_a_pass_the_leg_cut_after_it_set_its_map_is_kept_like_any_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=False)

    first = await session.leg(CUT_LEG, pass_needs=80.0)

    assert (first.exit_code, first.passes, first.shares) == (HANDED_OVER, 1, ())

    second = await session.leg(LONG_LEG)

    assert second.passes == 0 and second.mapped.count(DOSSIER_KEPT) == 1, "its map is made: the next leg hands it out"
    assert len(second.shares) == 2


async def test_a_map_approved_between_two_legs_is_handed_out_with_no_second_pass_and_no_second_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=True)

    first = await session.leg(LONG_LEG)

    assert (first.exit_code, first.passes, first.shares) == (HANDED_OVER, 1, ())
    assert first.reviews == (REVIEW_REQUESTED,) and review.load(session.review)["status"] == review.PENDING
    assert review.decide(session.review, True, "reviewer", "read it", session.now) == []

    second = await session.leg(LONG_LEG)

    assert second.passes == 0 and second.mapped.count(DOSSIER_KEPT) == 1
    assert second.reviews == (REVIEW_APPROVED,), "the decision taken between the legs is read, and none is asked for"
    assert len(second.shares) == 2
    decided = review.load(session.review)
    assert (decided["status"], decided["by"]) == (review.APPROVED, "reviewer")


async def test_a_map_rejected_between_two_legs_opens_no_share_and_the_session_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=True)
    await session.leg(LONG_LEG)
    assert review.decide(session.review, False, "reviewer", "not this map", session.now) == []

    second = await session.leg(LONG_LEG)

    assert second.passes == 0 and second.reviews == (REVIEW_REJECTED,) and second.shares == ()
    # A rejected map of a mapping branch opens no share and does not end the session: the leg ran to its hand-off.
    assert (second.exit_code, second.stop) == (HANDED_OVER, SessionStopReason.LEG_TIME_EXHAUSTED)
    assert review.load(session.review)["status"] == review.REJECTED


async def test_a_review_still_pending_in_the_next_leg_is_asked_anew_with_that_leg_s_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=True)
    await session.leg(LONG_LEG)
    asked = review.load(session.review)

    second = await session.leg(LONG_LEG)

    assert second.passes == 0 and second.reviews == (REVIEW_REQUESTED,) and second.shares == ()
    again = review.load(session.review)
    assert again["status"] == review.PENDING
    # What was first asked stays, so a file edited since is still named as changed; the clock is this leg's.
    assert again["requested_at_iso"] == asked["requested_at_iso"]
    assert again["requested_digests"] == asked["requested_digests"]
    assert again["open_by_iso"] > asked["open_by_iso"] and again["explore_end_iso"] > asked["explore_end_iso"]

    assert review.decide(session.review, True, "reviewer", "read it", session.now) == []
    third = await session.leg(LONG_LEG)

    assert third.passes == 0 and third.reviews == (REVIEW_APPROVED,) and len(third.shares) == 2


async def test_a_map_on_record_that_is_no_longer_there_is_mapped_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=False)
    await session.leg(SHORT_LEG)
    session.files[0].unlink()

    second = await session.leg(SHORT_LEG)

    assert second.passes == 1 and DOSSIER_KEPT not in second.mapped, "with its map gone the record says nothing"
