# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A map a mapping branch's dossier pass made outlives the leg that made it.

A session in legs whose map a mapping branch makes: two component agents and no map given. A leg that holds the pass
and not a share after it leaves the map to the next leg, which hands it out with no second pass; and a review of that
map decided between two legs is the one the next leg reads, whenever the leg before was killed. Each case runs on the
session stage (:mod:`hyperloom.tests.test_skeleton`), with a pass and a share shorter than the options' defaults: the
stage polls through every minute.
"""

from __future__ import annotations

import asyncio
import functools
import json
import math
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from hyperloom.scheduling import lifecycle, made_map, review
from hyperloom.scheduling.agent_plans import DOSSIER_KEPT, DOSSIER_STARTED, GENERATED_MAP, SHARES_TOO_LATE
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
    _as_another_pod,
    _decisions,
    _origins,
    _pass_wrote,
    _resumed,
    _stage,
    _two_component_agents,
)
from hyperloom.workflow import steps

AGENTS = ("/agents/component", "/agents/component")
PLANS = ("/shares/share-1.json", "/shares/share-2.json")
MINUTE = 60.0
PASS_MINUTES, SHARE_MINUTES = 20.0, 20.0
#: A leg that holds the pass and, after it, less than a share; and one that holds both.
SHORT_LEG, LONG_LEG = 55.0, 80.0
#: A leg whose EXPLORE ends before the pass's minutes do: the pass is given a little less than its allowance.
CUT_LEG = 20.0
#: A floor for the shares that such a leg has at its start, so its mapping branch opens, and not once the pass ran.
CUT_SHARE_MINUTES = 10.0
#: How long the stand-in pass takes to set its map; given less, it is stopped at its deadline with none.
PASS_NEEDS = 19.5
NO_MAP = "it set no map by its deadline and was stopped"
NO_CARDS = "no cards were leased for it"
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


def _write_map(map_file: Path, *directions: str) -> None:
    map_file.parent.mkdir(parents=True, exist_ok=True)
    map_file.write_text(json.dumps({"directions": [{"id": name} for name in directions]}))


def _directions(map_file: Path) -> list[str]:
    return [str(entry["id"]) for entry in review.directions(map_file)]


class Session:
    """A session of two component agents and no given map, run a leg at a time on the stage. ``split`` holds the
    directions of each map the session split, as it read them."""

    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, review_on: bool, pass_minutes: float = PASS_MINUTES
    ) -> None:
        self.split: list[list[str]] = []

        async def split(agents: tuple[str, ...], map_file: str, work_dir: Path, *_more: object) -> tuple[str, ...]:
            self.split.append(_directions(Path(map_file)))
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
            agent_share_minutes=SHARE_MINUTES,
            agent_dossier_minutes=pass_minutes,
        )
        self.stage.judge = ScriptedCompletion([])
        self.review = self.stage.layout.review
        self._legs = 0
        self.dossiers: list[Path | None] = []
        self.now = 0.0

    async def leg_kept_at_every_change(self, keep: Path, minutes: float = LONG_LEG) -> tuple[Leg, list[Path]]:
        """Run a leg of ``minutes``, and keep under ``keep`` the session's directory as a kill would leave it before each write
        of the made map's record, of the review, and, from the first of those on, of the flow's record."""

        kept: list[Path] = []

        def keeping(write: Callable[..., None], begins: bool) -> Callable[..., None]:
            def kept_first(path: Path, *args: object, **how: object) -> None:
                if kept or begins:
                    kept.append(keep / f"{len(kept)}-{path.name}")
                    shutil.copytree(self.stage.layout.root, kept[-1], symlinks=True)
                write(path, *args, **how)

            return kept_first

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(made_map, "write_shared_text", keeping(made_map.write_shared_text, begins=True))
            patch.setattr(review, "write_shared_text", keeping(review.write_shared_text, begins=True))
            patch.setattr(steps, "write_shared_bytes", keeping(steps.write_shared_bytes, begins=False))
            return await self.leg(minutes), kept

    def killed_at(self, kept: Path) -> None:
        """Put the session's directory back as ``kept`` has it, its processes gone with their pod."""

        shutil.rmtree(self.stage.layout.root)
        shutil.copytree(kept, self.stage.layout.root, symlinks=True)
        _as_another_pod(self.stage.layout.pids)

    async def leg(
        self, minutes: float, pass_needs: float = PASS_NEEDS, *, fails: bool = False, named: Path | None = None
    ) -> Leg:
        """Run the session's next leg, of ``minutes``, with a dossier pass that sets its map after ``pass_needs``
        minutes, and is stopped at its deadline with no map when it is given less; one that ``fails`` ends after a
        minute with nothing. A resume names the session's directory as ``named``, its own path without it."""

        first = self.stage
        before = len(_decisions(first)) if first.layout.decisions.exists() else 0
        persisted = await asyncio.to_thread(resumable_run, named or first.layout.root) if self._legs else None
        leg = first
        if persisted is not None:
            leg = _resumed(SimpleNamespace(layout=persisted.layout), persisted.settings)  # type: ignore[arg-type]
        self._legs += 1

        async def a_pass(start: DossierStart) -> DossierOutcome:
            if fails:
                await leg.time.sleep(MINUTE)
                return DossierOutcome(None, None, NO_CARDS)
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
        self.dossiers.append(leg.sessions.maps.dossier())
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
    assert first.mapped.count(SHARES_TOO_LATE) == 1  # the pass took its minutes, and a share has too few left

    second = await session.leg(SHORT_LEG)

    assert second.passes == 0, "the pass is the session's: the next leg does not run it again"
    assert second.mapped.count(DOSSIER_KEPT) == 1 and SHARES_TOO_LATE not in second.mapped
    assert len(second.shares) == 2, "and each component agent's share opens in the leg that holds one"
    assert session.dossiers[-1] == session.files[1], "a share there is given the dossier the pass wrote"
    assert second.exit_code == HANDED_OVER

    third = await session.leg(LONG_LEG)

    # The map was handed out: the record says nothing more, and a mapping branch that opens now maps again.
    assert DOSSIER_KEPT not in third.mapped and third.passes == 1


async def test_a_pass_the_leg_cut_before_it_set_a_map_is_run_again_by_the_next_leg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=False)
    session.stage.settings = replace(session.stage.settings, agent_share_minutes=CUT_SHARE_MINUTES)

    first = await session.leg(CUT_LEG)

    # EXPLORE ends with the leg, before the pass's minutes do: it is stopped with no map, and no share fits.
    assert (first.exit_code, first.passes, first.shares) == (HANDED_OVER, 1, ())
    assert first.mapped.count(SHARES_TOO_LATE) == 1

    second = await session.leg(LONG_LEG)

    assert second.passes == 1 and DOSSIER_KEPT not in second.mapped, "a pass that was cut short made nothing to keep"
    assert len(second.shares) == 2, "with its whole allowance the pass sets its map, and the shares open on it"


async def test_a_pass_the_leg_cut_after_it_set_its_map_is_kept_like_any_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=False)
    session.stage.settings = replace(session.stage.settings, agent_share_minutes=CUT_SHARE_MINUTES)

    first = await session.leg(CUT_LEG, pass_needs=10.0)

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


async def test_a_decision_taken_as_the_next_leg_reads_the_review_is_not_asked_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=True)
    await session.leg(LONG_LEG)
    read, decided = review.digests, []

    def decided_meanwhile(map_file: Path | None, dossier: Path | None) -> dict[str, str]:
        if not decided:
            decided.append(True)
            assert review.decide(session.review, True, "reviewer", "read it", session.now) == []
        return read(map_file, dossier)

    monkeypatch.setattr(review, "digests", decided_meanwhile)

    second = await session.leg(LONG_LEG)

    assert decided and second.reviews == (REVIEW_APPROVED,) and len(second.shares) == 2
    assert review.load(session.review)["by"] == "reviewer"


async def _generated(checkout: Path, shares: object, source: str, work_dir: Path) -> Path:
    _write_map(work_dir / GENERATED_MAP, "m-attn", "m-gemm")
    return work_dir / GENERATED_MAP


@pytest.mark.parametrize("through_link", [True, False], ids=["link", "relative"])
async def test_an_edited_and_approved_map_is_kept_by_a_resume_that_names_the_session_by_another_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, through_link: bool
) -> None:
    monkeypatch.setattr(lifecycle, "generated_map", _generated)
    session = Session(tmp_path, monkeypatch, review_on=True, pass_minutes=0.0)
    root = session.stage.layout.root
    await session.leg(LONG_LEG)
    _write_map(session.stage.layout.agent_plans / GENERATED_MAP, "m-gemm")
    assert review.decide(session.review, True, "reviewer", "attention is done", session.now) == []
    (tmp_path / "link").symlink_to(root)
    monkeypatch.chdir(root.parent)

    second = await session.leg(LONG_LEG, named=tmp_path / "link" if through_link else Path(root.name))

    assert second.reviews == (REVIEW_APPROVED,) and len(second.shares) == 2 and session.split == [["m-gemm"]]


async def test_a_pass_that_failed_long_before_its_leg_s_end_is_the_session_s_and_its_approved_map_is_handed_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The leg ends before the pass's minutes would, and the pass had failed by itself long before."""
    monkeypatch.setattr(lifecycle, "generated_map", _generated)
    session = Session(tmp_path, monkeypatch, review_on=True, pass_minutes=LONG_LEG + 10.0)

    first = await session.leg(LONG_LEG, fails=True)

    assert (first.passes, first.reviews, first.shares) == (1, (REVIEW_REQUESTED,), ())
    _write_map(session.stage.layout.agent_plans / GENERATED_MAP, "m-gemm")
    assert review.decide(session.review, True, "reviewer", "attention is done", session.now) == []

    second = await session.leg(LONG_LEG)

    assert second.passes == 0 and second.reviews == (REVIEW_APPROVED,)
    assert len(second.shares) == 2 and session.split == [["m-gemm"]]


async def test_a_pass_that_ends_at_once_for_want_of_time_is_run_again_by_a_leg_that_has_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine starts nothing it has no time to end, and says so long before the leg's end."""
    # As the leg starts a share would have a few minutes more than the floor, and the pass's one minute is most of them.
    session = Session(tmp_path, monkeypatch, review_on=True, pass_minutes=LONG_LEG)
    session.stage.settings = replace(session.stage.settings, agent_share_minutes=12.5)

    first = await session.leg(SHORT_LEG - SHARE_MINUTES, fails=True)

    assert (first.passes, first.reviews, first.shares) == (1, (), ())

    second = await session.leg(2 * LONG_LEG)

    assert second.passes == 1 and DOSSIER_KEPT not in second.mapped
    assert second.reviews == (REVIEW_REQUESTED,) and review.load(session.review)["map"] == str(session.files[0])


async def test_a_generated_map_a_person_edited_and_approved_between_two_legs_is_the_one_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lifecycle, "generated_map", _generated)
    session = Session(tmp_path, monkeypatch, review_on=True, pass_minutes=0.0)
    map_file = session.stage.layout.agent_plans / GENERATED_MAP

    first = await session.leg(LONG_LEG)

    assert (first.exit_code, first.passes, first.reviews) == (HANDED_OVER, 0, (REVIEW_REQUESTED,))
    _write_map(map_file, "m-gemm")
    assert review.decide(session.review, True, "reviewer", "attention is done", session.now) == []

    second = await session.leg(LONG_LEG)

    assert second.reviews == (REVIEW_APPROVED,) and len(second.shares) == 2
    assert session.split == [["m-gemm"]] and _directions(map_file) == ["m-gemm"], "the map as the person left it"
    assert review.load(session.review)["changed"] == [str(map_file)]


async def test_a_map_edited_while_its_review_was_pending_is_shown_as_it_is_and_still_named_as_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=True)
    await session.leg(LONG_LEG)
    _write_map(session.files[0], "m-moe")

    second = await session.leg(LONG_LEG)

    assert second.passes == 0 and second.reviews == (REVIEW_REQUESTED,)
    page = (session.review / review.REVIEW_PAGE).read_text()
    assert "m-moe" in page and "m-attn" not in page
    assert review.decide(session.review, True, "reviewer", "as edited", session.now) == []

    third = await session.leg(LONG_LEG)

    assert third.reviews == (REVIEW_APPROVED,) and session.split == [["m-moe"]]
    assert review.load(session.review)["changed"] == [str(session.files[0])]


async def test_a_leg_killed_at_any_change_of_the_map_and_its_review_loses_neither(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=True)
    _first, kept = await session.leg_kept_at_every_change(tmp_path / "kept")
    names = [cut.name.partition("-")[2] for cut in kept]
    assert names[:3] == [made_map.PASS, review.REVIEW_PAGE, review.REVIEW_FILE] and len(names) > 3, names

    for cut in kept:
        session.killed_at(cut)
        _write_map(session.files[0], "m-attn")
        asked = review.load(session.review)
        if asked is not None:
            _write_map(session.files[0], "m-moe")
            assert review.decide(session.review, True, "reviewer", "as edited", session.now) == []
        session.split.clear()

        after = await session.leg(LONG_LEG)

        assert after.passes == (1 if cut is kept[0] else 0), f"{cut.name}: a pass that ended is not run again"
        if asked is None:
            assert (after.reviews, session.split) == ((REVIEW_REQUESTED,), []), cut.name
        else:
            assert (after.reviews, session.split) == ((REVIEW_APPROVED,), [["m-moe"]]), cut.name


async def test_a_leg_killed_at_any_change_after_the_decision_opens_its_shares_on_the_approved_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=True)
    await session.leg(LONG_LEG)
    _write_map(session.files[0], "m-moe")
    assert review.decide(session.review, True, "reviewer", "as edited", session.now) == []

    _second, kept = await session.leg_kept_at_every_change(tmp_path / "kept")
    names = [cut.name.partition("-")[2] for cut in kept]
    assert names[:2] == [review.REVIEW_FILE, made_map.PASS] and len(names) > 2, names

    for cut in kept:
        session.killed_at(cut)
        session.split.clear()

        after = await session.leg(LONG_LEG)

        # Killed before the record says the map was handed out, the leg hands it out; after it, its branch maps again.
        assert after.passes == (0 if cut in kept[:2] else 1), cut.name
        assert (after.reviews, session.split) == ((REVIEW_APPROVED,), [["m-moe"]]), cut.name
        assert review.load(session.review)["by"] == "reviewer", cut.name


async def test_a_mapping_branch_restarted_after_its_pass_ended_hands_out_that_pass_s_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=False)
    split, crashed = lifecycle.agent_plans, []

    async def crashes_once(*given: object) -> tuple[str, ...]:
        if not crashed:
            crashed.append(given)
            raise RuntimeError("the split crashed")
        return await split(*given)

    monkeypatch.setattr(lifecycle, "agent_plans", crashes_once)

    first = await session.leg(LONG_LEG)

    assert crashed and first.passes == 1 and first.mapped.count(DOSSIER_KEPT) == 1
    assert session.split == [["m-attn"]] and len(first.shares) == 2


async def test_a_session_that_is_told_no_time_and_was_killed_hands_out_the_map_its_pass_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = Session(tmp_path, monkeypatch, review_on=False)
    session.stage.settings = replace(session.stage.settings, max_hours=3.0)
    whole, kept = await session.leg_kept_at_every_change(tmp_path / "kept", math.inf)
    assert (whole.exit_code, whole.passes, len(whole.shares)) == (0, 1, 2)

    session.killed_at(kept[1])  # its pass is on record, and that its shares were asked is not
    after = await session.leg(math.inf)

    assert (after.exit_code, after.passes) == (0, 0) and after.mapped.count(DOSSIER_KEPT) == 1
    assert len(after.shares) >= 2


async def test_a_session_with_no_mapping_branch_keeps_no_record_of_a_pass(tmp_path: Path) -> None:
    stage = _stage(tmp_path)

    outcome = await stage.run()

    assert outcome.exit_code == 0 and stage.sessions.maps is None
    assert not (stage.layout.agent_plans / made_map.WARM_DIR).exists()
