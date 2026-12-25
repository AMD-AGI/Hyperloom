# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The branch requests the rule gate makes: an admitted fork or repair takes a slot at once, with the K of the branch
that asked, and waits on the desk until it is released; past the cap it waits in a queue, first in first out, and
enters a freed slot before anything new; a stopped or unknown branch, a stopping session and a full queue refuse it,
and a stopped branch or session voids what it queued."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.contracts.fork import (
    AdmissionStatus,
    ForkAdmission,
    ForkRequest,
    RepairRequest,
    ShareRequest,
)
from hyperloom.contracts.judgement import AccuracyVerdict, Judgement, Verdict
from hyperloom.contracts.intent import Intent, IntentLayer
from hyperloom.session.clock import Clock
from hyperloom.scheduling.decisions import DecisionLog
from hyperloom.scheduling.forks import (
    QUEUE_FULL,
    WAITING,
    WAITING_FOR_NODE,
    AdmittedBranch,
    ForkDesk,
    NamedAgent,
    PendingBranch,
)
from hyperloom.scheduling.roster import BranchOrigin, BranchStatus, BranchStop, Roster
from hyperloom.contracts.blackboard.vocab import StopCause
from hyperloom.session.settings import RosterCaps
from hyperloom.scheduling.tests.peer_fakes import tagged

CLOCK = Clock(now=lambda: 1_700_000_000.0)
FIX = ForkRequest("b01", "c1", "fp8 fix regresses")
BLOCKED = Judgement(
    Verdict.BLOCKED, 6.0, 2.0, ("r1", "r2"), {"output_throughput": 1060.0}, accuracy=AccuracyVerdict.FAILED
)


def _repair(
    branch: str = "b01", mechanism: str = "fp8 kv cache", *, parent: str = "c1", change: str = "fp8-kv"
) -> RepairRequest:
    intent = Intent(branch, parent, "attention", mechanism, IntentLayer.CONFIG)
    return RepairRequest(intent, tagged(change), BLOCKED, "per-tensor KV scales; scale per head")


def _desk(tmp_path: Path, max_branches: int) -> tuple[Roster, ForkDesk]:
    roster = Roster(RosterCaps(max_branches, 2, 8), tmp_path / "MB-roster.json", CLOCK)
    roster.open(roster.next_branch_id(), origin=BranchOrigin.FIRST_BATCH, start_commit="c0", k=2)
    return roster, ForkDesk(roster, DecisionLog(tmp_path / "MB-decisions.jsonl", CLOCK), CLOCK)


def _logged(tmp_path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in (tmp_path / "MB-decisions.jsonl").read_text().splitlines()]


async def test_an_accepted_fork_names_its_branch_and_waits_on_the_desk_until_released(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=2)

    answer = await desk.admit(FIX)

    assert answer == ForkAdmission(AdmissionStatus.ACCEPTED, FIX.reason, "b02")
    entry = roster.entry("b02")
    assert (entry.status, entry.origin, entry.from_branch, entry.k) == (
        BranchStatus.ADMITTED,
        BranchOrigin.FORK,
        "b01",
        2,
    )
    assert "b02" not in roster.quota_policy((), {}).branch_k
    assert desk.waiting() == desk.waiting() == (AdmittedBranch("b02", "c1"),)
    desk.release("b02")
    assert desk.waiting() == ()
    [logged] = _logged(tmp_path)
    assert (logged["kind"], logged["branch"], logged["detail"]["status"]) == ("fork", "b02", "accepted")


async def test_an_accepted_repair_inherits_its_branch_k_and_carries_its_request(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=3)
    request = _repair()

    answer = await desk.admit_repair(request)

    assert (answer.status, answer.branch) == (AdmissionStatus.ACCEPTED, "b02")
    entry = roster.entry("b02")
    assert (entry.origin, entry.from_branch, entry.k) == (BranchOrigin.REPAIR, "b01", 2)
    assert desk.waiting() == (AdmittedBranch("b02", "c1", request),)
    logged = _logged(tmp_path)[-1]
    assert (logged["kind"], logged["detail"]["diagnosis"]) == ("repair", "per-tensor KV scales; scale per head")


async def test_an_intent_is_repaired_once_per_commit(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=4)

    first = await desk.admit_repair(_repair())
    again = await desk.admit_repair(_repair(change="fp8-kv-per-head"))
    other = await desk.admit_repair(_repair(mechanism="bf16 kv cache", change="bf16-kv"))

    assert [first.status, again.status, other.status] == [
        AdmissionStatus.ACCEPTED,
        AdmissionStatus.REJECTED,
        AdmissionStatus.ACCEPTED,
    ]
    assert again.reason.startswith("b02 already repairs") and "replay what it lands" in again.reason
    assert [admitted.branch for admitted in desk.waiting()] == ["b02", "b03"]


async def test_one_change_blocked_on_two_heads_is_repaired_once_and_distinct_changes_each_once(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=4)
    roster.open(roster.next_branch_id(), origin=BranchOrigin.FIRST_BATCH, start_commit="c0", k=1)

    first = await desk.admit_repair(_repair("b01", parent="c1"))
    replayed = await desk.admit_repair(_repair("b02", "replayed fp8 kv cache", parent="c2"))
    distinct = await desk.admit_repair(_repair("b02", "bf16 kv cache", parent="c2", change="bf16-kv"))

    assert [(first.status, first.branch), (replayed.status, replayed.branch), (distinct.status, distinct.branch)] == [
        (AdmissionStatus.ACCEPTED, "b03"),
        (AdmissionStatus.REJECTED, ""),
        (AdmissionStatus.ACCEPTED, "b04"),
    ]
    assert replayed.reason.startswith("b03 already repairs this change")
    assert [(admitted.branch, admitted.parent_commit) for admitted in desk.waiting()] == [("b03", "c1"), ("b04", "c2")]


async def test_a_request_past_the_cap_waits_and_enters_the_first_freed_slot(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=2)
    roster.open(roster.next_branch_id(), origin=BranchOrigin.FIRST_BATCH, start_commit="c0", k=1)

    pending = await desk.admit(FIX)
    desk.fill_free_slots()

    assert pending == ForkAdmission(AdmissionStatus.PENDING, WAITING, "b03")
    assert desk.pending() == (PendingBranch("b03", BranchOrigin.FORK, "b01", "c1", CLOCK.now()),)
    assert [entry.branch for entry in roster.entries()] == ["b01", "b02"] and desk.waiting() == ()

    roster.stop("b02", BranchStop(StopCause.JUDGE, "flat", CLOCK.now()))
    desk.fill_free_slots()

    assert desk.pending() == () and desk.waiting() == (AdmittedBranch("b03", "c1"),)
    entry = roster.entry("b03")
    assert (entry.status, entry.origin, entry.from_branch, entry.k) == (
        BranchStatus.ADMITTED,
        BranchOrigin.FORK,
        "b01",
        2,
    )
    logged = _logged(tmp_path)
    assert [(row["kind"], row["branch"], row["detail"]["status"]) for row in logged] == [
        ("fork", "b03", "pending"),
        ("fork", "b03", "dequeued"),
    ]
    assert logged[0]["reason"] == FIX.reason


async def test_a_request_arriving_while_others_wait_queues_behind_them_even_on_a_free_slot(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=2)
    roster.open(roster.next_branch_id(), origin=BranchOrigin.FIRST_BATCH, start_commit="c0", k=1)

    first = await desk.admit(FIX)
    roster.stop("b02", BranchStop(StopCause.JUDGE, "flat", CLOCK.now()))
    second = await desk.admit_repair(_repair())

    assert [(first.status, first.branch), (second.status, second.branch)] == [
        (AdmissionStatus.PENDING, "b03"),
        (AdmissionStatus.PENDING, "b04"),
    ]
    assert [pending.branch for pending in desk.pending()] == ["b03", "b04"]
    desk.fill_free_slots()
    assert [admitted.branch for admitted in desk.waiting()] == ["b03"]
    assert [pending.branch for pending in desk.pending()] == ["b04"]


async def test_a_full_queue_and_a_stopping_session_refuse_a_request(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=1)

    queued = await desk.admit(FIX)
    full = await desk.admit_repair(_repair())
    roster.close()
    closing = await desk.admit(FIX)

    assert (queued.status, queued.branch) == (AdmissionStatus.PENDING, "b02")
    assert (full.status, full.reason) == (AdmissionStatus.REJECTED, QUEUE_FULL)
    assert (closing.status, closing.reason) == (AdmissionStatus.REJECTED, "the session is stopping")
    assert [entry.branch for entry in roster.entries()] == ["b01"]
    assert [row["detail"]["status"] for row in _logged(tmp_path)] == ["pending", "rejected", "rejected"]
    assert len(desk.pending()) == 1 and desk.waiting() == ()


async def test_a_queued_repair_of_an_intent_refuses_the_same_intent_until_it_is_voided(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=1)

    queued = await desk.admit_repair(_repair())
    again = await desk.admit_repair(_repair())
    assert desk.void_all("time_exhausted") == ("b02",)
    retried = await desk.admit_repair(_repair())

    assert [(queued.status, queued.branch), (again.status, again.branch), (retried.status, retried.branch)] == [
        (AdmissionStatus.PENDING, "b02"),
        (AdmissionStatus.REJECTED, ""),
        (AdmissionStatus.PENDING, "b03"),
    ]
    assert again.reason.startswith("b02 already repairs")
    assert [pending.branch for pending in desk.pending()] == ["b03"]


async def test_a_stopped_branch_voids_what_it_queued_and_the_session_stop_voids_the_rest(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=2)
    roster.open(roster.next_branch_id(), origin=BranchOrigin.FIRST_BATCH, start_commit="c0", k=1)
    await desk.admit(FIX)
    await desk.admit(ForkRequest("b02", "c2", "fix f2 regresses"))

    assert desk.void_from("b01", "parent b01 stopped: flat") == ("b03",)

    assert [pending.branch for pending in desk.pending()] == ["b04"]
    assert desk.void_all("time_exhausted") == ("b04",)
    assert desk.pending() == ()
    roster.stop("b02", BranchStop(StopCause.JUDGE, "flat", CLOCK.now()))
    desk.fill_free_slots()
    assert desk.waiting() == () and [entry.branch for entry in roster.entries()] == ["b01", "b02"]
    voided = [row for row in _logged(tmp_path) if row["detail"]["status"] == "voided"]
    assert [(row["branch"], row["reason"]) for row in voided] == [
        ("b03", "voided: parent b01 stopped: flat"),
        ("b04", "voided: time_exhausted"),
    ]


@pytest.mark.parametrize("asks", ["fork", "repair"])
@pytest.mark.parametrize("branch", ["b01", "b09"], ids=["stopped", "unknown"])
async def test_a_request_of_a_stopped_or_unknown_branch_is_refused(tmp_path: Path, branch: str, asks: str) -> None:
    roster, desk = _desk(tmp_path, max_branches=3)
    roster.stop("b01", BranchStop(StopCause.JUDGE, "flat", CLOCK.now()))

    if asks == "fork":
        answer = await desk.admit(ForkRequest(branch, "c1", "fp8 fix regresses"))
    else:
        answer = await desk.admit_repair(_repair(branch))

    assert answer.status is AdmissionStatus.REJECTED
    assert answer.reason == ("parent branch is stopped" if branch == "b01" else f"unknown parent branch {branch!r}")
    assert [entry.branch for entry in roster.entries()] == ["b01"]


async def test_shares_take_the_slots_their_mapping_branch_held_and_outlive_its_stop(tmp_path: Path) -> None:
    # b01 maps for three component agents in a session of four slots: it holds two beside its own, so the specialist
    # opened meanwhile finds none, and the third share waits for the mapping branch's own slot.
    roster, desk = _desk(tmp_path, max_branches=4)
    roster.hold("b01", 2)
    roster.open(roster.next_branch_id(), origin=BranchOrigin.FIRST_BATCH, start_commit="c0", k=1)
    assert roster.open_refusal()

    answers = [
        await desk.admit_share(ShareRequest("b01", "c0", "/agents/component", f"/s/{n}.json")) for n in (1, 2, 3)
    ]

    assert [answer.status for answer in answers] == [AdmissionStatus.ACCEPTED] * 2 + [AdmissionStatus.PENDING]
    roster.stop("b01", BranchStop(StopCause.GAVE_UP, "the map is made and handed out", CLOCK.now()))
    assert desk.void_from("b01", "parent b01 stopped") == ()
    desk.fill_free_slots()
    waiting = desk.waiting()
    assert [admitted.branch for admitted in waiting] == [answer.branch for answer in answers]
    assert [admitted.share and admitted.share.plan for admitted in waiting] == ["/s/1.json", "/s/2.json", "/s/3.json"]
    assert all(roster.entry(admitted.branch).origin is BranchOrigin.SHARE for admitted in waiting)
    assert roster.entry(waiting[0].branch).origin.driver.value == "autonomous"
    assert {row["kind"] for row in _logged(tmp_path)} == {"share"}


async def test_a_fork_queued_while_its_mapping_branch_maps_takes_neither_the_held_slot_nor_the_mapping_slot(
    tmp_path: Path,
) -> None:
    # b01 maps for two component agents in a session of three slots: it holds one, b02 takes the last, and b02's fork
    # queues.
    roster, desk = _desk(tmp_path, max_branches=3)
    roster.hold("b01", 1)
    roster.open(roster.next_branch_id(), origin=BranchOrigin.FIRST_BATCH, start_commit="c0", k=1)
    fork = await desk.admit(ForkRequest("b02", "c1", "fp8 fix regresses"))
    assert fork.status is AdmissionStatus.PENDING

    first, last = [
        await desk.admit_share(ShareRequest("b01", "c0", "/agents/component", f"/s/{n}.json")) for n in (1, 2)
    ]

    assert first.status is AdmissionStatus.ACCEPTED
    assert last.status is AdmissionStatus.PENDING
    assert [pending.branch for pending in desk.pending()] == [last.branch, fork.branch]
    roster.stop("b01", BranchStop(StopCause.GAVE_UP, "the map is made and handed out", CLOCK.now()))
    desk.fill_free_slots()
    assert [admitted.branch for admitted in desk.waiting()] == [first.branch, last.branch]
    assert [pending.branch for pending in desk.pending()] == [fork.branch]


async def test_a_hold_survives_a_restart_of_the_roster_and_goes_with_its_branch_s_stop(tmp_path: Path) -> None:
    roster, _desk_ = _desk(tmp_path, max_branches=3)
    roster.hold("b01", 2)

    again = Roster(roster.caps, tmp_path / "MB-roster.json", CLOCK)

    assert again.free_slots() == 0
    again.unhold("b01")
    assert again.free_slots() == 1
    again.stop("b01", BranchStop(StopCause.GAVE_UP, "mapped", CLOCK.now()))
    assert again.free_slots() == 3


def test_a_named_agents_branch_waits_for_a_node_as_a_fork_waits_admitted_at_the_highest_k_holding_a_slot(
    tmp_path: Path,
) -> None:
    roster, desk = _desk(tmp_path, max_branches=3)
    named = NamedAgent("/agents/component", "/shares/share-1.json")

    admitted = desk.wait_for_node("c0", named)

    assert admitted == AdmittedBranch("b02", "c0", named=named)
    entry = roster.entry("b02")
    assert (entry.status, entry.origin, entry.from_branch, entry.k, entry.node) == (
        BranchStatus.ADMITTED,
        BranchOrigin.AGENT,
        "",
        2,
        "",
    )
    assert roster.free_slots() == 1
    assert "b02" not in roster.quota_policy((), {}).branch_k
    assert desk.waiting() == (admitted,) and desk.pending() == ()
    [row] = _logged(tmp_path)
    assert (row["kind"], row["reason"], row["branch"]) == ("open", WAITING_FOR_NODE, "b02")
    assert row["detail"] == {
        "status": "admitted",
        "start_commit": "c0",
        "agent": "/agents/component",
        "plan": "/shares/share-1.json",
    }


def test_a_branch_that_would_wait_for_a_node_takes_no_id_when_the_roster_has_no_slot_or_is_closing(
    tmp_path: Path,
) -> None:
    roster, desk = _desk(tmp_path, max_branches=1)

    assert desk.wait_for_node("c0", NamedAgent("/agents/component")) is None
    assert desk.waiting() == ()
    roster.stop("b01", BranchStop(StopCause.JUDGE, "flat", CLOCK.now()))
    roster.close()
    assert desk.wait_for_node("c0", NamedAgent("/agents/component")) is None
    assert roster.next_branch_id() == "b02"


async def test_a_fork_queues_behind_a_slot_kept_for_the_next_map_round_and_a_share_enters_it(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=2)
    roster.hold_round(1)

    fork = await desk.admit(FIX)
    share = await desk.admit_share(ShareRequest("b01", "c0", "/agents/component", ""))

    assert fork == ForkAdmission(AdmissionStatus.PENDING, WAITING, "b02")
    assert (share.status, share.branch) == (AdmissionStatus.ACCEPTED, "b03")
    assert roster.entry("b03").origin is BranchOrigin.SHARE
    assert [pending.branch for pending in desk.pending()] == ["b02"]


async def test_filling_the_free_slots_leaves_a_fork_queued_while_only_a_rounds_slots_are_free(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=2)
    roster.hold_round(1)
    await desk.admit(FIX)

    desk.fill_free_slots()

    assert [pending.branch for pending in desk.pending()] == ["b02"] and desk.waiting() == ()

    roster.hold_round(0)
    desk.fill_free_slots()

    assert desk.pending() == () and [admitted.branch for admitted in desk.waiting()] == ["b02"]


def test_an_agents_branch_that_waits_for_a_node_may_take_a_slot_kept_for_the_next_map_round(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=2)
    roster.hold_round(1)

    admitted = desk.wait_for_node("c0", NamedAgent("/agents/component"))

    assert admitted is not None and roster.entry(admitted.branch).status is BranchStatus.ADMITTED


async def test_a_share_that_waited_for_a_slot_enters_one_kept_for_the_next_map_round(tmp_path: Path) -> None:
    roster, desk = _desk(tmp_path, max_branches=2)
    other = roster.next_branch_id()
    roster.open(other, origin=BranchOrigin.FIRST_BATCH, start_commit="c0", k=2)
    share = await desk.admit_share(ShareRequest("b01", "c0", "/agents/component", ""))
    assert share.status is AdmissionStatus.PENDING
    roster.stop(other, BranchStop(StopCause.JUDGE, "flat", CLOCK.now()))
    roster.hold_round(1)

    desk.fill_free_slots()

    assert desk.pending() == () and [admitted.branch for admitted in desk.waiting()] == [share.branch]
