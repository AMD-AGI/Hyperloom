# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Contract of the live roster: the branch cap, K limits, stops, the quota it derives, and its snapshot file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.contracts.toolbox import RejectionCode
from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.session.clock import Clock
from hyperloom.scheduling.roster import (
    BranchOrigin,
    BranchStatus,
    BranchStop,
    BranchStopped,
    Roster,
    RosterFull,
    RoundSlots,
    StopCause,
)
from hyperloom.session.settings import RosterCaps
from hyperloom.toolbox.queue import WorkQueue

NOW = 1000.0
ROOT = "root"
NO_GAIN = "no gain"
MAX_K = 3


def _roster(tmp_path: Path, max_branches: int = 2) -> Roster:
    caps = RosterCaps(max_branches=max_branches, max_k_per_branch=MAX_K, max_parallel_tests=8)
    return Roster(caps, tmp_path / "MB-roster.json", Clock(now=lambda: NOW))


def _open(roster: Roster, start: str = ROOT, k: int = 1) -> str:
    branch = roster.next_branch_id()
    roster.open(branch, origin=BranchOrigin.FIRST_BATCH, start_commit=start, k=k)
    return branch


def _judge_stop(reason: str = NO_GAIN) -> BranchStop:
    return BranchStop(StopCause.JUDGE, reason, NOW)


def test_branch_ids_are_sequential_and_never_reused(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    first = _open(roster)
    roster.stop(first, _judge_stop())
    assert [first, roster.next_branch_id(), roster.next_branch_id()] == ["b01", "b02", "b03"]


def test_cap_counts_registered_branches_that_are_not_stopped(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    roster.add_integration(ROOT, k=1)
    first = _open(roster)
    fork = roster.next_branch_id()
    roster.open(fork, origin=BranchOrigin.FORK, start_commit="", k=1, from_branch=first)
    assert roster.free_slots() == 0
    assert "slots are taken" in roster.open_refusal()
    with pytest.raises(RosterFull, match="slots are taken"):
        _open(roster)
    roster.stop(fork, _judge_stop())
    assert (roster.free_slots(), roster.open_refusal()) == (1, "")
    _open(roster)


def test_closed_roster_opens_nothing(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    roster.close()
    assert roster.closed
    assert (roster.free_slots(), roster.open_refusal()) == (0, "the session is stopping")
    with pytest.raises(RosterFull, match="stopping"):
        _open(roster)


def test_k_is_clamped_on_open_and_set_k(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    branch = _open(roster, k=MAX_K + 5)
    assert roster.entry(branch).k == MAX_K
    assert roster.set_k(branch, 0).k == 1
    assert roster.add_integration(ROOT, k=MAX_K + 1).k == MAX_K + 1
    assert roster.set_k(INTEGRATION_BRANCH, MAX_K + 2).k == MAX_K + 2


def test_stopped_branch_is_never_restarted_or_resized(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    branch = _open(roster)
    fork = roster.next_branch_id()
    roster.open(fork, origin=BranchOrigin.FORK, start_commit="", k=1, from_branch=branch)
    roster.stop(fork, _judge_stop())
    with pytest.raises(BranchStopped):
        roster.started(fork, "fix")
    with pytest.raises(BranchStopped):
        roster.set_k(fork, 2)


def test_first_stop_is_kept(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    branch = _open(roster)
    first = roster.stop(branch, _judge_stop("plateau"))
    again = roster.stop(branch, BranchStop(StopCause.SESSION_END, "time", NOW + 1))
    assert again == first
    assert roster.entry(branch).stop == _judge_stop("plateau")


def test_unknown_branch_and_duplicate_open_raise(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    branch = _open(roster)
    with pytest.raises(KeyError):
        roster.entry("b99")
    with pytest.raises(ValueError, match="already"):
        roster.open(branch, origin=BranchOrigin.FIRST_BATCH, start_commit=ROOT, k=1)


def _submitted_by(queue: WorkQueue, branch: str) -> None:
    queue.check_branch_listed(TestRequest(TestKind.TEST, Purpose.EXPLORE, branch, ROOT))


def test_quota_lists_only_started_live_branches_and_the_toolbox_refuses_the_rest(tmp_path: Path) -> None:
    roster = _roster(tmp_path, max_branches=3)
    roster.add_integration(ROOT, k=1)
    running = _open(roster, k=2)
    stopped = _open(roster)
    roster.stop(stopped, _judge_stop())
    fork = roster.next_branch_id()
    roster.open(fork, origin=BranchOrigin.FORK, start_commit="", k=1, from_branch=running)
    policy = roster.quota_policy((), {})
    assert policy.global_concurrency == 8
    assert dict(policy.branch_k) == {INTEGRATION_BRANCH: 1, running: 2}
    queue = WorkQueue(policy)
    _submitted_by(queue, running)
    for refused in (stopped, fork):
        with pytest.raises(RequestRejected) as rejection:
            _submitted_by(queue, refused)
        assert rejection.value.code == RejectionCode.BRANCH_STOPPED
    assert roster.started(fork, "fix").status is BranchStatus.RUNNING
    assert roster.quota_policy((), {}).k_for(fork) == 1


def test_a_stopped_branch_keeps_its_k_while_the_toolbox_holds_tests_its_stop_let_finish(tmp_path: Path) -> None:
    roster = _roster(tmp_path, max_branches=3)
    judged, ended, idle = _open(roster, k=3), _open(roster, k=3), _open(roster, k=3)
    roster.stop(judged, _judge_stop())
    roster.stop(ended, BranchStop(StopCause.SESSION_END, "time_exhausted", 0.0))
    roster.stop(idle, _judge_stop())

    assert dict(roster.quota_policy({judged, ended}, {}).branch_k) == {judged: 3}


def test_every_k_of_the_quota_is_at_least_one_and_under_the_caps(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    roster.add_integration(ROOT, k=0)
    _open(roster, k=-4)
    _open(roster, k=MAX_K + 5)
    policy = roster.quota_policy((), {})
    assert policy.per_branch_k >= 1 and policy.global_concurrency >= 1
    assert sorted(policy.branch_k.values()) == [1, 1, MAX_K]


def test_snapshot_follows_every_change(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    snapshot = tmp_path / "MB-roster.json"
    assert json.loads(snapshot.read_text())["entries"] == []
    branch = _open(roster)
    roster.stop(branch, _judge_stop())
    roster.close()
    saved = json.loads(snapshot.read_text())
    assert saved["closed"] is True
    assert saved["caps"]["max_branches"] == 2
    [record] = saved["entries"]
    assert record["branch"] == branch
    assert record["status"] == "stopped"
    assert record["stop"] == {"cause": "judge", "reason": NO_GAIN, "at": NOW}


def test_a_branch_keeps_the_node_it_was_placed_on_across_a_restart_and_a_branch_at_home_writes_none(
    tmp_path: Path,
) -> None:
    roster = _roster(tmp_path, max_branches=3)
    home = _open(roster)
    placed = roster.next_branch_id()
    roster.open(placed, origin=BranchOrigin.AGENT, start_commit=ROOT, k=1)
    roster.placed(placed, "node-b")
    waiting = roster.next_branch_id()
    roster.open(waiting, origin=BranchOrigin.AGENT, start_commit="", k=1)

    roster.started(waiting, ROOT, "node-c")

    records = {record["branch"]: record for record in json.loads((tmp_path / "MB-roster.json").read_text())["entries"]}
    assert "node" not in records[home]
    assert (records[placed]["node"], records[waiting]["node"]) == ("node-b", "node-c")
    again = _roster(tmp_path, max_branches=3)
    assert [(entry.branch, entry.node) for entry in again.entries()] == [
        (home, ""),
        (placed, "node-b"),
        (waiting, "node-c"),
    ]
    assert again.entry(waiting).status is BranchStatus.RUNNING


def test_a_roster_written_before_branches_had_a_node_reads_every_branch_at_home(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    branch = _open(roster)
    snapshot = tmp_path / "MB-roster.json"
    assert "node" not in json.loads(snapshot.read_text())["entries"][0], "the file as an earlier run left it"

    assert _roster(tmp_path).entry(branch).node == ""


def test_a_slot_kept_for_the_next_map_round_is_free_to_an_agents_branch_and_to_no_other(tmp_path: Path) -> None:
    roster = _roster(tmp_path, max_branches=3)
    _open(roster)

    roster.hold_round(2)

    assert (roster.free_slots(), roster.free_slots(BranchOrigin.REFILL), roster.free_slots(BranchOrigin.FORK)) == (
        0,
        0,
        0,
    )
    assert (roster.free_slots(BranchOrigin.AGENT), roster.free_slots(BranchOrigin.SHARE)) == (2, 2)
    assert roster.open_refusal(BranchOrigin.REPAIR) == "all 3 branch slots are taken or kept for the next map round"
    assert roster.open_refusal(BranchOrigin.SHARE) == ""
    with pytest.raises(RosterFull):
        roster.open(roster.next_branch_id(), origin=BranchOrigin.REFILL, start_commit=ROOT, k=1)
    share = roster.next_branch_id()
    roster.open(share, origin=BranchOrigin.SHARE, start_commit="", k=1)
    assert roster.entry(share).status is BranchStatus.ADMITTED
    assert roster.free_slots(BranchOrigin.SHARE) == 1, "the share took a slot of the three, not one more"
    roster.open(roster.next_branch_id(), origin=BranchOrigin.AGENT, start_commit=ROOT, k=1)
    assert roster.open_refusal(BranchOrigin.AGENT) == "all 3 branch slots are taken", "none is kept from it"

    roster.stop(share, _judge_stop())

    assert (roster.free_slots(), roster.free_slots(BranchOrigin.SHARE)) == (0, 1), "kept from the moment it is left"
    roster.open(roster.next_branch_id(), origin=BranchOrigin.SHARE, start_commit="", k=1)

    roster.hold_round(0)

    assert roster.free_slots() == 0 and roster.open_refusal() == "all 3 branch slots are taken"


def test_a_round_that_opens_ends_the_hold_and_is_counted_and_a_roster_taken_up_again_keeps_both(
    tmp_path: Path,
) -> None:
    roster = _roster(tmp_path, max_branches=3)
    snapshot = tmp_path / "MB-roster.json"
    roster.hold_round(2)
    assert json.loads(snapshot.read_text())["map_rounds"] == {"held": 2, "opened": 0}
    assert _roster(tmp_path, max_branches=3).rounds == RoundSlots(held=2, opened=0)

    assert roster.count_round(1) == 1
    roster.hold_round(0)

    assert roster.rounds == RoundSlots(held=0, opened=1) and roster.free_slots() == 3
    assert json.loads(snapshot.read_text())["map_rounds"] == {"held": 0, "opened": 1}
    again = _roster(tmp_path, max_branches=3)
    assert again.rounds == RoundSlots(held=0, opened=1)
    assert again.count_round(1) == 2
    assert again.count_round(-1) == 1, "a round the roster refused was none"


def test_the_roster_of_a_session_of_one_map_round_says_nothing_of_rounds(tmp_path: Path) -> None:
    roster = _roster(tmp_path)
    _open(roster)

    roster.hold_round(0)
    roster.hold_round(-1)

    assert roster.rounds == RoundSlots() and roster.agents_slots() == 0
    assert "map_rounds" not in json.loads((tmp_path / "MB-roster.json").read_text())
    assert _roster(tmp_path).rounds == RoundSlots()


def test_the_slots_a_mapping_branch_holds_for_its_shares_are_counted_apart_from_a_rounds(tmp_path: Path) -> None:
    roster = _roster(tmp_path, max_branches=4)
    mapping = roster.next_branch_id()
    roster.open(mapping, origin=BranchOrigin.AGENT, start_commit=ROOT, k=1)
    roster.hold(mapping, 2)

    assert roster.agents_slots() == 3 and roster.rounds.held == 0
    roster.unhold(mapping)
    assert roster.agents_slots() == 2
    roster.stop(mapping, _judge_stop())
    assert roster.agents_slots() == 0
