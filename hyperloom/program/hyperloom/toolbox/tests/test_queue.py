# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from hyperloom.contracts.measurement import Purpose, TestKind
from hyperloom.contracts.toolbox import Backpressure
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.toolbox.queue import (
    QueuedTest,
    QueuePolicy,
    State,
    WorkQueue,
    exempt_from_k,
)
from hyperloom.toolbox.tests.helpers import req


def _item(name: str, branch: str = "b1", **fields: object) -> QueuedTest:
    request = req(branch, **fields).accepted(name)  # type: ignore[arg-type]
    return QueuedTest(request, QueuePolicy().priority_of(request), 0)


def _queue(**policy: object) -> WorkQueue:
    return WorkQueue(QueuePolicy(**policy))  # type: ignore[arg-type]


def test_default_priorities_follow_the_purpose() -> None:
    policy = QueuePolicy()
    confirm = req(purpose=Purpose.CONFIRM, retest_of="x")
    repro = req(purpose=Purpose.REPRO, kind=TestKind.REPRO, attachments=_attachment())
    got = [
        policy.priority_of(r)
        for r in (confirm, repro, req(purpose=Purpose.INTEGRATION), req(purpose=Purpose.PROFILE), req())
    ]
    assert got == [0, 1, 2, 3, 4]


def test_an_explicit_priority_wins_and_the_scheduler_override_applies_to_the_rest() -> None:
    policy = QueuePolicy(priority_override={"explore": 1, "baseline": 0})
    assert policy.priority_of(req(priority=3)) == 3
    assert policy.priority_of(req()) == 1
    assert policy.priority_of(req(purpose=Purpose.BASELINE)) == 0


def test_the_queue_hands_out_the_highest_priority_first_then_arrival_order() -> None:
    queue = _queue(per_branch_k=9, global_concurrency=9)
    for name, priority in [("a", 4), ("b", 2), ("c", 4), ("d", 0), ("e", 2)]:
        item = _item(name, priority=priority)
        queue.push(item)
    order = []
    while (item := queue.take()) is not None:
        order.append(item.request_id)
    assert order == ["d", "b", "e", "a", "c"]


def _starts(queue: WorkQueue, count: int) -> list[str]:
    """The branches of the next ``count`` tests the queue starts; when none may start, the test running longest ends."""
    running = [item.request_id for item in queue.items() if item.state is State.RUNNING]
    branches: list[str] = []
    while len(branches) < count:
        item = queue.take()
        if item is None:
            queue.remove(running.pop(0))
            continue
        branches.append(item.branch)
        running.append(item.request_id)
    return branches


def _backlog(queue: WorkQueue, branch: str, tests: range) -> None:
    for index in tests:
        queue.push(_item(f"{branch}-{index}", branch))


def test_branches_that_each_hold_a_backlog_start_their_tests_in_rotation() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=2)
    branches = ["b1", "b2", "b3", "b4", "b5"]
    for branch in branches:
        _backlog(queue, branch, range(4))
    assert _starts(queue, 20) == branches * 4


def test_a_branch_of_twice_the_k_takes_twice_the_starts_and_no_more() -> None:
    queue = _queue(per_branch_k=1, branch_k={"wide": 2}, global_concurrency=2)
    _backlog(queue, "wide", range(8))
    for branch in ("n1", "n2", "n3", "n4"):
        _backlog(queue, branch, range(4))
    assert _starts(queue, 18) == ["wide", "n1", "n2", "n3", "n4", "wide"] * 3


def test_a_branch_that_queues_late_takes_its_turn_and_none_of_the_turns_it_missed() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=1)
    _backlog(queue, "b1", range(8))
    _backlog(queue, "b2", range(8))
    assert _starts(queue, 6) == ["b1", "b2"] * 3
    _backlog(queue, "late", range(4))
    assert _starts(queue, 6) == ["late", "b1", "b2"] * 2


def test_a_branch_that_had_nothing_to_start_is_owed_no_turn_when_it_queues_again() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=1)
    _backlog(queue, "b1", range(2))
    _backlog(queue, "b2", range(8))
    assert _starts(queue, 7) == ["b1", "b2", "b1", "b2", "b2", "b2", "b2"]
    _backlog(queue, "b1", range(2, 6))
    assert _starts(queue, 4) == ["b1", "b2", "b1", "b2"]


def test_a_changed_k_weighs_only_the_tests_started_under_it() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=1)
    _backlog(queue, "b1", range(8))
    _backlog(queue, "b2", range(8))
    assert _starts(queue, 4) == ["b1", "b2"] * 2
    queue.set_policy(QueuePolicy(per_branch_k=1, branch_k={"b2": 2}, global_concurrency=1))
    assert _starts(queue, 6) == ["b1", "b2", "b2"] * 2


def test_a_test_of_a_higher_priority_starts_first_and_costs_its_branch_no_turn_in_the_lower_one() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=1)
    _backlog(queue, "b1", range(3))
    _backlog(queue, "b2", range(3))
    assert _starts(queue, 2) == ["b1", "b2"]
    queue.push(_item("urgent", "b1", priority=2))
    assert _starts(queue, 5) == ["b1", "b1", "b2", "b1", "b2"]


def test_an_exempt_test_takes_no_turn_and_keeps_its_arrival_order() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=1)
    _backlog(queue, "b1", range(2))
    queue.push(_item("health", "b2", purpose=Purpose.HEALTH))
    _backlog(queue, "b2", range(2))
    order = [queue.take().request_id]  # type: ignore[union-attr]
    while len(order) < 5:
        queue.remove(order[-1])
        order.append(queue.take().request_id)  # type: ignore[union-attr]
    assert order == ["b1-0", "health", "b2-0", "b1-1", "b2-1"]


def test_queued_ahead_counts_the_tests_that_take_their_turn_first_and_takes_none() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=1)
    _backlog(queue, "b1", range(4))
    _backlog(queue, "b2", range(1))
    assert queue.take().request_id == "b1-0"  # type: ignore[union-attr]
    assert queue.queued_ahead("b2-0") == 0, "b1 took its turn, so the three tests it still holds come after"
    assert [queue.queued_ahead(f"b1-{index}") for index in (1, 2, 3)] == [1, 2, 3]
    queue.remove("b1-0")
    assert queue.take().request_id == "b2-0"  # type: ignore[union-attr]


def test_the_cards_of_the_toolbox_lower_the_global_concurrency_but_never_raise_it() -> None:
    queue = _queue(per_branch_k=9, global_concurrency=3)
    for name in "abcd":
        queue.push(_item(name))
    assert [queue.take(parallel_limit=2).request_id, queue.take(parallel_limit=2).request_id] == ["a", "b"]  # type: ignore[union-attr]
    assert queue.take(parallel_limit=2) is None, "two run and the cards run two"
    assert queue.take(parallel_limit=9).request_id == "c"  # type: ignore[union-attr]
    assert queue.take(parallel_limit=9) is None, "three run and the policy allows three"


def _profile(name: str, branch: str = "b1") -> QueuedTest:
    return _item(name, branch, kind=TestKind.PROFILE, purpose=Purpose.PROFILE)


def test_no_test_starts_beside_a_running_profile() -> None:
    queue = _queue(per_branch_k=9, global_concurrency=4)
    queue.push(_profile("profile"))
    assert queue.take().request_id == "profile"  # type: ignore[union-attr]
    queue.push(_item("explore", "b2"))
    queue.push(_item("confirm", "b2", purpose=Purpose.CONFIRM, retest_of="x"))

    assert queue.take() is None, "not a test of a higher priority either"
    state = queue.state()
    assert (state.idle_test_slots, state.free_test_slots) == (0, 0), "the queue starts nothing beside a profile"
    queue.remove("profile")
    assert _starts(queue, 2) == ["b2", "b2"]


def test_the_tests_a_profile_keeps_from_starting_do_not_count_as_waiting_for_cards() -> None:
    queue = _queue(per_branch_k=9, global_concurrency=4)
    queue.push(_item("running"))
    queue.take()
    queue.push(_profile("profile"))
    for index in range(5):
        queue.push(_item(f"later-{index}", "b2"))
    assert queue.take() is None

    state = queue.state()
    assert (state.queued, state.queued_for_cards) == (6, 3), "three slots are free for the profile and two tests"
    queue.remove("running")
    assert queue.take().request_id == "profile"  # type: ignore[union-attr]
    state = queue.state()
    assert (state.queued, state.queued_for_cards) == (5, 2), "three of the five would run beside the profile"
    queue.remove("profile")
    assert _starts(queue, 4) == ["b2", "b2", "b2", "b2"]
    state = queue.state()
    assert (state.queued, state.queued_for_cards) == (1, 1), "with no profile every queued test waits for a card"


def test_a_held_profile_is_passed_by_no_test_of_its_priority_or_a_lower_one_however_many_arrive() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=4)
    queue.push(_item("running", "b0"))
    queue.take()
    queue.push(_profile("profile"))
    for index in range(6):
        queue.push(_item(f"explore-{index}", f"b{index + 2}"))
        assert queue.take() is None, "a test that started here would keep the profile waiting for it in turn"
    queue.remove("running")

    assert queue.take().request_id == "profile"  # type: ignore[union-attr]
    assert queue.take() is None
    queue.remove("profile")
    assert queue.take().request_id == "explore-0", "the tests it held keep their order"  # type: ignore[union-attr]


def test_a_test_of_a_higher_priority_starts_before_a_held_profile_and_the_profile_waits_for_it_too() -> None:
    queue = _queue(per_branch_k=9, global_concurrency=4)
    queue.push(_item("running"))
    queue.take()
    queue.push(_profile("profile"))
    queue.push(_item("confirm", purpose=Purpose.CONFIRM, retest_of="x"))

    assert queue.take().request_id == "confirm", "the hold begins when the profile's own turn comes"  # type: ignore[union-attr]
    queue.remove("running")
    assert queue.take() is None
    queue.remove("confirm")
    assert queue.take().request_id == "profile"  # type: ignore[union-attr]


def test_a_profile_its_branch_k_keeps_waiting_holds_nothing() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=4)
    queue.push(_item("running"))
    queue.take()
    queue.push(_profile("profile"))
    queue.push(_item("other", "b2"))

    assert queue.take().request_id == "other", "b1's K is full, so its profile's turn has not come"  # type: ignore[union-attr]


def test_a_held_profile_costs_its_branch_no_turn_until_it_starts() -> None:
    """However often the queue is asked while it holds the profile, the profile's branch has taken one turn."""
    queue = _queue(per_branch_k=1, global_concurrency=4)
    for name in ("b3-0", "b3-1"):
        queue.push(_item(name, "b3", priority=3))
        assert queue.take().request_id == name  # type: ignore[union-attr]
        queue.remove(name)
    queue.push(_item("running", "b0"))
    queue.take()
    queue.push(_profile("profile"))
    for _ in range(3):
        assert queue.take() is None
        queue.state()
    queue.remove("running")
    assert queue.take().request_id == "profile"  # type: ignore[union-attr]
    queue.remove("profile")
    queue.push(_item("b1-next", "b1", priority=3))
    queue.push(_item("b3-next", "b3", priority=3))

    assert _starts(queue, 2) == ["b1", "b3"], "b1 stands where b3 does, which took its turns before, and queued first"


def test_a_held_profile_that_is_withdrawn_lets_the_tests_behind_it_start_at_once() -> None:
    queue = _queue(per_branch_k=9, global_concurrency=4)
    queue.push(_item("running"))
    queue.take()
    queue.push(_profile("profile"))
    queue.push(_item("later", "b2"))
    assert queue.take() is None

    queue.remove("profile")

    assert queue.take().request_id == "later"  # type: ignore[union-attr]
    assert queue.state().idle_test_slots == 2


def test_a_profile_waiting_for_its_builds_holds_nothing_until_they_are_ready() -> None:
    queue = _queue(per_branch_k=9, global_concurrency=4)
    queue.push(_item("running"))
    queue.take()
    queue.push(_pending("profile", kind=TestKind.PROFILE, purpose=Purpose.PROFILE))
    queue.push(_item("later", "b2"))
    queue.push(_item("last", "b2"))

    assert queue.state().idle_test_slots == 3
    assert queue.take().request_id == "later"  # type: ignore[union-attr]
    queue.release("profile", 1.0)
    assert queue.take() is None, "its builds are ready and its turn has come"


@pytest.mark.parametrize("parallel_limit", [None, 2, 9])
def test_a_profile_runs_alone_whatever_the_cards_of_the_toolbox_run_at_once(parallel_limit: int | None) -> None:
    queue = _queue(per_branch_k=9, global_concurrency=4)
    queue.push(_item("running"))
    assert queue.take(parallel_limit).request_id == "running"  # type: ignore[union-attr]
    queue.push(_profile("profile"))
    queue.push(_item("later", "b2"))

    assert queue.take(parallel_limit) is None, "a test runs, so neither the profile nor the test behind it starts"
    state = queue.state(parallel_limit)
    assert (state.idle_test_slots, state.free_test_slots) == (0, 0), "the queue starts nothing until that test ends"
    queue.remove("running")
    assert queue.take(parallel_limit).request_id == "profile"  # type: ignore[union-attr]
    assert queue.take(parallel_limit) is None
    state = queue.state(parallel_limit)
    assert (state.idle_test_slots, state.free_test_slots) == (0, 0)
    queue.remove("profile")
    assert queue.take(parallel_limit).request_id == "later"  # type: ignore[union-attr]


def test_a_branch_never_runs_more_than_k() -> None:
    queue = _queue(per_branch_k=2, global_concurrency=9)
    for name in "abcd":
        queue.push(_item(name))
    assert [queue.take().request_id, queue.take().request_id] == ["a", "b"]  # type: ignore[union-attr]
    assert queue.take() is None
    queue.push(_item("other", "b2"))
    assert queue.take().request_id == "other"  # type: ignore[union-attr]


def test_a_confirm_retest_is_not_blocked_by_a_full_k() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=9)
    queue.push(_item("explore"))
    assert queue.take().request_id == "explore"  # type: ignore[union-attr]
    queue.push(_item("confirm", purpose=Purpose.CONFIRM, retest_of="explore"))
    queue.push(_item("another-explore"))
    assert queue.take().request_id == "confirm"  # type: ignore[union-attr]
    assert queue.take() is None, "the exempt test must not have freed or used a slot of K"


def test_a_running_confirm_does_not_use_a_slot_of_k() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=9)
    queue.push(_item("confirm", purpose=Purpose.CONFIRM, retest_of="x"))
    assert queue.take().request_id == "confirm"  # type: ignore[union-attr]
    queue.push(_item("explore"))
    assert queue.take().request_id == "explore"  # type: ignore[union-attr]


def test_branches_whose_k_overcommits_the_slots_keep_their_explores_behind_confirms_and_merge_tests() -> None:
    queue = _queue(per_branch_k=2, branch_k={"integration": 1}, global_concurrency=2)
    _backlog(queue, "b1", range(2))
    _backlog(queue, "b2", range(2))
    assert _starts(queue, 2) == ["b1", "b2"]
    queue.push(_item("merge", "integration", purpose=Purpose.INTEGRATION))
    queue.push(_item("confirm", "b2", purpose=Purpose.CONFIRM, retest_of="b2-0"))
    order = []
    for running in ("b1-0", "b2-0", "confirm", "merge"):
        queue.remove(running)
        order.append(queue.take().request_id)  # type: ignore[union-attr]
    assert order == ["confirm", "merge", "b1-1", "b2-1"]


def test_the_global_limit_applies_to_exempt_tests_too() -> None:
    queue = _queue(per_branch_k=5, global_concurrency=1)
    queue.push(_item("confirm", purpose=Purpose.CONFIRM, retest_of="x"))
    queue.push(_item("explore"))
    assert queue.take().request_id == "confirm"  # type: ignore[union-attr]
    assert queue.take() is None


def test_repro_by_kind_or_purpose_is_exempt_and_explore_is_not() -> None:
    assert exempt_from_k(req(purpose=Purpose.REPRO, kind=TestKind.REPRO, attachments=_attachment()))
    assert not exempt_from_k(req())


def test_session_measurements_are_exempt_and_integration_and_profile_tests_are_not() -> None:
    for purpose in (Purpose.BASELINE, Purpose.HEALTH, Purpose.FINAL):
        assert exempt_from_k(req(purpose=purpose)), purpose
    for purpose in (Purpose.INTEGRATION, Purpose.PROFILE, Purpose.ACCURACY, Purpose.EXPLORE):
        assert not exempt_from_k(req(purpose=purpose)), purpose


def test_several_baseline_tests_of_one_branch_run_at_once_under_a_k_of_one() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=9)
    for name in "abc":
        queue.push(_item(name, purpose=Purpose.BASELINE))
    assert sorted(queue.take().request_id for _ in range(3)) == ["a", "b", "c"]  # type: ignore[union-attr]


def _attachment():
    from hyperloom.contracts.measurement import AttachmentRef

    return (AttachmentRef("case", "file", "0" * 64),)


def test_backpressure_counts_queued_tests_of_the_branch_and_spares_exempt_ones() -> None:
    queue = _queue(per_branch_k=1, max_queued_per_branch=2)
    for name in "ab":
        queue.check_backpressure(req())
        queue.push(_item(name))
    with pytest.raises(Backpressure) as refused:
        queue.check_backpressure(req())
    assert (refused.value.branch_id, refused.value.queued, refused.value.limit) == ("b1", 2, 2)
    queue.check_backpressure(req("b2"))
    queue.check_backpressure(req(purpose=Purpose.CONFIRM, retest_of="a"))


def test_the_queue_state_counts_by_priority_branch_and_running() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=9)
    queue.push(_item("a", priority=0))
    queue.push(_item("b", priority=4))
    queue.take()
    state = queue.state()
    assert dict(state.queued_by_priority) == {0: 0, 1: 0, 2: 0, 3: 0, 4: 1}
    assert dict(state.running_by_branch) == {"b1": 1} and dict(state.queued_by_branch) == {"b1": 1}


def test_the_queue_state_gives_each_branch_its_k_and_the_slots_of_it_its_running_tests_leave() -> None:
    queue = _queue(per_branch_k=1, branch_k={"b1": 3, "idle": 2}, global_concurrency=9)
    queue.push(_item("explore"))
    queue.push(_item("profile", purpose=Purpose.PROFILE))
    queue.push(_item("confirm", purpose=Purpose.CONFIRM, retest_of="explore"))
    queue.push(_item("baseline", "integration", purpose=Purpose.BASELINE))
    while queue.take() is not None:
        pass
    state = queue.state()
    assert dict(state.k_by_branch) == {"b1": 3, "idle": 2, "integration": 1}
    assert dict(state.free_slots_by_branch) == {"b1": 1, "idle": 2, "integration": 1}, (
        "a confirm or baseline takes none"
    )


def test_a_branch_s_free_slots_are_those_the_queue_would_start_its_next_test_in() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=2)
    queue.push(_item("queued"))
    queue.push(_pending("built"))
    assert queue.state().free_slots_by_branch["b1"] == 1, "a waiting test takes no slot of K"
    assert queue.take().request_id == "queued"  # type: ignore[union-attr]
    assert queue.state().free_slots_by_branch["b1"] == 0


def test_a_test_slot_is_free_only_where_no_queued_test_that_may_start_would_take_it() -> None:
    queue = _queue(per_branch_k=2, global_concurrency=2)
    for branch in ("b1", "b2", "b3"):
        queue.push(_item(f"{branch}-0", branch))
    assert _starts(queue, 2) == ["b1", "b2"]
    assert queue.state().free_test_slots == 0, "both slots run and b3 waits"
    queue.remove("b1-0")
    assert queue.state().free_test_slots == 0, "the slot b1 left is b3's"
    queue.take()
    queue.remove("b2-0")
    assert queue.state().free_test_slots == 1


def test_a_queued_test_held_back_by_its_branch_k_leaves_the_slot_free() -> None:
    queue = _queue(per_branch_k=1, global_concurrency=3)
    queue.push(_item("a"))
    queue.push(_item("b"))
    queue.take()
    assert queue.state().free_test_slots == 2
    assert queue.state(parallel_limit=1).free_test_slots == 0, "the cards run one test"


def test_a_branch_backlog_beyond_its_k_takes_only_the_slots_its_k_leaves() -> None:
    queue = _queue(per_branch_k=2, global_concurrency=4)
    _backlog(queue, "b1", range(4))
    queue.take()
    assert queue.state().free_test_slots == 2, "one of the three queued may start beside the running one"


@pytest.mark.parametrize(("parallel_limit", "idle"), [(None, 1), (5, 1), (2, 0), (1, 0)])
def test_the_idle_test_slots_are_what_the_queue_would_start_beside_the_running_tests_whatever_waits(
    parallel_limit: int | None, idle: int
) -> None:
    queue = _queue(per_branch_k=2, global_concurrency=3)
    for name in "abcd":
        queue.push(_item(name))
    assert _starts(queue, 2) == ["b1", "b1"]
    assert queue.state(parallel_limit).idle_test_slots == idle, "the two queued wait behind K; a lower limit idles none"


def test_a_new_policy_reprioritises_only_queued_tests_without_an_explicit_priority() -> None:
    queue = _queue()
    queue.push(_item("default"))
    queue.push(_item("explicit", priority=4))
    queue.set_policy(QueuePolicy(priority_override={"explore": 0}))
    queue.reprioritise()
    assert (queue.get("default").priority, queue.get("explicit").priority) == (0, 4)  # type: ignore[union-attr]


def test_a_policy_outside_the_contract_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        QueuePolicy(per_branch_k=0)
    with pytest.raises(ValueError, match="outside"):
        QueuePolicy(priority_override={"explore": 7})


def test_k_is_a_default_with_per_branch_overrides() -> None:
    policy = QueuePolicy(per_branch_k=2, branch_k={"slow": 1, "wide": 5})
    assert [policy.k_for(b) for b in ("other", "slow", "wide")] == [2, 1, 5]
    with pytest.raises(ValueError, match="at least 1"):
        QueuePolicy(branch_k={"a": 0})


def test_the_queue_applies_each_branchs_own_k_and_backpressure_limit() -> None:
    queue = _queue(per_branch_k=1, branch_k={"wide": 2}, global_concurrency=9)
    for name in ("a", "b", "c"):
        queue.push(_item(name, "wide"))
        queue.push(_item(f"n{name}", "narrow"))
    while queue.take() is not None:
        pass
    running = {"wide": 0, "narrow": 0}
    for item in queue.items():
        running[item.branch] += item.state.value == "running"
    assert running == {"wide": 2, "narrow": 1}
    assert queue.policy.queue_limit_for("wide") == 8 and queue.policy.queue_limit_for("narrow") == 4


def test_a_listed_only_policy_refuses_a_branch_that_has_no_quota() -> None:
    queue = _queue(branch_k={"b1": 2}, listed_branches_only=True)
    queue.check_branch_listed(req("b1"))
    with pytest.raises(RequestRejected) as refused:
        queue.check_branch_listed(req("b2"))
    assert refused.value.code == "branch_stopped"


def test_without_the_listed_only_flag_an_unlisted_branch_runs_at_the_default_k() -> None:
    _queue(branch_k={"b1": 2}).check_branch_listed(req("b2"))


def test_open_branches_say_who_may_submit_apart_from_the_k_map() -> None:
    queue = _queue(branch_k={"b1": 2, "b2": 3}, open_branches=frozenset({"b2", "b3"}))

    queue.check_branch_listed(req("b2"))
    queue.check_branch_listed(req("b3"))
    assert queue.policy.k_for("b3") == queue.policy.per_branch_k, "open with no K entry: the default K"
    with pytest.raises(RequestRejected) as refused:
        queue.check_branch_listed(req("b1"))
    assert refused.value.code == "branch_stopped" and "closed to new tests" in refused.value.reason
    assert queue.policy.k_for("b1") == 2, "a closed branch keeps its K for the tests it has"


def test_open_branches_win_over_the_listing_and_none_keeps_it() -> None:
    _queue(branch_k={"b1": 2}, listed_branches_only=True, open_branches=frozenset({"b9"})).check_branch_listed(
        req("b9")
    )
    with pytest.raises(RequestRejected):
        _queue(branch_k={"b1": 2}, listed_branches_only=True, open_branches=None).check_branch_listed(req("b9"))


@pytest.mark.parametrize("value", [{"b1"}, frozenset({1})], ids=["a-set", "not-ids"])
def test_open_branches_that_are_not_a_frozenset_of_ids_are_refused(value: object) -> None:
    with pytest.raises(ValueError, match="open_branches must be a frozenset"):
        QueuePolicy(open_branches=value)  # type: ignore[arg-type]


def _pending(name: str, branch: str = "b1", **fields: object) -> QueuedTest:
    item = _item(name, branch, **fields)
    item.state = State.PENDING_BUILD
    return item


def test_a_test_pending_its_builds_counts_for_backpressure_but_is_never_taken_and_is_neither_queued_nor_running() -> (
    None
):
    queue = _queue(per_branch_k=1, max_queued_per_branch=2)
    queue.push(_pending("built"))
    queue.push(_item("plain"))
    assert queue.queued_counted("b1") == 2
    with pytest.raises(Backpressure):
        queue.check_backpressure(req("b1"))
    assert queue.take().request_id == "plain"  # type: ignore[union-attr]
    assert queue.take() is None, "the pending test holds no card and is not handed out"
    state = queue.state()
    assert (state.queued, state.running, state.queued_by_branch) == (0, 1, {})
    assert state.pending_build_by_branch == {"b1": 1}


def test_release_moves_a_pending_test_to_queued_with_its_queue_time_starting_then() -> None:
    queue = _queue(per_branch_k=1)
    queue.push(_pending("built"))
    assert queue.release("built", 500.0) is True
    item = queue.get("built")
    assert (item.state, item.queued_at) == (State.QUEUED, 500.0)  # type: ignore[union-attr]
    assert queue.release("built", 600.0) is False, "a queued test is not pending any more"
    assert queue.release("unknown", 600.0) is False
    assert queue.take().request_id == "built"  # type: ignore[union-attr]


def test_a_running_test_cannot_be_pushed() -> None:
    item = _item("a")
    item.state = State.RUNNING
    with pytest.raises(ValueError, match="enters the queue waiting, not running"):
        _queue().push(item)


def test_the_branch_deadline_defaults_to_none() -> None:
    assert QueuePolicy().branch_deadline == {}
    assert QueuePolicy(branch_deadline={"b1": 1.0}).branch_deadline["b1"] == 1.0
