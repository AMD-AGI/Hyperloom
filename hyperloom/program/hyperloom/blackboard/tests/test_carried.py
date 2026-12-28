# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A commit's value carried to the session's latest baseline, and two commits' values set beside each other: the
reading of a head set beside another head or beside the baseline, and the value as it is recorded in a session of
one baseline."""

from __future__ import annotations

from typing import Any

import pytest

from hyperloom.blackboard.carried import NOW, beside, carried_value, head_worth, heads_beside, worth
from hyperloom.blackboard.tests.two_nodes import METRIC, ROOT, CarriedOn, OneNode
from hyperloom.contracts.blackboard.records import BranchProgress

#: The commits the first node recorded: ``c1``, the head it merged, and ``c2``, which led it by 0.38 %.
FIRST_NODE = frozenset({"c1", "c2"})
#: A session begun on a node whose root read 1000 and carried on to one that reads 2 % lower. ``c3`` was recorded
#: on the later node.
MOVED: Any = CarriedOn(1000.0, 980.0, {"c1": 1040.0, "c2": 1044.0, "c3": 1010.0}, FIRST_NODE)
#: The same move, where the head does not reproduce its record on the later node: ``c1``'s record is worth 1019.2
#: there, and that node measured it again at 1010. ``c3`` was recorded there at 1017, and ``c4`` at 1030.
OFF: Any = CarriedOn(
    1000.0, 980.0, {"c1": 1040.0, "c2": 1044.0, "c3": 1017.0, "c4": 1030.0}, FIRST_NODE, {"c1": 1010.0}
)


def _row(branch: str, head: str, value: float | None) -> BranchProgress:
    return BranchProgress(branch, True, ROOT, head, 3, 1, 10.0, {} if value is None else {METRIC: value})


def _lead_pct(pair: tuple[float | None, float | None]) -> float:
    value, base = pair
    assert value is not None and base is not None
    return (value / base - 1.0) * 100.0


def test_a_record_of_an_earlier_node_is_worth_what_it_gained_there_over_the_latest_baseline() -> None:
    assert carried_value(MOVED, "c1", METRIC) == pytest.approx(1040.0 * 0.98)
    assert carried_value(MOVED, "c2", METRIC) == pytest.approx(1044.0 * 0.98)
    assert carried_value(MOVED, "c3", METRIC) == pytest.approx(1010.0), "recorded against the latest: as it is"


def test_a_commit_of_the_earlier_leg_stands_beside_the_head_as_that_leg_recorded_it() -> None:
    """``c2`` led ``c1`` by 0.38 % where both were recorded. The later node measured ``c1`` again: by ``c2``'s
    record and that measurement ``c2`` would lead by 2.4 % where the head reproduced its record, and by 3.4 % where
    it read 1010, leads no node measured."""

    for snapshot, measured_again in ((MOVED, 1019.2), (OFF, 1010.0)):
        pair = beside(snapshot, "c2", "c1", METRIC, (1044.0, measured_again))

        assert pair == (pytest.approx(1044.0 * 0.98), pytest.approx(1040.0 * 0.98))
        assert _lead_pct(pair) == pytest.approx((1044.0 / 1040.0 - 1.0) * 100.0)
    assert (1044.0 / 1019.2 - 1.0) * 100.0 == pytest.approx(2.43, abs=0.01)
    assert (1044.0 / 1010.0 - 1.0) * 100.0 == pytest.approx(3.37, abs=0.01)


def test_a_commit_of_the_later_leg_stands_beside_the_head_as_the_later_node_measured_it() -> None:
    """Both values are the later node's own: ``c3`` at 1017 leads the head it measured again at 1010 by 0.69 %.
    Beside the head's record carried there, 1019.2, it would be no lead."""

    pair = beside(OFF, "c3", "c1", METRIC, (1017.0, 1010.0))

    assert pair == (pytest.approx(1017.0), pytest.approx(1010.0))
    assert _lead_pct(pair) == pytest.approx(0.693, abs=0.001)
    assert heads_beside(OFF, _row("b03", "c3", 1017.0), _row("integration", "c1", 1010.0), METRIC) == pair


def test_a_head_made_after_a_commit_had_no_value_by_then_and_is_read_by_its_record() -> None:
    """``c4`` was made on the later node, after ``c2`` on the first: no node measured both, and each is carried.
    And within one node: ``c1`` set beside ``c2`` reads the same whichever of the two was made first."""

    assert beside(OFF, "c2", "c4", METRIC, (1044.0, 1030.0)) == (pytest.approx(1044.0 * 0.98), pytest.approx(1030.0))
    assert beside(MOVED, "c1", "c2", METRIC, (1040.0, 1044.0)) == (
        pytest.approx(1040.0 * 0.98),
        pytest.approx(1044.0 * 0.98),
    )


def test_a_head_measured_again_stands_beside_a_later_merge_as_that_node_measured_it_whichever_is_named_first() -> None:
    """The later node measured both: ``c1`` again at 1010, and ``c3``, which that leg merged on it, at 1017. By the
    first node's record of ``c1`` carried, 1019.2, the merge would read as a loss no node measured."""

    pair = beside(OFF, "c1", "c3", METRIC, (1010.0, 1017.0))

    assert pair == (pytest.approx(1010.0), pytest.approx(1017.0))
    for one, other in (("c1", "c2"), ("c1", "c3"), ("c2", "c3"), ("c2", "c4"), (ROOT, "c3")):
        assert beside(OFF, one, other, METRIC, (0.0, 0.0)) == beside(OFF, other, one, METRIC, (0.0, 0.0))[::-1]


def test_what_the_session_holds_now_of_a_head_measured_again_is_that_measurement() -> None:
    assert worth(OFF, "c1", METRIC, 1010.0, NOW) == pytest.approx(1010.0)
    assert worth(OFF, "c1", METRIC, 1010.0) == pytest.approx(1040.0 * 0.98), "its record, carried"
    assert head_worth(OFF, _row("integration", "c1", 1010.0), METRIC, NOW) == pytest.approx(1010.0)
    assert head_worth(OFF, _row("b02", "c2", 1044.0), METRIC, NOW) == pytest.approx(1044.0 * 0.98), "not measured again"


def test_the_root_is_the_reference_and_is_worth_the_latest_baseline() -> None:
    assert carried_value(MOVED, ROOT, METRIC) == 980.0
    assert worth(MOVED, ROOT, METRIC, 1000.0) == 980.0, "whatever an earlier leg read of it"
    assert beside(MOVED, "c2", ROOT, METRIC, (1044.0, 1000.0)) == (pytest.approx(1044.0 * 0.98), 980.0)
    assert beside(MOVED, "c3", ROOT, METRIC, (1010.0, 980.0)) == (pytest.approx(1010.0), 980.0)


def test_a_record_nothing_carries_is_worth_the_value_as_it_is_recorded() -> None:
    assert carried_value(MOVED, "c9", METRIC) is None, "a commit the lineage does not hold"
    assert carried_value(MOVED, "c1", "another_metric") is None
    assert worth(MOVED, "c9", METRIC, 990.0) == 990.0
    assert worth(MOVED, "c1", "another_metric", 3.5) == 3.5
    assert worth(MOVED, "c9", METRIC, None) is None
    assert beside(MOVED, "c9", "c1", METRIC, (990.0, 1019.2)) == (990.0, pytest.approx(1040.0 * 0.98))


def test_a_session_of_one_baseline_reads_the_value_as_it_is_recorded_and_nothing_else() -> None:
    one: Any = OneNode()

    assert worth(one, "c1", METRIC, 1040.0) == 1040.0
    assert worth(one, "c1", METRIC, None) is None
    assert worth(one, "c1", METRIC, 1040.0, NOW) == 1040.0
    assert head_worth(one, _row("b01", "c1", 1040.0), METRIC) == 1040.0
    assert beside(one, "c2", "c1", METRIC, (1044.0, 1040.0)) == (1044.0, 1040.0)
    assert heads_beside(one, _row("b02", "c2", 1044.0), _row("integration", "c1", None), METRIC) == (1044.0, None)


def test_a_branch_s_head_is_worth_its_record_carried_and_none_without_a_value() -> None:
    assert head_worth(MOVED, _row("b02", "c2", 1044.0), METRIC) == pytest.approx(1044.0 * 0.98)
    assert head_worth(MOVED, _row("b09", "c9", None), METRIC) is None
