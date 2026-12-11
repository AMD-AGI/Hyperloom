# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a budget does when it runs out, played on a clock nobody has to wait for."""

from __future__ import annotations


import pytest

from hyperloom.common.deadline import Deadline, seconds_until


class TestUnboundedIsNotUnlimited:
    """``None`` means nobody set a bound, and still buys a finite wait."""

    def test_an_unbounded_wait_is_capped_at_what_the_caller_named(self):
        assert seconds_until(None, unbounded_cap=30.0) == 30.0

    def test_an_expired_deadline_waits_no_time_at_all(self):
        assert seconds_until(Deadline.after(-600.0), unbounded_cap=30.0) == 0.0

    def test_an_expired_deadline_is_not_confused_with_an_absent_one(self):
        expired = seconds_until(Deadline.after(-600.0), unbounded_cap=30.0)
        absent = seconds_until(None, unbounded_cap=30.0)
        assert expired < absent

    def test_an_infinite_cap_is_refused(self):
        with pytest.raises(ValueError):
            seconds_until(None, unbounded_cap=float("inf"))

    def test_remaining_keeps_its_sign_so_overrun_stays_visible(self):
        assert Deadline.after(-600.0).remaining() == pytest.approx(-600.0, abs=1.0)


class TestCombiningBoundsOnlyEverTightens:
    """No spelling here grants time; that is what survives a layer crossing."""

    def test_the_earlier_bound_wins(self):
        soon, later = Deadline.after(10.0), Deadline.after(1_000.0)
        assert soon.tightened_to(later) is soon
        assert later.tightened_to(soon) is soon

    def test_an_unbounded_partner_leaves_the_bound_standing(self):
        bound = Deadline.after(10.0)
        assert bound.tightened_to(None) is bound

    def test_an_expired_bound_beats_a_live_one(self):
        expired = Deadline.after(-1.0)
        assert Deadline.after(3_600.0).tightened_to(expired) is expired
