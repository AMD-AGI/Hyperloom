# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a budget does when it runs out, played on a clock nobody has to wait for."""

from __future__ import annotations


import pytest

from hyperloom.common.deadline import Deadline


def test_remaining_keeps_its_sign_so_overrun_stays_visible():
    assert Deadline.after(-600.0).remaining() == pytest.approx(-600.0, abs=1.0)
