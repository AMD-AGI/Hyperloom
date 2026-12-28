# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a leg that is told its time says when it did not get through the baseline of its node."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.scheduling.leg_watch import LegWatch
from hyperloom.session.clock import Clock
from hyperloom.session.layout import SessionLayout


@pytest.mark.parametrize(("minutes", "started"), [(40, False), (70, True)], ids=["not started", "cut in its tests"])
def test_the_baseline_s_node_is_named_only_while_the_record_still_names_it(
    tmp_path: Path, minutes: int, started: bool
) -> None:
    """The first of its tests takes the baseline from the node it was measured on: that node measures it again too."""

    leg = LegWatch(SessionLayout(tmp_path), Clock(now=lambda: 0.0), minutes * 60.0)

    assert leg.holds_baseline(50 * 60.0, 5 * 60.0) is started

    said = leg.without_baseline(5 * 60.0)
    assert "a leg needs 55 minutes" in said and ("on the baseline's node" in said) is not started
