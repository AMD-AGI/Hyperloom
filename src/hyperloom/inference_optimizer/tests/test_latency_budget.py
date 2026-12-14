# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--max-latency-ms``: one veto on KEEP, and the contract that feeds it.

The gate fails closed, so what reaches it is as much the subject here as the
decision itself: a lane that does not carry ``e2el_mean_ms`` refuses every KEEP
it would ever have made, and that is a bug in the lane, not in the lookup. The
lane tests therefore drive each executor's real return dict rather than a
fixture already shaped the way the gate wants.
"""

from __future__ import annotations

import pytest

from hyperloom.common.perf_metric import (
    latency_veto_reason,
)


class TestPredicate:
    """The whole decision, in one function."""

    def test_a_candidate_under_the_ceiling_is_not_vetoed(self):
        assert latency_veto_reason(150.0, 200.0) == ""

    def test_a_candidate_over_the_ceiling_is_vetoed(self):
        assert latency_veto_reason(1211.0, 250.0) == "latency_budget_exceeded"

    def test_the_ceiling_itself_passes(self):
        """A ceiling is a maximum, so equality is inside it."""
        assert latency_veto_reason(250.0, 250.0) == ""

    @pytest.mark.parametrize("missing", [None, "", "183", float("nan"), 0.0, -1.0, True])
    def test_an_unmeasured_candidate_is_refused_not_admitted(self, missing):
        """Fail closed: a constraint nobody measured is not one anybody satisfied."""
        assert latency_veto_reason(missing, 250.0) == "latency_unmeasured"

    @pytest.mark.parametrize("off", [0.0, None])
    def test_no_budget_vetoes_nothing(self, off):
        """Off by default, including for a candidate that reported nothing."""
        assert latency_veto_reason(5000.0, off) == ""
        assert latency_veto_reason(None, off) == ""
