# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A kernel stage's reading against its plan's reference (arbor/stages.py ``judge``): within the tolerance, the edge
included, passes; past it fails, on either side of the reference. The values are exact in binary (25%: 125.0 and
75.0 from 100.0). test_stages.py holds the stages' rules; a reading on the edge read as off still passed it (a
mutation probe)."""

from __future__ import annotations

import pytest

from arbor import stages

SPEC = {"gate": {"measure": "region_us", "reference": 100.0, "tolerance_pct": 25}}


@pytest.mark.parametrize("value,verdict", [(100.0, "pass"), (125.0, "pass"), (75.0, "pass"),
                                           (126.0, "fail"), (74.0, "fail")])
def test_a_reference_reading_passes_up_to_its_tolerance_edge_included(value, verdict):
    got, why = stages.judge(SPEC, stages.KINDS["S1"], {"region_us": value}, None)
    assert got == verdict, why
    if verdict == "fail":
        assert "from the reference 100.0 (tolerance 25 %)" in why[0]


def test_a_reading_with_no_number_fails_and_says_so():
    got, why = stages.judge(SPEC, stages.KINDS["S1"], {"region_us": "fast"}, None)
    assert got == "fail" and why == ["measured has no number for region_us"]
