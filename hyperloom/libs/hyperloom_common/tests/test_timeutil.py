# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from hyperloom_common.timeutil import iso_z, now_iso


def test_now_iso_z_suffix():
    assert now_iso(z_suffix=True).endswith("Z")
    assert "+00:00" in now_iso()


class TestIsoZ:
    def test_none_and_empty(self):
        assert iso_z(None) == ""
        assert iso_z("") == ""
        assert iso_z("   ") == ""

    def test_z_suffix_second_precision(self):
        assert iso_z("2021-01-01T00:00:00.123456Z") == "2021-01-01T00:00:00Z"

    def test_offset_converted_to_utc(self):
        assert iso_z("2021-01-01T01:00:00+01:00") == "2021-01-01T00:00:00Z"

    def test_naive_assumed_utc(self):
        assert iso_z("2021-01-01T00:00:00") == "2021-01-01T00:00:00Z"

    def test_unparseable_returned_unchanged(self):
        assert iso_z("not-a-timestamp") == "not-a-timestamp"
