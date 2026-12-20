# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A standalone session's time budget survives a resume."""

from __future__ import annotations

import json

from arbor import master


def test_the_spent_time_is_kept_and_read_back(tmp_path):
    assert master._spent(tmp_path) == 0.0                       # a fresh session has spent nothing
    master._record_spent(tmp_path, 8 * 3600 + 38 * 60)          # a run that died after 8 h 38 min
    assert master._spent(tmp_path) == 31080.0
    assert json.loads((tmp_path / master.CLOCK_FILE).read_text())["spent_s"] == 31080.0
    assert not list(tmp_path.glob(".*.tmp"))                    # written whole, by a rename


def test_a_broken_clock_counts_nothing(tmp_path):
    (tmp_path / master.CLOCK_FILE).write_text("not json")
    assert master._spent(tmp_path) == 0.0
    (tmp_path / master.CLOCK_FILE).write_text(json.dumps({"spent_s": -5}))
    assert master._spent(tmp_path) == 0.0
    master._record_spent(tmp_path / "gone", 10)                 # a session that cannot be written: said, not raised
