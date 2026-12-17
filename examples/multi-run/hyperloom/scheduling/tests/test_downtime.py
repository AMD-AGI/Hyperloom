# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How long a session was down, for the run that takes it up: from its last sign of life, which is its last
decision, or the clock its driver last wrote beside the decision log when that is later."""

from __future__ import annotations

from pathlib import Path

from hyperloom_common.io import append_shared_jsonl
from hyperloom.scheduling.decisions import alive_file, downtime_until, note_alive

LAST_DECISION = 1000.0
NOW = 1300.0


def _log(tmp_path: Path) -> Path:
    path = tmp_path / "MB-decisions.jsonl"
    for at in (400.0, LAST_DECISION):
        append_shared_jsonl(path, {"at": at, "kind": "judge", "reason": "applied", "branch": "", "detail": {}})
    return path


def test_a_session_that_was_stopped_was_down_since_its_last_decision(tmp_path: Path) -> None:
    path = _log(tmp_path)

    assert downtime_until(path, NOW) == NOW - LAST_DECISION, "a session that never wrote its clock"

    note_alive(path, LAST_DECISION - 20.0)  # the driver's last word before the stop, which the session decided after
    assert downtime_until(path, NOW) == NOW - LAST_DECISION


def test_a_session_that_was_killed_was_down_since_its_driver_last_wrote_its_clock(tmp_path: Path) -> None:
    path = _log(tmp_path)
    note_alive(path, LAST_DECISION + 240.0)  # it ran four minutes more and decided nothing, then was killed

    assert downtime_until(path, NOW) == NOW - LAST_DECISION - 240.0

    note_alive(path, NOW + 5.0)  # written on a node whose clock is ahead of the one that reads it
    assert downtime_until(path, NOW) == 0.0


def test_a_sign_of_life_that_does_not_read_as_a_time_is_passed_over(tmp_path: Path) -> None:
    path = _log(tmp_path)
    alive_file(path).write_text("not a time", encoding="utf-8")

    assert downtime_until(path, NOW) == NOW - LAST_DECISION
