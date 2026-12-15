# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A running session writes its clock beside its decision log while its flow is driven, so that a run which takes
it up after a kill does not give it back the time since its last decision as time it was down."""

from __future__ import annotations

from pathlib import Path

from hyperloom.scheduling.decisions import ALIVE_SECONDS, alive_file, downtime_until
from hyperloom.tests.test_session_in_legs import GRACE, _handed_over, _leg
from hyperloom.tests.test_skeleton import DOWNTIME_SECONDS, START, _decisions, _stage


async def test_a_session_writes_its_clock_while_its_flow_is_driven_and_its_stop_is_its_last_sign_of_life(
    tmp_path: Path,
) -> None:
    stage, hand_off = _stage(tmp_path), START + 1000.0

    _, outcome = await _leg(stage, hand_off)

    assert _handed_over(outcome)
    written = float(alive_file(stage.layout.decisions).read_text(encoding="utf-8"))
    stopped = float(str(_decisions(stage)[-1]["at"]))
    assert START < written <= stopped, "the driver wrote it, and the stop was decided after"
    assert stopped - written <= ALIVE_SECONDS + GRACE, "it was written until the flow's drive ended"
    # A session that stopped is down from its stop, as before.
    assert downtime_until(stage.layout.decisions, stopped + DOWNTIME_SECONDS) == DOWNTIME_SECONDS
