# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How the loop moves between exploiting and diversifying: stalls, flat marginal-gain windows and empty-diff streaks."""

from __future__ import annotations

from kernelforge.tests.workflows.forge_loop.iteration._iteration_loop import lane_agents

import asyncio

import pytest

from kernelforge.workflows.forge_loop.campaign.run_state import (
    LoopStateStore,
)
from kernelforge.workflows.forge_loop.iteration.iteration_types import WindowGain
from kernelforge.workflows.forge_loop.search.search_policy import (
    NO_CHANGES_STREAK_WINDOW,
)
from kernelforge.workflows.forge_loop.iteration import iteration_phases
from kernelforge.tests.workflows.forge_loop.iteration._iteration_loop import (
    _make_loop,
    _unused_supervisor,
)


def test_a_window_gain_is_never_both_a_ratio_and_a_reason():
    """The two fields are exclusive, so neither can be read as the other."""
    with pytest.raises(ValueError, match="either a ratio or a reason"):
        WindowGain(ratio=None, unavailable=None)
    with pytest.raises(ValueError, match="either a ratio or a reason"):
        WindowGain(ratio=0.02, unavailable="short_window")


def test_an_outage_run_cannot_push_the_first_empty_diff_out_of_the_window(
    tmp_path,
    monkeypatch,
):
    """The streak window counts outcomes, so outages cannot exhaust it.

    An iteration writes several events, so a window measured in raw log events
    covers only a handful of iterations: five interleaved outages would push the
    first empty diff out of it and silently disable the escalation. The streak
    is rebuilt from that same log rather than carried in a schema field, so what
    each session saw is asserted directly.
    """
    loop, workspace = _make_loop(tmp_path, monkeypatch, session_count=8)
    plan = "fuse the two passes"
    observed_modes = []
    observed_streaks = []

    async def outage_agent(_kernel_path, _history, session_sink):
        session_sink["plan"] = plan
        observed_modes.append(loop.run_state.search_mode)
        observed_streaks.append(loop._consecutive_no_changes(loop.state_store.recent_results(NO_CHANGES_STREAK_WINDOW)))
        if 1 <= len(loop.results) <= 5:
            session_sink["end_reason"] = iteration_phases.EXHAUSTED_END_REASON
            return "agent session ended with an API error"
        return "No source change was needed."

    asyncio.run(loop.run(lane_agents(outage_agent, supervisor_fn=_unused_supervisor)))

    reopened = LoopStateStore(str(workspace))
    live = reopened.load()
    events = reopened.read_events()
    decisions = [event.get("decision") for event in events if event.get("type") == "iteration_result"]
    resumed_streak = loop._consecutive_no_changes(reopened.recent_results(NO_CHANGES_STREAK_WINDOW))

    assert decisions == ["NO_CHANGES"] + ["API_ERROR"] * 5 + ["NO_CHANGES"] * 2
    # Without this the run would not exercise the distinction: a window counted
    # in raw events would still have held every outcome.
    assert len(events) > NO_CHANGES_STREAK_WINDOW
    # The last session is the whole point: it reached two only because the first
    # empty diff was still inside the window after five outages, and because the
    # outages neither reset it nor counted toward it.
    assert observed_streaks == [0, 1, 1, 1, 1, 1, 1, 2]
    assert observed_modes[-1] == "DIVERSIFY"
    assert live.search_reason_codes == ["REPEATED_NO_CHANGES"]
    # Reading the same log back reaches the same verdict for the mode the run
    # now sits in: the escalation moved it to DIVERSIFY, under which only the
    # last iteration's empty diff has been observed.
    assert resumed_streak == 1
