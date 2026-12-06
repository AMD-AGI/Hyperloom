# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import pytest

from hyperloom_multibranch.contracts.toolbox import QueueState
from hyperloom_multibranch.training.toolbox import KeeperAction, keeper_action

IDLE = QueueState()
QUEUED = QueueState(queued_by_priority={0: 0, 1: 0, 2: 0, 3: 0, 4: 1})
RUNNING = QueueState(running_by_branch={"b01": 1})


@pytest.mark.parametrize(
    ("state", "filler", "idle_for", "began", "action"),
    [
        (IDLE, False, 130.0, True, KeeperAction.FILL),
        (IDLE, False, 60.0, True, KeeperAction.WAIT),
        (IDLE, False, 600.0, False, KeeperAction.WAIT),
        (RUNNING, False, 600.0, True, KeeperAction.WAIT),
        (QUEUED, False, 600.0, True, KeeperAction.WAIT),
        (QUEUED, True, 0.0, True, KeeperAction.YIELD),
        (RUNNING, True, 0.0, True, KeeperAction.WAIT),
    ],
    ids=[
        "idle-long-enough",
        "idle-briefly",
        "before-the-work-began",
        "a-test-runs",
        "a-test-waits",
        "filler-yields-to-queued-work",
        "filler-runs-alone",
    ],
)
def test_the_keeper_fills_an_idle_node_and_a_filler_yields_to_real_work(state, filler, idle_for, began, action):
    assert keeper_action(state, filler, idle_for, began, idle_seconds=120.0) is action
