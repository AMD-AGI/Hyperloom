# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A real child process that stops as a round does: when the action's published cancel scope is cancelled."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Sequence

from hyperloom_common.proctree import collect_tree, kill_tree
from hyperloom.common.deadline import cancel_scope_listener
from hyperloom.rounds.subprocess_kill import ORCHESTRATOR_CANCELLED_RETURNCODE

_POLL_SECONDS = 0.05
_KILL_CONFIRM_SECONDS = 5.0


def run_until_cancelled(cmd: Sequence[str], *, timeout_sec: float) -> int:
    """Run ``cmd`` in a session of its own and return its returncode, or ``ORCHESTRATOR_CANCELLED_RETURNCODE`` once
    the published cancel scope is cancelled. Its process tree is killed, and seen gone, before this returns, while it
    still listens.

    Raises:
        subprocess.TimeoutExpired: When the child outlives ``timeout_sec``.
    """
    with cancel_scope_listener() as scope:
        proc = subprocess.Popen(list(cmd), start_new_session=True)
        try:
            deadline = time.monotonic() + timeout_sec
            while proc.poll() is None:
                if scope is not None and scope.cancelled:
                    return ORCHESTRATOR_CANCELLED_RETURNCODE
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(list(cmd), timeout_sec)
                time.sleep(_POLL_SECONDS)
            return proc.returncode
        finally:
            kill_tree(collect_tree([proc.pid]), grace_sec=_KILL_CONFIRM_SECONDS, confirm_sec=_KILL_CONFIRM_SECONDS)
            proc.wait()
