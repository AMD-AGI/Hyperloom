# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A real child process that stops as a round does: when the action's published cancel scope is cancelled."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Sequence

from hyperloom.common.deadline import cancel_scope_listener
from hyperloom.rounds.subprocess_kill import ORCHESTRATOR_CANCELLED_RETURNCODE

_POLL_SECONDS = 0.05


def run_until_cancelled(cmd: Sequence[str], *, timeout_sec: float) -> int:
    """Run ``cmd`` in a session of its own and return its returncode, or ``ORCHESTRATOR_CANCELLED_RETURNCODE`` once
    the published cancel scope is cancelled. Its process group is killed before this returns, while it still listens.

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
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
