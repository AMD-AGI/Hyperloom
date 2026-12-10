# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The concurrency sweep ``hyperloom optimize`` runs once its session has closed.

The sweep holds the session's lock, so it refuses a session another process is running, and SIGINT or SIGTERM cancel
it: the points already measured stay in the report, which then reads ``cancelled``. It pins the session as the
process's current one, which every round resolves its frozen base from.
"""

from __future__ import annotations

import os
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from hyperloom.inference_optimizer.session.lock import SessionLock
from hyperloom.common.workspace import ENV_CURRENT_SESSION_DIR
from hyperloom.rounds.cancel_channel import CancelScope, use_cancel_scope

from .runner import run_conc_sweep


@contextmanager
def _cancelled_by_signals(scope: CancelScope) -> Iterator[None]:
    """Turn SIGINT and SIGTERM into a cancel of ``scope`` for the length of the block."""

    def on_signal(signum: int, _frame: object) -> None:
        scope.cancel(reason=signal.Signals(signum).name)

    previous = {signum: signal.signal(signum, on_signal) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler if handler is not None else signal.SIG_DFL)


async def sweep_session(session_dir: Path) -> dict[str, Any]:
    """Run the sweep of the session in ``session_dir`` under its lock; raises ``SessionAlreadyRunning``."""
    session_dir = session_dir.resolve()
    os.environ[ENV_CURRENT_SESSION_DIR] = str(session_dir)
    scope = CancelScope()
    with SessionLock(session_dir), use_cancel_scope(scope), _cancelled_by_signals(scope):
        return await run_conc_sweep(session_dir)


__all__ = ["sweep_session"]
