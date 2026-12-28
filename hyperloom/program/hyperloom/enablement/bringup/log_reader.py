# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read a bring-up attempt's server log whole, telling a log never written from one that could not be read."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

#: A log that exists but could not be read back.
DEGRADED_UNREADABLE = "observation_unreadable"


@dataclass(frozen=True)
class BringupLog:
    """One bring-up log as far as it could be read.

    Attributes:
        text: The decoded log; empty when no log was written and empty when
            the log could not be read.
        degraded: Empty when the read answered for the log's contents; :data:`DEGRADED_UNREADABLE` when a log that
            exists could not be read back.
    """

    text: str
    degraded: str = ""


def read_bringup_log(path: Path) -> BringupLog:
    """Read a server log whole for bring-up classification.

    Neither what the ladder looks for nor where it lies is bounded: a build that
    logs per kernel shape pushes the later milestones megabytes in, and a worker's
    root traceback can sit megabytes above the engine-dead consequence that ends
    the log. The read is linear in the log's size, so callers run it off the
    event loop.

    A log that was never written and a log the mount refuses to serve are
    different answers, and both are answers: an ESTALE or EIO on the session
    mount degrades the observation rather than costing the round.

    Args:
        path: The log file to read.

    Returns:
        BringupLog: The decoded text and the degraded outcome when a log that
        exists could not be read.
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return BringupLog("")
    except OSError as exc:
        log.warning("bringup: server log %s could not be read (%s)", path, exc)
        return BringupLog("", DEGRADED_UNREADABLE)
    return BringupLog(data.decode("utf-8", "replace"))


__all__ = ["DEGRADED_UNREADABLE", "BringupLog", "read_bringup_log"]
