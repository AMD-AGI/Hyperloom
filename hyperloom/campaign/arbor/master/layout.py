# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Master: what every part of the master names: its logger, the literals, the clock's file.

A part of ``arbor.master``, which gives every name here back; import from there.
"""

from __future__ import annotations

import logging
from arbor import component


#: Named so because functions here have a ``log`` of their own (a workspace's git log).
# The entry's name, as before the module was a package: a part's own would be another logger.
_logger = logging.getLogger("arbor.master")

#: The attribute of a component block that holds a host's deadline.
_DEADLINE_ATTR = "deadline"
#: The exit's reason when a host's deadline ended the run.
_DEADLINE_REASON = "deadline"
#: The command a run was started by, when it is not the master's own.
_RUN_COMMAND = "run"
#: An objective's direction, as a pack writes it.
_MAXIMIZE = "max"
_MINIMIZE = "min"
#: The file in the session that says why a run stopped.
_ABORTED_FILE = "ABORTED.md"
#: Seconds in a minute.
_MINUTE_S = 60
_MINUTE_S_FLOAT = 60.0
_BASH = "bash"
#: A bench result's status when the bench gave no reading.
_BENCH_FAILED = "failed"
#: The group's write bit of a umask.
_GROUP_WRITE = 0o020
#: The journal's kind for a lifecycle event, as lifecycle.last reads it.
_EVENT_KIND = "event"
_UTF8 = "utf-8"
#: The time in the name of an ABORTED.md that is set aside.
_STAMP = "%Y%m%dT%H%M%SZ"
#: What a pending round end comes to: the run goes on, hands off, stops or exits.
_HANDOFF_OUTCOME = "handoff"
_EXIT_OUTCOME = "exit"
_STOP_OUTCOME = "stop"
_PENDING_OUTCOME = "pending"
#: A step's kinds: the loop ends, or runs an iteration.
_STEP_EXIT = "exit"
_STEP_RUN = "run"
#: The exit's reason when the campaign ended by itself.
_DONE_REASON = "done"
#: The attribute of the parsed arguments that says the master deals its map.
_DEAL_OPTION = "deal"

#: <session>/: the Arbor time a standalone session has spent, so a resume counts it against time_budget_minutes.
CLOCK_FILE = component.CLOCK_FILE
BUDGET_SAID = component.BUDGET_SAID
