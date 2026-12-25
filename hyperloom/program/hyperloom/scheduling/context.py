# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What every part of one session's scheduler shares: :class:`SchedulerContext`."""

from __future__ import annotations

from dataclasses import dataclass, field

from hyperloom.contracts.fork import ReservedBranches
from hyperloom.contracts.blackboard import Blackboard
from hyperloom.session.clock import Clock
from hyperloom.scheduling.decisions import DecisionLog
from hyperloom.scheduling.forks import ForkDesk
from hyperloom.session.layout import SessionLayout
from hyperloom.scheduling.placement import HomeOnly, Places
from hyperloom.session.processes import ProcessRegistry
from hyperloom.scheduling.roster import Roster


@dataclass(frozen=True)
class SchedulerContext:
    """One session's scheduler state and services: the session directory, the roster, the scheduler's blackboard
    handle, the decision log, the registry of every process the session starts, the clock it runs on, the fork
    desk that admits and queues the rule gate's branch requests onto the roster, the rule gate's side of the
    branches the desk reserved, which lands each admitted fork and records each voided fork and repair, and the
    places an agent's branch can run on (:mod:`~hyperloom.scheduling.placement`): the session's own node alone,
    unless the session was given more."""

    layout: SessionLayout
    roster: Roster
    blackboard: Blackboard
    decisions: DecisionLog
    processes: ProcessRegistry
    clock: Clock
    desk: ForkDesk
    reserved: ReservedBranches
    places: Places = field(default_factory=HomeOnly)


__all__ = ["SchedulerContext"]
