# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Dev sandbox lease limits and the capacity available for shared-card offers."""

from dataclasses import dataclass

from hyperloom.common.ports import DEV_SANDBOX_PORTS
from hyperloom.contracts.toolbox import QueueState

MINUTE = 60.0


@dataclass(frozen=True)
class DevLimits:
    """How many leases the session lends at once, how long one lasts and when the runtime takes it back; how long a
    call may hold the MCP request, which times out at 60 s; and the ports and CPU priority a lease's commands get."""

    cap: int = 0
    #: The cards a lease takes when the specialist names none; the hosted backend leases the session's TP only.
    cards: int = 1
    #: The most cards a lease asking for more than are free is given instead of a refusal.
    partial_cards: int = 4
    max_s: float = 1800.0
    #: The hard limit on a long lease (a Forge fusion or rewrite), including all shared renewals.
    long_max_s: float = 6 * 3600.0
    #: How often a held lease's Forge spend is charged, so the session's dollar cap sees it during a long lease.
    spend_s: float = 60.0
    queued_s: float = 300.0
    cooldown_s: float = 600.0
    #: How long a lease given back is held for the first branch in line before it passes to the next.
    hold_s: float = 300.0
    #: Only a local single-card session can lend its idle measurement card (``BranchLeases.shares``).
    shared: bool = False
    shared_slice_s: float = 5 * MINUTE
    #: Includes queue detection and the local sandbox's SIGTERM-to-SIGKILL grace.
    shared_grace_s: float = MINUTE
    idle_s: float = 600.0
    idle_running_s: float = 900.0
    #: How long a lease call waits for its sandbox before it answers that the sandbox is starting.
    lease_wait_s: float = 45.0
    run_s: float = 40.0
    read_s: float = 40.0
    read_poll_s: float = 0.5
    poll_s: float = 5.0
    #: The range the measurement's port picker never draws from.
    port: int = DEV_SANDBOX_PORTS.start
    ports: int = 10
    niceness: int = 10

    @property
    def slots(self) -> int:
        """The configured cap cannot create a second slot on a single shared card."""
        return min(1, self.cap) if self.shared else self.cap

    @property
    def short_max_s(self) -> float:
        """A short request never renews, so on a shared card it lasts at most one slice."""
        return min(self.max_s, self.shared_slice_s) if self.shared else self.max_s


def shared_card_idle(state: QueueState) -> bool:
    """An empty queue alone does not rule out a lease still draining on the driver."""
    return state.idle_test_slots > 0 and not (state.running or state.queued or state.pending_build_by_branch)
