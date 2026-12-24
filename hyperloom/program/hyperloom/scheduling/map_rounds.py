# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Map rounds: once the agents' branches of a session have all ended, one more map and its branches.

A session's component agents work the directions of one map: the map is made, split into a share an agent, and each
share runs on a branch of its own until its agent ends. That is one map round, and a session runs one unless it is
given more (:class:`MapRounds`). A further round opens a mapping branch from the integration head as it stands once
the agents' branches of the round before have all ended. That head may not yet hold that round's keeps: a keep is
merged after tests of the merged head, and the round does not wait for them, so one still in those tests is not on
the head the round opens from. That branch maps there, and its shares are asked of the fork desk and open as
branches where it opened, all by the code that opens the first round's. So the map of a further round is reviewed
when the session reviews its maps, and a split that comes too late for the shares to run opens none. Every round is
inside the one EXPLORE: the specialists' branches and the integrator run across it.

:class:`RoundKeeper` is the explore loop's part of it, asked every tick. While a further round is still to come it
keeps the slots of the agents' branches for that round (:meth:`~hyperloom.scheduling.roster.Roster.hold_round`): a
slot an agent's branch leaves as it ends is free to no branch of the judge's, and to no fork or repair, which queue
behind it as behind a taken one. Once no agent's branch is left, none is held for and no share waits for a slot, it
opens the next round's mapping branch. A further round opens only while as much of EXPLORE is left as one needs
(:meth:`MapRounds.needs_seconds`); once less is left, the slots go back to every branch and the session ends EXPLORE
as one of a single round does. The roster's record carries the hold and how many further rounds opened, so a session
taken up again does not start its count over.

A session of one map round, which is every session that is not given more, holds nothing and opens nothing here.
"""

from __future__ import annotations

from dataclasses import dataclass

from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.vocab import BranchDriver
from hyperloom.scheduling.branches import BranchControl
from hyperloom.scheduling.context import SchedulerContext
from hyperloom.scheduling.decisions import Decision, DecisionKind
from hyperloom.scheduling.roster import BranchOrigin
from hyperloom.session.settings import SHARE_MINUTES

ROUND_OPENED = "map round opened"
ROUND_TOO_LATE = "no further map round: less of EXPLORE is left than one needs"


@dataclass(frozen=True)
class MapRounds:
    """How many map rounds a session runs, and what a further one takes: ``rounds``, a count, one unless the session
    is given more, and one for any count below it; ``agents``, the component agents a further round maps for, a
    branch each, none in a session without them; ``dossier_seconds``, how long a round's dossier pass may take; and
    ``share_seconds``, the least a share must have left to open, which is what one iteration of a component agent is
    taken to need (the session's ``agent_share_minutes``)."""

    rounds: int = 1
    agents: tuple[str, ...] = ()
    dossier_seconds: float = 0.0
    share_seconds: float = SHARE_MINUTES * 60.0

    def needs_seconds(self, test_seconds: float) -> float:
        """The least of EXPLORE a further round opens into: its dossier pass, one iteration of an agent, and one test
        of the workload (``test_seconds``), which a keep of that iteration takes to be judged. A round opened into
        less would hold its cards and land nothing."""

        return self.dossier_seconds + self.share_seconds + test_seconds


class RoundKeeper:
    """Keeps the slots of a session's further map rounds and opens each; nothing in a session of one round."""

    def __init__(self, context: SchedulerContext, branches: BranchControl) -> None:
        self._roster = context.roster
        self._desk = context.desk
        self._decisions = context.decisions
        self._clock = context.clock
        self._branches = branches
        self._late = False

    def begin(self) -> None:
        """EXPLORE starts, or starts again in a session taken up: the agents' branches open anew, so nothing is kept
        until the first tick finds what they take."""

        self._roster.hold_round(0)

    async def tick(self, rounds: MapRounds, explore_end: float, test_seconds: float) -> bool:
        """Keep the next round's slots, or open that round once the agents' branches of the one before have all ended;
        whether a round opened. ``explore_end`` is when EXPLORE ends now, ``test_seconds`` one test of the workload."""

        if not rounds.agents or 1 + self._roster.rounds.opened >= rounds.rounds:
            self._roster.hold_round(0)
            return False
        left = explore_end - self._clock.now()
        if left < rounds.needs_seconds(test_seconds):
            self._too_late(rounds, left, test_seconds)
            return False
        taken = self._agents_slots()
        self._roster.hold_round(len(rounds.agents) - taken)
        if taken or self._roster.open_refusal(BranchOrigin.AGENT):
            return False
        return await self._open(rounds, explore_end)

    def _agents_slots(self) -> int:
        """The slots the agents' branches of the round under way take or will take: each agent's branch that is
        admitted or running, each slot a mapping branch holds for a share it has still to ask for, and each share that
        waits in the desk's queue for a slot."""

        live = sum(1 for entry in self._roster.entries() if entry.counts_toward_cap and _agents(entry.origin))
        queued = sum(1 for pending in self._desk.pending() if _agents(pending.origin))
        return live + self._roster.held_for_shares() + queued

    async def _open(self, rounds: MapRounds, explore_end: float) -> bool:
        """Open the next round's mapping branch from the integration head. The round counts before its branch starts,
        since the branch reads the record of its own round as soon as it runs (:mod:`.made_map`), and its slots stay
        kept until the branch holds them. A branch whose start failed is a round spent, as a first round's would be;
        one the roster refused is not."""

        head = await self._branches.integration_head()
        number = 1 + self._roster.count_round(1)
        opened = await self._branches.open_map_branch(rounds.agents, head, explore_end)
        if not opened:
            self._roster.count_round(-1)
            return False
        self._roster.hold_round(0)
        detail = {"round": number, "of": rounds.rounds, "start_commit": head, "agents": list(rounds.agents)}
        self._decisions.record(Decision(DecisionKind.SHARE, ROUND_OPENED, opened[0].branch, detail))
        return True

    def _too_late(self, rounds: MapRounds, left: float, test_seconds: float) -> None:
        """Give the kept slots back, as no further round opens in what is left of EXPLORE, and say so once."""

        self._roster.hold_round(0)
        if self._late:
            return
        self._late = True
        detail = {
            "round": 2 + self._roster.rounds.opened,
            "of": rounds.rounds,
            "explore_left_seconds": round(left),
            "needs_seconds": round(rounds.needs_seconds(test_seconds)),
        }
        self._decisions.record(Decision(DecisionKind.SHARE, ROUND_TOO_LATE, INTEGRATION_BRANCH, detail))


def _agents(origin: BranchOrigin) -> bool:
    """Whether a branch of ``origin`` is an agent's: a named agent's, a mapping branch or a share."""

    return origin.driver is BranchDriver.AUTONOMOUS


__all__ = ["ROUND_OPENED", "ROUND_TOO_LATE", "MapRounds", "RoundKeeper"]
