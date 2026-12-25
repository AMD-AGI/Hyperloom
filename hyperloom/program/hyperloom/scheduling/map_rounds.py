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

:class:`RoundKeeper` is the explore loop's part of it, asked every tick. While a further round is still to come it has
the roster keep the agents' slots for that round (:meth:`~hyperloom.scheduling.roster.Roster.hold_round`): a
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

    def needs_seconds(self, margin: float) -> float:
        """The least of EXPLORE a further round opens into: its dossier pass, one iteration of an agent, and ``margin``,
        how long before EXPLORE's end an agent stops for its keep to be judged. That is what a share must have left to
        open, after a pass that takes all its time: a round opened into less could open none. A share with no least time
        opens whatever is left, and then the pass is all a round needs."""

        return self.dossier_seconds + (self.share_seconds + margin if self.share_seconds else 0.0)


class RoundKeeper:
    """Keeps the slots of a session's further map rounds and opens each; nothing in a session of one round."""

    def __init__(self, context: SchedulerContext, branches: BranchControl) -> None:
        self._roster = context.roster
        self._desk = context.desk
        self._decisions = context.decisions
        self._clock = context.clock
        self._blackboard = context.blackboard
        self._branches = branches
        self._late = False

    def begin(self) -> None:
        """EXPLORE starts, or starts again in a session taken up: the agents' branches open anew, so nothing is kept
        until they have (:meth:`keep`)."""

        self._roster.hold_round(0)

    async def tick(self, rounds: MapRounds, explore_end: float) -> bool:
        """Keep the next round's slots, or open that round once the agents' branches of the one before have all ended,
        and no share of it waits in the desk's queue; whether a round opened. ``explore_end`` is when EXPLORE ends
        now."""

        if not await self.keep(rounds, explore_end):
            return False
        waits = any(pending.origin is BranchOrigin.SHARE for pending in self._desk.pending())
        if waits or self._roster.agents_slots() or self._roster.open_refusal(BranchOrigin.AGENT):
            return False
        return await self._open(rounds, explore_end)

    async def keep(self, rounds: MapRounds, explore_end: float) -> bool:
        """Keep the next round's slots while one is to come and EXPLORE has the time for it; whether it has. Asked
        before the opening batch too, which in a session taken up after its agents were done would take them all."""

        slots = self._slots(rounds)
        if not slots:
            self._roster.hold_round(0)
            return False
        left, needs = explore_end - self._clock.now(), rounds.needs_seconds(await self._margin())
        if left < needs:
            self._too_late(rounds, left, needs)
            return False
        self._roster.hold_round(slots)
        return True

    def _slots(self, rounds: MapRounds) -> int:
        """How many slots the next round's branches take; none without a round to come."""

        return len(rounds.agents) if 1 + self._roster.rounds.opened < rounds.rounds else 0

    async def _margin(self) -> float:
        """How long before EXPLORE's end a share's agent stops, as the share itself reckons it. The tests in flight now
        are left out: they are over by the time a pass has ended."""

        from hyperloom.specialist.autonomous_session import CUTOFF_SECONDS, collection_margin

        records = (await self._blackboard.snapshot()).records
        return collection_margin([record for record in records if not record.in_flight], CUTOFF_SECONDS)

    async def _open(self, rounds: MapRounds, explore_end: float) -> bool:
        """Open the next round's mapping branch from the integration head. The round counts before its branch starts,
        since the branch reads the record of its own round as soon as it runs (:mod:`.made_map`). A branch whose start
        failed is a round spent, as a first round's would be; one the roster refused is not."""

        head = await self._branches.integration_head()
        number = 1 + self._roster.count_round(1)
        opened = await self._branches.open_map_branch(rounds.agents, head, explore_end)
        if not opened:
            self._roster.count_round(-1)
            return False
        self._roster.hold_round(self._slots(rounds))
        detail = {"round": number, "of": rounds.rounds, "start_commit": head, "agents": list(rounds.agents)}
        self._decisions.record(Decision(DecisionKind.SHARE, ROUND_OPENED, opened[0].branch, detail))
        return True

    def _too_late(self, rounds: MapRounds, left: float, needs: float) -> None:
        """Give the kept slots back, as no further round opens in what is left of EXPLORE, and say so once."""

        self._roster.hold_round(0)
        if self._late:
            return
        self._late = True
        detail = {
            "round": 2 + self._roster.rounds.opened,
            "of": rounds.rounds,
            "explore_left_seconds": round(left),
            "needs_seconds": round(needs),
        }
        self._decisions.record(Decision(DecisionKind.SHARE, ROUND_TOO_LATE, INTEGRATION_BRANCH, detail))


__all__ = ["ROUND_OPENED", "ROUND_TOO_LATE", "MapRounds", "RoundKeeper"]
