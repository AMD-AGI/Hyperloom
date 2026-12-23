# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's phases: PRELUDE, the map, EXPLORE and FINAL, of a first run and of a run that takes a session up.

:class:`SessionPhases` is the part of :class:`~hyperloom.scheduling.lifecycle.Session` that holds them. It reads
what the session built when it was made.
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import TYPE_CHECKING, NamedTuple

from hyperloom.blackboard.codec import encode
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import LineageEvent
from hyperloom.contracts.blackboard.vocab import LineageKind
from hyperloom.scheduling.budget import explore_gpu_seconds
from hyperloom.scheduling.decisions import Decision, DecisionKind
from hyperloom.scheduling.explore import ExploreWindow
from hyperloom.scheduling.final import FinalCandidates, session_candidates
from hyperloom.scheduling.policy import SCHEDULING_POLICY
from hyperloom.scheduling.prelude import PreludeFailed, PreludeResult
from hyperloom.scheduling.review import ReviewRejected
from hyperloom.scheduling.session_types import SessionOutcome
from hyperloom.scheduling.stops import SessionStopReason

if TYPE_CHECKING:
    from hyperloom.scheduling.budget import SessionBudget

logger = logging.getLogger(__name__)

NO_CARDS_LEFT = "the toolbox has fewer usable cards than one test needs, so FINAL could not run"


class AgentBranches(NamedTuple):
    """The agents EXPLORE opens a branch for at once, each one's share of the directions, and the component agents a
    mapping branch maps for (empty for none)."""

    agents: tuple[str, ...]
    plans: tuple[str, ...]
    map_for: tuple[str, ...] = ()


class SessionPhases:
    """The phases of one session. Everything they read is the session's own, built when the session was made."""

    async def _phases(self, budget: SessionBudget) -> SessionOutcome:
        await self._toolbox.start()
        await self._branches.push_quota()
        self._phase("prelude")
        self._decisions.record(
            Decision(DecisionKind.PRELUDE, "scheduling policy", detail={"values": dict(SCHEDULING_POLICY)})
        )
        try:
            prelude = await self._root_session()
        except PreludeFailed as exc:
            return SessionOutcome(SessionStopReason.PRELUDE_FAILED, None, None, str(exc))
        await self._record_versions()
        if self._settings.stop_after_map:
            # Its stop is the review point: the map is kept and reviewed offline, so the session does not pause.
            return await self._stop_after_map(prelude)
        return await self._explore_and_final(prelude, budget)

    async def _resumed_phases(self, budget: SessionBudget, ended: SessionStopReason) -> SessionOutcome:
        await self._take_up(ended)
        await self._stopper.end_exploration(ended)
        if self._roster.reopen():
            reopen = LineageEvent(LineageKind.REOPEN, INTEGRATION_BRANCH, reason=f"resumed after {ended.value}")
            await self._blackboard.record_lineage(reopen)
        await self._branches.push_quota()
        prelude = await self._prelude.landed()
        self._briefs.references = await asyncio.to_thread(self._reference_leads, prelude.profile)
        await self._record_versions()
        return await self._explore_and_final(prelude, budget)

    async def _explore_and_final(self, prelude: PreludeResult, budget: SessionBudget) -> SessionOutcome:
        self._prelude = prelude
        try:
            opening = await self._agent_branches(prelude)
        except ReviewRejected as exc:
            logger.info("the agent map was rejected at its review: %s", exc)
            return SessionOutcome(SessionStopReason.REVIEW_REJECTED, None, None, "")
        budget = self._budget or budget  # a review's pause moved the deadline
        now = self._clock.now()
        explore_end = self._explore_end = budget.explore_end(now, prelude.longest_root_test)
        self._phase("explore", explore_end=explore_end)
        window = ExploreWindow(
            prelude.root_commit,
            prelude.start_commit,
            explore_end,
            budget.deadline,
            prelude.longest_root_test,
            explore_gpu_seconds(self._settings.max_gpu_hours),
            self._settings.max_llm_usd or math.inf,
            self._settings.user_directions,
            opening.agents,
            opening.plans,
            opening.map_for,
            source_changes=self._settings.source_changes,
        )
        reason = await self._explorer().run(window)
        if reason is SessionStopReason.NO_MEASUREMENT_CARDS:
            return SessionOutcome(reason, None, None, NO_CARDS_LEFT)
        return await self._final(await self._final_candidates(), reason)

    async def _root_session(self) -> PreludeResult:
        """PRELUDE: the root commit with its baseline, the commit EXPLORE opens on and the warm-start leads every
        specialist is briefed on."""

        prelude = await self._prelude.root(self._settings.workload, self._base_image_digest)
        self._briefs.warm = prelude.warm_leads
        self._briefs.references = await asyncio.to_thread(self._reference_leads, prelude.profile)
        return prelude

    async def _final(self, candidates: FinalCandidates, reason: SessionStopReason) -> SessionOutcome:
        self._in_final = True
        self._phase("final", candidates=encode(candidates.each))
        final = await self._selector.select(candidates)
        self._decisions.record(Decision(DecisionKind.FINAL, final.reason, detail={"chosen": encode(final.chosen)}))
        return SessionOutcome(reason, final, None, "")

    async def _final_candidates(self) -> FinalCandidates:
        return await session_candidates(self._blackboard, self._repo, self._settings.workload.metric)

    def _phase(self, name: str, **detail: object) -> None:
        self._decisions.record(Decision(DecisionKind.PHASE, name, detail=detail))


__all__ = [
    "NO_CARDS_LEFT",
    "AgentBranches",
    "SessionPhases",
]
