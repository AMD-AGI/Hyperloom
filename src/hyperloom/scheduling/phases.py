# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's phases, as the entries of its flow (:mod:`.session_flow`).

PRELUDE, the map, EXPLORE and FINAL each run as one job of the session's flow, awaited in the session's own task.
The flow's record says which phase the session is in and how each ended; the phase itself is what it was. An entry
gives the outcome the session ends with, or ``None`` when the phase after it is to run.

:class:`SessionPhases` is the part of :class:`~hyperloom.scheduling.lifecycle.Session` that holds them. It reads
what the session built when it was made, and keeps between two phases what the later one needs of the earlier.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from hyperloom.blackboard.codec import encode
from hyperloom.scheduling import session_flow
from hyperloom.scheduling.budget import explore_gpu_seconds
from hyperloom.scheduling.decisions import Decision, DecisionKind
from hyperloom.scheduling.explore import ExploreWindow
from hyperloom.scheduling.final import FinalCandidates, session_candidates
from hyperloom.scheduling.policy import SCHEDULING_POLICY
from hyperloom.scheduling.prelude import PreludeFailed, PreludeResult
from hyperloom.scheduling.review import ReviewRejected
from hyperloom.scheduling.session_types import SessionOutcome
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.workflow import driver
from hyperloom.workflow.awaited import Awaited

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


async def _as_job(entry: Callable[[], Awaitable[SessionOutcome | None]], ended: list[SessionOutcome], out: Path) -> int:
    """Run a phase as a job of the session's flow. A phase that ended the session leaves the reason in its folder,
    and its outcome in ``ended``."""

    outcome = await entry()
    if outcome is not None:
        ended.append(outcome)
        session_flow.leave_ending(out, outcome.stop_reason.value, outcome.error)
    return 0


class SessionPhases:
    """The phases of one session. Everything an entry reads is the session's own, built when the session was made;
    ``_rooted``, ``_opening`` and ``_explored`` are what one phase leaves for the next."""

    _rooted: PreludeResult
    _opening: AgentBranches
    _explored: SessionStopReason

    async def _phases(self, budget: SessionBudget) -> SessionOutcome:
        """The session's phases as the jobs of its flow, each awaited here, in this task: a stop cancels the phase
        in flight as it always did, and a phase's error is the session's. The outcome is that of the phase that
        ended the session."""

        ended: list[SessionOutcome] = []
        entries = {
            session_flow.PRELUDE: self._enter_prelude,
            session_flow.MAP: self._enter_map,
            session_flow.EXPLORE: partial(self._enter_explore, budget),
            session_flow.FINAL: self._enter_final,
        }
        jobs = Awaited({name: partial(_as_job, entry, ended) for name, entry in entries.items()})
        flow = session_flow.open_flow(self._layout.flow)
        # The session holds its directory by its own rules, so the flow's driver takes no lock of its own.
        code = await jobs.drive(partial(driver.more, driver.passes(flow, jobs)))
        if code or not ended:
            raise RuntimeError(f"the session's flow ended with {code} before a phase ended the session")
        return ended[-1]

    async def _enter_prelude(self) -> SessionOutcome | None:
        """PRELUDE: the toolbox started, the session rooted with its baseline, its playbook and its policy versions
        recorded. A failed PRELUDE ends the session."""

        await self._toolbox.start()
        await self._branches.push_quota()
        self._phase(session_flow.PRELUDE)
        self._decisions.record(
            Decision(DecisionKind.PRELUDE, "scheduling policy", detail={"values": dict(SCHEDULING_POLICY)})
        )
        try:
            self._rooted = await self._root_session()
        except PreludeFailed as exc:
            return SessionOutcome(SessionStopReason.PRELUDE_FAILED, None, None, str(exc))
        await self._adopt_playbook()
        await self._record_versions()
        return None

    async def _enter_map(self) -> SessionOutcome | None:
        """The map: which agents open a branch at once, and each one's share of the directions. A run asked to stop
        once its component agents' directions are mapped ends here, and so does one whose map a person rejected."""

        if self._settings.stop_after_map:
            # Its stop is the review point: the map is kept and reviewed offline, so the session does not pause.
            return await self._stop_after_map(self._rooted)
        return await self._mapped(self._rooted)

    async def _mapped(self, prelude: PreludeResult) -> SessionOutcome | None:
        self._prelude = prelude
        try:
            self._opening = await self._agent_branches(prelude)
        except ReviewRejected as exc:
            logger.info("the agent map was rejected at its review: %s", exc)
            return SessionOutcome(SessionStopReason.REVIEW_REJECTED, None, None, "")
        return None

    async def _enter_explore(self, budget: SessionBudget) -> SessionOutcome | None:
        """EXPLORE, up to the end the budget and the cap give it. An EXPLORE that ran out of cards to measure on
        ends the session; any other leaves why it ended for FINAL."""

        prelude, opening = self._prelude, self._opening
        budget = self._budget or budget  # a review's pause moved the deadline
        final_cap = partial(self._final_cap, prelude.longest_root_test)
        cap = await final_cap()
        now = self._clock.now()
        explore_end = self._explore_end = budget.explore_end(now, prelude.longest_root_test, cap)
        detail = {"explore_cap": cap} if math.isfinite(cap) else {}
        self._phase(session_flow.EXPLORE, explore_end=explore_end, **detail)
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
            final_cap,
            source_changes=self._settings.source_changes,
            rounds=await self._map_rounds(),
        )
        reason = await self._explorer().run(window)
        if reason is SessionStopReason.NO_MEASUREMENT_CARDS:
            return SessionOutcome(reason, None, None, NO_CARDS_LEFT)
        self._explored = reason
        return None

    async def _enter_final(self) -> SessionOutcome:
        """FINAL over the candidates the session has now; the session ends for the reason EXPLORE ended."""

        return await self._final(await self._final_candidates(), self._explored)

    async def _explore_and_final(self, prelude: PreludeResult, budget: SessionBudget) -> SessionOutcome:
        """The map, EXPLORE and FINAL of a session taken up again, whose PRELUDE landed in an earlier run: one after
        the other, outside the flow."""

        ended = await self._mapped(prelude)
        if ended is None:
            ended = await self._enter_explore(budget)
        return ended if ended is not None else await self._enter_final()

    async def _root_session(self) -> PreludeResult:
        """PRELUDE: the root commit with its baseline, the commit EXPLORE opens on and the warm-start leads every
        specialist is briefed on."""

        prelude = await self._prelude.root(self._settings.workload, self._base_image_digest)
        self._briefs.warm = prelude.warm_leads
        self._briefs.references = await asyncio.to_thread(self._reference_leads, prelude.profile)
        return prelude

    async def _final(self, candidates: FinalCandidates, reason: SessionStopReason) -> SessionOutcome:
        self._in_final = True
        self._phase(session_flow.FINAL, candidates=encode(candidates.each))
        final = await self._selector.select(candidates)
        self._decisions.record(Decision(DecisionKind.FINAL, final.reason, detail={"chosen": encode(final.chosen)}))
        return SessionOutcome(reason, final, None, "")

    async def _final_cap(self, test_seconds: float) -> float:
        """:attr:`_explore_cap` of the FINAL the session would run now, one test taking ``test_seconds``."""

        if self._explore_cap is None:
            return math.inf
        return self._explore_cap(await self._selector.planned_work(await self._final_candidates(), test_seconds))

    async def _final_candidates(self) -> FinalCandidates:
        return await session_candidates(self._blackboard, self._repo, self._settings.workload.metric)

    def _phase(self, name: str, **detail: object) -> None:
        self._decisions.record(Decision(DecisionKind.PHASE, name, detail=detail))


__all__ = ["NO_CARDS_LEFT", "AgentBranches", "SessionPhases"]
