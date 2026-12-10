# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The serial repair of one combo: one baseline, then one round at a time until it serves or nothing moves.

A round classifies where the accepted recipe stops, hands a specialist the mandate for that failure, takes what the
session delivers (a launch change, patches, setup commands, whole files), tests the accepted recipe with it and
grades the test (:class:`RoundOutcome`). An enabled round ends the repair; an advanced one is kept and the next round
starts from the deeper failure; a discarded one leaves the accepted recipe as it was. :data:`STALLED_ROUNDS`
discarded rounds in a row end it.

The driver stands on a :class:`Bench`: what measures a recipe and runs a specialist. It keeps no session of its own
beyond the accepted recipe the bench holds, so a run that is cut short starts over.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol

from hyperloom.bringup import check_environment, round_advanced, write_trees
from hyperloom.bringup.launch import LaunchNotHandedOver, measured_base
from hyperloom.bringup.mandate import build_mandate
from hyperloom.bringup.trees import TreeIdentity, tree_roots
from hyperloom.common.bringup import BootObservation
from hyperloom.contracts.recipe import Recipe, RecipeDelta
from hyperloom_common.jsonio import read_json_strict
from hyperloom_multibranch.enablement.artifacts import ArtifactRefused, artifact_changes
from hyperloom_multibranch.enablement.deliverable import Deliverable
from hyperloom_multibranch.enablement.grading import Graded, Records, TestRun, grade_test
from hyperloom_multibranch.enablement.in_place import Replaced, change_in_place, restore
from hyperloom_multibranch.enablement.setup_commands import SetupRunner
from hyperloom_multibranch.enablement.verdict import Origin, StopReason, Verdict
from hyperloom_multibranch.scheduling.settings import Workload
from inference_suite.contracts import BaseLaunch
from inference_suite.contracts.launch import Launch
from inference_suite.contracts.layout import LAUNCH_FILE

log = logging.getLogger(__name__)

#: Discarded rounds in a row before the repair gives up, as many as ``hyperloom optimize`` allowed its lane.
STALLED_ROUNDS = 8
_PATCH, _ARTIFACTS, _SETUP = "patch", "kept_artifacts", "setup_commands"


class RoundOutcome(Enum):
    """What the gate makes of a test: the combo serves and meets the floor; it stops deeper than before, so the
    change is kept; or neither, so the change is dropped."""

    ENABLED = "enabled"
    ADVANCED = "advanced"
    DISCARDED = "discarded"


def grade(before: BootObservation | None, after: Graded) -> RoundOutcome:
    """The outcome of a round whose test is ``after``, against where the accepted recipe stopped ``before`` it."""
    if after.passed:
        return RoundOutcome.ENABLED
    return RoundOutcome.ADVANCED if round_advanced(before, after.observation) else RoundOutcome.DISCARDED


class Bench(Protocol):
    """What the driver repairs on: it tests the accepted recipe with a change, folds a kept change into it, runs one
    specialist session on it, and lays its patches over the installed packages."""

    @property
    def accepted(self) -> Recipe:
        """The root recipe with every kept change."""

    async def test(self, change: RecipeDelta) -> TestRun:
        """Measure the accepted recipe with ``change``."""

    async def keep(self, change: RecipeDelta) -> None:
        """Make ``change`` part of the accepted recipe."""

    async def author(self, round_number: int, task: str) -> Deliverable:
        """Run one specialist session on the accepted recipe, given ``task``, and return what it delivered."""

    def source_changed(self) -> None:
        """The installed packages changed under the bench: its copies of them are laid out again."""

    def land(self, backups: Path) -> None:
        """Lay the accepted recipe's patches over the installed packages, keeping what they replace in ``backups``;
        raises ``ValueError`` or ``OSError`` when they cannot be, with the packages as they were."""


@dataclass(frozen=True)
class Combo:
    """What is being enabled: the workload, and the source trees its failures are read against and its whole files
    may be written into."""

    workload: Workload
    trees: tuple[TreeIdentity, ...]


@dataclass(frozen=True)
class Ending:
    """How a run ended, and, for an enabled combo, the base launch and the recipe it hands over."""

    verdict: Verdict
    base: BaseLaunch | None = None
    recipe: Recipe | None = None


class _Stopped(Exception):
    """The repair cannot go on; carries why."""

    def __init__(self, reason: StopReason, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


class _Void(Exception):
    """The round's deliverable was not tested; the message says why."""


def _measured_launch(directory: Path | None) -> Launch:
    """The launch the test that landed in ``directory`` measured with, which every round of it shares."""
    found = sorted(directory.rglob(LAUNCH_FILE)) if directory is not None else []
    if not found:
        raise LaunchNotHandedOver(f"the passing test left no {LAUNCH_FILE} in {directory}")
    return Launch.from_document(read_json_strict(found[0]))


@dataclass
class Driver:
    """Repairs ``combo`` on ``bench``. ``work`` holds the files of its rounds, ``records`` what the gate observed,
    ``setup`` runs the rounds' setup commands, and ``stack_changed`` names the facts of the measured stack that differ
    from the ones the bench was built on, ``""`` when none does."""

    bench: Bench
    combo: Combo
    records: Records
    work: Path
    setup: SetupRunner
    stack_changed: Callable[[], str]
    _origin: Origin = field(default=Origin.NONE, init=False)
    _rounds: int = field(default=0, init=False)
    #: The test of the accepted recipe, and the last test that served.
    _last: Graded = field(default=Graded(), init=False)
    _served: Graded = field(default=Graded(), init=False)
    _note: str = field(default="", init=False)
    _setup_applied: bool = field(default=False, init=False)
    _kept: list[Replaced] = field(default_factory=list, init=False)
    _unsupported: list[Mapping[str, object]] = field(default_factory=list, init=False)

    async def run(self) -> Ending:
        """Try the baseline and repair it; returns once the combo is enabled or the repair stops."""
        fault = check_environment(model=self.combo.workload.model)
        if fault.terminal:
            return self.stopped(StopReason.ENVIRONMENT_FAULT, fault.detail)
        write_trees(self.combo.trees, self.records.directory)
        try:
            self._last = await self._graded(RecipeDelta())
            if self._last.refused:
                return self.stopped(StopReason.MEASUREMENT_FAILED, self._last.failure)
            if self._last.passed:
                return self._handed_over()
            self._origin = Origin.EVAL if self._last.served else Origin.BOOT
            log.info("enablement: the baseline does not pass (%s): %s", self._origin.value, self._last.failure)
            return await self._repaired()
        except _Stopped as stop:
            return self.stopped(stop.reason, str(stop))

    def stopped(self, reason: StopReason, detail: str) -> Ending:
        """End the run not enabled: the whole files its kept rounds installed are put back, and the verdict names
        what could not be."""
        restore(self._kept)
        self._kept.clear()
        return Ending(self._verdict(False, reason, detail, (_SETUP,) if self._setup_applied else ()))

    async def _repaired(self) -> Ending:
        stalled = 0
        while stalled < STALLED_ROUNDS:
            self._rounds += 1
            outcome = await self._round(self._rounds)
            if outcome is RoundOutcome.ENABLED:
                return self._handed_over()
            stalled = 0 if outcome is RoundOutcome.ADVANCED else stalled + 1
        return self.stopped(
            StopReason.ATTEMPTS_EXHAUSTED, f"{STALLED_ROUNDS} rounds in a row moved nothing: {self._last.failure}"
        )

    async def _round(self, number: int) -> RoundOutcome:
        delivered = await self.bench.author(number, self._task())
        self._unsupported += delivered.unsupported
        try:
            replaced = await self._prepared(number, delivered)
        except _Void as void:
            return self._discarded(number, str(void))
        try:
            after = await self._graded(delivered.change)
            outcome = grade(self._last.observation, after)
        except BaseException:
            restore(replaced)
            raise
        if outcome is RoundOutcome.DISCARDED:
            restore(replaced)
            return self._discarded(number, after.failure)
        await self.bench.keep(delivered.change)
        self._kept += replaced
        if replaced:
            self.bench.source_changed()
        self._last, self._note = after, ""
        log.info("enablement round %d: %s", number, outcome.value)
        return outcome

    async def _prepared(self, number: int, delivered: Deliverable) -> tuple[Replaced, ...]:
        """Change the environment as the round asks before its test: run its setup commands, then install its whole
        files, returned with what they replaced. Raises :class:`_Void` for a deliverable that is not tested."""
        requests = ", ".join(str(request["kind"]) for request in delivered.unsupported)
        if delivered.refusal:
            raise _Void(delivered.refusal)
        if delivered.changes_nothing:
            raise _Void(f"unsupported repair requested: {requests}" if requests else "the session delivered no change")
        if delivered.setup_commands:
            ran = await asyncio.to_thread(self.setup.run_round, number, delivered.setup_commands)
            await self._after_setup(ran.applied)
            if ran.failure:
                raise _Void(ran.failure)
        try:
            changes = artifact_changes(delivered.artifacts, sources=delivered.sources, targets=self._tree_roots())
            return change_in_place(changes, self.work / f"round-{number:03d}" / "replaced")
        except (ArtifactRefused, OSError) as exc:
            raise _Void(f"the round's whole files were not installed: {exc}") from exc

    async def _after_setup(self, applied: int) -> None:
        """Take in what ``applied`` setup commands changed: the bench lays its copies of the packages out again, and
        a stack that is no longer the measured one ends the repair."""
        if not applied:
            return
        self._setup_applied = True
        changed = await asyncio.to_thread(self.stack_changed)
        if changed:
            raise _Stopped(
                StopReason.STACK_CHANGED,
                f"a setup command replaced part of the stack the tests are measured on ({changed}); "
                "this environment no longer runs what the baseline was measured on",
            )
        self.bench.source_changed()

    def _task(self) -> str:
        """The mandate for where the accepted recipe stops, with where its test landed and what became of the round
        before."""
        workload = self.combo.workload
        mandate = build_mandate(workload.framework, workload.model, self._last.signature)
        landed = f"THE TEST THAT FAILED: {self._last.failure}\nITS OUTPUT: {self._last.directory}"
        return "\n\n".join(part for part in (mandate, landed, self._note) if part)

    def _tree_roots(self) -> Sequence[Path]:
        return [Path(root) for root in tree_roots(self.combo.trees)]

    async def _graded(self, change: RecipeDelta) -> Graded:
        run = await self.bench.test(change)
        graded = await asyncio.to_thread(grade_test, run, self.combo.workload, self.records)
        if graded.infra:
            raise _Stopped(StopReason.MEASUREMENT_FAILED, graded.failure)
        if graded.served:
            self._served = graded
        return graded

    def _discarded(self, number: int, why: str) -> RoundOutcome:
        log.info("enablement round %d: discarded: %s", number, why)
        self._note = f"THE PREVIOUS ROUND WAS DISCARDED: {why}"
        return RoundOutcome.DISCARDED

    def _handed_over(self) -> Ending:
        """The ending of an enabled combo: its accepted patches laid over the installed packages, and the launch its
        passing test measured with as a base that names what the run left in place."""
        recipe = self.bench.accepted
        kept = {_PATCH: any(c.patches for c in recipe.components), _ARTIFACTS: self._kept, _SETUP: self._setup_applied}
        left = tuple(kind for kind, there in kept.items() if there)
        try:
            base = measured_base(_measured_launch(self._last.directory), left)
            self.bench.land(self.work / "landed")
        except (OSError, ValueError) as exc:
            return self.stopped(StopReason.NOT_HANDED_OVER, f"the combo passes, but is not handed over: {exc}")
        return Ending(self._verdict(True, None, "", left), base, recipe)

    def _verdict(self, enabled: bool, reason: StopReason | None, detail: str, left: tuple[str, ...]) -> Verdict:
        return Verdict(
            enabled, self._origin, self._rounds, self._served.reading, reason, detail, tuple(self._unsupported), left
        )


__all__ = ["STALLED_ROUNDS", "Bench", "Combo", "Driver", "Ending", "RoundOutcome", "grade"]
