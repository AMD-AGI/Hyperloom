# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The ``kernel_check`` tool of a training session: a candidate's Primus-Turbo tests, run against its code on one card
while the node runs no test, and timed against its parent's code.

A specialist changing a kernel asks for it before it submits the candidate for measurement: the tests that compare the
kernels, forward and backward, against reference implementations run against the candidate's tree, staged as a test's
is, with the bench script's ``kernel_check`` mode. With ``timing`` (the default) the profiler records every GPU kernel
they run, and the same tests also run against the parent's tree on the same card, before and after the candidate's run
(the candidate's test files copied in, since the test is usually the candidate's own): the two parent runs bracket the
candidate's, so a drift of the card's clocks cancels and their difference is the noise a change must clear. The result
names each kernel whose time changed past it, so the specialist sees what the change is worth at the kernel before it
spends a measured test. The check waits for an idle slot
(:mod:`.idle_runs`). The confirming retest of a kernel change runs the same tests on the node it holds (:mod:`.executor`),
and a gain whose tests fail there is blocked; this tool is how a branch finds that out early, at no cost to measured time.
"""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from hyperloom.contracts.measurement import KernelCheck, MeasurementError
from hyperloom.contracts.recipe import RecipeError
from hyperloom_multibranch.toolbox.analysis import (
    KERNEL_CHECK_DELTA,
    KERNEL_CHECK_PARENT,
    KERNEL_CHECK_SELECTORS,
    KERNEL_CHECK_TIMING,
    KERNEL_CHECK_TOOL,
)
from hyperloom_multibranch.toolbox.tools.base import InvalidRequest, ToolFailure, ToolOutput, ToolRequest
from hyperloom_multibranch.toolbox.tools.kernel_shares import kernel_label
from hyperloom_multibranch.training.executor import KERNEL_CHECK, RESULT_FILE
from hyperloom_multibranch.training.idle_runs import Card, IdleRuns
from hyperloom_multibranch.training.backends import TURBO_ROOT
from hyperloom_multibranch.training.planner import TrainingJob

#: How the candidate of a check is planned: its parent commit and delta document in, its job out (raises RecipeError).
PlanCandidate = Callable[[str, Mapping[str, Any]], Awaitable[TrainingJob]]
KERNEL_TIMES_FILE = "kernel_times.json"
#: A kernel's time is reported as changed past this fraction and NOISE_MULTIPLE times the difference between the two
#: parent runs, when it takes at least MIN_SHARE of the tests' GPU time.
MIN_CHANGE = 0.05
NOISE_MULTIPLE = 2.0
MIN_SHARE = 0.01
TOP_CHANGES = 10


class KernelCheckTool:
    """Runs a candidate's kernel tests on a card of an idle node, and times them against its parent's."""

    name = KERNEL_CHECK_TOOL

    def __init__(self, plan: PlanCandidate, runs: IdleRuns) -> None:
        self._plan = plan
        self._runs = runs

    def validate(self, request: ToolRequest) -> None:
        if not isinstance(request.params.get(KERNEL_CHECK_DELTA), Mapping):
            raise InvalidRequest(f"{KERNEL_CHECK_TOOL} needs the candidate's {KERNEL_CHECK_DELTA}")

    async def run(self, request: ToolRequest, workdir: Path) -> ToolOutput:
        parent_commit = request.params[KERNEL_CHECK_PARENT]
        try:
            job = await self._plan(parent_commit, request.params[KERNEL_CHECK_DELTA])
            parent = await self._plan(parent_commit, {}) if request.params.get(KERNEL_CHECK_TIMING, True) else None
        except RecipeError as error:
            raise ToolFailure(f"the candidate cannot be planned: {error}") from error
        selectors = tuple(request.params.get(KERNEL_CHECK_SELECTORS) or job.kernel_tests)
        if not selectors:
            raise ToolFailure(f"name the Primus-Turbo tests to run in {KERNEL_CHECK_SELECTORS}: the delta writes none")

        async def check(card: Card) -> int:
            await self._runs.stage(card, job.patches)
            if parent is None:
                outcome = await self._runs.run(card, 0, KERNEL_CHECK, selectors, dict(job.envs), self._timeout)
                _keep(outcome.out_dir, workdir / "candidate", outcome.lost)
                return card.number
            tests = _test_files(card.staging, selectors)
            for step, side in enumerate(("parent-before", "candidate", "parent-after")):
                chosen = job if side == "candidate" else parent
                await self._runs.stage(card, chosen.patches)
                if chosen is parent:
                    for path, text in tests.items():
                        (card.staging / path).parent.mkdir(parents=True, exist_ok=True)
                        (card.staging / path).write_text(text)
                envs = {**chosen.envs, "HL_TIMING": "1"}
                outcome = await self._runs.run(card, step, KERNEL_CHECK, selectors, envs, self._timeout)
                _keep(outcome.out_dir, workdir / side, outcome.lost)
            return card.number

        number = await self._runs.on_cards(workdir.name, check)
        checked = _checked(workdir / "candidate" / RESULT_FILE)
        summary = f"{checked.passed} of {checked.tests} kernel tests passed on card {number}"
        if checked.failures:
            summary += f"; first failure: {checked.failures[0]}"
        result: dict[str, Any] = {
            "kernel_check": checked.to_document(),
            "selectors": list(selectors),
            "output_dir": str(workdir),
        }
        if parent is not None:
            before, after = _times(workdir / "parent-before"), _times(workdir / "parent-after")
            changes = kernel_changes(before, after, _times(workdir / "candidate"))
            result["kernel_time_changes"] = changes
            summary += "; " + (
                ", ".join(_change(change) for change in changes[:3]) if changes else "no kernel's time changed"
            )
        return ToolOutput(result, summary, ok=checked.ok)

    @property
    def _timeout(self) -> int:
        return self._runs.setup.timeouts.kernel_check_sec


def _change(change: Mapping[str, Any]) -> str:
    percent = "new" if change["change_pct"] is None else f"{change['change_pct']:+.1f}%"
    return f"{change['kernel']} {change['parent_ms']:.2f} -> {change['candidate_ms']:.2f} ms ({percent})"


def _test_files(staging: Path, selectors: tuple[str, ...]) -> dict[str, str]:
    """The test files the selectors name, as the candidate's tree holds them, by their path in the checkout."""

    files = {}
    for selector in selectors:
        path = TURBO_ROOT + selector.split("::", 1)[0]
        if (staging / path).is_file():
            files[path] = (staging / path).read_text()
    return files


def _keep(out_dir: Path | None, kept: Path, lost: str) -> None:
    if out_dir is not None and out_dir.is_dir():
        shutil.copytree(out_dir, kept, dirs_exist_ok=True)
    if lost:
        raise ToolFailure(f"the check's run was lost: {lost}")


def _times(kept: Path) -> dict[str, dict[str, float]]:
    try:
        return json.loads((kept / KERNEL_TIMES_FILE).read_text())
    except (OSError, ValueError):
        return {}


def kernel_changes(
    before: Mapping[str, Mapping[str, float]],
    after: Mapping[str, Mapping[str, float]],
    candidate: Mapping[str, Mapping[str, float]],
) -> list[dict]:
    """The kernels whose summed time in the candidate's run of the tests differs from the parent's (the mean of its runs
    ``before`` and ``after``) by over :data:`MIN_CHANGE` and :data:`NOISE_MULTIPLE` times the difference between those
    two, among kernels taking at least :data:`MIN_SHARE` of a run's GPU time; by kernel label (a GEMM without its tile),
    the largest change of time first. A kernel only one side launched shows as from or to zero, a new one with no
    percentage."""

    def by_label(times: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
        totals: dict[str, float] = defaultdict(float)
        for name, entry in times.items():
            totals[kernel_label(name)] += float(entry.get("total_us", 0.0))
        return totals

    first, second, new_times = by_label(before), by_label(after), by_label(candidate)
    floor = MIN_SHARE * max(sum(first.values()), sum(second.values()), sum(new_times.values()), 1e-9)
    changes = []
    for label in first.keys() | second.keys() | new_times.keys():
        old = (first.get(label, 0.0) + second.get(label, 0.0)) / 2.0
        noise = abs(first.get(label, 0.0) - second.get(label, 0.0))
        new = new_times.get(label, 0.0)
        if max(old, new) < floor or abs(new - old) <= max(MIN_CHANGE * old, NOISE_MULTIPLE * noise):
            continue
        changes.append(
            {
                "kernel": label,
                "parent_ms": old / 1000.0,
                "candidate_ms": new / 1000.0,
                "change_pct": 100.0 * (new - old) / old if old else None,
                "noise_ms": noise / 1000.0,
            }
        )
    return sorted(changes, key=lambda c: -abs(c["candidate_ms"] - c["parent_ms"]))[:TOP_CHANGES]


def _checked(result_file: Path) -> KernelCheck:
    try:
        result = json.loads(result_file.read_text())
    except (OSError, ValueError) as error:
        raise ToolFailure(f"the check wrote no readable result: {error}") from error
    if not result.get("completed"):
        raise ToolFailure("the check ran no test: see its train.log for the collection error")
    try:
        return KernelCheck.from_document(result.get("kernel_check"))
    except (MeasurementError, TypeError) as error:
        raise ToolFailure(f"the check's result is unreadable: {error}") from error


__all__ = ["KernelCheckTool", "PlanCandidate", "kernel_changes"]
