# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's FINAL keeps the steps of its validation in the session's own directory, and ends its attempt when it
has chosen; a FINAL a stop signal cut is finished from them, by ``final-only`` and by ``run --resume``; which node a kept
step must be of is read from what the session's toolbox knows."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.measurement import Purpose, TestKind, TestResult
from hyperloom.scheduling.final import FinalSelector
from hyperloom.scheduling.final_steps import CHECKS_DIR, CHOSEN_FILE, REGRESSION, REPRODUCTION, SWEEP
from hyperloom.scheduling.resumption import persisted_run, resumable_run
from hyperloom.scheduling.session_types import SessionOutcome
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import BASE_IMAGE_DIGEST, LeasingToolbox
from hyperloom.session.layout import SessionLayout
from hyperloom.session.requests import SessionChecks
from hyperloom.session.settings import RosterCaps
from hyperloom.tests.test_skeleton import (  # noqa: F401
    FINAL_TEST_SECONDS,
    SCRIPTS,
    SETTINGS,
    Stage,
    _recovery,
    _resumed,
    _stage,
    framework,
    no_branch_grace,
    no_knowledge_targets,
)
from hyperloom.toolbox.attempts import TestJob
from hyperloom.toolbox.resume_guard import MeasuredOn


async def test_a_session_s_final_keeps_each_step_and_ends_its_attempt_when_it_has_chosen(tmp_path: Path) -> None:
    stage = _stage(tmp_path)
    stage.scripts = SCRIPTS

    outcome = await stage.run()

    assert outcome.final is not None and outcome.final.chosen is not None
    [attempt] = (stage.layout.final / CHECKS_DIR).iterdir()
    assert json.loads((attempt / CHOSEN_FILE).read_text()) == {"chosen": outcome.final.chosen.commit}
    validated = [check for check in outcome.final.checks if not check.error]
    assert validated, "a candidate was validated"
    for check in validated:
        kept = {path.stem for path in (attempt / check.candidate.commit).glob("*.json")}
        assert kept == {REPRODUCTION, SWEEP, REGRESSION}


def _signalled_in_its_sweeps(stage: Stage) -> type[LeasingToolbox]:
    """A toolbox whose FINAL sweeps run on after every other step has ended, until the operator stops the session. A
    test double for a FINAL that is cut, not a placeholder."""

    class SignalledToolbox(LeasingToolbox):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            measure = self.executor.run

            async def run(job: TestJob) -> TestResult:
                if job.request.purpose is Purpose.FINAL and job.request.kind is TestKind.SWEEP:
                    await stage.time.sleep(FINAL_TEST_SECONDS)
                    if not stage.signalled_at:
                        stage.signalled_at = stage.time.now()
                        os.kill(os.getpid(), signal.SIGTERM)
                    await stage.time.sleep(FINAL_TEST_SECONDS)
                return await measure(job)

            self.executor.run = run  # type: ignore[method-assign]

    return SignalledToolbox


#: The session of a stage taken up again after its FINAL was cut: the stage of the run that did, and its outcome.
TakenUp = tuple[Stage, SessionOutcome]


async def _by_final_only(stage: Stage) -> TakenUp:
    persisted = persisted_run(stage.layout.root)
    recovery = _recovery(stage, persisted.settings)
    return recovery, await recovery.finish(persisted.ended)


async def _by_run_resume(stage: Stage) -> TakenUp:
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    return resumed, await resumed.resume(persisted.ended)


@pytest.mark.parametrize("take_up", [_by_final_only, _by_run_resume], ids=["final-only", "run-resume"])
async def test_a_final_cut_by_a_stop_signal_is_finished_by_the_steps_that_had_not_ended_alone(
    tmp_path: Path, take_up: Callable[[Stage], Awaitable[TakenUp]]
) -> None:
    stage = _stage(tmp_path)
    stage.scripts = SCRIPTS
    stage.settings = replace(SETTINGS, caps=RosterCaps(3, 2, 4))  # the four tests of two candidates run side by side
    stage.toolbox_type = _signalled_in_its_sweeps(stage)

    cut = await stage.run()

    assert (cut.stop_reason, cut.final) == (SessionStopReason.SIGNAL, None)
    [attempt] = (stage.layout.final / CHECKS_DIR).iterdir()
    assert not (attempt / CHOSEN_FILE).exists(), "a FINAL that was cut chose nothing"
    kept = {(path.parent.name, path.stem) for path in attempt.glob("*/*.json")}
    earlier = set(stage.toolbox.requests)

    finishing, outcome = await take_up(stage)

    assert outcome.final is not None and outcome.final.chosen is not None
    commits = {check.candidate.commit for check in outcome.final.checks}
    assert len(commits) == 2 and kept == {(commit, step) for commit in commits for step in (REPRODUCTION, REGRESSION)}
    asked = [test for rid, test in finishing.toolbox.requests.items() if rid not in earlier]
    assert {(test.purpose, test.kind) for test in asked} == {(Purpose.FINAL, TestKind.SWEEP)}
    assert {test.parent_commit for test in asked} == commits and len(asked) == 2
    assert list((stage.layout.final / CHECKS_DIR).iterdir()) == [attempt], "the same validation was carried on"
    assert json.loads((attempt / CHOSEN_FILE).read_text()) == {"chosen": outcome.final.chosen.commit}


def _node_of(layout: SessionLayout, measured_on: MeasuredOn | None) -> str | None:
    """The node the session's selector holds a kept step to."""

    checks = SessionChecks(None, None, None)  # type: ignore[arg-type]
    selector = FinalSelector.of_session(checks, SETTINGS, layout, measured_on)
    return selector._records._node


def test_a_kept_step_is_held_to_the_node_of_a_session_on_this_machine_s_cards_alone(tmp_path: Path) -> None:
    layout = SessionLayout(tmp_path / "MB-session")
    here = MeasuredOn(layout.toolbox, "node-a", BASE_IMAGE_DIGEST, 8)

    assert _node_of(layout, here) == "node-a"
    assert _node_of(layout, None) is None, "a toolbox that says nothing of where its tests run"
    layout.runner_source.mkdir(parents=True)
    assert _node_of(layout, here) is None, "a session measured in a grant's sandboxes"
