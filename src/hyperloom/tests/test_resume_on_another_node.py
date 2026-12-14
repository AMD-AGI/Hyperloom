# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session whose tests run on this machine's cards, resumed where a scheduler's next job put it: on the node of its
baseline it goes on as it was, on another node of the same kind it measures its baseline again before it explores, and
in another image it is refused before it writes anything."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.blackboard import Role
from hyperloom.contracts.measurement import Purpose
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.measure.pins import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.rulegate.inferencex import BASELINE_TESTS
from hyperloom.scheduling.node_baseline import BASELINE_MEASURED_AGAIN
from hyperloom.scheduling.resumption import ResumeRefused, resumable_run
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import BASE_IMAGE_DIGEST, LeasingToolbox
from hyperloom.session.manifest import read_manifest
from hyperloom.tests.test_skeleton import (  # noqa: F401
    Stage,
    _decisions,
    FINAL_TEST_SECONDS,
    _resumed,
    _signalling,
    _stage,
    framework,
    no_branch_grace,
    no_knowledge_targets,
)
from hyperloom.toolbox.resume_guard import BASELINE_ENVIRONMENT_FILE, MeasuredOn

#: The node the session's first leg ran on, and another of the same kind.
FIRST, OTHER = "node-a", "node-b"
#: How many cards the session's pool holds on either.
CARDS = 8
OTHER_IMAGE = "sha256:" + "c" * 64
#: Why the toolbox of a node that cannot measure refuses a baseline test.
REFUSAL = "this node's cards are not ready"


@pytest.fixture(autouse=True)
def _this_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process runs in the image the stage's toolbox measures in, as the session's first leg did."""

    monkeypatch.setenv(IMAGE_REF_VAR, "registry.example/vllm:session")
    monkeypatch.setenv(IMAGE_DIGEST_VAR, BASE_IMAGE_DIGEST)


def _on(node: str, *, refusing: bool = False) -> type[LeasingToolbox]:
    """The stage's toolbox on ``node``: it knows where its tests run, as the toolbox of a session on this machine's
    cards does, so its first baseline test records it. ``refusing`` refuses every baseline test."""

    class OnNode(LeasingToolbox):
        def __init__(self, *args: Any, log: Path, **kwargs: Any) -> None:
            super().__init__(*args, log=log, **kwargs)
            self.measured_on = MeasuredOn(log.parent, node, BASE_IMAGE_DIGEST, CARDS)
            if refusing:
                self.reject_if(lambda test: RequestRejected(REFUSAL) if test.purpose is Purpose.BASELINE else None)

    return OnNode


def _cut_in_final_on(stage: Stage, node: str) -> type[LeasingToolbox]:
    """The stage's toolbox on ``node``, whose first FINAL test the operator stops the session in: FINAL has not
    chosen, and the stop withdraws its tests as any stop does."""

    class CutInFinal(_on(node)):  # type: ignore[misc]
        def __init__(self, *args: Any, log: Path, **kwargs: Any) -> None:
            super().__init__(*args, log=log, **kwargs)
            measure = self.executor.run

            async def run(job: Any) -> Any:
                if job.request.purpose is Purpose.FINAL and not stage.signalled_at:
                    stage.signalled_at = stage.time.now()
                    os.kill(os.getpid(), signal.SIGTERM)
                    await stage.time.sleep(FINAL_TEST_SECONDS)
                return await measure(job)

            self.executor.run = run  # type: ignore[method-assign]

    return CutInFinal


async def _left_on_the_first_node(tmp_path: Path) -> Stage:
    """A session stopped by a signal in EXPLORE, its baseline measured on :data:`FIRST`."""

    stage = _stage(tmp_path)
    stage.toolbox_type, stage.steps = _on(FIRST), _signalling(stage)
    stopped = await stage.run()
    assert stopped.stop_reason is SessionStopReason.SIGNAL and _record(stage)["node"] == FIRST
    return stage


def _record(stage: Stage) -> dict[str, Any]:
    recorded: dict[str, Any] = json.loads((stage.layout.toolbox / BASELINE_ENVIRONMENT_FILE).read_text())
    return recorded


async def _resume_on(stage: Stage, node: str, *, refusing: bool = False) -> tuple[Stage, Any]:
    """Resume ``stage``'s session on ``node``: the stage of the resumed leg and its outcome."""

    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.toolbox_type = _on(node, refusing=refusing)
    return resumed, await resumed.resume(persisted.ended)


def _baseline_tests(stage: Stage, resumed: Stage) -> list[Any]:
    """The baseline tests the resumed leg asked for."""

    asked = (test for rid, test in resumed.toolbox.requests.items() if rid not in stage.toolbox.requests)
    return [test for test in asked if test.purpose is Purpose.BASELINE]


async def test_a_resume_on_the_node_of_its_baseline_measures_no_baseline_again(tmp_path: Path) -> None:
    stage = await _left_on_the_first_node(tmp_path)

    resumed, outcome = await _resume_on(stage, FIRST)

    assert (outcome.stop_reason, outcome.error, outcome.exit_code) == (SessionStopReason.TIME_EXHAUSTED, "", 0)
    assert _baseline_tests(stage, resumed) == [] and _record(stage)["node"] == FIRST
    assert not [row for row in _decisions(stage) if row["reason"] == BASELINE_MEASURED_AGAIN]


async def test_a_resume_on_another_node_measures_its_baseline_there_before_it_explores(tmp_path: Path) -> None:
    stage = await _left_on_the_first_node(tmp_path)
    root = await stage.root()
    first = await stage.handle(Role.OBSERVER).baseline()

    resumed, outcome = await _resume_on(stage, OTHER)

    assert (outcome.stop_reason, outcome.error, outcome.exit_code) == (SessionStopReason.TIME_EXHAUSTED, "", 0)
    assert outcome.final is not None and outcome.final.chosen is not None
    again = _baseline_tests(stage, resumed)
    assert len(again) == BASELINE_TESTS and {test.parent_commit for test in again} == {root}
    baseline = await stage.handle(Role.OBSERVER).baseline()
    assert baseline.root_commit == root and baseline.request_ids != first.request_ids
    assert set(baseline.request_ids) <= set(resumed.toolbox.requests) - set(stage.toolbox.requests)
    assert _record(stage)["node"] == OTHER
    reasons = [row["reason"] for row in _decisions(stage)]
    measured, explore = reasons.index(BASELINE_MEASURED_AGAIN), len(reasons) - 1 - reasons[::-1].index("explore")
    assert reasons.index("resume") < measured < explore, "after the resume is recorded, before this leg's EXPLORE"
    assert resumed.sessions.started, "EXPLORE opened branches"


async def test_a_resume_in_another_image_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = await _left_on_the_first_node(tmp_path)
    decisions, manifest = _decisions(stage), read_manifest(stage.layout.manifest)
    monkeypatch.setenv(IMAGE_DIGEST_VAR, OTHER_IMAGE)
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.toolbox_type = _on(OTHER)

    with pytest.raises(ResumeRefused, match="cannot be resumed on this machine: the baseline was measured with image"):
        await resumed.resume(persisted.ended)

    assert _decisions(stage) == decisions and read_manifest(stage.layout.manifest) == manifest
    assert not resumed.toolbox.serving and resumed.toolbox.requests.keys() <= stage.toolbox.requests.keys()
    assert _record(stage)["node"] == FIRST
    assert (await asyncio.to_thread(resumable_run, stage.layout.root)).ended is SessionStopReason.SIGNAL


async def test_a_baseline_that_cannot_be_measured_on_the_other_node_ends_the_leg_and_leaves_the_session_resumable(
    tmp_path: Path,
) -> None:
    stage = await _left_on_the_first_node(tmp_path)
    first = await stage.handle(Role.OBSERVER).baseline()

    resumed, outcome = await _resume_on(stage, OTHER, refusing=True)

    assert outcome.stop_reason is SessionStopReason.ABORTED and outcome.exit_code == 1
    assert outcome.error.startswith("NodeBaselineFailed: the toolbox refused a root test")
    assert outcome.final is None and outcome.close is not None and not resumed.sessions.started
    assert await stage.handle(Role.OBSERVER).baseline() == first
    assert _record(stage)["node"] is None, "no node's resume takes the baseline for its own"
    assert (await asyncio.to_thread(resumable_run, stage.layout.root)).ended is SessionStopReason.ABORTED

    again, mended = await _resume_on(stage, FIRST)

    assert (mended.stop_reason, mended.error) == (SessionStopReason.TIME_EXHAUSTED, "")
    assert len(_baseline_tests(resumed, again)) == BASELINE_TESTS and _record(stage)["node"] == FIRST


async def test_a_resume_that_enters_at_final_on_another_node_measures_its_baseline_there_before_final(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.toolbox_type = _cut_in_final_on(stage, FIRST)
    stopped = await stage.run()
    assert stopped.stop_reason is SessionStopReason.SIGNAL and _record(stage)["node"] == FIRST
    root = await stage.root()

    resumed, outcome = await _resume_on(stage, OTHER)

    assert outcome.error == "" and outcome.final is not None and outcome.final.chosen is not None
    again = _baseline_tests(stage, resumed)
    assert len(again) == BASELINE_TESTS and {test.parent_commit for test in again} == {root}
    assert _record(stage)["node"] == OTHER
    reasons = [row["reason"] for row in _decisions(stage)]
    assert reasons.count("explore") == 1 and not resumed.sessions.started, "EXPLORE did not open again"
    measured, final = reasons.index(BASELINE_MEASURED_AGAIN), len(reasons) - 1 - reasons[::-1].index("final")
    assert reasons.index("resume") < measured < final, "after the resume is recorded, before this run's FINAL"
