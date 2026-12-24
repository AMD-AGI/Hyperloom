# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session writes its clock beside its decision log while it runs, so that a run which takes
it up after a kill does not give it back the time since its last decision as time it was down. It writes none
while it waits for a person's review: that pause is not the session's time, and a kill must not make it so."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.scheduling import lifecycle, review
from hyperloom.scheduling.decisions import ALIVE_SECONDS, alive_file, downtime_until
from hyperloom.scheduling.review import REVIEW_APPROVED
from hyperloom.scheduling.resumption import persisted_run, resumable_run, resume_deadline
from hyperloom.scheduling.stops import COMPLETED_REASONS, SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import LeasingToolbox
from hyperloom.tests.test_skeleton import (
    DOWNTIME_SECONDS,
    SETTINGS,
    START,
    ScriptedCompletion,
    Stage,
    _as_another_pod,
    _decide,
    _decisions,
    _recovery,
    _resumed,
    _review_steps,
    _slow_final,
    _stage,
    _two_component_agents,
)

#: A session with half an hour of time, killed an hour into the review's pause and taken up ten minutes later.
PAUSED_SECONDS, DOWN_SECONDS = 3600.0, 600.0
#: How long the person takes over the review once the session waits for it again.
DECIDED_AFTER_SECONDS = 120.0
#: How long a branch of a session runs before the session is stopped, over which the session writes its clock.
RUN_SECONDS = 5.5 * ALIVE_SECONDS


def _last_sign(stage: Stage) -> float:
    return float(alive_file(stage.layout.decisions).read_text(encoding="utf-8"))


async def _stopped_in_explore(tmp_path: Path) -> Stage:
    """A session its operator stopped while a branch ran, :data:`RUN_SECONDS` into it."""

    stage = _stage(tmp_path)

    async def interrupted(_branch: str) -> None:
        await stage.time.sleep(RUN_SECONDS)
        stage.signalled_at = stage.time.now()
        os.kill(os.getpid(), signal.SIGTERM)

    stage.steps = {"b01": interrupted}
    outcome = await stage.run()
    assert outcome.stop_reason is SessionStopReason.SIGNAL
    return stage


async def test_a_session_writes_its_clock_while_it_runs_and_its_stop_is_its_last_sign_of_life(tmp_path: Path) -> None:
    stage = await _stopped_in_explore(tmp_path)

    written = _last_sign(stage)
    stopped = float(str(_decisions(stage)[-1]["at"]))
    assert START < written <= stopped, "the driver wrote it, and the stop was decided after"
    assert stage.signalled_at - written <= ALIVE_SECONDS, "it was written until the session was stopped"
    # A session that stopped is down from its stop.
    assert downtime_until(stage.layout.decisions, stopped + DOWNTIME_SECONDS) == DOWNTIME_SECONDS


async def test_a_final_only_writes_the_session_s_clock_until_its_final_has_chosen(tmp_path: Path) -> None:
    stage = await _stopped_in_explore(tmp_path)
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
    recovery = _recovery(stage, persisted.settings)
    recovery.toolbox_type = _slow_final(recovery)

    outcome = await recovery.finish(persisted.ended)

    assert outcome.final is not None and outcome.final.chosen is not None
    [chose] = [float(str(row["at"])) for row in _decisions(recovery) if row["kind"] == "final"]
    assert 0 <= chose - _last_sign(recovery) <= ALIVE_SECONDS, "a kill in FINAL gives back no time FINAL ran"


@pytest.mark.parametrize("command", ["resume", "final-only"])
async def test_a_run_that_takes_a_session_up_writes_its_clock_while_it_withdraws_the_earlier_run_s_tests(
    tmp_path: Path, command: str
) -> None:
    stage = await _stopped_in_explore(tmp_path)
    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
    later = (_resumed if command == "resume" else _recovery)(stage, persisted.settings)
    signs: list[float] = []

    class SlowToWithdraw(LeasingToolbox):
        async def withdraw_all(self, reason: str = "session stopped") -> tuple[str, ...]:
            await later.time.sleep(RUN_SECONDS)
            signs.append(later.time.now() - _last_sign(later))
            return await super().withdraw_all(reason)

    later.toolbox_type = SlowToWithdraw

    await (later.resume if command == "resume" else later.finish)(persisted.ended)

    assert 0 <= signs[0] <= ALIVE_SECONDS


def _reviewing_a_given_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Stage:
    """A session of two component agents with a map given and the review on: it pauses before EXPLORE."""

    given = tmp_path / "maps" / "d.json"
    given.parent.mkdir()
    given.write_text(json.dumps({"directions": [{"id": "m-attn"}, {"id": "m-gemm"}]}))

    async def split(agents: tuple[str, ...], map_file: str, work_dir: Path, *_shares: object) -> tuple[str, ...]:
        return ("/shares/share-1.json", "/shares/share-2.json")

    monkeypatch.setattr(lifecycle, "agent_plans", split)
    monkeypatch.setattr(lifecycle, "component_agents", _two_component_agents)
    stage = _stage(tmp_path)
    stage.settings = replace(
        SETTINGS, agents=("/agents/component", "/agents/component"), agent_directions=str(given), review_gate=True
    )
    stage.judge = ScriptedCompletion([])
    return stage


async def _kill(stage: Stage, running: asyncio.Future[object]) -> None:
    """Leave the session's directory as a kill of its process at this moment leaves it, its processes' records
    another pod's. The run itself is let to its end apart, on a decision of its own, so that no task of it is left
    running; what it wrote after this moment is thrown away."""

    left = stage.layout.root.with_name(f"{stage.layout.root.name}-as-killed")
    shutil.copytree(stage.layout.root, left, symlinks=True)
    assert review.decide(stage.layout.review, True, "nobody", "to end the run", stage.time.now()) == []
    await running
    shutil.rmtree(stage.layout.root)
    left.rename(stage.layout.root)
    _as_another_pod(stage.layout.pids)


async def test_a_session_killed_while_it_waits_for_a_review_gets_the_pause_back_and_waits_for_the_review_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _reviewing_a_given_map(tmp_path, monkeypatch)
    running = asyncio.ensure_future(stage.run())
    while review.load(stage.layout.review) is None:
        await stage.time.sleep(5.0)
    await stage.time.sleep(PAUSED_SECONDS)
    asked = float(str(_decisions(stage)[-1]["at"]))
    assert stage.time.now() - asked >= PAUSED_SECONDS, "nothing was decided while the session waited"

    await _kill(stage, running)
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings, downtime=PAUSED_SECONDS + DOWN_SECONDS)
    left = resume_deadline(resumed.layout, resumed.time.now()).until - resumed.time.now()

    assert persisted.ended is SessionStopReason.KILLED
    # The pause and the time it was down are given back: what is left is what the session had when it asked.
    assert left == pytest.approx(SETTINGS.max_hours * 3600 - (asked - START))

    outcome, decided = await asyncio.gather(
        resumed.resume(persisted.ended), _decide(resumed, True, after=DECIDED_AFTER_SECONDS)
    )

    assert outcome.stop_reason in COMPLETED_REASONS and outcome.exit_code == 0
    [approved] = [row for row in _decisions(resumed) if row["reason"] == REVIEW_APPROVED]
    assert approved["detail"]["paused_seconds"] >= DECIDED_AFTER_SECONDS, "it waited for the person again"
    assert decided["status"] == review.APPROVED and _review_steps(resumed)[-1] == REVIEW_APPROVED
