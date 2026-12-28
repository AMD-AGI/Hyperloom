# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session whose tests run on this machine's cards, resumed where a scheduler's next job put it: on the node of its
baseline it goes on as it was, on another node of the same kind it measures its baseline again before it explores, and
in another image it is refused before it writes anything. A ``final-only`` reads its gains over the latest baseline
and so measures it again too, on another node than that baseline's, before FINAL."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import re
import signal
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from hyperloom.blackboard.knowledge.recipe_writeback import GAIN_METRIC, KB_METRIC
from hyperloom.blackboard.rsi.archive import tree_from_snapshot
from hyperloom.blackboard.rsi.stranded import stranded_leads
from hyperloom.common.agentx_objective import DECODE_SPEED_BELOW_ROOT
from hyperloom.common.perf_metric import GRADED_OUTPUT
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH, Role
from hyperloom.contracts.blackboard.vocab import FAILED_MERGES
from hyperloom.contracts.measurement import JitCacheState, Purpose, TestResult
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.contracts.toolbox import RequestRejected
from hyperloom.measure.pins import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.recipe_kb.models import RemoteWriteResult
from hyperloom.rulegate import rules as rulegate_rules
from hyperloom.rulegate.inferencex import BASELINE_TESTS, GAIN_BELOW_THRESHOLD
from hyperloom.scheduling import resumption
from hyperloom.scheduling.budget import SessionBudget
from hyperloom.scheduling.final import BELOW_REPRODUCTION_TOLERANCE, BEST_BRANCH_LABEL, CandidateCheck
from hyperloom.scheduling.final_nodes import session_anchor
from hyperloom.scheduling.node_baseline import BASELINE_MEASURED_AGAIN
from hyperloom.scheduling.session_types import SessionHost
from hyperloom.scheduling.resumption import ResumeRefused, persisted_run, resumable_run
from hyperloom.scheduling.roster import final_quota
from hyperloom.scheduling.stops import SessionStopReason
from hyperloom.scheduling.tests.peer_fakes import (
    BASE_IMAGE_DIGEST,
    MAIN_POINT,
    Curves,
    LeasingToolbox,
    OneChampionKB,
    tagged,
)
from hyperloom.session.manifest import read_manifest
from hyperloom.session.settings import RunSettings
from hyperloom.specialist.following import _lead
from hyperloom.tests import test_skeleton
from hyperloom.tests.test_skeleton import (  # noqa: F401
    AGENTX,
    CONC,
    CURVES,
    EXPLORED,
    ONE_TEST_SECONDS,
    SCRIPTS,
    SETTINGS,
    START,
    VIRTUAL_POLL_SECONDS,
    Stage,
    _decisions,
    FINAL_TEST_SECONDS,
    _judge_state,
    _recovery,
    _resumed,
    _signalling,
    _stage,
    framework,
    no_branch_grace,
    no_knowledge_targets,
)
from hyperloom.toolbox.resume_guard import BASELINE_ENVIRONMENT_FILE, MeasuredOn
from hyperloom.toolbox.tests.fake_model import DEFAULT_BASELINE, TPOT_P50

#: The node the session's first leg ran on, and another of the same kind.
FIRST, OTHER = "node-a", "node-b"
#: How many cards the session's pool holds on either.
CARDS = 8
OTHER_IMAGE = "sha256:" + "c" * 64
#: Why the toolbox of a node that cannot measure refuses a baseline test.
REFUSAL = "this node's cards are not ready"
#: What a test reads on :data:`OTHER` in the session that is finished back on :data:`FIRST`, of what it reads there.
SLOWER = 0.9
#: The recipe of the head that session merged, and what its root reads on :data:`FIRST`.
MERGED: frozenset[str] = frozenset({"c1"})
ROOT_VALUE = CURVES[frozenset()][CONC]
#: What the merged head reads on :data:`FIRST` by the time the session is finished there: under its root.
HEAD_AT_THE_END = 990.0
#: The recipe of the head of the branch that did not merge, which FINAL validates as the best single branch.
BRANCH_HEAD: frozenset[str] = frozenset({"c2"})
#: The recipe a branch of a second leg commits.
SECOND_LEG_HEAD: frozenset[str] = frozenset({"c3"})
#: The recipe a branch of a second leg commits on the head the first leg merged.
ON_THE_MERGED_HEAD: frozenset[str] = MERGED | SECOND_LEG_HEAD


@pytest.fixture(autouse=True)
def _this_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process runs in the image the stage's toolbox measures in, as the session's first leg did."""

    monkeypatch.setenv(IMAGE_REF_VAR, "registry.example/vllm:session")
    monkeypatch.setenv(IMAGE_DIGEST_VAR, BASE_IMAGE_DIGEST)


def _on(node: str, *, refusing: bool = False, headless: bool = False, cards: int = CARDS) -> type[LeasingToolbox]:
    """The stage's toolbox on ``node``, whose pool holds ``cards``: it knows where its tests run, as the toolbox of a
    session on this machine's cards does, so its first baseline test records it, and every result names ``node``, as
    that toolbox's do: the fake names the nodes of a fleet, which no test of such a session runs on. ``refusing``
    refuses every baseline test, ``headless`` has the test of the integration head beside them drop requests."""

    class OnNode(LeasingToolbox):
        def __init__(self, *args: Any, log: Path, **kwargs: Any) -> None:
            super().__init__(*args, log=log, **kwargs)
            self.measured_on = MeasuredOn(log.parent, node, BASE_IMAGE_DIGEST, cards)
            if refusing:
                self.reject_if(lambda test: RequestRejected(REFUSAL) if test.purpose is Purpose.BASELINE else None)
            measure = self.executor.run

            async def run(job: Any) -> Any:
                if headless:
                    dropped = 4.0 if job.request.purpose is Purpose.INTEGRATION else 0.0
                    cast(dict[str, float], self.config.error_rates)[RecipeDelta().fingerprint()] = dropped
                result = await measure(job)
                named = None if result.sandbox is None else replace(result.sandbox, node_name=node)
                return replace(result, sandbox=named)

            self.executor.run = run  # type: ignore[method-assign]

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


async def _resume_on(stage: Stage, node: str, **on: Any) -> tuple[Stage, Any]:
    """Resume ``stage``'s session on ``node``: the stage of the resumed leg and its outcome. ``on`` is :func:`_on`'s."""

    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.toolbox_type = _on(node, **on)
    return resumed, await resumed.resume(persisted.ended)


def _baseline_tests(stage: Stage, resumed: Stage) -> list[Any]:
    """The baseline tests the resumed leg asked for."""

    asked = (test for rid, test in resumed.toolbox.requests.items() if rid not in stage.toolbox.requests)
    return [test for test in asked if test.purpose is Purpose.BASELINE]


class TakingKB(OneChampionKB):
    """A Recipe KB that holds no champion and takes every write: ``written`` is the knowledge it was handed."""

    def __init__(self) -> None:
        super().__init__()
        self.written: list[dict[str, Any]] = []

    def search_identities(self, **_: Any) -> dict[str, Any]:
        return {"items": [], "next_offset": None}

    def write_if_better(
        self, canonical_id: str, session_id: str, bundle: Any, profile: object, **options: object
    ) -> RemoteWriteResult:
        self.written.append(dict(bundle.knowledge))
        return RemoteWriteResult("written", "", canonical_id, session_id)


async def _finish_on(
    stage: Stage, node: str, reads: Curves | None = None, kb: OneChampionKB | None = None, **on: Any
) -> tuple[Stage, Any]:
    """Finish the session ``stage`` left with ``final-only`` on ``node``, where every test reads ``reads`` when it is
    given, its CLOSE writing to ``kb``: the stage of that run and its outcome. ``on`` is :func:`_on`'s."""

    persisted = await asyncio.to_thread(persisted_run, stage.layout.root)
    recovery = _recovery(stage, persisted.settings)
    recovery.toolbox_type, recovery.recipe_kb = _on(node, **on), kb
    if reads is not None:
        recovery.measured = recovery.explored = reads
    return recovery, await recovery.finish(persisted.ended)


def _tree_gains(snapshot: Any) -> dict[str, list[float]]:
    """What each commit gained in the session's search tree, by branch."""

    tree = tree_from_snapshot(snapshot, GRADED_OUTPUT)
    return {branch.name: [commit.gain_pct for commit in branch.commits] for branch in tree.branches}


def _reading(curves: Curves, reads: float) -> Curves:
    """``curves`` on a node where every test reads ``reads`` times what it reads on :data:`FIRST`."""

    return {recipe: {point: value * reads for point, value in curve.items()} for recipe, curve in curves.items()}


def _last(reasons: list[Any], reason: str) -> int:
    return len(reasons) - 1 - reasons[::-1].index(reason)


async def test_a_resume_on_the_node_of_its_baseline_measures_no_baseline_again(tmp_path: Path) -> None:
    stage = await _left_on_the_first_node(tmp_path)

    resumed, outcome = await _resume_on(stage, FIRST)

    assert (outcome.stop_reason, outcome.error, outcome.exit_code) == (SessionStopReason.TIME_EXHAUSTED, "", 0)
    assert _baseline_tests(stage, resumed) == [] and _record(stage)["node"] == FIRST
    assert not [row for row in _decisions(stage) if row["reason"] == BASELINE_MEASURED_AGAIN]


def _decided_and_reported(stage: Stage) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """What ``stage``'s session decided and the FINAL its report gives, its commits without their ids."""

    report = re.sub(r"[0-9a-f]{40}", "commit", (stage.layout.reports / "MB-report.json").read_text())
    return sorted((row["kind"], row["reason"]) for row in _decisions(stage)), json.loads(report)["final"]


async def test_a_session_that_stays_on_its_node_decides_and_reports_as_one_that_records_no_node(tmp_path: Path) -> None:
    stage = await _left_on_the_first_node(tmp_path / "node")
    _, outcome = await _resume_on(stage, FIRST)
    plain = _stage(tmp_path / "plain")
    plain.steps = _signalling(plain)
    await plain.run()
    persisted = await asyncio.to_thread(resumable_run, plain.layout.root)
    without = await _resumed(plain, persisted.settings).resume(persisted.ended)

    decided, final = _decided_and_reported(stage)
    assert (decided, final) == _decided_and_reported(plain) and outcome.exit_code == without.exit_code == 0
    offered = [final["chosen"], *(check["candidate"] for check in final["checks"])]
    assert offered and all(candidate["node"] is candidate["carried"] is None for candidate in offered)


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


def _slow_on(
    stage: Stage,
    node: str,
    final_seconds: float = ONE_TEST_SECONDS,
    headless: bool = False,
    cold: bool = False,
    warm_up_seconds: float = ONE_TEST_SECONDS,
) -> type[LeasingToolbox]:
    """The stage's toolbox on ``node``, each of whose tests takes :data:`ONE_TEST_SECONDS` of the session's clock, and
    one of FINAL ``final_seconds``; ``headless`` is :func:`_on`'s. On a ``cold`` one the first test finds the
    compiled-code cache empty, takes ``warm_up_seconds`` and fills it for every later one."""

    class SlowOnNode(_on(node, headless=headless)):  # type: ignore[misc]
        def __init__(self, *args: Any, log: Path, **kwargs: Any) -> None:
            super().__init__(*args, log=log, **kwargs)
            measure, states = self.executor.run, iter(("miss",) if cold else ())

            async def run(job: Any) -> Any:
                state = next(states, "hit")
                seconds = final_seconds if job.request.purpose is Purpose.FINAL else ONE_TEST_SECONDS
                seconds = warm_up_seconds if state == "miss" else seconds
                await stage.time.sleep(seconds)
                result = await measure(job)
                met = (JitCacheState("aiter_jit", state),)
                return replace(result, finished_at=result.started_at + seconds, jit_cache=met)

            self.executor.run = run  # type: ignore[method-assign]

    return SlowOnNode


async def _leg_on(
    stage: Stage,
    node: str,
    seconds: float | None = None,
    *,
    tests: bool = False,
    reads: Curves | None = None,
    **slow: Any,
) -> tuple[Stage, Any]:
    """Resume ``stage``'s session on ``node``, whose tests take their time, in a leg of ``seconds``; with ``tests``
    the specialist of each of its branches asks for one, and every test reads ``reads`` when it is given. ``slow`` is
    :func:`_slow_on`'s."""

    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.toolbox_type = _slow_on(resumed, node, **slow)
    if reads is not None:
        resumed.measured = resumed.explored = reads
    resumed.scripts = {f"b{number:02d}": (tagged("c1"),) for number in range(30)} if tests else {}
    with pytest.MonkeyPatch.context() as patch:
        if seconds is not None:
            host = functools.partial(SessionHost, hand_off=resumed.time.now() + seconds)
            patch.setattr(test_skeleton, "SessionHost", host)
        return resumed, await resumed.resume(persisted.ended)


async def test_a_resume_on_another_node_with_less_time_than_the_baseline_takes_measures_it_and_goes_to_final(
    tmp_path: Path,
) -> None:
    """800 s of the session are left where the baseline's three tests take 1800 s, one after another: the resume runs
    FINAL over it and chooses, as the same resume on the baseline's node does."""

    for node in (FIRST, OTHER):
        stage = _stage(tmp_path / node)
        stage.toolbox_type = _on(FIRST)

        async def stopped(_branch: str, stage: Stage = stage) -> None:
            await stage.time.sleep(START + 1000.0 - stage.time.now())
            stage.signalled_at = stage.time.now()
            os.kill(os.getpid(), signal.SIGTERM)

        stage.steps = {"b01": stopped}
        assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL

        resumed, outcome = await _leg_on(stage, node)

        assert (outcome.stop_reason, outcome.error, outcome.exit_code) == (SessionStopReason.TIME_EXHAUSTED, "", 0)
        assert outcome.final is not None and outcome.final.chosen is not None
        assert len(_baseline_tests(stage, resumed)) == (0 if node == FIRST else BASELINE_TESTS)
        assert _record(stage)["node"] == node and bool(resumed.sessions.started) == (node == FIRST)


async def test_a_leg_on_another_node_too_short_for_the_baseline_starts_none_of_it_and_says_how_long_a_leg_must_be(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.settings, stage.toolbox_type = replace(SETTINGS, max_hours=6.0), _on(FIRST)
    stage.steps = _signalling(stage)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL

    short, outcome = await _leg_on(stage, OTHER, 900.0)

    assert (outcome.stop_reason, outcome.exit_code) == (SessionStopReason.LEG_TIME_EXHAUSTED, 1), "not 75 for ever"
    assert "measuring it on this one takes about 40 minutes: a leg needs" in outcome.error
    assert _baseline_tests(stage, short) == [] and _record(stage)["node"] == FIRST, "the baseline is as it was"

    back, _handed_over = await _leg_on(short, FIRST, 900.0)

    assert _baseline_tests(short, back) == [], "and its own node goes on with no measurement again"


async def test_the_leg_asked_for_holds_the_warm_up_of_a_node_whose_compile_cache_is_empty(tmp_path: Path) -> None:
    stage, cold = _stage(tmp_path), {"cold": True, "warm_up_seconds": 3 * ONE_TEST_SECONDS}
    stage.settings, stage.toolbox_type = replace(SETTINGS, max_hours=12.0), _slow_on(stage, FIRST, **cold)
    stage.steps = _signalling(stage)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    short, outcome = await _leg_on(stage, OTHER, 900.0)
    said = re.search(r"a leg needs (\d+) minutes", outcome.error)
    assert said is not None and _baseline_tests(stage, short) == [], outcome.error

    longer, _outcome = await _leg_on(short, OTHER, (int(said[1]) + 5) * 60.0, **cold)

    assert len(_baseline_tests(short, longer)) == BASELINE_TESTS + 1 and _record(stage)["node"] == OTHER


async def test_a_leg_that_ends_no_test_but_the_baseline_s_is_not_handed_over_and_a_longer_or_a_settled_one_is(
    tmp_path: Path,
) -> None:
    """The next leg on a node of its own would spend its time on the baseline as this one did, and so on without end."""

    stage = _stage(tmp_path)
    stage.settings, stage.toolbox_type = replace(SETTINGS, max_hours=12.0), _on(FIRST)
    stage.steps = _signalling(stage)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    seconds = 4.5 * ONE_TEST_SECONDS + SessionBudget.from_hours(12.0, START).close_grace_seconds

    moved, outcome = await _leg_on(stage, OTHER, seconds)

    assert (outcome.stop_reason, outcome.exit_code) == (SessionStopReason.LEG_TIME_EXHAUSTED, 1), "not 75 for ever"
    said = re.search(
        r"no other test ended in it: .* needs more than (\d+) minutes: .* the same NODE_NAME", outcome.error
    )
    assert said is not None, outcome.error
    assert len(_baseline_tests(stage, moved)) == BASELINE_TESTS and _record(stage)["node"] == OTHER

    settled, outcome = await _leg_on(moved, OTHER, seconds)  # no test ends in it either, and none was paid again

    assert (outcome.error, outcome.exit_code) == ("", 75) and _baseline_tests(moved, settled) == []

    longer, outcome = await _leg_on(settled, FIRST, (int(said[1]) + 5) * 60.0, tests=True, cold=True)

    assert (outcome.error, outcome.exit_code) == ("", 75), "it measured the baseline, and a test of EXPLORE ended"
    assert len(_baseline_tests(settled, longer)) == BASELINE_TESTS + 1, "as many root tests as a baseline takes"


async def test_a_leg_of_final_alone_that_the_baseline_leaves_no_step_says_what_keeps_the_baseline(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.toolbox_type = _cut_in_final_on(stage, FIRST)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    grace = SessionBudget.from_hours(SETTINGS.max_hours, START).close_grace_seconds

    moved, outcome = await _leg_on(stage, OTHER, 8 * ONE_TEST_SECONDS + grace, final_seconds=FINAL_TEST_SECONDS)

    assert outcome.exit_code == 1 and len(_baseline_tests(stage, moved)) == BASELINE_TESTS
    assert "FINAL ended no step" in outcome.error and "the same NODE_NAME" in outcome.error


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


@pytest.mark.parametrize("again", [_resume_on, _finish_on], ids=["run --resume", "final-only"])
async def test_final_alone_on_another_node_goes_on_when_only_the_head_could_not_be_measured_there(
    tmp_path: Path, again: Any
) -> None:
    stage = _stage(tmp_path)
    stage.scripts, stage.toolbox_type = {"b01": SCRIPTS["b01"]}, _cut_in_final_on(stage, FIRST)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    root, head = await stage.root(), await stage.repo.head(INTEGRATION_BRANCH)
    assert head != root
    kept = await stage.handle(Role.OBSERVER).recorded_value(head)

    leg, outcome = await again(stage, OTHER, headless=True)

    assert outcome.error == "" and outcome.final is not None and outcome.final.chosen is not None
    assert len(_baseline_tests(stage, leg)) == BASELINE_TESTS
    assert await stage.handle(Role.OBSERVER).recorded_value(head) == kept
    assert _record(stage)["node"] is None, "a later run measures the baseline again"


async def test_a_leg_of_final_alone_whose_head_could_not_be_measured_ends_by_what_final_ended_in_it(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.scripts, stage.toolbox_type = {"b01": SCRIPTS["b01"]}, _cut_in_final_on(stage, FIRST)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    grace = SessionBudget.from_hours(SETTINGS.max_hours, START).close_grace_seconds
    seconds = 6.2 * ONE_TEST_SECONDS + grace

    stuck, outcome = await _leg_on(stage, OTHER, seconds, final_seconds=FINAL_TEST_SECONDS, headless=True)

    assert outcome.exit_code == 1 and len(_baseline_tests(stage, stuck)) == BASELINE_TESTS
    assert "FINAL ended no step" in outcome.error and "the baseline's node" not in outcome.error, "no node has it"

    _, outcome = await _leg_on(stuck, OTHER, seconds, headless=True)

    assert (outcome.error, outcome.exit_code, outcome.final) == ("", 75, None), "a step of FINAL ended"


async def test_legs_of_final_alone_on_one_node_whose_head_test_always_fails_do_not_go_on_for_ever(
    tmp_path: Path,
) -> None:
    """Each measures the root again, which reads a little other, so a kept reproduction is run again in each."""

    stage = _stage(tmp_path)
    stage.scripts, stage.toolbox_type = {"b01": SCRIPTS["b01"]}, _cut_in_final_on(stage, FIRST)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    grace = SessionBudget.from_hours(SETTINGS.max_hours, START).close_grace_seconds
    seconds = 6.2 * ONE_TEST_SECONDS + grace

    first, outcome = await _leg_on(stage, OTHER, seconds, headless=True, cold=True)
    assert (outcome.error, outcome.exit_code) == ("", 75)

    second, outcome = await _leg_on(first, OTHER, seconds, reads=_reading(CURVES, 1.001), headless=True, cold=True)

    assert outcome.exit_code == 1 and "another node" not in outcome.error
    said = re.search(r"the integration head gave no value.* so a leg needs (\d+) minutes", outcome.error)
    assert said is not None, outcome.error

    needed = int(said[1]) * 60.0
    _, outcome = await _leg_on(second, OTHER, needed, reads=_reading(CURVES, 1.002), headless=True, cold=True)

    assert (outcome.error, outcome.exit_code) == ("", 0) and outcome.final is not None


async def test_a_final_only_on_another_node_than_the_latest_baselines_measures_it_there_before_final(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    stage.scripts, stage.toolbox_type = {"b01": SCRIPTS["b01"]}, _cut_in_final_on(stage, FIRST)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.toolbox_type = _cut_in_final_on(resumed, OTHER)
    resumed.measured = resumed.explored = _reading(CURVES, SLOWER)
    cut = await resumed.resume(persisted.ended)
    assert (cut.stop_reason, cut.final) == (SessionStopReason.SIGNAL, None) and _record(stage)["node"] == OTHER
    root, head = await stage.root(), await stage.repo.head(INTEGRATION_BRANCH)
    assert head != root, "the first leg merged its branch's commit"

    at_the_end, taking = {**CURVES, MERGED: dict.fromkeys(CURVES[MERGED], HEAD_AT_THE_END)}, TakingKB()
    recovery, outcome = await _finish_on(resumed, FIRST, at_the_end, taking)

    again = _baseline_tests(resumed, recovery)
    assert len(again) == BASELINE_TESTS and {test.parent_commit for test in again} == {root}
    assert _record(stage)["node"] == FIRST
    reasons = [row["reason"] for row in _decisions(stage)]
    assert reasons.count(BASELINE_MEASURED_AGAIN) == 2, "by the resume on the other node, and by this run"
    ended_before = _last(reasons, f"session_end: {SessionStopReason.SIGNAL.value}")
    assert ended_before < _last(reasons, BASELINE_MEASURED_AGAIN) < _last(reasons, "final"), "in this run, before FINAL"
    assert outcome.error == "" and outcome.final is not None and outcome.final.chosen is not None
    assert outcome.final.chosen.commit == head
    ended = json.loads((stage.layout.reports / "session_breakdown.json").read_text())["outcome"]
    assert ended["baseline"]["output_throughput"] == pytest.approx(ROOT_VALUE), "this node's, not the other's 900"
    assert ended["final"]["output_throughput"] == pytest.approx(HEAD_AT_THE_END)
    assert ended["final"]["gain_pct"] == pytest.approx(-1.0), "under this node's root, not 10 % over the other's"
    [written] = taking.written
    assert (written[KB_METRIC], written[GAIN_METRIC]) == (pytest.approx(HEAD_AT_THE_END), pytest.approx(-1.0))
    gains = _tree_gains(await stage.handle(Role.OBSERVER).snapshot())
    assert gains[INTEGRATION_BRANCH] == [pytest.approx(-1.0)], "the head as this node measured it again, over its root"
    assert gains["b01"] == [pytest.approx(4.0)], "the branch's commit, 1040 over the 1000 of the leg that recorded it"


async def test_a_session_resumed_on_a_slower_node_hands_on_the_value_and_the_gain_final_measured_there(
    tmp_path: Path,
) -> None:
    """Stopped in FINAL on one node with ``c1`` merged at 1040 over a baseline of 1000, and resumed on a node that
    reads 0.9x: the head measures 936 there over a baseline of 900. The Recipe KB is handed that value and its
    +4.0 %, and the search tree reads each commit over the baseline of the node it was recorded on: no figure
    divides one node's value by the other node's baseline."""

    stage = _stage(tmp_path)
    stage.scripts, stage.toolbox_type = SCRIPTS, _cut_in_final_on(stage, FIRST)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    head, c2 = await stage.repo.head(INTEGRATION_BRANCH), await stage.repo.head("b02")
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed, taking = _resumed(stage, persisted.settings), TakingKB()
    resumed.toolbox_type, resumed.recipe_kb = _on(OTHER), taking
    resumed.measured, resumed.explored = _reading(CURVES, SLOWER), _reading(EXPLORED, SLOWER)

    outcome = await resumed.resume(persisted.ended)

    assert (outcome.error, outcome.exit_code) == ("", 0)
    final = outcome.final
    assert final is not None and final.chosen is not None and final.chosen.commit == head
    check = final.chosen_check
    assert check is not None and (check.curve[CONC], check.gain_pct) == (pytest.approx(936.0), pytest.approx(4.0))
    [written] = taking.written
    assert (written[KB_METRIC], written[GAIN_METRIC]) == (pytest.approx(936.0), pytest.approx(4.0))
    ended = json.loads((stage.layout.reports / "session_breakdown.json").read_text())["outcome"]
    assert (ended["final"]["output_throughput"], ended["final"]["gain_pct"]) == (
        pytest.approx(936.0),
        pytest.approx(4.0),
    )
    snapshot = await stage.handle(Role.OBSERVER).snapshot()
    first, here = snapshot.baselines
    assert (first.values[GRADED_OUTPUT], here.values[GRADED_OUTPUT]) == (pytest.approx(1000.0), pytest.approx(900.0))
    assert snapshot.value_of(head)[GRADED_OUTPUT] == pytest.approx(936.0)
    assert (snapshot.baseline_of(head), snapshot.baseline_of(c2)) == (here, first)
    gains = _tree_gains(snapshot)
    assert gains[INTEGRATION_BRANCH] == [pytest.approx(4.0)], "936 over this node's 900"
    assert gains["b02"] == [pytest.approx(6.0)], "1060 over the first node's 1000"


async def test_a_final_only_on_the_node_of_the_latest_baseline_measures_no_baseline_again(tmp_path: Path) -> None:
    stage = await _left_on_the_first_node(tmp_path)

    recovery, outcome = await _finish_on(stage, FIRST)

    assert outcome.error == "" and outcome.final is not None and outcome.final.chosen is not None
    assert _baseline_tests(stage, recovery) == [] and _record(stage)["node"] == FIRST
    assert not [row for row in _decisions(stage) if row["reason"] == BASELINE_MEASURED_AGAIN]
    assert recovery.toolbox.policies == [final_quota(SETTINGS.caps)]


async def test_a_final_only_whose_baseline_cannot_be_measured_on_its_node_chooses_nothing_and_leaves_the_session_open(
    tmp_path: Path,
) -> None:
    stage = await _left_on_the_first_node(tmp_path)
    first = await stage.handle(Role.OBSERVER).baseline()

    recovery, outcome = await _finish_on(stage, OTHER, refusing=True)

    assert (outcome.stop_reason, outcome.final, outcome.exit_code) == (SessionStopReason.SIGNAL, None, 1)
    assert outcome.error.startswith("NodeBaselineFailed: the toolbox refused a root test")
    assert outcome.close is not None and "final" not in [row["reason"] for row in _decisions(stage)]
    assert await stage.handle(Role.OBSERVER).baseline() == first
    assert _record(stage)["node"] is None, "no node's run takes the baseline for its own"
    assert persisted_run(stage.layout.root).ended is SessionStopReason.SIGNAL, "open to another final-only"
    assert (await asyncio.to_thread(resumable_run, stage.layout.root)).ended is SessionStopReason.SIGNAL

    again, mended = await _finish_on(recovery, OTHER)

    assert mended.error == "" and mended.final is not None and mended.final.chosen is not None
    assert len(_baseline_tests(recovery, again)) == BASELINE_TESTS and _record(stage)["node"] == OTHER


async def test_a_final_only_on_another_count_of_cards_is_not_refused_and_reads_the_baseline_as_it_is_recorded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stage = await _left_on_the_first_node(tmp_path)
    first = await stage.handle(Role.OBSERVER).baseline()

    with caplog.at_level(logging.WARNING, logger=resumption.__name__):
        recovery, outcome = await _finish_on(stage, OTHER, cards=CARDS // 2)

    assert outcome.error == "" and outcome.final is not None and outcome.final.chosen is not None
    assert _baseline_tests(stage, recovery) == [] and await stage.handle(Role.OBSERVER).baseline() == first
    assert _record(stage)["node"] == FIRST and _record(stage)["cards"] == CARDS
    [said] = [record.getMessage() for record in caplog.records if record.name == resumption.__name__]
    assert said.startswith("FINAL reads its candidates against the baseline as the session recorded it: ")
    assert str(CARDS) in said and str(CARDS // 2) in said


async def _final_on_the_other_node(
    tmp_path: Path,
    reads: Curves,
    settings: RunSettings = SETTINGS,
    *,
    scripts: Mapping[str, Sequence[RecipeDelta]] = SCRIPTS,
    measured: Curves = CURVES,
    finishing: bool = False,
) -> tuple[Stage, SessionStopReason, str, str]:
    """A session of ``settings`` stopped in FINAL on :data:`FIRST`, and the stage of the run that carries it on on
    :data:`OTHER`, where every test reads ``reads``: a ``run --resume``, or with ``finishing`` a ``final-only``.
    That stage, how the first leg ended, the merged head and the head of ``b02``. By default the first leg merged
    ``c1`` and committed ``c2`` on ``b02``, which did not merge; ``scripts`` and ``measured`` are what its
    specialists do and what its own tests read."""

    stage = _stage(tmp_path)
    stage.settings, stage.scripts, stage.measured = settings, scripts, measured
    stage.toolbox_type = _cut_in_final_on(stage, FIRST)
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    persisted = await asyncio.to_thread(persisted_run if finishing else resumable_run, stage.layout.root)
    carried_on = (_recovery if finishing else _resumed)(stage, persisted.settings)
    carried_on.toolbox_type, carried_on.measured, carried_on.explored = _on(OTHER), reads, reads
    return carried_on, persisted.ended, await stage.repo.head(INTEGRATION_BRANCH), await stage.repo.head("b02")


def _checks(outcome: Any, head: str, branch_head: str) -> tuple[CandidateCheck, CandidateCheck]:
    """FINAL's checks of the merged head and of the branch's head, recorded on the node each names."""

    by_commit = {check.candidate.commit: check for check in outcome.final.checks}
    return by_commit[head], by_commit[branch_head]


async def test_a_merged_head_measured_again_under_its_record_is_not_reproduced_and_nothing_is_published(
    tmp_path: Path,
) -> None:
    """One machine whose node name changed between two legs. The first merged ``c2`` at 1060, 6.0 % over its root at
    1000. The second measures the root again at 1000 and the head at 980, which is what its new tests are judged
    against. FINAL holds the head to its record as that is worth here, 1060: its cold start at 980 is 7.5 % below
    and does not reproduce it. FINAL chooses nothing and the Recipe KB is handed nothing, as when the name had not
    changed."""

    merges = {**CURVES, BRANCH_HEAD: {**CURVES[BRANCH_HEAD], MAIN_POINT: 1060.0}}
    reads = {**CURVES, BRANCH_HEAD: {**CURVES[BRANCH_HEAD], MAIN_POINT: 980.0}}
    scripts = {"b02": SCRIPTS["b02"]}
    resumed, ended, head, _c2 = await _final_on_the_other_node(tmp_path, reads, scripts=scripts, measured=merges)
    resumed.recipe_kb = taking = TakingKB()

    outcome = await resumed.resume(ended)

    assert outcome.final is not None and outcome.final.chosen is None and outcome.exit_code == 1
    [merged] = outcome.final.checks
    measured_again = merged.candidate
    assert (measured_again.commit, measured_again.node) == (head, OTHER)
    assert (measured_again.recorded_value, measured_again.carried) == (980.0, 1060.0)
    assert merged.gain_pct == pytest.approx(-2.0) and merged.reproduction_pct == pytest.approx((980 / 1060 - 1) * 100)
    assert not merged.reproduced and merged.refused_by == (BELOW_REPRODUCTION_TOLERANCE,) and merged.waived == ()
    assert taking.written == []


async def test_a_branch_head_recorded_on_another_node_that_reads_under_this_node_s_root_is_not_reproduced(
    tmp_path: Path,
) -> None:
    """``c2`` was recorded at 1060 on the first node. Resumed under another node name, the root reads 1000 again and
    ``c2`` cold-starts at 980: 2.0 % under the root this leg measured, and 7.5 % below what its record is worth
    here. It is not reproduced. The rule's bar, which compares the cold start with the other node's value, is not
    what refuses it. The merged head is reproduced and chosen."""

    reads = {**CURVES, BRANCH_HEAD: {**CURVES[BRANCH_HEAD], MAIN_POINT: 980.0}}
    resumed, ended, head, c2 = await _final_on_the_other_node(tmp_path, reads)

    outcome = await resumed.resume(ended)

    assert (outcome.error, outcome.exit_code) == ("", 0)
    merged, branch = _checks(outcome, head, c2)
    assert (merged.candidate.node, branch.candidate.node) == (OTHER, FIRST)
    assert branch.gain_pct == pytest.approx(-2.0) and not branch.reproduced
    assert branch.refused_by == (BELOW_REPRODUCTION_TOLERANCE,) and branch.waived == (GAIN_BELOW_THRESHOLD,)
    assert merged.reproduced and merged.waived == () and outcome.final.chosen.commit == head


async def test_a_branch_head_recorded_on_another_node_that_holds_its_gain_on_this_one_is_reproduced_and_chosen(
    tmp_path: Path,
) -> None:
    """On a node that reads 0.9x the root reads 900 and ``c2``, recorded at 1060 over 1000 on the first node, is
    worth 954. It cold-starts at 954: 10 % below the value as it was recorded, and what the record is worth here.
    It is reproduced, and FINAL chooses it over the merged head at 936."""

    slower = _reading(CURVES, SLOWER)
    reads = {**slower, BRANCH_HEAD: {**slower[BRANCH_HEAD], MAIN_POINT: 954.0}}
    resumed, ended, head, c2 = await _final_on_the_other_node(tmp_path, reads)

    outcome = await resumed.resume(ended)

    assert (outcome.error, outcome.exit_code) == ("", 0)
    merged, branch = _checks(outcome, head, c2)
    assert (branch.candidate.node, branch.candidate.carried) == (FIRST, pytest.approx(954.0))
    assert branch.reproduction_pct == pytest.approx(0.0) and branch.gain_pct == pytest.approx(6.0)
    assert branch.reproduced and branch.refused_by == () and branch.waived == (GAIN_BELOW_THRESHOLD,)
    assert merged.reproduced and merged.curve[CONC] == pytest.approx(936.0)
    assert outcome.final.chosen.commit == c2


async def test_a_final_only_on_another_node_that_chooses_a_branch_head_publishes_the_pair_that_head_s_node_recorded(
    tmp_path: Path,
) -> None:
    """Stopped in FINAL on the first node, with ``c1`` merged and ``c2`` recorded on a branch at 1060, 6.0 % over
    the root at 1000. Finished with ``final-only`` on a node that reads 0.9x, where ``c2`` reads what its record is
    worth there, 954, over the merged head's 936: FINAL chooses it. The Recipe KB is handed the pair the first
    node recorded, 1060.0 and +6.0 %, and the search tree reads the head so: one node's value over that node's
    baseline, for a chosen branch head as for the merged head."""

    slower = _reading(CURVES, SLOWER)
    reads = {**slower, BRANCH_HEAD: {**slower[BRANCH_HEAD], MAIN_POINT: 954.0}}
    finishing, ended, head, c2 = await _final_on_the_other_node(tmp_path, reads, finishing=True)
    finishing.recipe_kb = taking = TakingKB()

    outcome = await finishing.finish(ended)

    assert outcome.error == "" and outcome.final is not None and outcome.final.chosen is not None
    assert outcome.final.chosen.commit == c2
    merged, branch = _checks(outcome, head, c2)
    assert (merged.curve[CONC], branch.curve[CONC]) == (pytest.approx(936.0), pytest.approx(954.0))
    [written] = taking.written
    assert (written[KB_METRIC], written[GAIN_METRIC]) == (pytest.approx(1060.0), pytest.approx(6.0))
    gains = _tree_gains(await finishing.handle(Role.OBSERVER).snapshot())
    assert gains["b02"] == [pytest.approx(6.0)], "1060 over the first node's 1000"
    assert gains[INTEGRATION_BRANCH] == [pytest.approx(4.0)], "the head measured again here, 936 over 900"


@pytest.mark.parametrize("finishing", [False, True], ids=["run_resume", "final_only"])
async def test_an_agentx_branch_head_recorded_on_another_node_is_held_to_the_decode_speed_of_this_node_s_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finishing: bool
) -> None:
    """``c2`` was recorded on the first node. Resumed under another node name, or finished there with
    ``final-only``, its cold start reads a P50 interactivity over the merged head's and a decode speed 6.0 % under
    the root this run measured. That floor reads this node's root and nothing of the other node's record, so it
    holds: the head is refused by it, and FINAL chooses the merged head."""

    reads = {**CURVES, BRANCH_HEAD: {**CURVES[BRANCH_HEAD], MAIN_POINT: 1060.0}}
    agentx = replace(SETTINGS, workload=AGENTX)
    carried_on, ended, head, c2 = await _final_on_the_other_node(tmp_path, reads, agentx, finishing=finishing)
    read = rulegate_rules.agentx_reading

    def with_a_slow_decode(result: TestResult, graded: str) -> dict[str, float]:
        """The rule's reading of a result; of FINAL's cold start of ``c2``, with a TPOT whose decode speed is 6.0 %
        under the root's, which the fake toolbox, moving every axis together, cannot measure."""

        request = carried_on.toolbox.requests[result.request_id]
        if request.purpose is Purpose.FINAL and request.parent_commit == c2:
            slow = DEFAULT_BASELINE[TPOT_P50] / 0.94
            rounds = tuple(replace(row, metrics={**row.metrics, TPOT_P50: slow}) for row in result.rounds)
            result = replace(result, rounds=rounds)
        return read(result, graded)

    monkeypatch.setattr(rulegate_rules, "agentx_reading", with_a_slow_decode)

    outcome = await (carried_on.finish(ended) if finishing else carried_on.resume(ended))

    assert outcome.error == "" and outcome.final is not None
    assert finishing or outcome.exit_code == 0, "a final-only ends as the session ended, by a signal here"
    merged, branch = _checks(outcome, head, c2)
    assert (merged.candidate.node, branch.candidate.node) == (OTHER, FIRST)
    assert branch.curve[CONC] > merged.curve[CONC], "by its interactivity alone it would be chosen"
    assert not branch.reproduced and branch.refused_by == (DECODE_SPEED_BELOW_ROOT,)
    assert DECODE_SPEED_BELOW_ROOT not in branch.waived
    assert merged.reproduced and outcome.final.chosen.commit == head


async def test_the_best_single_branch_of_heads_from_two_nodes_is_the_one_that_gained_more_on_its_own_node(
    tmp_path: Path,
) -> None:
    """``b02`` committed ``c2`` at 1060 on the first node, 6.0 % over its root at 1000, before the operator stopped
    the session. Resumed on a node that reads 0.9x, ``b03`` commits ``c3`` at 990, 10 % over this node's root at
    900. Neither merges. By their recorded values ``c2`` is the higher; it gained less, and carried to this node it
    is worth 954. FINAL takes ``c3`` for the session's single-branch work."""

    stage = _stage(tmp_path)

    async def stopped_by_the_operator(_branch: str, _head: str) -> None:
        stage.signalled_at = stage.time.now()
        os.kill(os.getpid(), signal.SIGTERM)

    stage.toolbox_type, stage.scripts = _on(FIRST), {"b02": SCRIPTS["b02"]}
    stage.steps = {"b02": stage.once_committed(stopped_by_the_operator)}
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    c2 = await stage.repo.head("b02")
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.toolbox_type, resumed.scripts = _on(OTHER), {"b03": (tagged("c3"),)}
    resumed.measured = {**_reading(CURVES, SLOWER), SECOND_LEG_HEAD: {MAIN_POINT: 900.0}}
    resumed.explored = {**_reading(EXPLORED, SLOWER), SECOND_LEG_HEAD: {MAIN_POINT: 990.0}}

    outcome = await resumed.resume(persisted.ended)

    assert outcome.error == "" and outcome.final is not None
    c3 = await resumed.repo.head("b03")
    progress = await stage.handle(Role.OBSERVER).progress()
    recorded = {row.head_commit: row.head_value[GRADED_OUTPUT] for row in progress if row.commits}
    assert recorded == {c2: pytest.approx(1060.0), c3: pytest.approx(990.0)}, "by its recorded value c2 is the higher"
    [best] = [check.candidate for check in outcome.final.checks if check.candidate.label == BEST_BRANCH_LABEL]
    assert (best.branch, best.commit, best.node, best.carried) == ("b03", c3, OTHER, pytest.approx(990.0))
    anchor = await session_anchor(stage.handle(Role.OBSERVER), progress, GRADED_OUTPUT)
    assert anchor.carried[c2] == pytest.approx(954.0), "1060 over the first node's 1000, where the root reads 900"


#: What ``b02``'s commit is recorded at on the first node where its lead is under the merge bar: 0.38 % over the
#: merged head's 1040.
UNDER_THE_BAR = 1044.0
#: And where its lead is over the bar: 1.0 % over the merged head's 1040.
OVER_THE_BAR = 1050.4


def _told(leg: Stage) -> list[str]:
    """Every stranded lead the judge of the leg ``leg`` was told, in the order of its calls."""

    return [lead for _system, said in leg.judge.calls for lead in _judge_state(said)["stranded_leads"]]


async def _stopped_once_its_merge_was_refused(
    tmp_path: Path, recorded: float = UNDER_THE_BAR
) -> tuple[Stage, str, str]:
    """A session on :data:`FIRST` that merged ``c1`` at 1040 over a root at 1000 and recorded ``c2`` on ``b02`` at
    ``recorded``, stopped by the operator in EXPLORE once ``c2``'s merge test refused it: its stage, the merged
    head and ``c2``."""

    stage = _stage(tmp_path)

    async def stopped_once_refused(_branch: str, head: str) -> None:
        observer = stage.handle(Role.OBSERVER)
        while True:
            committed = (await observer.snapshot()).committed
            merged = any(commit.merged_into is not None for commit in committed if commit.branch == "b01")
            last = next((commit.last_merge for commit in committed if commit.commit_id == head), None)
            if merged and last is not None and last.outcome in FAILED_MERGES:
                break
            await stage.time.sleep(VIRTUAL_POLL_SECONDS)
        stage.signalled_at = stage.time.now()
        os.kill(os.getpid(), signal.SIGTERM)

    stage.toolbox_type, stage.scripts = _on(FIRST), SCRIPTS
    stage.explored = {**CURVES, BRANCH_HEAD: {MAIN_POINT: recorded}}
    stage.steps = {"b02": stage.once_committed(stopped_once_refused)}
    assert (await stage.run()).stop_reason is SessionStopReason.SIGNAL
    return stage, await stage.repo.head(INTEGRATION_BRANCH), await stage.repo.head("b02")


@pytest.mark.parametrize(
    ("node", "reads"),
    [(FIRST, 1.0), (OTHER, 1.0), (OTHER, 0.98), (OTHER, 0.9)],
    ids=["the same node", "another name for it", "a node 2 % lower", "a node 10 % lower"],
)
async def test_a_lead_under_the_bar_where_both_heads_were_recorded_is_no_lead_on_the_node_the_session_is_carried_to(
    tmp_path: Path, node: str, reads: float
) -> None:
    """``b02``'s head leads the merged head by 0.38 % on the node that recorded both, under the merge bar. A leg on
    a node that reads 2 % lower measures the merged head again at 1019.2; by the two values as they are recorded
    ``b02`` would then lead by 2.4 %, a lead no node measured. Read as both records are worth there, it is still
    0.38 %: the judge is told of no stranded lead, the integrator does not test that merge once more, and a
    specialist that asks for its branch to follow the head is not told its head leads it."""

    stage, head, c2 = await _stopped_once_its_merge_was_refused(tmp_path)
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.toolbox_type = _on(node)
    resumed.measured, resumed.explored = _reading(CURVES, reads), _reading(stage.explored, reads)

    outcome = await resumed.resume(persisted.ended)

    assert outcome.error == "" and resumed.judge.calls, "the leg explored, and its judge was asked"
    snapshot = await stage.handle(Role.OBSERVER).snapshot()
    assert _told(resumed) == [] and stranded_leads(snapshot, GRADED_OUTPUT) == ()
    [attempts] = [commit.merge_attempts for commit in snapshot.committed if commit.commit_id == c2]
    assert attempts == 1, "the one test the first node ran of it"
    assert await stage.repo.head(INTEGRATION_BRANCH) == head and _lead(snapshot, c2, head) == ""


@pytest.mark.parametrize("reads", [1.0, 1.02, 0.9], ids=["the same values", "1.02x", "0.9x"])
async def test_a_lead_over_the_bar_where_both_heads_were_recorded_is_that_lead_on_the_node_the_session_is_carried_to(
    tmp_path: Path, reads: float
) -> None:
    """The other way. ``b02``'s head leads the merged head by 1.0 % on the node that recorded both, over the merge
    bar, and its merge test refused it. A leg on a node that reads 2 % higher measures the merged head again at
    1060.8, over ``b02``'s record: by the two values as they are recorded the lead is gone there, and on a node
    that reads 10 % lower it is 12.2 %. Read as both records are worth there, it is 1.0 % on every node: the judge
    of that leg is told so, and a specialist that asks for its branch to follow the head is told its head leads
    it by that much."""

    stage, head, c2 = await _stopped_once_its_merge_was_refused(tmp_path, OVER_THE_BAR)
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.toolbox_type = _on(OTHER)
    resumed.measured, resumed.explored = _reading(CURVES, reads), _reading(stage.explored, reads)

    outcome = await resumed.resume(persisted.ended)

    assert outcome.error == "" and resumed.judge.calls, "the leg explored, and its judge was asked"
    told = _told(resumed)
    assert told and all(line.startswith("b02 (stopped) leads integration by +1.0% on") for line in told)
    snapshot = await stage.handle(Role.OBSERVER).snapshot()
    [lead] = stranded_leads(snapshot, GRADED_OUTPUT)
    assert (lead.branch, lead.head_commit, lead.lead_pct) == ("b02", c2, pytest.approx(1.0))
    assert "+1.00% above the integration head" in _lead(snapshot, c2, head)


@pytest.mark.parametrize("reads", [1.0, 1.02, 1.1, 0.9], ids=["the same values", "1.02x", "1.1x", "0.9x"])
async def test_a_lead_that_strands_on_the_node_a_session_was_carried_to_is_reported_over_that_node_s_root(
    tmp_path: Path, reads: float
) -> None:
    """Nothing merged on the first node, whose root read 1000. On the node the session is carried to, ``b03``
    commits ``c3`` 6.0 % over that node's root, and its merge test refuses it. That leg's judge is told a lead of
    6.0 %, and CLOSE's breakdown reports the span at that peak. Over the root as the first node read it, the peak
    would be 16.6 % on a node that reads 1.1x, and there would be no span on one that reads 0.9x."""

    stage = await _left_on_the_first_node(tmp_path)
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.toolbox_type, resumed.scripts = _on(OTHER), {"b03": (tagged("c3"),)}
    resumed.measured = {**_reading(CURVES, reads), SECOND_LEG_HEAD: {MAIN_POINT: ROOT_VALUE * reads}}
    resumed.explored = {**_reading(EXPLORED, reads), SECOND_LEG_HEAD: {MAIN_POINT: 1.06 * ROOT_VALUE * reads}}

    outcome = await resumed.resume(persisted.ended)

    assert outcome.error == ""
    told = _told(resumed)
    assert told and all(line.startswith("b03 leads integration by +6.0% on output_throughput") for line in told)
    [span] = json.loads((stage.layout.reports / "session_breakdown.json").read_text())["close"]["stranded"]
    assert (span["branch"], span["peak_lead_pct"]) == ("b03", pytest.approx(6.0))
    said = _lead(await stage.handle(Role.OBSERVER).snapshot(), await resumed.repo.head("b03"), await stage.root())
    assert "+6.00% above the integration head" in said
    assert "the two as the session held them when the later was recorded, carried to its latest baseline" in said


async def test_a_branch_of_the_later_leg_is_read_beside_the_head_as_that_node_measured_it_again(tmp_path: Path) -> None:
    """The merged head does not reproduce its record on the node the session is carried to: its record, 1040 over a
    root at 1000, is worth 1019.2 against that node's root at 980, and that node measures it again at 1010. ``b03``
    then commits ``c3`` on it at 1017 there, and its merge test refuses it. Both values are that node's own: the
    lead is 0.69 %, over the bar, and the judge of that leg is told so; beside the head's record carried there it
    would be no lead. ``b02``, which the first node recorded 0.38 % over the head it recorded, is no lead on either
    node, whatever the later node measured the head at."""

    stage, head, c2 = await _stopped_once_its_merge_was_refused(tmp_path)
    persisted = await asyncio.to_thread(resumable_run, stage.layout.root)
    resumed = _resumed(stage, persisted.settings)
    resumed.toolbox_type, resumed.scripts = _on(OTHER), {"b03": (tagged("c3"),)}
    again = {MERGED: dict.fromkeys(CURVES[MERGED], 1010.0), ON_THE_MERGED_HEAD: {MAIN_POINT: 1010.0}}
    resumed.measured = {**_reading(CURVES, 0.98), **again}
    resumed.explored = {**_reading(stage.explored, 0.98), ON_THE_MERGED_HEAD: {MAIN_POINT: 1017.0}}

    outcome = await resumed.resume(persisted.ended)

    assert outcome.error == ""
    told = _told(resumed)
    assert told and all(line.startswith("b03 leads integration by +0.7% on") for line in told), told
    snapshot = await stage.handle(Role.OBSERVER).snapshot()
    [lead] = stranded_leads(snapshot, GRADED_OUTPUT)
    assert (lead.branch, lead.lead_pct) == ("b03", pytest.approx(0.693, abs=0.001))
    assert (lead.head_value, lead.integration_value) == (pytest.approx(1017.0), pytest.approx(1010.0))
    spans = json.loads((stage.layout.reports / "session_breakdown.json").read_text())["close"]["stranded"]
    peaks = {span["branch"]: span["peak_lead_pct"] for span in spans}
    # ``b02``'s span is the first node's: its commit stood 4.4 % over the root there until ``c1`` merged.
    assert peaks == {"b02": pytest.approx(4.4), "b03": pytest.approx(0.693, abs=0.001)}
    assert await stage.repo.head(INTEGRATION_BRANCH) == head and _lead(snapshot, c2, head) == ""
    assert "+0.69% above the integration head" in _lead(snapshot, await resumed.repo.head("b03"), head)
