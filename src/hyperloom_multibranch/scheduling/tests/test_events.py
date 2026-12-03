# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The events the judge is shown: a merge that moved the integration head by a large gain, the bottleneck of the
integration head's profile moving, a quarantined node, and how far each branch lies behind the integration head."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest
from hyperloom.measure.failures import PROFILER_DIED
from hyperloom.contracts.recipe import LaunchConfig, Recipe
from hyperloom_multibranch.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom_multibranch.contracts.blackboard.records import (
    BranchProgress,
    EnvironmentChange,
    OpShares,
    QuarantineEvent,
    TestRecord,
)
from hyperloom_multibranch.contracts.blackboard.vocab import MergeOutcome, QuarantineAction
from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.scheduling.clock import Clock
from hyperloom_multibranch.scheduling.decisions import DecisionLog
from hyperloom_multibranch.scheduling.events import (
    HEAD_MOVED_DURING_PROFILE,
    MB_BIG_GAIN_BARS,
    MB_BOTTLENECK_SHIFT_PP,
    PROFILE_EXISTS,
    PROFILE_UNAVAILABLE,
    PROFILE_NOT_ANALYSED,
    TRACE_UNUSABLE,
    EventKind,
    IntegrationProfiler,
    SessionEvents,
    behind_integration_pct,
    bottleneck_moved,
    integration_moved,
)
from hyperloom_multibranch.scheduling.integrator import MergeReport
from hyperloom_multibranch.scheduling.requests import SessionTests, integration_test_request
from hyperloom_multibranch.scheduling.settings import InferenceXShape, KernelOptimizer, Workload
from hyperloom_multibranch.toolbox.analysis import CODE_PROFILE_UNVERIFIED
from hyperloom_multibranch.toolbox.tests.fake import FakeToolbox, FakeWiring
from hyperloom_multibranch.toolbox.tests import fake_model
from hyperloom_multibranch.toolbox.tests.fake_model import Fate, FakeToolboxConfig
from hyperloom_multibranch.toolbox.tools.base import JobStatus

METRIC = "output_throughput"
BAR = 2.0
INFERENCEX = Workload("org/model", "vllm", 1, 16, "fp8", "mi355x", KernelOptimizer.FORGE, InferenceXShape(1024, 1024))
AGENTX = replace(INFERENCEX, inferencex=None)


def _merged(gain_pct: float, outcome: MergeOutcome = MergeOutcome.MERGED) -> MergeReport:
    merged = "c-merged" if outcome is MergeOutcome.MERGED else None
    return MergeReport("c1", "c-root", outcome, "", "r1", merged, gain_pct=gain_pct, threshold_pct=BAR)


@pytest.mark.parametrize("gain_pct", [-1.5, 0.5], ids=["regressed", "below_the_large_gain"])
def test_a_merged_foundation_fix_moves_the_integration_head_whatever_its_gain(gain_pct: float) -> None:
    event = integration_moved(replace(_merged(gain_pct), foundation_fix=True))

    assert event is not None and event.kind is EventKind.INTEGRATION_MOVED
    assert event.reason.startswith("a foundation fix moved the integration head")
    assert (event.detail["gain_pct"], event.detail["foundation_fix"]) == (gain_pct, True)


def _row(branch: str, value: float | None, *, running: bool = True) -> BranchProgress:
    head_value = {} if value is None else {METRIC: value}
    return BranchProgress(branch, running, "c-root", f"c-{branch}", 3, 1, 10.0, head_value)


def test_each_running_specialist_branch_is_shown_how_far_it_lies_behind_the_integration_head() -> None:
    progress = (
        _row(INTEGRATION_BRANCH, 1200.0),
        _row("b01", 1100.0),
        _row("b02", 1250.0),
        _row("b03", 900.0, running=False),
        _row("b04", None),
    )

    behind = behind_integration_pct(progress, {METRIC: 1200.0}, {METRIC: 1000.0}, METRIC)

    assert behind == {"b01": pytest.approx(10.0), "b02": pytest.approx(-5.0)}
    assert behind_integration_pct(progress, {}, {METRIC: 1000.0}, METRIC) == {}


@dataclass(frozen=True)
class _Snapshot:
    """The two views of a blackboard snapshot the events read."""

    quarantined: tuple[QuarantineEvent, ...]
    environment_changes: tuple[EnvironmentChange, ...]


class _Health:
    """The blackboard's snapshot as the events read it: the quarantines in force and the environment changes."""

    def __init__(self) -> None:
        self.events: list[QuarantineEvent] = []
        self.changes: list[EnvironmentChange] = []

    async def record_quarantine(self, event: QuarantineEvent) -> None:
        self.events.append(event)

    async def snapshot(self) -> Any:
        quarantined = tuple(event for event in self.events if event.action is QuarantineAction.QUARANTINE)
        return _Snapshot(quarantined, tuple(self.changes))


def _logged(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def log(tmp_path: Path) -> Path:
    return tmp_path / "MB-decisions.jsonl"


async def _no_wait(seconds: float) -> None:
    del seconds
    await asyncio.sleep(0)


CLOCK = Clock(now=lambda: 7.0, sleep=_no_wait)


class _Shares:
    """The blackboard's op shares by commit, as the TraceLens results put them there, a commit no analysis left any of
    its own taking the latest of its recipe (``recipes`` names, for a commit, the commit whose recipe it holds), and the
    records of the tests ``toolbox`` holds."""

    def __init__(self, shares: Mapping[str, OpShares] | None = None, recipes: Mapping[str, str] | None = None) -> None:
        self.shares = dict(shares or {})
        self.recipes = dict(recipes or {})
        self.reads: list[str] = []
        self.toolbox: FakeToolbox

    async def op_shares(self, commit_id: str) -> OpShares | None:
        self.reads.append(commit_id)
        own = self.shares.get(commit_id)
        if own is not None:
            return own
        recipe = self.recipes.get(commit_id, commit_id)
        return next(
            (found for commit, found in reversed(self.shares.items()) if self.recipes.get(commit, commit) == recipe),
            None,
        )

    async def record(self, request_id: str) -> TestRecord:
        return TestRecord(self.toolbox.requests[request_id])


def _events(
    health: _Health,
    log: Path,
    toolbox: FakeToolbox | None = None,
    shares: _Shares | None = None,
    workload: Workload = INFERENCEX,
) -> SessionEvents:
    toolbox = toolbox or FakeToolbox()
    records = shares or _Shares()
    records.toolbox = toolbox
    profiler = IntegrationProfiler(toolbox, SessionTests(toolbox, CLOCK), records, CLOCK)  # type: ignore[arg-type]
    return SessionEvents(health, DecisionLog(log, CLOCK), profiler, toolbox, workload)


async def test_a_node_whose_environment_moved_is_shown_once_with_each_field_before_and_after(log: Path) -> None:
    health = _Health()
    events = _events(health, log)
    health.changes.append(
        EnvironmentChange("node-0", "r7", 5.0, {"power_cap_w": ("750.0", "600.0"), "image_digest": ("sha:a", "sha:b")})
    )

    assert await events.detect()
    [shown] = events.hand_over()

    assert shown.kind is EventKind.ENVIRONMENT_CHANGED
    assert shown.reason == "node node-0 moved: image_digest sha:a -> sha:b, power_cap_w 750.0 -> 600.0"
    assert shown.detail == {
        "node": "node-0",
        "request_id": "r7",
        "changed": {
            "power_cap_w": {"before": "750.0", "after": "600.0"},
            "image_digest": {"before": "sha:a", "after": "sha:b"},
        },
    }
    assert not await events.detect()
    health.changes.append(EnvironmentChange("node-0", "r9", 6.0, {"gpu_model": ("MI300X", "MI355X")}))
    assert await events.detect()
    assert [event.detail["request_id"] for event in events.hand_over()] == ["r9"]
    assert [row["detail"]["event"] for row in _logged(log)] == ["environment_changed", "environment_changed"]


def _op_shares(
    commit: str, shares: Mapping[str, float], job: str = "job-0", profile_request_id: str = "r-profile"
) -> OpShares:
    return OpShares(commit, job, profile_request_id, shares)


@pytest.mark.parametrize(
    ("after", "moved"),
    [
        ({"attn": 55.0, "gemm": 30.0}, False),
        ({"attn": 60.0 - MB_BOTTLENECK_SHIFT_PP - 1, "gemm": 30.0}, True),
        ({"gemm": 50.0, "attn": 40.0}, True),
    ],
    ids=["same_op_small_drop", "same_op_large_drop", "new_largest_op"],
)
def test_the_bottleneck_moves_when_the_largest_op_changes_or_its_share_falls_far(
    after: dict[str, float], moved: bool
) -> None:
    event = bottleneck_moved(_op_shares("c-old", {"attn": 60.0, "gemm": 30.0}), _op_shares("c-new", after))

    assert (event is not None) is moved
    if event is not None:
        assert event.kind is EventKind.BOTTLENECK_MOVED
        assert (event.detail["previous_largest_op"], event.detail["commit"]) == ("attn", "c-new")


class _HeadRecipes:
    """An experiment repository in which every commit holds a recipe of its own, as heads a large merge moved between
    do, except that each commit ``merged`` maps to holds the recipe of the commit it merged; the toolbox keys a
    profile by its recipe, so heads sharing one share a profile. Its root is ``c-root``, the head every merge here
    moves from."""

    def __init__(self, merged: Mapping[str, str] | None = None) -> None:
        self._merged = dict(merged or {})

    async def root(self) -> str:
        return "c-root"

    async def read_recipe(self, commit: str) -> Recipe:
        recipe_of = self._merged.get(commit, commit)
        return Recipe(FakeToolboxConfig().image_digest, LaunchConfig(envs={"HL_TEST_HEAD": recipe_of}))


class _AnalysingToolbox(FakeToolbox):
    """The toolbox module's fake with an analysis route: a TraceLens job that runs until ``finish`` puts its op shares
    in the blackboard; not a placeholder, the fake has no tool jobs of its own."""

    def __init__(self, shares: _Shares, repo: _HeadRecipes | None = None, **options: Any) -> None:
        super().__init__(wiring=FakeWiring(repo=repo or _HeadRecipes()), **options)  # type: ignore[arg-type]
        self._shares = shares
        self.analyses: list[tuple[str, str, dict[str, Any], str]] = []
        self.status = JobStatus.RUNNING
        self.error_class = ""
        self.rejection: RequestRejected | None = None
        self.asked: list[TestRequest] = []

    async def submit_test(self, request: TestRequest) -> str:
        self.asked.append(request)
        return await super().submit_test(request)

    async def submit_analysis(
        self, branch: str, tool: str, params: Mapping[str, Any], profile_request_id: str = ""
    ) -> str:
        if self.rejection is not None:
            raise self.rejection
        self.analyses.append((branch, tool, dict(params), profile_request_id))
        return f"job-{len(self.analyses)}"

    def tool_status(self, job_id: str) -> JobStatus:
        return self.status

    def tool_result(self, job_id: str) -> dict[str, Any]:
        return {"status": "failed", "error_class": self.error_class} if self.error_class else {}

    def finish(self, commit: str, shares: Mapping[str, float]) -> None:
        profiled = self.analyses[-1][3]
        self._shares.shares[commit] = _op_shares(commit, shares, f"job-{len(self.analyses)}", profiled)
        self.status = JobStatus.SUCCEEDED


BEFORE = {"attn": 60.0, "gemm": 30.0}
WAIT_SECONDS = 10.0


def _moved_onto(head: str) -> MergeReport:
    return MergeReport(
        "c1", "c-root", MergeOutcome.MERGED, "", "r1", head, gain_pct=MB_BIG_GAIN_BARS * BAR, threshold_pct=BAR
    )


async def _until(condition: Any) -> None:
    """Bounded by wall time, not a count of yields, which a loaded CI runner can exhaust. It yields without
    sleeping, so it sees a state the next step of the event loop would leave, such as a profile still running."""

    deadline = time.monotonic() + WAIT_SECONDS
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("the condition never held")
        await asyncio.sleep(0)


@pytest.mark.parametrize(
    ("error_class", "profiles_again"),
    [("trace_without_gpu_kernels", False), ("trace_without_serving_steps", False), ("subprocess_timeout", True)],
)
async def test_a_trace_no_analysis_can_use_ends_the_profiles_and_any_other_analysis_failure_does_not(
    log: Path, error_class: str, profiles_again: bool
) -> None:
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    await _until(lambda: toolbox.analyses)

    toolbox.status, toolbox.error_class = JobStatus.FAILED, error_class
    await _until(lambda: not events.profiling)
    assert not await events.detect()
    events.note_merges((_moved_onto("c-next"),))
    await events.detect()

    assert events.profiling is profiles_again
    profiled = ["c-merged", "c-next"][: 1 + profiles_again]
    await _until(lambda: [request.parent_commit for request in toolbox.requests.values()] == profiled)
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert profile["reason"] == (PROFILE_NOT_ANALYSED if profiles_again else TRACE_UNUSABLE)
    assert (profile["detail"]["analysis"], profile["detail"]["error_class"]) == ("failed", error_class)
    await events.stop_profiling()


async def test_a_head_that_moved_while_a_profile_ran_is_profiled_when_that_one_ends(log: Path) -> None:
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    await _until(lambda: toolbox.analyses)

    events.note_merges((_moved_onto("c-next"),))
    await events.detect()
    toolbox.finish("c-merged", {"gemm": 55.0, "attn": 30.0})
    await _until(lambda: not events.profiling)
    await events.detect()

    await _until(lambda: len(toolbox.requests) == 2)
    assert [request.parent_commit for request in toolbox.requests.values()] == ["c-merged", "c-next"]
    assert events.profiling
    await events.stop_profiling()


async def test_a_head_whose_recipe_a_branch_is_profiling_waits_for_that_profile_and_analyses_it(log: Path) -> None:
    shares = _Shares(recipes={"c-merged": "c-b01"})
    toolbox = _AnalysingToolbox(shares, _HeadRecipes({"c-merged": "c-b01"}), autorun=False)
    branch_profile = await _branch_profiled(toolbox, "c-b01")
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))

    await events.detect()
    await _until(lambda: len(toolbox.asked) == 2)
    assert events.profiling and toolbox.analyses == []
    await toolbox.drain()
    await _until(lambda: toolbox.analyses)
    toolbox.finish("c-merged", {"gemm": 55.0, "attn": 30.0})
    await _until(lambda: not events.profiling)
    assert not await events.detect()

    assert list(toolbox.requests) == [branch_profile]
    assert toolbox.analyses == [(INTEGRATION_BRANCH, "tracelens", {}, branch_profile)]
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert (profile["reason"], profile["detail"]["request_id"], profile["detail"]["job_id"]) == (
        PROFILE_EXISTS,
        branch_profile,
        "job-1",
    )
    assert [aim.op for aim in await events.focus_on("c-merged", (), 1)] == ["gemm"]


@pytest.mark.parametrize("ended", ["failed", "withdrawn"])
async def test_a_reused_profile_that_ended_without_a_trace_leaves_the_head_unprofiled_and_profiling_on(
    log: Path, ended: str
) -> None:
    shares = _Shares()
    toolbox = _AnalysingToolbox(shares, autorun=False)
    toolbox.script(lambda request: request.branch_id == "b01", [Fate.MEASUREMENT])
    branch_profile = await _branch_profiled(toolbox, "c-merged")
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))

    await events.detect()
    await _until(lambda: len(toolbox.asked) == 2)
    if ended == "failed":
        await toolbox.drain()
    else:
        await toolbox.cancel(branch_profile)
    await _until(lambda: not events.profiling)
    assert not await events.detect()

    assert toolbox.analyses == []
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert profile["reason"] == PROFILE_EXISTS and profile["detail"]["request_id"] == branch_profile
    assert {"failed": "validity", "withdrawn": "withdrawn"}[ended] in profile["detail"]
    events.note_merges((_moved_onto("c-next"),))
    await events.detect()
    assert events.profiling, "another branch's profile that ended without a trace says nothing of the backend"
    await events.stop_profiling()


async def test_a_profile_whose_server_died_in_its_window_twice_ends_unmeasured_and_no_profile_is_asked_again(
    log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A death in the window that the retry meets again is the image's tracer: the profile ends unmeasured, not the
    commit's failure, and the session asks for no profile again."""
    monkeypatch.setitem(fake_model.FAILURE_REASONS, Fate.INFRA, f"{PROFILER_DIED}: RuntimeError: cancelled")
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    toolbox.script(lambda request: request.kind is TestKind.PROFILE, [Fate.INFRA, Fate.INFRA, Fate.OK])
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    events.hand_over()
    await _until(lambda: not events.profiling)

    events.note_merges((_moved_onto("c-next"),))
    await events.detect()

    assert not events.profiling and len(toolbox.requests) == 1 and toolbox.analyses == []
    [request_id] = toolbox.requests
    assert len((await toolbox.outcome(request_id)).attempts) == 2, "the death in the window was retried once only"
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert profile["reason"] == PROFILE_UNAVAILABLE
    assert profile["detail"]["validity"] == "measurement_failed"
    assert profile["detail"]["failure_reason"].startswith(f"{PROFILER_DIED}: ")


async def test_a_profile_that_failed_unexpectedly_raises_once_from_stop(log: Path) -> None:
    shares = _Shares()
    toolbox = _AnalysingToolbox(shares)
    toolbox.rejection = RequestRejected("backend gone", "backend_gone")
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    await _until(lambda: not events.profiling)

    with pytest.raises(RequestRejected, match="backend gone"):
        await events.stop_profiling()
    await events.stop_profiling()


async def test_a_merge_during_the_profile_is_recorded_and_the_next_move_profiles_again(log: Path) -> None:
    shares = _Shares()
    toolbox = _AnalysingToolbox(shares)
    toolbox.rejection = RequestRejected("not on the head", CODE_PROFILE_UNVERIFIED)
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    await _until(lambda: not events.profiling)

    await events.detect()
    events.note_merges((_moved_onto("c-next"),))
    await events.detect()

    await _until(lambda: len(toolbox.requests) == 2)
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert (profile["reason"], profile["detail"]["code"]) == (HEAD_MOVED_DURING_PROFILE, CODE_PROFILE_UNVERIFIED)


async def _branch_profiled(toolbox: _AnalysingToolbox, commit: str) -> str:
    return await toolbox.submit_test(
        replace(integration_test_request(TestKind.PROFILE, Purpose.PROFILE, commit), branch_id="b01")
    )


async def test_an_agentx_head_whose_recipe_a_branch_profiled_reads_that_profiles_shares_without_profiling_again(
    log: Path,
) -> None:
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)}, recipes={"c-merged": "c-b01"})
    toolbox = _AnalysingToolbox(shares, _HeadRecipes({"c-merged": "c-b01"}), autorun=False)
    branch_profile = await _branch_profiled(toolbox, "c-b01")
    await toolbox.drain()
    shares.shares["c-b01"] = OpShares("c-b01", "job-b01", branch_profile, {"gemm": 55.0, "attn": 30.0})
    events = _events(_Health(), log, toolbox, shares, workload=AGENTX)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    events.hand_over()

    events.branches_opened_on("c-merged")
    await _until(lambda: not events.profiling)

    assert await events.detect()
    [shifted] = events.hand_over()
    assert (shifted.kind, shifted.detail["commit"]) == (EventKind.BOTTLENECK_MOVED, "c-b01")
    assert list(toolbox.requests) == [branch_profile] and toolbox.analyses == []
    assert [aim.op for aim in await events.focus_on("c-merged", ("moe",), 2)] == ["moe", "gemm"]
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert (profile["reason"], profile["detail"]["request_id"]) == (PROFILE_EXISTS, branch_profile)
