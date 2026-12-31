# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The events the judge is shown: a merge that moved the integration head by a large gain, the bottleneck of the
integration head's profile moving, cards of a node lost, and how far each branch lies behind the integration head."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from hyperloom.blackboard.tests.two_nodes import CarriedOn, OneNode
from hyperloom.contracts.toolbox import RejectionCode
from hyperloom.contracts.measurement import Purpose, TestKind, TestRequest
from hyperloom.measure.failures import PROFILER_DIED
from hyperloom.contracts.recipe import LaunchConfig, Recipe
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.contracts.blackboard.records import (
    BranchProgress,
    EnvironmentChange,
    OpShares,
    QuarantineEvent,
    TestRecord,
)
from hyperloom.contracts.blackboard.vocab import MergeOutcome, QuarantineAction
from hyperloom.contracts.toolbox import MeasurementCapacity, RequestRejected
from hyperloom.session.clock import Clock
from hyperloom.scheduling.decisions import DecisionLog
from hyperloom.scheduling.events import (
    HEAD_MOVED_DURING_PROFILE,
    BIG_GAIN_BARS,
    BOTTLENECK_SHIFT_PP,
    PROFILE_EXISTS,
    PROFILE_NOT_SCHEDULED,
    PROFILE_UNAVAILABLE,
    PROFILE_WITHDRAWN,
    PROFILED,
    PROFILE_NOT_ANALYSED,
    TRACE_UNUSABLE,
    EventKind,
    IntegrationProfiler,
    SessionEvents,
    behind_integration_pct,
    bottleneck_moved,
    integration_moved,
    no_measurement_cards,
)
from hyperloom.scheduling.explore import ExploreWindow
from hyperloom.scheduling.integrator import MergeReport
from hyperloom.scheduling.tests.loop_doubles import doubled_loop
from hyperloom.scheduling.tests.test_branches import NOW
from hyperloom.session.requests import SessionTests, integration_test_request
from hyperloom.session.settings import InferenceXShape, Workload
from hyperloom.toolbox.tests.fake import FakeToolbox, FakeWiring
from hyperloom.toolbox.tests import fake_model
from hyperloom.toolbox.tests.fake_model import Fate, FakeToolboxConfig
from hyperloom.toolbox.tools.base import JobStatus

METRIC = "output_throughput"
BAR = 2.0
INFERENCEX = Workload("org/model", "vllm", 1, 16, "fp8", "mi355x", InferenceXShape(1024, 1024))
AGENTX = replace(INFERENCEX, inferencex=None)


def _merged(gain_pct: float, outcome: MergeOutcome = MergeOutcome.MERGED) -> MergeReport:
    merged = "c-merged" if outcome is MergeOutcome.MERGED else None
    return MergeReport("c1", "c-root", outcome, "", "r1", merged, gain_pct=gain_pct, threshold_pct=BAR)


@pytest.mark.parametrize(("bars", "moved"), [(BIG_GAIN_BARS, True), (1.5, False)], ids=["two_bars", "one_and_a_half"])
def test_a_merge_moves_the_integration_head_from_its_gain_in_bars(bars: float, moved: bool) -> None:
    event = integration_moved(_merged(bars * BAR))

    assert (event is not None) is moved
    if event is not None:
        assert event.kind is EventKind.INTEGRATION_MOVED
        assert event.detail == {
            "candidate": "c1",
            "merged_commit": "c-merged",
            "gain_pct": bars * BAR,
            "threshold_pct": BAR,
            "foundation_fix": False,
        }


@pytest.mark.parametrize("gain_pct", [-1.5, 0.5], ids=["regressed", "below_the_large_gain"])
def test_a_merged_foundation_fix_moves_the_integration_head_whatever_its_gain(gain_pct: float) -> None:
    event = integration_moved(replace(_merged(gain_pct), foundation_fix=True))

    assert event is not None and event.kind is EventKind.INTEGRATION_MOVED
    assert event.reason.startswith("a foundation fix moved the integration head")
    assert (event.detail["gain_pct"], event.detail["foundation_fix"]) == (gain_pct, True)


def test_only_a_merged_report_moves_the_integration_head() -> None:
    assert integration_moved(_merged(10 * BAR, MergeOutcome.NOT_STACKABLE)) is None
    assert integration_moved(replace(_merged(0.0, MergeOutcome.NOT_STACKABLE), foundation_fix=True)) is None
    assert integration_moved(MergeReport("c1", "c-root", MergeOutcome.MERGED, "", "r1", "c-merged")) is None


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

    one_node: Any = OneNode()

    behind = behind_integration_pct(one_node, progress, {METRIC: 1000.0}, METRIC)

    assert behind == {"b01": pytest.approx(10.0), "b02": pytest.approx(-5.0)}
    assert behind_integration_pct(one_node, progress[1:], {METRIC: 1000.0}, METRIC) == {}
    assert behind_integration_pct(one_node, progress, {}, METRIC) == {}


def test_a_branch_an_earlier_node_recorded_lies_behind_the_head_by_what_the_two_gained_not_by_the_nodes() -> None:
    """The session began where its root read 1000 and was carried on to a node that reads 2 % lower, which measured
    the merged head again at 1010: under what its record is worth there, 1019.2. ``b01``'s head, recorded at 1030 on
    the first node, was 1 % of the root behind the head's 1040 there, and still is; by the two values as they are
    recorded it would lead by 2 %. ``b02``'s head, recorded on the later node at 1000, lies behind the head as that
    node measured it, and not behind the head's record carried there."""

    moved: Any = CarriedOn(
        1000.0,
        980.0,
        {"c-integration": 1040.0, "c-b01": 1030.0, "c-b02": 1000.0},
        frozenset({"c-integration", "c-b01"}),
        {"c-integration": 1010.0},
    )
    progress = (_row(INTEGRATION_BRANCH, 1010.0), _row("b01", 1030.0), _row("b02", 1000.0))

    behind = behind_integration_pct(moved, progress, {METRIC: 980.0}, METRIC)

    assert behind == {"b01": pytest.approx(1.0), "b02": pytest.approx((1010.0 - 1000.0) / 980.0 * 100.0)}
    assert (1010.0 - 1030.0) / 980.0 * 100.0 == pytest.approx(-2.04, abs=0.01)


def test_a_branch_that_has_not_committed_lies_behind_a_merge_of_its_leg_by_that_leg_s_own_two_values() -> None:
    """The later node measured the merged head again at 1010 and merged on it at 1017. ``b03`` opened on that head there
    and has not committed: it is 0.71 % of the root behind. By the head's first record carried, 1019.2, it would be
    told ahead."""

    moved: Any = CarriedOn(1000.0, 980.0, {"c1": 1040.0, "c2": 1017.0}, frozenset({"c1"}), {"c1": 1010.0})
    progress = (
        BranchProgress(INTEGRATION_BRANCH, True, "c-root", "c2", 1, 2, 1.0, {METRIC: 1017.0}),
        BranchProgress("b03", True, "c1", "c1", 1, 0, 1.0, {METRIC: 1010.0}),
    )

    assert behind_integration_pct(moved, progress, {METRIC: 980.0}, METRIC) == {"b03": pytest.approx(700.0 / 980.0)}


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
    """The blackboard's op shares by commit, as the trace digests put them there, a commit no analysis left any of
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


def _largest(shares: OpShares | None, count: int) -> list[str]:
    return [op for op, _ in shares.largest(count)] if shares is not None else []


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


@pytest.mark.parametrize(
    ("capacity", "stops"),
    [
        (MeasurementCapacity(8, 3), True),
        (MeasurementCapacity(8, 4), False),
        (MeasurementCapacity.unknown(), False),
    ],
    ids=["fewer_than_a_test_needs", "as_many_as_a_test_needs", "unknown"],
)
def test_a_toolbox_runs_out_of_cards_below_what_one_test_needs_and_never_when_it_does_not_know(
    capacity: MeasurementCapacity, stops: bool
) -> None:
    event = no_measurement_cards(capacity, 4)

    assert (event is not None) is stops
    if event is not None:
        assert (event.kind, event.reason) == (
            EventKind.NO_MEASUREMENT_CARDS,
            "the toolbox can measure on 3 of its 8 cards, a test needs 4",
        )
        assert event.detail == {"usable_cards": 3, "total_cards": 8, "cards_per_test": 4}


async def test_a_card_shortage_is_recorded_and_never_shown_to_the_judge(log: Path) -> None:
    toolbox = FakeToolbox()
    enough = _events(_Health(), log, toolbox, workload=replace(INFERENCEX, tp=8))
    short = _events(_Health(), log, toolbox, workload=replace(INFERENCEX, tp=9))

    assert not await enough.record_card_shortage() and _logged(log) == []
    assert await short.record_card_shortage()
    assert short.hand_over() == ()
    [row] = _logged(log)
    assert (row["kind"], row["detail"]["event"]) == ("event", "no_measurement_cards")


async def test_lost_cards_are_shown_once_and_recorded(log: Path) -> None:
    health = _Health()
    events = _events(health, log)
    await health.record_quarantine(QuarantineEvent("node-0", QuarantineAction.QUARANTINE, "sandbox kept", (2, 3)))

    assert await events.detect()
    [shown] = events.hand_over()

    assert (shown.kind, shown.detail) == (
        EventKind.ENVIRONMENT_CHANGED,
        {"node": "node-0", "gpu_ids": [2, 3], "quarantine_reason": "sandbox kept"},
    )
    assert not await events.detect() and events.hand_over() == ()
    [row] = _logged(log)
    assert (row["kind"], row["reason"], row["detail"]["event"]) == (
        "event",
        "cards 2, 3 of node node-0 lost",
        "environment_changed",
    )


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


async def test_a_big_merge_is_an_event_at_the_next_detection_and_a_small_one_is_not(log: Path) -> None:
    events = _events(_Health(), log)
    events.note_merges((_merged(1.5 * BAR), _merged(BIG_GAIN_BARS * BAR)))

    assert await events.detect()
    assert [event.kind for event in events.hand_over()] == [EventKind.INTEGRATION_MOVED]
    events.note_merges(())
    assert not await events.detect()
    assert [row["detail"]["event"] for row in _logged(log)] == ["integration_moved"]


async def test_events_wait_for_the_next_judge_call_however_many_ticks_pass(log: Path) -> None:
    health = _Health()
    events = _events(health, log)
    events.note_merges((_merged(BIG_GAIN_BARS * BAR),))
    assert await events.detect()
    await health.record_quarantine(QuarantineEvent("node-0", QuarantineAction.QUARANTINE, "lost", (2,)))
    assert await events.detect()

    assert [event.kind for event in events.hand_over()] == [EventKind.INTEGRATION_MOVED, EventKind.ENVIRONMENT_CHANGED]


def _op_shares(
    commit: str, shares: Mapping[str, float], job: str = "job-0", profile_request_id: str = "r-profile"
) -> OpShares:
    return OpShares(commit, job, profile_request_id, shares)


@pytest.mark.parametrize(
    ("after", "moved"),
    [
        ({"attn": 55.0, "gemm": 30.0}, False),
        ({"attn": 60.0 - BOTTLENECK_SHIFT_PP - 1, "gemm": 30.0}, True),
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


def test_a_bottleneck_without_shares_to_compare_has_not_moved() -> None:
    assert bottleneck_moved(None, _op_shares("c-new", {"gemm": 50.0})) is None
    assert bottleneck_moved(_op_shares("c-old", {"gemm": 50.0}), None) is None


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
    """The toolbox module's fake with an analysis route: a trace job that runs until ``finish`` puts its op shares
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
        "c1", "c-root", MergeOutcome.MERGED, "", "r1", head, gain_pct=BIG_GAIN_BARS * BAR, threshold_pct=BAR
    )


async def _until(condition: Any) -> None:
    """Bounded by wall time, not a count of yields, which a loaded CI runner can exhaust. It yields without
    sleeping, so it sees a state the next step of the event loop would leave, such as a profile still running."""

    deadline = time.monotonic() + WAIT_SECONDS
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("the condition never held")
        await asyncio.sleep(0)


async def test_a_large_merge_profiles_the_integration_head_and_a_moved_bottleneck_is_an_event(log: Path) -> None:
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))

    assert await events.detect()
    [moved] = events.hand_over()
    await _until(lambda: toolbox.analyses)

    [(request_id, request)] = toolbox.requests.items()
    assert (request.kind, request.purpose, request.branch_id, request.parent_commit) == (
        TestKind.PROFILE,
        Purpose.PROFILE,
        INTEGRATION_BRANCH,
        "c-merged",
    )
    assert toolbox.analyses == [(INTEGRATION_BRANCH, "trace", {}, request_id)]
    assert toolbox.results[request_id].profile_location
    assert events.profiling and not await events.detect() and "c-merged" not in shares.reads

    toolbox.finish("c-merged", {"gemm": 55.0, "attn": 30.0})
    await _until(lambda: not events.profiling)

    assert await events.detect()
    [shifted] = events.hand_over()
    assert (shifted.kind, shifted.detail["largest_op"], shifted.detail["previous_largest_op"]) == (
        EventKind.BOTTLENECK_MOVED,
        "gemm",
        "attn",
    )
    rows = _logged(log)
    assert [(row["kind"], row["reason"]) for row in rows[1:]] == [("profile", PROFILED), ("event", shifted.reason)]
    assert rows[1]["detail"]["request_id"] == request_id and rows[1]["detail"]["analysis"] == "succeeded"


_UNNAMED = {"gemm": 66.0, "gemm [Qwen3]": 9.0, "attn": 6.0}
_ATTENTION_FIRST = {"attn": 34.0, "gemm [MLP.Up]": 18.0, "gemm [MLP.Down]": 14.0, "gemm [Attn.In]": 14.0}


@pytest.mark.parametrize(
    ("root", "head", "moved"),
    [
        (_UNNAMED, {"gemm [MLP.Up]": 35.0, "gemm [MLP.Down]": 20.0, "gemm [Attn.Out]": 20.0, "attn": 6.0}, False),
        (_UNNAMED, {"gemm [MLP.Up]": 15.0, "gemm [MLP.Down]": 20.0, "gemm [Attn.Out]": 20.0, "attn": 6.0}, True),
        (_ATTENTION_FIRST, {"gemm [MLP.Up]": 25.0, "gemm [MLP.Down]": 21.0, "my_attn": 20.5}, True),
        (_ATTENTION_FIRST, {"my_attn": 25.0, "attn": 9.0, "gemm [MLP.Up]": 24.0, "gemm [MLP.Down]": 21.0}, True),
    ],
    ids=["named_apart", "named_apart_and_faster", "replaced", "partly_replaced"],
)
async def test_modules_only_one_profile_names_move_no_bottleneck_and_a_replaced_kernel_does(
    log: Path, root: dict[str, float], head: dict[str, float], moved: bool
) -> None:
    """The root's profiler may not name the modules of the matrix products it saw replayed, where the head's does."""
    shares = _Shares({"c-root": _op_shares("c-root", root)})
    toolbox = _AnalysingToolbox(shares)
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    events.hand_over()
    await _until(lambda: toolbox.analyses)

    toolbox.finish("c-merged", head)
    await _until(lambda: not events.profiling)

    assert await events.detect() is moved


async def test_a_profile_whose_analysis_left_no_shares_is_not_a_profile_the_head_has(log: Path) -> None:
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    events.hand_over()
    await _until(lambda: toolbox.analyses)

    toolbox.status = JobStatus.FAILED
    await _until(lambda: not events.profiling)

    assert not await events.detect() and events.hand_over() == ()
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert profile["reason"] == PROFILE_NOT_ANALYSED
    assert (profile["detail"]["analysis"], profile["detail"]["commit"]) == ("failed", "c-merged")
    assert "largest_op" not in profile["detail"]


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


@pytest.mark.parametrize(
    ("same_profile", "reason"), [(True, PROFILED), (False, PROFILE_NOT_ANALYSED)], ids=["same_profile", "other_profile"]
)
async def test_the_head_takes_the_shares_of_its_profile_whichever_analysis_wrote_them_last(
    log: Path, same_profile: bool, reason: str
) -> None:
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    events.hand_over()
    await _until(lambda: toolbox.analyses)

    [(request_id, _)] = toolbox.requests.items()
    profiled = request_id if same_profile else "r-other-profile"
    shares.shares["c-merged"] = _op_shares("c-merged", {"attn": 45.0, "gemm": 40.0}, "job-b04", profiled)
    toolbox.status = JobStatus.SUCCEEDED
    await _until(lambda: not events.profiling)

    assert await events.detect() is same_profile
    assert [event.kind for event in events.hand_over()] == [EventKind.BOTTLENECK_MOVED] * same_profile
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert (profile["reason"], profile["detail"]["job_id"]) == (reason, "job-1")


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
    assert toolbox.analyses == [(INTEGRATION_BRANCH, "trace", {}, branch_profile)]
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert (profile["reason"], profile["detail"]["request_id"], profile["detail"]["job_id"]) == (
        PROFILE_EXISTS,
        branch_profile,
        "job-1",
    )
    assert _largest(await shares.op_shares("c-merged"), 1) == ["gemm"]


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


async def test_one_profile_runs_at_a_time_and_does_not_hold_up_the_tick(log: Path) -> None:
    toolbox = FakeToolbox(autorun=False)
    events = _events(_Health(), log, toolbox)
    events.note_merges((_moved_onto("c-merged"),))
    assert await events.detect()
    await _until(lambda: toolbox.requests)

    events.note_merges((_moved_onto("c-next"),))
    assert await events.detect()

    assert events.profiling and [request.parent_commit for request in toolbox.requests.values()] == ["c-merged"]
    [request_id] = toolbox.requests
    await events.stop_profiling()
    assert request_id in toolbox.withdrawn and not events.profiling


async def test_a_framework_whose_profile_leaves_no_op_shares_has_no_head_profiled_by_the_scheduler(log: Path) -> None:
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    shares.toolbox = toolbox
    loom = replace(INFERENCEX, framework="loom")
    assert not loom.scheduler_profiles and INFERENCEX.scheduler_profiles
    tests = SessionTests(toolbox, CLOCK)  # type: ignore[arg-type]
    profiler = IntegrationProfiler(toolbox, tests, shares, CLOCK, scheduled=loom.scheduler_profiles)  # type: ignore[arg-type]

    root = await profiler.profile_root("c-root")
    events = SessionEvents(_Health(), DecisionLog(log, CLOCK), profiler, toolbox, loom)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()

    assert (root.reason, root.detail, root.available) == (PROFILE_NOT_SCHEDULED, {"commit": "c-root"}, False)
    assert not events.profiling and toolbox.requests == {} and toolbox.analyses == []


@pytest.mark.parametrize(
    "rejection",
    [RequestRejected("no tool jobs", RejectionCode.NO_TOOL_EXECUTOR), None],
    ids=["no_tool_executor", "profile_failed"],
)
async def test_a_backend_that_cannot_profile_is_tried_once_per_session(
    log: Path, rejection: RequestRejected | None
) -> None:
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    toolbox.rejection = rejection
    if rejection is None:
        toolbox.script(lambda request: request.kind is TestKind.PROFILE, [Fate.MEASUREMENT])
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    events.hand_over()
    await _until(lambda: not events.profiling)

    assert not await events.detect() and events.hand_over() == ()
    events.note_merges((_moved_onto("c-next"),))
    await events.detect()

    assert not events.profiling and len(toolbox.requests) == 1 and toolbox.analyses == []
    profiles = [row for row in _logged(log) if row["kind"] == "profile"]
    assert [row["reason"] for row in profiles] == [PROFILE_UNAVAILABLE]
    assert not [row for row in _logged(log) if row["detail"].get("event") == "bottleneck_moved"]


async def test_a_profile_whose_server_died_in_its_window_is_retried_once_elsewhere_and_profiling_goes_on(
    log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real attempts rerun the profile once on another node: a fault of the first node does not switch profiling
    off for the session."""
    monkeypatch.setitem(fake_model.FAILURE_REASONS, Fate.INFRA, f"{PROFILER_DIED}: RuntimeError: cancelled")
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    toolbox.script(lambda request: request.kind is TestKind.PROFILE, [Fate.INFRA, Fate.OK])
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    events.hand_over()
    await _until(lambda: toolbox.analyses)

    [(request_id, _)] = toolbox.requests.items()
    first, retry = (await toolbox.outcome(request_id)).attempts
    assert first.failure_reason.startswith(f"{PROFILER_DIED}: ") and retry.failure_class is None
    assert first.node != retry.node, "the retry ran on another node"
    toolbox.finish("c-merged", {"gemm": 55.0, "attn": 30.0})
    await _until(lambda: not events.profiling)
    await events.detect()
    events.hand_over()
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert profile["reason"] == PROFILED

    events.note_merges((_moved_onto("c-next"),))
    await events.detect()
    assert events.profiling, "the profile that succeeded on its retry keeps profiling on"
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


async def test_a_head_s_profile_the_toolbox_withdrew_leaves_the_head_unprofiled_and_profiling_on(log: Path) -> None:
    """The toolbox withdraws a profile at its turn when it could not end before exploration does: that is no error of
    the session, and says nothing of the backend."""
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares, autorun=False)
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    await _until(lambda: toolbox.requests)
    [request_id] = toolbox.requests

    await toolbox.cancel(request_id)
    await _until(lambda: not events.profiling)
    await events.detect()

    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert profile["reason"] == PROFILE_WITHDRAWN
    assert profile["detail"] == {
        "commit": "c-merged",
        "request_id": request_id,
        "withdrawn": toolbox.withdrawn[request_id],
    }
    events.note_merges((_moved_onto("c-next"),))
    await events.detect()
    assert events.profiling, "the next head a merge moves is profiled"
    await events.stop_profiling()


class _SlowToTakeBack(_AnalysingToolbox):
    """A toolbox that holds every attempt, and whose take-back of a test is under way from ``taking_back`` until
    ``taken_back`` is set."""

    def __init__(self, shares: _Shares) -> None:
        super().__init__(shares, autorun=False)
        self.taking_back, self.taken_back = asyncio.Event(), asyncio.Event()

    async def cancel(self, request_id: str) -> Any:
        self.taking_back.set()
        await self.taken_back.wait()
        return await super().cancel(request_id)


async def test_a_cancellation_that_arrives_while_the_head_s_profile_is_taken_back_ends_explore(
    log: Path, tmp_path: Path
) -> None:
    """EXPLORE takes the head's profile back before it waits for a merge's confirm. A cancellation of EXPLORE that
    arrives meanwhile (a signal, the leg's end, the deadline) is EXPLORE's own, not the end of the profile's task: it
    ends EXPLORE, which waits for no confirm, and the profile is still taken back."""
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _SlowToTakeBack(shares)
    events = _events(_Health(), log, toolbox, shares)
    events.start_profiling("c-merged", "c-root")
    await _until(lambda: toolbox.requests)
    loop = doubled_loop(tmp_path / "loop")
    loop.explorer._events = events
    window = ExploreWindow("root", "root", NOW + 60.0, NOW + 3600.0, 5.0, math.inf, math.inf, (), ())
    exploring = asyncio.ensure_future(loop.explorer.run(window))
    await asyncio.wait_for(toolbox.taking_back.wait(), WAIT_SECONDS)

    exploring.cancel()
    toolbox.taken_back.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(exploring, WAIT_SECONDS)
    assert "confirm waited for" not in loop.noted
    await _until(lambda: toolbox.withdrawn)


async def test_a_merge_during_the_profile_is_recorded_and_the_next_move_profiles_again(log: Path) -> None:
    shares = _Shares()
    toolbox = _AnalysingToolbox(shares)
    toolbox.rejection = RequestRejected("not on the head", RejectionCode.PROFILE_REQUEST_UNVERIFIED)
    events = _events(_Health(), log, toolbox, shares)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    await _until(lambda: not events.profiling)

    await events.detect()
    events.note_merges((_moved_onto("c-next"),))
    await events.detect()

    await _until(lambda: len(toolbox.requests) == 2)
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert (profile["reason"], profile["detail"]["code"]) == (
        HEAD_MOVED_DURING_PROFILE,
        RejectionCode.PROFILE_REQUEST_UNVERIFIED,
    )


async def test_an_inferencex_merge_profiles_the_head_it_moved_at_once_and_a_branch_opened_on_it_profiles_nothing_more(
    log: Path,
) -> None:
    toolbox = FakeToolbox(autorun=False)
    events = _events(_Health(), log, toolbox, workload=INFERENCEX)
    events.note_merges((_moved_onto("c-merged"),))
    await events.detect()
    await _until(lambda: toolbox.requests)

    events.branches_opened_on("c-merged")
    await events.detect()

    assert [request.parent_commit for request in toolbox.requests.values()] == ["c-merged"]
    await events.stop_profiling()


async def test_an_agentx_merge_leaves_the_head_unprofiled_until_branches_open_on_it_and_then_profiles_it_once(
    log: Path,
) -> None:
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    events = _events(_Health(), log, toolbox, shares, workload=AGENTX)
    events.note_merges((_moved_onto("c-merged"),))

    assert await events.detect()
    [moved] = events.hand_over()
    for _ in range(20):
        await asyncio.sleep(0)
    assert moved.kind is EventKind.INTEGRATION_MOVED
    assert not events.profiling and toolbox.requests == {}

    events.branches_opened_on("c-merged")
    await _until(lambda: toolbox.analyses)
    events.branches_opened_on("c-merged")
    toolbox.finish("c-merged", {"gemm": 55.0, "attn": 30.0})
    await _until(lambda: not events.profiling)

    assert await events.detect() and not events.profiling
    [shifted] = events.hand_over()
    assert (shifted.kind, shifted.detail["previous_commit"]) == (EventKind.BOTTLENECK_MOVED, "c-root")
    assert [request.parent_commit for request in toolbox.requests.values()] == ["c-merged"]
    assert _largest(await shares.op_shares("c-merged"), 2) == ["gemm", "attn"]


async def test_an_agentx_profile_that_ended_unread_is_reported_before_the_next_head_opened_on_is_profiled(
    log: Path,
) -> None:
    shares = _Shares({"c-root": _op_shares("c-root", BEFORE)})
    toolbox = _AnalysingToolbox(shares)
    events = _events(_Health(), log, toolbox, shares, workload=AGENTX)
    events.note_merges((_moved_onto("c-h1"),))
    await events.detect()
    events.branches_opened_on("c-h1")
    await _until(lambda: toolbox.analyses)

    events.note_merges((_moved_onto("c-h2"),))
    assert await events.detect()
    toolbox.finish("c-h1", {"gemm": 55.0, "attn": 30.0})
    await _until(lambda: not events.profiling)
    events.branches_opened_on("c-h2")

    assert await events.detect()
    profiles = [row for row in _logged(log) if row["kind"] == "profile"]
    assert [(row["reason"], row["detail"]["commit"]) for row in profiles] == [(PROFILED, "c-h1")]
    assert EventKind.BOTTLENECK_MOVED in [event.kind for event in events.hand_over()]
    await _until(lambda: len(toolbox.requests) == 2)
    assert [request.parent_commit for request in toolbox.requests.values()] == ["c-h1", "c-h2"]
    await events.stop_profiling()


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
    assert _largest(await shares.op_shares("c-merged"), 1) == ["gemm"]
    [profile] = [row for row in _logged(log) if row["kind"] == "profile"]
    assert (profile["reason"], profile["detail"]["request_id"]) == (PROFILE_EXISTS, branch_profile)
