# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The conc sweep of a closed session runs past FINAL, sweeps the root and, when FINAL chose a commit that gained, that
commit over the recipe's points, one test per AgentX point and one per InferenceX arm, keeps what an earlier run of it
measured, and ends cancelled on a stop signal with the points measured before it. A FINAL that chose no gaining commit
sweeps the root alone; a session that closed with no FINAL is not swept."""

from __future__ import annotations

import asyncio
import csv
import json
import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.contracts.measurement import RoundValue, TestRequest, TestResult, Validity
from hyperloom.launch import frozen_base
from hyperloom.launch.server_pins import SERVER_PINS_FILE, ServerPins, write_server_pins
from hyperloom.cli import session as cli
from hyperloom.blackboard.codec import encode
from hyperloom.contracts.toolbox import TestWithdrawn
from hyperloom.scheduling.conc_sweep.points import (
    LAUNCHES_SESSION,
    NO_SOURCE_LAUNCHES,
    SCHEMA_VERSION,
    SweepPoints,
)
from hyperloom.scheduling import final
from hyperloom.scheduling.final import CandidateCheck, FinalChoice
from hyperloom.scheduling.final_candidates import FinalCandidate
from hyperloom.scheduling.final_root import RootStart, root_beside
from hyperloom.session.layout import SessionLayout
from hyperloom.session.settings import InferenceXShape, RosterCaps, RunSettings, Workload
from hyperloom.scheduling.stops import SessionStopReason
from inference_suite.contracts import SourceKind

WORKLOAD = Workload("/models/Llama-3.1-8B-Instruct", "sglang", 2, 16, "fp8", "mi355x", InferenceXShape(1024, 512))
AGENTX = replace(WORKLOAD, inferencex=None)
CHOSEN = FinalCandidate("integration", "integration", "c0ffee", 130.0)


def _settings(
    workload: Workload = WORKLOAD, *, parallel: int = 2, concs: tuple[int, ...] = (), sweep_parallel: int = 2
) -> RunSettings:
    caps = RosterCaps(4, 2, parallel)
    return RunSettings(
        workload,
        3.0,
        0.0,
        0.0,
        caps,
        conc_sweep=True,
        conc_sweep_concs=concs,
        conc_sweep_parallel=sweep_parallel,
    )


FIXTURES = Path(__file__).parent / "fixtures"
ROOT = replace(CHOSEN, commit="root", root=True)


def _layout(tmp_path: Path, chosen: FinalCandidate | None = CHOSEN, gain_pct: float | None = 4.0) -> SessionLayout:
    layout = SessionLayout(tmp_path / "MB-session")
    layout.reports.mkdir(parents=True)
    _write_final(layout, chosen, gain_pct)
    return layout


def _write_final(layout: SessionLayout, chosen: FinalCandidate | None, gain_pct: float | None = 4.0) -> None:
    checks = () if chosen is None else (CandidateCheck(chosen, gain_pct=gain_pct),)
    final = FinalChoice(chosen, checks, "the higher output_throughput at conc 16", "output_throughput", 16)
    layout.report.write_text(json.dumps({"stop_reason": "time_exhausted", "final": encode(final)}))


def _no_final(tmp_path: Path) -> SessionLayout:
    layout = _layout(tmp_path)
    layout.report.write_text(json.dumps({"stop_reason": "no_baseline", "final": None}))
    return layout


@pytest.fixture
def inferencex_base(monkeypatch: pytest.MonkeyPatch) -> None:
    from inference_suite.contracts import SourcePointLaunch

    point = SimpleNamespace(source_concs=(4, 32), source_launches=tuple(SourcePointLaunch(c, (), {}) for c in (4, 32)))
    source = SimpleNamespace(kind=SourceKind.INFERENCEX, repo="InferenceX", commit="c22b4b2", entry="e", locator="l")
    image = SimpleNamespace(run="sglang:v0.5", recipe=None)
    launch = SimpleNamespace(source=source, point=point, image=image, args=(), env={}, golden_al=None, cards=2)
    monkeypatch.setattr(frozen_base, "frozen_base", lambda _toolbox: SimpleNamespace(launch=launch))


class _Tests:
    """Answers each sweep test with a measure round per concurrency, and records every request."""

    def __init__(self, failing: frozenset[str] = frozenset()) -> None:
        self.requests: list[TestRequest] = []
        self.withdrawn: list[str] = []
        self.failing = failing
        self.hold = asyncio.Event()
        self.held = False

    async def result(self, request: TestRequest) -> TestResult:
        self.requests.append(request)
        if self.held and len(self.requests) > 1:
            await self.hold.wait()
            raise TestWithdrawn(f"t{len(self.requests)}", self.withdrawn[-1])
        scale = 100.0 if request.parent_commit == "root" else 130.0
        rounds = tuple(
            RoundValue("measure", conc, {"output_throughput": scale * conc, "total_token_throughput": 2 * scale * conc})
            for conc in request.concurrency
        )
        failed = request.parent_commit in self.failing
        validity = Validity.CANDIDATE_FAILED if failed else Validity.SUCCEEDED
        return TestResult(request_id=f"t{len(self.requests)}", validity=validity, rounds=() if failed else rounds)

    async def withdraw_integration(self, reason: str) -> tuple[str, ...]:
        self.withdrawn.append(reason)
        self.hold.set()
        return ()


def _sweep(
    layout: SessionLayout, settings: RunSettings, tests: _Tests, deadline_unix: float | None = None
) -> final.ConcSweep:
    plan = final.sweep_plan(layout, settings)
    assert isinstance(plan, final.SweepPlan)
    parallel = final.sweep_tests_at_once(settings)
    return final.ConcSweep(plan, "root", layout, settings.workload, tests, parallel, 600.0, deadline_unix)


async def _never() -> int:
    await asyncio.Event().wait()
    return 0


def _summary(layout: SessionLayout) -> dict[str, Any]:
    return json.loads((layout.reports / "conc_sweep_summary.json").read_text())


@pytest.mark.parametrize(
    ("chosen", "gain_pct"),
    [(None, None), (ROOT, 4.0), (CHOSEN, 0.0), (CHOSEN, -2.0), (CHOSEN, None)],
    ids=["chose_none", "chose_root", "no_gain", "lost", "not_judged"],
)
def test_a_final_that_chose_no_gaining_commit_beside_the_root_sweeps_the_root_alone(
    tmp_path: Path, inferencex_base: None, chosen: FinalCandidate | None, gain_pct: float | None
):
    plan = final.sweep_plan(_layout(tmp_path, chosen, gain_pct), _settings())

    assert plan == final.SweepPlan(None, SweepPoints((4, 16, 32), "inferencex"))


@pytest.mark.parametrize(("value", "swept"), [(1040.0, CHOSEN.commit), (990.0, None)])
def test_where_final_could_not_measure_the_root_the_chosen_commit_is_swept_when_it_beat_the_baseline(
    tmp_path: Path, inferencex_base: None, value: float, swept: str | None
):
    layout = _layout(tmp_path)
    check, root = CandidateCheck(CHOSEN, {16: value}), root_beside(RootStart(error="cards lost"), 1000.0)
    choice = FinalChoice(CHOSEN, (check,), "the higher value", "output_throughput", 16, root=root)
    layout.report.write_text(json.dumps({"stop_reason": "time_exhausted", "final": encode(choice)}))

    assert final.sweep_plan(layout, _settings()) == final.SweepPlan(swept, SweepPoints((4, 16, 32), "inferencex"))


def test_a_session_that_closed_with_no_final_has_no_baseline_to_sweep(tmp_path: Path, inferencex_base: None):
    layout = _no_final(tmp_path)

    assert final.sweep_plan(layout, _settings()) == final.NO_OPTIMIZATION


def test_the_plan_sweeps_the_chosen_commit_over_the_recipes_points_with_the_workloads_conc(
    tmp_path: Path, inferencex_base: None
):
    plan = final.sweep_plan(_layout(tmp_path), _settings())

    assert plan == final.SweepPlan("c0ffee", SweepPoints((4, 16, 32), "inferencex"))
    assert (plan.test_points(WORKLOAD), plan.test_points(AGENTX)) == (3, 1)


def test_a_dataset_sweep_test_is_not_lengthened_by_the_session_as_its_executor_lengthens_it(
    tmp_path: Path, inferencex_base: None
):
    """Its levels boot servers of their own, and the executor scales such a test by its points."""
    plan = final.sweep_plan(_layout(tmp_path), _settings())
    dataset = replace(WORKLOAD, inferencex=InferenceXShape(1024, 512, dataset="/data/prompts.jsonl"))

    assert plan.test_points(dataset) == 1


def test_the_operators_points_replace_the_recipes(tmp_path: Path, inferencex_base: None):
    plan = final.sweep_plan(_layout(tmp_path), _settings(concs=(2,)))

    assert plan == final.SweepPlan("c0ffee", SweepPoints((2, 16), "operator"))


def test_a_base_no_inferencex_arm_gave_sweeps_the_operators_points_or_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = SimpleNamespace(kind=SourceKind.USER_FILE, repo="", commit="", entry="", locator="")
    point = SimpleNamespace(source_concs=(), source_launches=())
    launch = SimpleNamespace(source=source, point=point, args=(), env={}, golden_al=None, cards=2)
    monkeypatch.setattr(frozen_base, "frozen_base", lambda _toolbox: SimpleNamespace(launch=launch))
    layout = _layout(tmp_path)

    assert final.sweep_plan(layout, _settings(concs=(64, 4))) == final.SweepPlan(
        "c0ffee", SweepPoints((4, 16, 64), "operator")
    )
    assert final.sweep_plan(layout, _settings()) == final.NO_SWEEP_POINTS


def test_an_inferencex_arm_is_one_sweep_test_and_both_arms_run_at_once(tmp_path: Path, inferencex_base: None):
    layout, tests = _layout(tmp_path), _Tests()

    payload = asyncio.run(_sweep(layout, _settings(), tests).run(_never()))

    assert sorted((r.parent_commit, r.concurrency) for r in tests.requests) == [
        ("c0ffee", (16, 4, 32)),
        ("root", (16, 4, 32)),
    ], "one test per arm, the workload's conc first"
    assert {r.purpose.value for r in tests.requests} == {"health"} and not any(r.accuracy for r in tests.requests)
    assert payload["status"] == "succeeded" and payload["summary"]["successful_pairs"] == 3
    assert _summary(layout)["optimized"]["commit"] == "c0ffee"
    assert payload["estimated_sec"] == 600 * 3


def test_the_session_breakdown_beside_the_report_carries_the_sweep(tmp_path: Path, inferencex_base: None):
    layout = _layout(tmp_path)
    breakdown = layout.reports / "session_breakdown.json"
    breakdown.write_text(json.dumps({"schema_version": "multibranch-2", "tests": []}))

    asyncio.run(_sweep(layout, _settings(), _Tests()).run(_never()))

    document = json.loads(breakdown.read_text())
    assert document["conc_sweep_summary"] == _summary(layout)
    assert (document["schema_version"], document["tests"]) == ("multibranch-2", [])


def test_each_agentx_test_lands_in_the_session_breakdown_as_it_ends(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    layout = _layout(tmp_path)
    breakdown = layout.reports / "session_breakdown.json"
    breakdown.write_text(json.dumps({"schema_version": "multibranch-2"}))
    carried: list[int] = []
    record = final.ConcSweep._record

    def record_then_read(self: final.ConcSweep, rows: list[dict[str, Any]]) -> None:
        record(self, rows)
        section = json.loads(breakdown.read_text())["conc_sweep_summary"]
        carried.append(sum(len(section[arm]["points"]) for arm in ("baseline", "optimized")))

    monkeypatch.setattr(final.ConcSweep, "_record", record_then_read)

    asyncio.run(_sweep(layout, _settings(AGENTX, parallel=1), _Tests()).run(_never()))

    assert carried == [1, 2, 3, 4, 5, 6]


def test_a_skipped_sweep_is_carried_in_the_session_breakdown(tmp_path: Path):
    layout = _layout(tmp_path)
    breakdown = layout.reports / "session_breakdown.json"
    breakdown.write_text(json.dumps({"schema_version": "multibranch-2"}))

    final.write_skipped(layout, WORKLOAD, final.NO_OPTIMIZATION)

    assert json.loads(breakdown.read_text())["conc_sweep_summary"]["skip_reason"] == final.NO_OPTIMIZATION


@pytest.mark.parametrize("content", ["{truncated", "[]"], ids=["unparseable", "not_an_object"])
def test_a_breakdown_the_sweep_cannot_carry_its_report_in_does_not_stop_the_sweep(
    tmp_path: Path, inferencex_base: None, content: str
):
    layout = _layout(tmp_path)
    breakdown = layout.reports / "session_breakdown.json"
    breakdown.write_text(content)

    payload = asyncio.run(_sweep(layout, _settings(), _Tests()).run(_never()))

    assert payload["status"] == "succeeded" and _summary(layout)["status"] == "succeeded"
    assert breakdown.read_text() == content


def test_a_breakdown_that_cannot_be_replaced_does_not_stop_the_sweep(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    from hyperloom.blackboard.knowledge import breakdown as breakdown_module

    layout = _layout(tmp_path)
    breakdown = layout.reports / "session_breakdown.json"
    breakdown.write_text(json.dumps({"schema_version": "multibranch-2"}))

    def refuse(path: Path, _document: object) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(breakdown_module, "atomic_write_json", refuse)

    payload = asyncio.run(_sweep(layout, _settings(), _Tests()).run(_never()))

    assert payload["status"] == "succeeded" and _summary(layout)["status"] == "succeeded"
    assert json.loads(breakdown.read_text()) == {"schema_version": "multibranch-2"}


def test_a_session_without_a_breakdown_still_gets_its_report(
    tmp_path: Path, inferencex_base: None, caplog: pytest.LogCaptureFixture
):
    layout = _layout(tmp_path)
    logger = "hyperloom.scheduling.conc_sweep.report"

    with caplog.at_level(logging.WARNING, logger=logger):
        asyncio.run(_sweep(layout, _settings(), _Tests()).run(_never()))

    assert _summary(layout)["status"] == "succeeded"
    assert not (layout.reports / "session_breakdown.json").exists()
    missing = [record for record in caplog.records if record.name == logger]
    assert missing and all("no breakdown at" in r.getMessage() and r.exc_info is None for r in missing)


def test_an_agentx_point_is_a_test_of_its_own(tmp_path: Path, inferencex_base: None):
    tests = _Tests()

    asyncio.run(_sweep(_layout(tmp_path), _settings(AGENTX, parallel=1), tests).run(_never()))

    assert [r.concurrency for r in tests.requests if r.parent_commit == "root"] == [(16,), (4,), (32,)]


def test_an_arm_that_failed_leaves_the_sweep_failed_and_a_later_run_measures_only_it(
    tmp_path: Path, inferencex_base: None
):
    layout = _layout(tmp_path)
    assert asyncio.run(_sweep(layout, _settings(), _Tests(frozenset({"c0ffee"}))).run(_never()))["status"] == "failed"

    tests = _Tests()
    payload = asyncio.run(_sweep(layout, _settings(), tests).run(_never()))

    assert [r.parent_commit for r in tests.requests] == ["c0ffee"]
    assert payload["status"] == "succeeded"


def test_a_later_run_measures_again_the_arm_whose_commit_changed(tmp_path: Path, inferencex_base: None):
    layout = _layout(tmp_path)
    asyncio.run(_sweep(layout, _settings(), _Tests()).run(_never()))
    settings, tests = _settings(), _Tests()
    plan = replace(final.sweep_plan(layout, settings), chosen="beef")
    sweep = final.ConcSweep(plan, "root", layout, settings.workload, tests, settings.caps.max_parallel_tests, 600.0)

    payload = asyncio.run(sweep.run(_never()))

    assert [r.parent_commit for r in tests.requests] == ["beef"]
    assert (payload["status"], payload["optimized"]["commit"]) == ("succeeded", "beef")


def test_a_later_run_measures_again_a_report_an_earlier_schema_wrote(tmp_path: Path, inferencex_base: None):
    layout = _layout(tmp_path)
    asyncio.run(_sweep(layout, _settings(), _Tests()).run(_never()))
    summary = layout.reports / "conc_sweep_summary.json"
    summary.write_text(json.dumps({**json.loads(summary.read_text()), "schema_version": "2.0"}))
    tests = _Tests()

    asyncio.run(_sweep(layout, _settings(), tests).run(_never()))

    assert sorted(r.parent_commit for r in tests.requests) == ["c0ffee", "root"]
    kept = json.loads((layout.reports / "conc_sweep_summary.2.0.json").read_text())
    assert kept["schema_version"] == "2.0", "the earlier schema's report is set aside, not written over"


def test_a_skip_sets_aside_an_earlier_report_that_measured_points(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    layout = _layout(tmp_path)
    asyncio.run(_sweep(layout, _settings(), _Tests()).run(_never()))
    unfilled = SimpleNamespace(source_concs=(4, 32), source_launches=())
    source = SimpleNamespace(kind=SourceKind.INFERENCEX, repo="InferenceX", commit="c22b4b2", entry="e", locator="l")
    image = SimpleNamespace(run="sglang:v0.5", recipe=None)
    launch = SimpleNamespace(source=source, point=unfilled, image=image, args=(), env={}, golden_al=None, cards=2)
    monkeypatch.setattr(frozen_base, "frozen_base", lambda _toolbox: SimpleNamespace(launch=launch))

    reason = final.sweep_plan(layout, _settings())
    payload = final.write_skipped(layout, WORKLOAD, reason)

    kept = json.loads((layout.reports / f"conc_sweep_summary.{SCHEMA_VERSION}.json").read_text())
    assert kept["status"] == "succeeded" and len(kept["baseline"]["points"]) == 3
    assert (payload["skip_reason"], payload["point_launches"]) == (NO_SOURCE_LAUNCHES, LAUNCHES_SESSION)
    assert _summary(layout) == payload


def test_the_raw_csv_has_a_row_per_point_with_the_columns_its_readers_pivot_on(tmp_path: Path, inferencex_base: None):
    layout = _layout(tmp_path)

    asyncio.run(_sweep(layout, _settings(), _Tests()).run(_never()))

    with (layout.reports / "conc_sweep_raw.csv").open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert list(rows[0]) == [
        "arm",
        "conc",
        "status",
        "output_throughput",
        "request_throughput",
        "total_token_throughput",
        "input_throughput",
        "e2e_norm_intvty_p90",
        "tpot_p90_ms",
        "ttft_mean_ms",
        "e2el_mean_ms",
        "duration_seconds",
        "completed_requests",
        "error_class",
        "error",
        "e2e_norm_intvty_p50",
    ]
    assert sorted((row["arm"], int(row["conc"])) for row in rows) == [
        (arm, conc) for arm in ("baseline", "optimized") for conc in (4, 16, 32)
    ]


def _stopped_after_its_first_test(layout: SessionLayout) -> _Tests:
    """A sweep of ``layout``, one test at a time, stopped by a signal once its first test has landed in the report
    and ended cancelled; the tests it was asked for."""
    tests = _Tests()
    tests.held = True

    async def stop_after_first() -> int:
        while not layout.reports.joinpath("conc_sweep_summary.json").is_file():
            await asyncio.sleep(0)
        return 15

    payload = asyncio.run(_sweep(layout, _settings(AGENTX, parallel=1), tests).run(stop_after_first()))
    assert (payload["status"], payload["cancel_reason"]) == ("cancelled", "signal 15")
    return tests


def test_a_stop_signal_takes_the_tests_back_and_keeps_what_landed(tmp_path: Path, inferencex_base: None):
    layout = _layout(tmp_path)

    tests = _stopped_after_its_first_test(layout)

    assert tests.withdrawn == ["signal 15"]
    assert len(tests.requests) == 2, "a test still queued for a slot is not submitted once the stop came"
    measured = [p["conc"] for arm in ("baseline", "optimized") for p in _summary(layout)[arm]["points"]]
    assert measured == [WORKLOAD.conc]
    # The report is what a later run carries on from: it measures what this one left, the cut test first.
    later = _Tests()
    asyncio.run(_sweep(layout, _settings(AGENTX, parallel=1), later).run(_never()))
    asked = [(request.parent_commit, tuple(request.concurrency)) for request in later.requests]
    assert asked[0] == ("c0ffee", (WORKLOAD.conc,)) and len(asked) == 5


@pytest.mark.parametrize(
    ("stop", "held", "swept"),
    [
        (SessionStopReason.TIME_EXHAUSTED, False, True),
        (SessionStopReason.SIGNAL, False, False),
        (SessionStopReason.TIME_EXHAUSTED, True, False),
    ],
    ids=["closed", "signalled", "lock_held"],
)
def test_a_new_session_sweeps_once_closed_unless_a_signal_stopped_it_or_another_run_holds_its_lock(
    stop: SessionStopReason, held: bool, swept: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    monkeypatch.setattr(cli, "require_specialist_reach", lambda branches: None)
    sweeps: list[Path] = []
    roots: list[Path] = []

    class Closed:
        def __init__(self, *_: object) -> None:
            pass

        async def run(self) -> SimpleNamespace:
            return SimpleNamespace(stop_reason=stop, exit_code=0)

    async def sweep_closed(layout: SessionLayout, *_: object) -> None:
        sweeps.append(layout.root)

    def announce(layout: SessionLayout, workload: object) -> None:
        roots.append(layout.root)
        if held:
            layout.final_only_lock.write_text("1\n")

    monkeypatch.setattr(cli, "Session", Closed)
    monkeypatch.setattr(cli, "sweep_closed", sweep_closed)
    handlers = list(logging.getLogger().handlers)
    try:
        assert cli.run_session(_settings(), None, None, announce) == 0  # type: ignore[arg-type]
    finally:
        for handler in set(logging.getLogger().handlers) - set(handlers):
            logging.getLogger().removeHandler(handler)
            handler.close()

    assert sweeps == (roots if swept else [])
    assert SessionLayout(roots[0]).final_only_lock.is_file() is held


class _Counting(_Tests):
    """Records how many tests run at once, each taking one 600 s step of ``clock``."""

    def __init__(self, clock: list[float] | None = None) -> None:
        super().__init__()
        self.running = self.peak = 0
        self.clock = clock

    async def result(self, request: TestRequest) -> TestResult:
        self.running += 1
        self.peak = max(self.peak, self.running)
        await asyncio.sleep(0)
        if self.clock is not None:
            self.clock[0] += 600.0
        try:
            return await super().result(request)
        finally:
            self.running -= 1


@pytest.mark.parametrize(("sweep_parallel", "parallel", "peak"), [(1, 8, 1), (2, 8, 2), (4, 8, 4), (4, 2, 2)])
def test_the_sweep_runs_as_many_tests_at_once_as_asked_within_the_tests_allowed_pairing_each_concurrency(
    tmp_path: Path, inferencex_base: None, sweep_parallel: int, parallel: int, peak: int
):
    tests = _Counting()
    settings = _settings(AGENTX, parallel=parallel, sweep_parallel=sweep_parallel)

    asyncio.run(_sweep(_layout(tmp_path), settings, tests).run(_never()))

    assert tests.peak == peak
    assert [(r.parent_commit, r.concurrency) for r in tests.requests][:2] == [("root", (16,)), ("c0ffee", (16,))]


def test_a_test_that_fails_in_the_sweep_itself_leaves_its_points_as_failed_with_the_error_and_the_rest_run(
    tmp_path: Path, inferencex_base: None, caplog: pytest.LogCaptureFixture
):
    """The failed point has a row, so it is not one left for want of time, which a run that follows would go on
    with: the test ended."""

    class Broken(_Tests):
        async def result(self, request: Any) -> TestResult:
            if request.parent_commit == "root" and tuple(request.concurrency) == (4,):
                raise LookupError("no such sandbox")
            return await super().result(request)

    payload = asyncio.run(_sweep(_layout(tmp_path), _settings(AGENTX, sweep_parallel=1), Broken()).run(_never()))

    rows = {(arm, row["conc"]): row for arm in (final.BASELINE, final.OPTIMIZED) for row in payload[arm]["points"]}
    assert sorted(rows) == [(arm, conc) for arm in ("baseline", "optimized") for conc in (4, 16, 32)]
    failed = {key: row["error"] for key, row in rows.items() if row["status"] != "succeeded"}
    assert failed == {("baseline", 4): "LookupError: no such sandbox"} and payload["status"] != "succeeded"
    assert "the test baseline-c4 could not be run or recorded" in caplog.text


def test_a_test_the_report_cannot_be_written_for_is_logged_by_its_name_and_the_rest_run(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    write, writes = final.write_report, []

    def unwritable_once(payload: dict[str, Any], reports: Path) -> None:
        writes.append(payload)
        if len(writes) == 1:
            raise OSError("no space left on device")
        write(payload, reports)

    monkeypatch.setattr(final, "write_report", unwritable_once)
    tests = _Tests()

    payload = asyncio.run(_sweep(_layout(tmp_path), _settings(AGENTX, sweep_parallel=1), tests).run(_never()))

    assert len(tests.requests) == 6 and payload["status"] == "succeeded"
    assert "the test baseline-c16 could not be run or recorded" in caplog.text


def test_a_point_its_test_left_without_a_row_is_failed_with_the_error_and_the_rest_run(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    """Each point is priced at 600 s, and a deadline 1300 s out fits two of an arm's three. The report cannot be written
    when the baseline's third is recorded as skipped, so the two that fit are never asked for, and the report says why."""
    clock = [1000.0]
    monkeypatch.setattr(final.time, "time", lambda: clock[0])
    write, writes = final.write_report, []

    def unwritable_once(payload: dict[str, Any], reports: Path) -> None:
        writes.append(payload)
        if len(writes) == 1:
            raise OSError("no space left on device")
        write(payload, reports)

    monkeypatch.setattr(final, "write_report", unwritable_once)
    tests = _Tests()

    payload = asyncio.run(_sweep(_layout(tmp_path), _settings(sweep_parallel=1), tests, 2300.0).run(_never()))

    rows = {
        arm: {p["conc"]: (p["status"], p.get("error")) for p in payload[arm]["points"]}
        for arm in (final.BASELINE, final.OPTIMIZED)
    }
    unwritten = ("failed", "OSError: no space left on device")
    assert rows["baseline"] == {4: unwritten, 16: unwritten, 32: (final.SKIPPED_BUDGET, None)}
    assert rows["optimized"] == {4: ("succeeded", None), 16: ("succeeded", None), 32: (final.SKIPPED_BUDGET, None)}
    assert [request.parent_commit for request in tests.requests] == ["c0ffee"]


def test_a_point_that_would_end_past_the_deadline_is_skipped_and_not_started(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    """Each point is priced at 600 s; one test at a time, a deadline 1900 s out fits three."""
    clock = [1000.0]
    monkeypatch.setattr(final.time, "time", lambda: clock[0])
    tests = _Counting(clock)
    sweep = _sweep(_layout(tmp_path), _settings(AGENTX, sweep_parallel=1), tests, deadline_unix=2900.0)

    payload = asyncio.run(sweep.run(_never()))

    assert [(r.parent_commit, r.concurrency) for r in tests.requests] == [
        ("root", (16,)),
        ("c0ffee", (16,)),
        ("root", (4,)),
    ]
    statuses = {(p["arm"], p["conc"]): p["status"] for arm in ("baseline", "optimized") for p in payload[arm]["points"]}
    assert [key for key, status in statuses.items() if status == final.SKIPPED_BUDGET] == [
        ("baseline", 32),
        ("optimized", 4),
        ("optimized", 32),
    ]


def test_a_sweep_given_a_clock_reads_its_deadline_against_it_and_not_the_wall_clock(
    tmp_path: Path, inferencex_base: None
):
    """A session's hand-off is a time on the session's own clock, which is not the wall clock's in every caller.
    Each point is priced at 600 s; 1,900 s of that clock fit three, where the wall clock would fit none."""

    clock = [1000.0]
    tests = _Counting(clock)
    sweep = _sweep(_layout(tmp_path), _settings(AGENTX, sweep_parallel=1), tests, deadline_unix=2900.0)
    sweep.now = lambda: clock[0]

    payload = asyncio.run(sweep.run(_never()))

    assert len(tests.requests) == 3 and final.points_left_for_time(payload) == 3


def test_only_a_point_no_test_ended_for_is_left_for_time(tmp_path: Path, inferencex_base: None):
    """A sweep that ran out of time and one whose points failed can both end without every point measured. What
    tells them apart is whether a later run has anything it could still measure."""

    failed = asyncio.run(_sweep(_layout(tmp_path / "failed"), _settings(), _Tests(frozenset({"c0ffee"}))).run(_never()))
    assert failed["status"] == "failed" and final.points_left_for_time(failed) == 0, "its tests ended"

    stopped = _layout(tmp_path / "stopped")
    _stopped_after_its_first_test(stopped)
    assert final.points_left_for_time(_summary(stopped)) == 5, "one point of six landed before the stop"

    alone = asyncio.run(_sweep(_layout(tmp_path / "alone", ROOT), _settings(AGENTX), _Tests()).run(_never()))
    assert alone["status"] == "succeeded" and final.points_left_for_time(alone) == 0, "a sweep of the root alone"

    skipped = final.write_skipped(_layout(tmp_path / "skipped"), WORKLOAD, final.NO_SWEEP_POINTS)
    assert final.points_left_for_time(skipped) == 0


def _per_conc_base(monkeypatch: pytest.MonkeyPatch, by_conc: dict[int, str]) -> None:
    from inference_suite.contracts import SourcePointLaunch

    launches = tuple(SourcePointLaunch(conc, tuple(args.split()), {}) for conc, args in by_conc.items())
    point = SimpleNamespace(source_concs=tuple(by_conc), source_launches=launches)
    source = SimpleNamespace(kind=SourceKind.INFERENCEX, repo="InferenceX", commit="c22b4b2", entry="e", locator="l")
    image = SimpleNamespace(run="sglang:v0.5", recipe=None)
    args = tuple(by_conc[WORKLOAD.conc].split())
    launch = SimpleNamespace(
        source=source, point=point, image=image, args=args, env={}, golden_al=None, cards=2, framework="sglang"
    )
    monkeypatch.setattr(frozen_base, "frozen_base", lambda _toolbox: SimpleNamespace(launch=launch))


def test_an_inferencex_sweep_runs_one_test_per_launch_its_recipe_caps_requests_with_included(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The recipe caps requests below the concurrency at 32 (as InferenceX's AgentX recipes do); the point still runs."""
    by_conc = {4: "--max-running-requests 8", 16: "--max-running-requests 32", 32: "--max-running-requests 16"}
    _per_conc_base(monkeypatch, by_conc)
    layout, tests = _layout(tmp_path), _Tests()

    plan = final.sweep_plan(layout, _settings())
    payload = asyncio.run(_sweep(layout, _settings(), tests).run(_never()))

    assert plan == final.SweepPlan("c0ffee", SweepPoints((4, 16, 32), "inferencex"), ((4,), (16,), (32,)))
    assert sorted((r.parent_commit, r.concurrency) for r in tests.requests) == sorted(
        (commit, (conc,)) for commit in ("root", "c0ffee") for conc in (4, 16, 32)
    )
    assert payload["status"] == "succeeded"


def test_an_inferencex_sweep_tests_the_launch_group_of_the_sessions_conc_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _per_conc_base(monkeypatch, {4: "--a 4", 16: "--a 16", 32: "--a 32"})
    tests = _Tests()

    asyncio.run(_sweep(_layout(tmp_path), _settings(parallel=1, sweep_parallel=1), tests).run(_never()))

    assert [r.concurrency for r in tests.requests][:2] == [(16,), (16,)]


@pytest.mark.parametrize(
    ("pins", "groups"),
    [(ServerPins(("--max-running-requests", "32")), ()), (ServerPins(), ((4,), (16,), (32,)))],
    ids=["pinned", "no pins"],
)
def test_an_inferencex_sweep_groups_its_levels_by_the_launch_each_serves_under_the_sessions_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pins: ServerPins, groups: tuple[tuple[int, ...], ...]
):
    """The source's launches differ only in a flag the session pins, so under the pins every level serves one launch."""
    by_conc = {
        4: "--a 1 --max-running-requests 8",
        16: "--a 1 --max-running-requests 32",
        32: "--a 1 --max-running-requests 16",
    }
    _per_conc_base(monkeypatch, by_conc)
    layout = _layout(tmp_path)
    layout.toolbox.mkdir(parents=True, exist_ok=True)
    write_server_pins(layout.toolbox, pins)

    plan = final.sweep_plan(layout, _settings())

    assert plan == final.SweepPlan("c0ffee", SweepPoints((4, 16, 32), "inferencex"), groups)


def test_server_pins_that_no_longer_load_refuse_the_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _per_conc_base(monkeypatch, {4: "--a 4", 16: "--a 16", 32: "--a 32"})
    layout = _layout(tmp_path)
    layout.toolbox.mkdir(parents=True, exist_ok=True)
    (layout.toolbox / SERVER_PINS_FILE).write_text("{}")

    with pytest.raises(final.FrozenBaseUnusable, match="server pins cannot be read"):
        final.sweep_plan(layout, _settings())


def test_under_a_deadline_a_test_of_several_points_runs_those_that_fit_and_skips_the_rest(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    """One launch serves 4, 16 and 32; each point is priced at 600 s, and a deadline 1300 s out fits two of them."""
    clock = [1000.0]
    monkeypatch.setattr(final.time, "time", lambda: clock[0])
    tests = _Tests()
    sweep = _sweep(_layout(tmp_path), _settings(sweep_parallel=1), tests, deadline_unix=2300.0)

    payload = asyncio.run(sweep.run(_never()))

    assert tests.requests[0].concurrency == (16, 4), "the workload's conc first, then low to high"
    baseline = {p["conc"]: p["status"] for p in payload["baseline"]["points"]}
    assert baseline[32] == final.SKIPPED_BUDGET


def test_an_inferencex_base_frozen_before_it_recorded_its_launches_is_not_swept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    point = SimpleNamespace(source_concs=(4, 32), source_launches=())
    source = SimpleNamespace(kind=SourceKind.INFERENCEX, repo="InferenceX", commit="c22b4b2", entry="e", locator="l")
    launch = SimpleNamespace(source=source, point=point, args=(), env={}, golden_al=None, cards=2)
    monkeypatch.setattr(frozen_base, "frozen_base", lambda _toolbox: SimpleNamespace(launch=launch))

    assert final.sweep_plan(_layout(tmp_path), _settings()) == NO_SOURCE_LAUNCHES


def test_a_frozen_base_that_no_longer_loads_refuses_the_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from hyperloom.launch.frozen_base import BaseLaunchMismatch

    def mismatch(_toolbox: Path) -> None:
        raise BaseLaunchMismatch("digest differs")

    monkeypatch.setattr(frozen_base, "frozen_base", mismatch)

    with pytest.raises(final.FrozenBaseUnusable, match="digest differs"):
        final.sweep_plan(_layout(tmp_path), _settings())


def test_a_report_header_names_no_base_where_the_frozen_base_fails_its_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def mismatch(_toolbox: Path) -> None:
        raise frozen_base.BaseLaunchMismatch("digest differs")

    monkeypatch.setattr(frozen_base, "frozen_base", mismatch)

    header = final._header(_layout(tmp_path), WORKLOAD)

    assert header["gpu_count"] == WORKLOAD.tp, "the workload's, not a base's cards"
    assert (header["base_image"], header["recipe"], header["point_launches"]) == (None, None, LAUNCHES_SESSION)


BASELINE_ONLY_ARM = {"commit": None, "points": [], "skip_reason": final.NO_OPTIMIZATION}


def test_a_baseline_only_sweep_runs_one_root_test_per_inferencex_launch_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _per_conc_base(monkeypatch, {4: "--a 4", 16: "--a 4", 32: "--a 32"})
    layout, tests = _layout(tmp_path, ROOT), _Tests()

    payload = asyncio.run(_sweep(layout, _settings(), tests).run(_never()))

    assert sorted((r.parent_commit, r.concurrency) for r in tests.requests) == [("root", (16, 4)), ("root", (32,))]
    assert payload["status"] == "succeeded"
    assert [p["conc"] for p in payload["baseline"]["points"]] == [4, 16, 32]


def test_a_baseline_only_agentx_sweep_runs_one_root_test_per_point(tmp_path: Path, inferencex_base: None):
    tests = _Tests()

    asyncio.run(_sweep(_layout(tmp_path, None), _settings(AGENTX, parallel=1), tests).run(_never()))

    assert [(r.parent_commit, r.concurrency) for r in tests.requests] == [
        ("root", (16,)),
        ("root", (4,)),
        ("root", (32,)),
    ]


def test_a_baseline_only_report_carries_an_empty_optimized_arm_and_pairs_nothing(tmp_path: Path, inferencex_base: None):
    layout = _layout(tmp_path, CHOSEN, 0.0)
    sweep = _sweep(layout, _settings(), _Tests())

    payload = asyncio.run(sweep.run(_never()))

    assert (sweep.arms, sweep.pending(final.OPTIMIZED)) == (((final.BASELINE, "root"),), [])

    assert payload["optimized"] == BASELINE_ONLY_ARM and payload["comparison"] == []
    assert (payload["summary"]["successful_pairs"], payload["summary"]["failed_pairs"]) == (0, 0)
    assert payload["baseline"]["commit"] == "root" and "skip_reason" not in payload
    assert (payload["schema_version"], _summary(layout)) == ("2.1", payload)


def _stable(payload: dict[str, Any]) -> dict[str, Any]:
    """``payload`` with what changes from run to run (the host, process and times) set to fixed values."""
    volatile = {"host": "example-host", "pid": 4242, "updated_at": "2026-12-08T00:00:00+00:00", "elapsed_sec": 1800.0}
    return {**payload, **{key: value for key, value in volatile.items() if key in payload}}


def test_the_baseline_only_summary_keeps_the_shape_its_readers_are_given(
    tmp_path: Path, inferencex_base: None, monkeypatch: pytest.MonkeyPatch
):
    """The fixture is the example handed to the summary's readers: a root-only sweep of three points."""
    monkeypatch.setattr(final, "_run_image", lambda: "rocm/sglang:v0.5@sha256:" + "0" * 64)

    payload = asyncio.run(_sweep(_layout(tmp_path, ROOT), _settings(), _Tests()).run(_never()))

    expected = json.loads((FIXTURES / "conc_sweep_summary_baseline_only.json").read_text())
    assert _stable(payload) == expected


class _FailingAt(_Tests):
    """Fails every point of ``concs``; measures the rest."""

    def __init__(self, concs: frozenset[int]) -> None:
        super().__init__()
        self.concs = concs

    async def result(self, request: TestRequest) -> TestResult:
        measured = await super().result(request)
        if set(request.concurrency) & self.concs:
            return replace(measured, validity=Validity.CANDIDATE_FAILED, rounds=())
        return measured


@pytest.mark.parametrize(
    ("failing", "status"),
    [(frozenset(), "succeeded"), (frozenset({32}), "partial"), (frozenset({4, 16, 32}), "failed")],
)
def test_a_baseline_only_sweep_is_judged_on_its_baseline_points(
    tmp_path: Path, inferencex_base: None, failing: frozenset[int], status: str
):
    payload = asyncio.run(_sweep(_layout(tmp_path, ROOT), _settings(AGENTX), _FailingAt(failing)).run(_never()))

    assert payload["status"] == status
    assert payload["summary"]["failed_pairs"] == 0


def test_a_later_final_that_chose_a_gaining_commit_measures_only_the_optimized_arm(
    tmp_path: Path, inferencex_base: None
):
    layout = _layout(tmp_path, ROOT)
    first = asyncio.run(_sweep(layout, _settings(), _Tests()).run(_never()))
    assert first["optimized"] == BASELINE_ONLY_ARM

    _write_final(layout, CHOSEN, 4.0)
    tests = _Tests()
    payload = asyncio.run(_sweep(layout, _settings(), tests).run(_never()))

    assert [(r.parent_commit, r.concurrency) for r in tests.requests] == [("c0ffee", (16, 4, 32))]
    assert payload["baseline"] == first["baseline"]
    assert (payload["status"], payload["summary"]["successful_pairs"]) == ("succeeded", 3)
