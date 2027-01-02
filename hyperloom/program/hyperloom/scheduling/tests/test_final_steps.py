# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FINAL keeps each step of a validation that ended.

A FINAL that was cut is carried on from the steps that ended; one that chose is not, nor one over another state of
the session; and a step recorded on another node, held to another value or other cases, or ended without an answer runs
again. One that has a window starts no step that would end past it, and says which it left.
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.contracts.blackboard import Role
from hyperloom.contracts.gate import RegressionOutcome, ResultUnverified
from hyperloom.contracts.measurement import FailureClass, Purpose, TestKind, TestRequest, TestResult, Validity
from hyperloom.rulegate import regression
from hyperloom.scheduling.final import FinalSelector
from hyperloom.scheduling.final_candidates import FinalCandidates
from hyperloom.scheduling.final_root import COLD_START
from hyperloom.scheduling.final_steps import (
    CHECKS_DIR,
    ACCURACY,
    CHOSEN_FILE,
    REGRESSION,
    REPRODUCTION,
    SWEEP,
    FinalUnfinished,
    FinalWindow,
    StepTime,
    session_state,
)
from hyperloom.scheduling.tests.peer_fakes import MAIN_POINT, FakeRegressionCheck
from hyperloom.scheduling.tests.test_final import AGENTX, CONC, STATE, Bench, CrashedSweepTests, Curves, _row
from hyperloom.session.layout import FINAL_DIR
from hyperloom.session.requests import SessionTests
from hyperloom.toolbox.tests.fake_model import Fate

#: The node FINAL began on, and another of the same kind.
FIRST, OTHER = "node-a", "node-b"
#: What a window prices one test at.
TEST_SECONDS = 600.0
CURVES = {frozenset({"i1"}): {MAIN_POINT: 1040.0, 128: 1040.0}}
TWO_CURVES = {**CURVES, frozenset({"c7"}): {MAIN_POINT: 1060.0, 128: 1060.0}}


@pytest.fixture(autouse=True)
def gate_waits_on_the_bench_s_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rule gate's wait for a test's record passes on the clock of the bench the test built, not in real time."""

    build = Bench.build

    async def built(bench: Bench, curves: Curves) -> Bench:
        monkeypatch.setattr(regression, "sleep", bench.time.sleep)
        return await build(bench, curves)

    monkeypatch.setattr(Bench, "build", built)


@pytest.fixture
async def records_read_in_turn() -> None:
    """FINAL starts a candidate's steps together, and each reads its record on a thread of the loop before it asks the
    window for time. With one thread they ask in the order FINAL started them, not in the order the threads ended."""

    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))


class HeldSweepTests(SessionTests):
    """Session tests whose sweeps never end: the rest of a validation ends, and the sweep is under way when FINAL is
    cut. A failure double, not a placeholder."""

    async def result(self, request: TestRequest) -> TestResult:
        if request.kind is TestKind.SWEEP:
            await asyncio.Event().wait()
        return await super().result(request)


class LostSweepTests(SessionTests):
    """Session tests whose sweeps all end ``measurement_failed``, as on a node that lost its cards. A failure double,
    not a placeholder."""

    async def result(self, request: TestRequest) -> TestResult:
        measured = await super().result(request)
        if request.kind is not TestKind.SWEEP:
            return measured
        lost = Validity.MEASUREMENT_FAILED
        return replace(measured, validity=lost, failure_class=FailureClass.INFRA, failure_reason="the cards were lost")


class UndecidedRegression(FakeRegressionCheck):
    """A regression set whose case ends without a verdict on every commit. A failure double, not a placeholder."""

    async def check_every_case(self, commit: str) -> RegressionOutcome:
        self.every_case.append(commit)
        return RegressionOutcome(
            False, "kv-overflow: ended measurement_failed (the cards were lost)", 1, undecided=True
        )


def _final(bench: Bench) -> Path:
    return bench.tmp_path / FINAL_DIR


def _selector(bench: Bench, node: str = FIRST) -> FinalSelector:
    return bench.selector(node=node)


def _candidates(bench: Bench, state: str = STATE) -> FinalCandidates:
    return replace(bench.candidates(both=False), state=state)


def _records(bench: Bench, attempt: str = f"{STATE}-1") -> dict[str, dict]:
    """The step records of the integration candidate in ``attempt``, by step."""

    directory = _final(bench) / CHECKS_DIR / attempt / bench.commits["i1"]
    return {path.stem: json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))}


async def _root_done(bench: Bench) -> bool:
    """Whether FINAL is done with the root's test: its start is kept, or it ended without measuring. FINAL asks for it
    beside the candidate's tests, so those can end before it has ended, or before it is asked for."""

    if (_final(bench) / CHECKS_DIR / f"{STATE}-1" / bench.root / f"{COLD_START.name}.json").exists():
        return True
    observer = bench.handle(Role.OBSERVER)
    results = [(await observer.record(request_id)).result for request_id in bench.root_starts()]
    return any(result is not None and result.validity is not Validity.SUCCEEDED for result in results)


async def _cut_with_its_sweep_under_way(bench: Bench, node: str = FIRST) -> None:
    """A FINAL of the integration head on ``node`` that is cancelled once its reproduction, its regression set and the
    root's test beside them ended, its sweep still running."""

    measuring = bench.tests
    bench.tests = HeldSweepTests(bench.toolbox, bench.time.clock)
    selecting = asyncio.ensure_future(_selector(bench, node).select(_candidates(bench)))
    while set(_records(bench)) != {REPRODUCTION, REGRESSION} or not await _root_done(bench):
        await asyncio.sleep(0)
    selecting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await selecting
    bench.tests = measuring


def _cut(_chosen: str | None) -> None:
    """FINAL is cut once every step has ended and before it has chosen."""

    raise asyncio.CancelledError


def _asked_since(bench: Bench, before: set[str]) -> list[str]:
    """The kinds of the FINAL tests the toolbox was asked for since ``before``, sorted."""

    return sorted(test.kind.value for rid, test in bench.final_tests().items() if rid not in before)


async def test_a_final_that_was_cut_is_carried_on_from_the_steps_that_ended(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    await _cut_with_its_sweep_under_way(bench)
    first = _records(bench)
    assert first[REPRODUCTION]["node"] == FIRST and first[REPRODUCTION]["held_to"] == 1040.0
    assert not (_final(bench) / CHECKS_DIR / f"{STATE}-1" / CHOSEN_FILE).exists(), "a FINAL that was cut chose nothing"
    before, asked_of_regression = set(bench.final_tests()), len(bench.regression.every_case)

    choice = await _selector(bench).select(_candidates(bench))

    assert _asked_since(bench, before) == [TestKind.SWEEP.value], "the sweep alone is run"
    assert len(bench.regression.every_case) == asked_of_regression
    [check] = choice.checks
    assert choice.chosen == check.candidate and check.reproduced and check.accuracy_passed
    assert dict(check.curve) == {32: 1040.0, CONC: 1040.0, 128: 1040.0}
    assert set(_records(bench)) == {REPRODUCTION, REGRESSION, SWEEP}
    chosen = json.loads((_final(bench) / CHECKS_DIR / f"{STATE}-1" / CHOSEN_FILE).read_text())
    assert chosen == {"chosen": bench.commits["i1"]}


async def test_a_final_that_chose_is_not_carried_on_and_a_later_one_measures_again(tmp_path: Path) -> None:
    """Running FINAL again over a session whose FINAL ended is asking for its measurements again."""

    bench = await Bench(tmp_path).build(CURVES)
    await _selector(bench).select(_candidates(bench))
    before = set(bench.final_tests())

    await _selector(bench).select(_candidates(bench))

    assert _asked_since(bench, before) == sorted([TestKind.SWEEP.value, TestKind.TEST.value])
    assert set(_records(bench, f"{STATE}-2")) == {REPRODUCTION, REGRESSION, SWEEP}


async def test_a_final_over_another_state_of_the_session_reads_nothing_of_the_one_that_was_cut(tmp_path: Path) -> None:
    """More EXPLORE moved a branch: FINAL's candidates and its regression set may be others."""

    bench = await Bench(tmp_path).build(CURVES)
    await _cut_with_its_sweep_under_way(bench)
    before, asked_of_regression = set(bench.final_tests()), len(bench.regression.every_case)

    await _selector(bench).select(_candidates(bench, state="ba9876543210"))

    assert _asked_since(bench, before) == sorted([TestKind.SWEEP.value, TestKind.TEST.value])
    assert len(bench.regression.every_case) == asked_of_regression + 1


def test_the_state_names_every_branch_s_head_and_its_commits() -> None:
    rows = [_row("b01", "c1", 1.0), _row("b02", "c7", 2.0, commits=2)]

    assert session_state(rows) == session_state(list(reversed(rows)))
    assert session_state(rows) != session_state([rows[0], _row("b02", "c8", 2.0, commits=3)])
    assert session_state(rows) != session_state([*rows, _row("b03", "c9", 3.0)])


async def test_on_another_node_what_was_measured_runs_again_and_the_regression_verdict_is_kept(tmp_path: Path) -> None:
    """Candidates are ranked on one node's reproductions; a case reproduces or it does not, wherever it ran."""

    bench = await Bench(tmp_path).build(CURVES)
    await _cut_with_its_sweep_under_way(bench, FIRST)
    before, asked_of_regression = set(bench.final_tests()), len(bench.regression.every_case)

    await _selector(bench, OTHER).select(_candidates(bench))

    assert _asked_since(bench, before) == sorted([TestKind.SWEEP.value, TestKind.TEST.value])
    assert len(bench.regression.every_case) == asked_of_regression
    assert {step: record["node"] for step, record in _records(bench).items()} == {
        REPRODUCTION: OTHER,
        SWEEP: OTHER,
        REGRESSION: FIRST,
    }


async def test_a_reproduction_held_to_a_value_measured_again_since_runs_again(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    await _cut_with_its_sweep_under_way(bench)
    before = set(bench.final_tests())
    measured_again = replace(_candidates(bench).integration, recorded_value=1010.0)

    await _selector(bench).select(replace(_candidates(bench), integration=measured_again))

    assert _asked_since(bench, before) == sorted([TestKind.SWEEP.value, TestKind.TEST.value])
    assert _records(bench)[REPRODUCTION]["held_to"] == 1010.0


async def test_a_regression_verdict_is_read_back_only_while_the_session_holds_the_cases_it_covered(
    tmp_path: Path,
) -> None:
    """The run that finishes the session adds a case of another session's, with no commit, and the candidate reproduces
    it: the candidate is refused on all three cases, though it had passed on the two there were."""

    bench = await Bench(tmp_path).build(CURVES)
    commit = bench.commits["i1"]
    bench.regression.held, bench.regression.cases = frozenset({"p1", "p2"}), {commit: 2}
    await _cut_with_its_sweep_under_way(bench)
    before = set(bench.final_tests())
    joined = {"held": frozenset({"p1", "p2", "p3"}), "cases": {commit: 3}, "failures": {commit: "p3: reproduced"}}
    bench.regression = replace(bench.regression, **joined)

    choice = await _selector(bench).select(_candidates(bench))

    [check] = choice.checks
    assert (choice.chosen, check.regression_passed, check.regression_cases) == (None, False, 3)
    assert _asked_since(bench, before) == [TestKind.SWEEP.value], "the reproduction is read back as before"


async def test_a_step_that_ended_without_an_answer_runs_again(tmp_path: Path) -> None:
    """The node lost its cards under the sweep and the regression set, and FINAL was cut before it chose. Neither says
    anything of the candidate: the FINAL that carries on runs both again, and the reproduction not."""

    bench = await Bench(tmp_path).build(CURVES)
    measuring, regression = bench.tests, bench.regression
    bench.tests, bench.regression = LostSweepTests(bench.toolbox, bench.time.clock), UndecidedRegression()
    cut = _selector(bench)
    cut._records.end = _cut  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        await cut.select(_candidates(bench))
    assert set(_records(bench)) == {REPRODUCTION}
    bench.tests, bench.regression, before = measuring, regression, set(bench.final_tests())

    choice = await _selector(bench).select(_candidates(bench))

    assert _asked_since(bench, before) == [TestKind.SWEEP.value]
    [check] = choice.checks
    assert choice.chosen == check.candidate and check.regression_passed and not check.note
    assert set(_records(bench)) == {REPRODUCTION, REGRESSION, SWEEP}


@pytest.mark.usefixtures("records_read_in_turn")
async def test_an_accuracy_test_left_or_kept_by_a_leg_is_run_once(tmp_path: Path) -> None:
    """The first leg has time for the reproduction alone and leaves the accuracy test; the second runs it and is cut
    before FINAL chooses; the third, on another node, reads the score back."""

    bench = await Bench(tmp_path).build_agentx()
    bench.keep_root(FIRST)
    candidates = _candidates(bench)
    with pytest.raises(FinalUnfinished) as unfinished:
        await bench.selector(AGENTX, FIRST).select(candidates, _window(bench, 1.5 * TEST_SECONDS))
    assert unfinished.value.left == {"integration": (ACCURACY,)}
    before = set(bench.final_tests())

    cut = bench.selector(AGENTX, FIRST)
    cut._records.end = _cut  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        await cut.select(candidates, _window(bench, 1.5 * TEST_SECONDS))
    assert _asked_since(bench, before) == [TestKind.ACCURACY.value]
    score, before = _records(bench)[ACCURACY]["result"]["score"], set(bench.final_tests())

    choice = await bench.selector(AGENTX, OTHER).select(candidates)

    assert _asked_since(bench, before) == [TestKind.TEST.value]
    assert choice.checks[0].accuracy_score == score and choice.chosen is not None


@pytest.mark.parametrize("ends", ["lost", "unverified"])
async def test_an_accuracy_test_that_says_nothing_of_the_candidate_runs_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    """The node failed it, or its result does not follow from its archived bundle: neither is the candidate's."""

    bench = await Bench(tmp_path).build_agentx()
    if ends == "lost":
        bench.fail("i1", Fate.MEASUREMENT, TestKind.ACCURACY)
    else:
        reverify = bench.toolbox.reverify

        async def unverified(request_id: str) -> None:
            if bench.toolbox.requests[request_id].kind is TestKind.ACCURACY:
                raise ResultUnverified(request_id, "the archive cannot be read")
            await reverify(request_id)

        monkeypatch.setattr(bench.toolbox, "reverify", unverified)
    cut = bench.selector(AGENTX, FIRST)
    cut._records.end = _cut  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        await cut.select(_candidates(bench))
    assert set(_records(bench)) == {REPRODUCTION, REGRESSION, SWEEP}


async def test_a_sweep_the_candidate_crashed_is_an_answer_and_is_kept(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    bench.tests = CrashedSweepTests(bench.toolbox, bench.time.clock)

    await _selector(bench).select(_candidates(bench))

    assert "server crashed" in _records(bench)[SWEEP]["result"]["note"]


async def test_a_record_that_cannot_be_read_runs_its_step_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    await _cut_with_its_sweep_under_way(bench)
    record = _final(bench) / CHECKS_DIR / f"{STATE}-1" / bench.commits["i1"] / f"{REPRODUCTION}.json"
    record.write_text("{ not a record")
    before = set(bench.final_tests())

    choice = await _selector(bench).select(_candidates(bench))

    assert _asked_since(bench, before) == sorted([TestKind.SWEEP.value, TestKind.TEST.value])
    assert choice.chosen is not None and "its record cannot be read" in caplog.text


async def test_records_that_cannot_be_written_do_not_end_final(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """FINAL has each step's result, and its choice, whether or not it could keep them."""

    bench = await Bench(tmp_path).build(CURVES)
    _final(bench).mkdir()
    (_final(bench) / CHECKS_DIR).write_text("no directory can be made here")

    choice = await _selector(bench).select(_candidates(bench))

    assert choice.chosen is not None
    assert caplog.text.count("cannot be written") == len((REPRODUCTION, SWEEP, REGRESSION, COLD_START, CHOSEN_FILE))


def _window(bench: Bench, seconds: float, tests_at_once: int = 1) -> FinalWindow:
    until = bench.time.now() + seconds
    return FinalWindow(until, bench.time.now, TEST_SECONDS, tests_at_once, accuracy_seconds=TEST_SECONDS)


async def test_a_step_that_would_end_past_the_window_is_not_started_and_final_says_what_it_left(tmp_path: Path) -> None:
    """The reproduction is one test and fits; the sweep is a test for each of its two concs and does not."""

    bench = await Bench(tmp_path).build(CURVES)
    bench.keep_root(FIRST)
    before = set(bench.final_tests())

    with pytest.raises(FinalUnfinished) as unfinished:
        await _selector(bench).select(_candidates(bench), _window(bench, 1.5 * TEST_SECONDS))

    assert unfinished.value.left == {"integration": (SWEEP,)}
    assert "integration: sweep" in str(unfinished.value)
    assert _asked_since(bench, before) == [TestKind.TEST.value], "what fits ran"
    assert set(_records(bench)) == {REPRODUCTION, REGRESSION} and not list(_final(bench).rglob(CHOSEN_FILE))
    before = set(bench.final_tests())

    choice = await _selector(bench).select(_candidates(bench))

    assert _asked_since(bench, before) == [TestKind.SWEEP.value], "the next leg runs what was left"
    assert choice.chosen is not None and choice.checks[0].reproduced


async def test_a_window_prices_an_accuracy_test_by_the_root_s_own(tmp_path: Path) -> None:
    """The replays are the long tests: with the root's accuracy known to take a tenth of one, both steps fit."""

    bench = await Bench(tmp_path).build_agentx()
    bench.keep_root(FIRST)
    window = replace(_window(bench, 1.5 * TEST_SECONDS), accuracy_seconds=0.1 * TEST_SECONDS)

    choice = await bench.selector(AGENTX, FIRST).select(_candidates(bench), window)

    assert choice.chosen is not None and not window.left


async def test_a_window_that_holds_every_step_changes_nothing(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)

    choice = await _selector(bench).select(_candidates(bench), _window(bench, 10 * TEST_SECONDS))

    assert choice.chosen is not None and set(_records(bench)) == {REPRODUCTION, REGRESSION, SWEEP}


async def test_the_regression_set_is_priced_by_the_runs_it_has_still_to_make(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    bench.regression.case_seconds = {bench.commits["i1"]: (4 * TEST_SECONDS, 4 * TEST_SECONDS)}
    asked_of_regression = len(bench.regression.every_case)

    with pytest.raises(FinalUnfinished) as unfinished:
        await _selector(bench).select(_candidates(bench), _window(bench, 5 * TEST_SECONDS))

    assert unfinished.value.left == {"integration": (REGRESSION,)}
    assert len(bench.regression.every_case) == asked_of_regression
    assert set(_records(bench)) == {REPRODUCTION, SWEEP}


async def test_a_step_waits_for_the_tests_of_the_steps_started_before_it_and_is_priced_with_them(
    tmp_path: Path,
) -> None:
    """Either candidate's reproduction would end in the window were it alone. One test runs at a time, so the second
    would run behind the first and end past it: it is left."""

    bench = await Bench(tmp_path).build(TWO_CURVES)
    bench.keep_root(FIRST)
    before = set(bench.final_tests())

    with pytest.raises(FinalUnfinished) as unfinished:
        await _selector(bench).select(bench.candidates(), _window(bench, 1.5 * TEST_SECONDS))

    assert _asked_since(bench, before) == [TestKind.TEST.value]
    left = {label: set(names) for label, names in unfinished.value.left.items()}
    assert sorted(map(len, left.values())) == [1, 2] and all(SWEEP in names for names in left.values())


async def test_steps_whose_tests_run_at_once_are_all_started_in_the_window_of_one(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(TWO_CURVES)
    bench.keep_root(FIRST)

    with pytest.raises(FinalUnfinished) as unfinished:
        await _selector(bench).select(bench.candidates(), _window(bench, 1.5 * TEST_SECONDS, tests_at_once=2))

    assert unfinished.value.left == {"integration": (SWEEP,), "best_branch": (SWEEP,)}


def test_a_window_counts_what_was_started_until_it_ends_and_the_longest_run_of_tests_that_wait_for_each_other() -> None:
    window = FinalWindow(100.0, lambda: 0.0, 10.0, tests_at_once=2)

    assert window.starts("a", SWEEP, StepTime(60.0, 60.0))
    assert window.starts("a", REPRODUCTION, StepTime(10.0, 10.0)), "beside the sweep"
    assert not window.starts("b", SWEEP, StepTime(80.0, 80.0)), "75 of tests for each slot, and 40 behind them"
    assert window.starts("b", REGRESSION, StepTime(60.0, 20.0)), "a set of short cases fills the free slot"
    window.ended("a", SWEEP)
    assert window.starts("b", SWEEP, StepTime(40.0, 40.0))
    assert window.left == {"b": {SWEEP: StepTime(80.0, 80.0)}}


async def test_the_cases_of_other_sessions_are_not_run_on_the_root_where_that_would_end_past_the_window(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    bench.regression.pooled = 2  # each on the root, on the candidate and on the root again

    with pytest.raises(FinalUnfinished) as unfinished:
        await _selector(bench).select(_candidates(bench), _window(bench, 5 * TEST_SECONDS))

    assert unfinished.value.left == {"integration": (REGRESSION,)} and bench.regression.collected == 0
    assert set(_records(bench)) == {REPRODUCTION, SWEEP}


async def test_a_verdict_an_earlier_leg_kept_is_read_in_a_window_too_short_to_run_its_cases(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    bench.regression.case_seconds = {bench.commits["i1"]: (4 * TEST_SECONDS,)}
    bench.keep_root(FIRST)
    await _cut_with_its_sweep_under_way(bench)
    asked_of_regression = len(bench.regression.every_case)

    choice = await _selector(bench).select(_candidates(bench), _window(bench, 2 * TEST_SECONDS))

    assert choice.chosen is not None and len(bench.regression.every_case) == asked_of_regression


async def test_a_window_progressed_once_a_step_that_ran_tests_is_kept_and_not_for_one_without_an_answer(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    bench.keep_root(FIRST)
    await _cut_with_its_sweep_under_way(bench)
    measuring, bench.regression.pooled = bench.tests, 9
    for tests, progressed in ((LostSweepTests(bench.toolbox, bench.time.clock), False), (measuring, True)):
        bench.tests, window = tests, _window(bench, 5 * TEST_SECONDS)

        with pytest.raises(FinalUnfinished) as unfinished:
            await _selector(bench).select(_candidates(bench), window)

        assert unfinished.value.left == {"integration": (REGRESSION,)}, "the reproduction was kept before"
        assert (window.progressed, window.running) == (progressed, False)


async def test_a_step_measured_again_on_another_node_is_no_progress_and_a_step_no_leg_had_ended_is(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    await _cut_with_its_sweep_under_way(bench, FIRST)
    bench.keep_root(OTHER)
    short = _window(bench, 1.5 * TEST_SECONDS)

    with pytest.raises(FinalUnfinished):
        await _selector(bench, OTHER).select(_candidates(bench), short)

    assert _records(bench)[REPRODUCTION]["node"] == OTHER
    assert (short.progressed, short.again) == (False, [StepTime(TEST_SECONDS, TEST_SECONDS)])
    takes, too_short = short.on_another_node()
    assert takes == 4 * TEST_SECONDS and too_short > 0, "the root, the reproduction again, and the sweep's two tests"

    longer = _window(bench, takes + 1.0)
    choice = await _selector(bench, FIRST).select(_candidates(bench), longer)

    assert choice.chosen is not None and longer.progressed, "it ended the sweep too"


@pytest.mark.parametrize("unsettled", [True, False])
async def test_a_step_held_to_a_value_measured_again_here_is_progress_unless_the_next_leg_measures_it_again_too(
    tmp_path: Path, unsettled: bool
) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    bench.keep_root(FIRST)
    await _cut_with_its_sweep_under_way(bench)
    window = replace(_window(bench, 1.5 * TEST_SECONDS), unsettled=unsettled)
    measured_again = replace(_candidates(bench).integration, recorded_value=1041.0)

    with pytest.raises(FinalUnfinished):
        await _selector(bench).select(replace(_candidates(bench), integration=measured_again), window)

    assert _records(bench)[REPRODUCTION]["held_to"] == 1041.0
    assert (window.progressed, len(window.again)) == ((False, 1) if unsettled else (True, 0))


async def test_the_time_a_leg_on_another_node_needs_counts_a_step_this_node_had_kept(tmp_path: Path) -> None:
    """The sweep is this node's and is read back; the reproduction another node's, and measured again."""

    bench = await Bench(tmp_path).build(CURVES)
    cut = _selector(bench, FIRST)
    cut._records.end = _cut  # type: ignore[method-assign]
    with pytest.raises(asyncio.CancelledError):
        await cut.select(_candidates(bench))
    [reproduction] = _final(bench).rglob(f"{REPRODUCTION}.json")
    reproduction.write_text(json.dumps({**json.loads(reproduction.read_text()), "node": OTHER}))
    before, window = set(bench.final_tests()), _window(bench, 1.5 * TEST_SECONDS)

    await _selector(bench, FIRST).select(_candidates(bench), window)

    assert _asked_since(bench, before) == [TestKind.TEST.value] and not window.progressed
    assert window.on_another_node()[0] == 4 * TEST_SECONDS, "the root, the reproduction, and the sweep's two tests"


def test_a_step_with_no_test_to_run_starts_however_little_time_is_left() -> None:
    """A session without a regression case, or an AgentX one without a sweep, has such steps: they are kept in the leg
    that began FINAL, and only what runs tests is left."""

    clock = [0.0]
    window = FinalWindow(100.0, lambda: clock[0], 100.0)
    assert window.starts("a", REPRODUCTION, StepTime(100.0, 100.0))
    clock[0] = 0.5

    assert window.starts("a", REGRESSION, StepTime(0.0, 0.0)) and not window.left


async def test_the_root_s_cold_start_is_a_step_that_is_left_for_want_of_time_and_kept_once_it_ended(
    tmp_path: Path,
) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    await _cut_with_its_sweep_under_way(bench)
    [ended] = _final(bench).rglob(f"{COLD_START.name}.json")
    kept = ended.read_text()
    ended.unlink()
    asked = len(bench.root_starts())

    with pytest.raises(FinalUnfinished) as unfinished:
        await _selector(bench).select(_candidates(bench), _window(bench, 0.5 * TEST_SECONDS))
    assert unfinished.value.left["root"] == (COLD_START.name,) and len(bench.root_starts()) == asked

    ended.write_text(kept)
    choice = await _selector(bench).select(_candidates(bench))

    assert len(bench.root_starts()) == asked, "the one that ended is read back"
    assert choice.root is not None and choice.root.value == 1000.0


async def test_a_root_that_did_not_measure_in_an_earlier_leg_is_started_again(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    lost: list[str | None] = []

    def first(request: TestRequest) -> bool:
        if request.purpose is Purpose.FINAL and request.parent_commit == bench.root and not lost:
            lost.append(request.request_id)
        return request.request_id in lost

    bench.toolbox.script(first, [Fate.MEASUREMENT])
    await _cut_with_its_sweep_under_way(bench)
    assert list(bench.root_starts()) == lost

    choice = await _selector(bench).select(_candidates(bench))

    assert choice.chosen is not None and len(bench.root_starts()) == 2
    assert choice.root is not None and choice.root.value == 1000.0
