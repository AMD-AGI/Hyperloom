# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FINAL keeps each step of a validation that ended, and is given a time to end by.

A FINAL that was cut is carried on from the steps that ended; one that chose is not, nor one over another state of
the session; a step recorded on another node, or held to another value, runs again; and with a window FINAL starts
no step that would end past it and says what it left.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import TestKind, TestRequest, TestResult
from hyperloom.scheduling.final import FinalCandidates, FinalSelector, FinalUnfinished, FinalWindow
from hyperloom.scheduling.final_steps import (
    CHECKS_DIR,
    CHOSEN_FILE,
    REGRESSION,
    REPRODUCTION,
    SWEEP,
    FinalRecords,
    session_state,
)
from hyperloom.scheduling.tests.peer_fakes import MAIN_POINT
from hyperloom.scheduling.tests.test_final import CONC, WORKLOAD, Bench, _row
from hyperloom.session.requests import SessionChecks, SessionTests

#: The node FINAL began on, and another of the same kind.
FIRST, OTHER = "node-a", "node-b"
STATE = "0123456789ab"
CURVES = {frozenset({"i1"}): {MAIN_POINT: 1040.0, 128: 1040.0}}
#: One test of the workload at its primary conc, as a window prices a step.
TEST_SECONDS = 600.0


class HeldSweepTests(SessionTests):
    """Session tests whose sweeps never end: the rest of a validation ends, and the sweep is under way when FINAL is
    cut. A failure double, not a placeholder."""

    async def result(self, request: TestRequest) -> TestResult:
        if request.kind is TestKind.SWEEP:
            await asyncio.Event().wait()
        return await super().result(request)


def _final(bench: Bench) -> Path:
    return bench.tmp_path / "MB-final"


def _selector(bench: Bench, node: str | None = FIRST) -> FinalSelector:
    checks = SessionChecks(bench.tests, bench.gate, bench.regression)
    return FinalSelector(checks, WORKLOAD, 1, FinalRecords(_final(bench), node))


def _candidates(bench: Bench, state: str = STATE) -> FinalCandidates:
    return replace(bench.candidates(both=False), state=state)


def _records(bench: Bench, attempt: str = f"{STATE}-1") -> dict[str, dict]:
    """The step records of the integration candidate in ``attempt``, by step."""

    directory = _final(bench) / CHECKS_DIR / attempt / bench.commits["i1"]
    return {path.stem: json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))}


async def _cut_with_its_sweep_under_way(bench: Bench, node: str = FIRST) -> None:
    """A FINAL of the integration head on ``node`` that is cancelled once its reproduction and its regression set
    ended, its sweep still running."""

    measuring = bench.tests
    bench.tests = HeldSweepTests(bench.toolbox, bench.time.clock)
    selecting = asyncio.ensure_future(_selector(bench, node).select(_candidates(bench)))
    while set(_records(bench)) != {REPRODUCTION, REGRESSION}:
        await asyncio.sleep(0)
    selecting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await selecting
    bench.tests = measuring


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


async def test_a_session_measured_in_a_grant_s_sandboxes_keeps_a_step_wherever_it_ran(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    await _cut_with_its_sweep_under_way(bench, FIRST)
    before = set(bench.final_tests())

    await _selector(bench, None).select(_candidates(bench))

    assert _asked_since(bench, before) == [TestKind.SWEEP.value]


async def test_a_reproduction_held_to_a_value_measured_again_since_runs_again(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)
    await _cut_with_its_sweep_under_way(bench)
    before = set(bench.final_tests())
    measured_again = replace(_candidates(bench).integration, recorded_value=1010.0)

    await _selector(bench).select(replace(_candidates(bench), integration=measured_again))

    assert _asked_since(bench, before) == sorted([TestKind.SWEEP.value, TestKind.TEST.value])
    assert _records(bench)[REPRODUCTION]["held_to"] == 1010.0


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


def _window(bench: Bench, seconds: float) -> FinalWindow:
    return FinalWindow(bench.time.now() + seconds, bench.time.now, TEST_SECONDS)


async def test_a_step_that_would_end_past_the_window_is_not_started_and_final_says_what_it_left(tmp_path: Path) -> None:
    """The reproduction is one test and fits; the sweep is a test for each of its two concs and does not."""

    bench = await Bench(tmp_path).build(CURVES)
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


async def test_a_selector_without_records_validates_as_it_did(tmp_path: Path) -> None:
    bench = await Bench(tmp_path).build(CURVES)

    choice = await bench.selector().select(bench.candidates(both=False))

    assert choice.chosen is not None and not _final(bench).exists()
