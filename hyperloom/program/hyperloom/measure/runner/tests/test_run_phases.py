# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the runner signs of where its time went: the phases of the run on its own clock, from the start command that
began it to the result it signs, with whatever the backend stamped between them."""

from __future__ import annotations

import time

import pytest

from hyperloom.contracts.measurement import SandboxFacts
from hyperloom.measure.manifest import ResultManifest
from hyperloom.measure.runner import run as runner
from hyperloom.measure.runner.tests.test_run import _Backend, _go, _ok, _sheet, env, key  # noqa: F401 - fixtures
from hyperloom.measure.runner.tests.test_run_cards import ok_backend  # noqa: F401 - a fixture
from hyperloom.measure.socket import MeasurementTimeout, TestCall, TestOutcome

NAP = 0.02


def _stamping(call: TestCall) -> TestOutcome:
    """A backend that stamps the phases a test goes through, as the real one does through the call's recorder."""
    call.phases.begin("kernel_tables")
    time.sleep(NAP)
    call.phases.begin("server_boot", point=0)
    time.sleep(NAP)
    call.phases.begin("measured", point=0)
    time.sleep(NAP)
    return _ok(call)


def _timing(tmp_path):
    return ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes()).timing


def test_the_signed_result_states_the_runners_phases_in_order_with_the_backends_between_them(
    tmp_path, env, monkeypatch
) -> None:
    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(_stamping))

    assert _go(tmp_path, env, _sheet()) == 0

    timing = _timing(tmp_path)
    names = [p.name for p in timing.phases]
    assert names == [
        "sheet_wait",
        "preflight",
        "env_rebuild",
        "kernel_tables",
        "server_boot",
        "measured",
        "result_signing",
    ]
    assert [p.point for p in timing.phases if p.name in ("server_boot", "measured")] == [0, 0]
    stated = sum(p.seconds for p in timing.phases)
    first, last = timing.phases[0], timing.phases[-1]
    assert stated == pytest.approx(last.started_at + last.seconds - first.started_at, abs=0.05), "no second is dropped"
    assert all(a.started_at + a.seconds <= b.started_at + 1e-6 for a, b in zip(timing.phases, timing.phases[1:]))


def test_a_test_that_failed_is_a_signed_result_with_the_phases_up_to_its_failure(tmp_path, env, monkeypatch) -> None:
    def failing_boot(call: TestCall) -> TestOutcome:
        call.phases.begin("server_boot", point=0)
        time.sleep(NAP)
        return TestOutcome(1, "", "CUDA out of memory: HIP out of memory", (), SandboxFacts(sandbox_id="x"))

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(failing_boot))

    assert _go(tmp_path, env, _sheet()) == 0

    names = [p.name for p in _timing(tmp_path).phases]
    assert names[-2:] == ["server_boot", "result_signing"] and "measured" not in names


def test_a_test_that_timed_out_is_a_signed_timeout_with_the_phases_up_to_it_and_its_notes(
    tmp_path, env, monkeypatch
) -> None:
    def timing_out(call: TestCall) -> TestOutcome:
        call.phases.begin("server_boot", point=0)
        time.sleep(NAP)
        raise MeasurementTimeout(call.task_id, call.timeout_sec, notes=("why",))

    monkeypatch.setattr(runner, "LocalMeasurementBackend", _Backend(timing_out))

    assert _go(tmp_path, env, _sheet()) == 0

    manifest = ResultManifest.from_bytes((tmp_path / "out" / "manifest.json").read_bytes())
    assert manifest.outcome.timed_out and "why" in manifest.notes
    assert [p.name for p in manifest.timing.phases][-2:] == ["server_boot", "result_signing"]


def test_the_wait_for_the_sheet_is_the_first_phase_of_the_run(tmp_path, env, ok_backend) -> None:
    assert _go(tmp_path, env, _sheet()) == 0

    assert _timing(tmp_path).phases[0].name == "sheet_wait"
