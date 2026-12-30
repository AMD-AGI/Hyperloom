# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the hosted executor takes from the backend's journal and from a landed bundle when part of it is missing or
cannot be read: a result claims the bundle's audit data only as far as the journal and the archive support it."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.common.agentx_early_stop import EarlyStopMode
from hyperloom.contracts.measurement import FailureClass, TestResult, Validity
from hyperloom.measure.checkpoint import CheckpointPlan
from hyperloom.measure.hosted_log import STATE_FINISHED, STATE_SENT, Record
from hyperloom.measure.points import AcceptedMeasurement
from hyperloom.measure.socket import RoundOutcome
from hyperloom.measure.tests.fake_runner import REPORT_PATH
from hyperloom.measure.tests.hosted_fixtures import point_yaml
from hyperloom.measure.tests.run_dirs import write_run_dir
from hyperloom.rounds.workload.agentx_checkpoint import CHECKPOINT_ARTIFACT_NAME
from hyperloom.toolbox.attempts import MeasurementRefused, TestJob
from hyperloom.toolbox.hosted_executor import HostedExecutor
from hyperloom.toolbox.landed_values import concurrencies_of, round_values
from hyperloom.toolbox.tests.helpers import req
from hyperloom.toolbox.tests.test_hosted_executor import _outcome, _Stub
from hyperloom.toolbox.tests.test_reverify import _accepted, _reason
from inference_suite.contracts import RunLayout

REQUEST_ID = "b1-000001"
BUNDLE = "a" * 64


def _attempt_dir(tmp_path: Path) -> Path:
    return tmp_path / "session" / "tests" / REQUEST_ID / "attempt-1"


def _record(tmp_path: Path, **changes: object) -> Record:
    """The journal's line of a finished attempt whose bundle verified, as the backend writes it for ``sbx-1``."""
    extra = {"verified": True, "manifest_sha256": BUNDLE, "signing_key_fingerprint": "key-1"}
    record = Record(REQUEST_ID, 1, STATE_FINISHED, "sbx-1", str(_attempt_dir(tmp_path)), REQUEST_ID, extra)
    return replace(record, **changes)  # type: ignore[arg-type]


async def _failed(tmp_path: Path, record: Record | None, checkpoint: CheckpointPlan | None = None) -> TestResult:
    """The result of an attempt that ended as the candidate's failure, with ``record`` the journal's newest line."""
    backend = _Stub(_outcome(1, FailureClass.CANDIDATE.value, "why"), record)
    accepted = AcceptedMeasurement(None, (point_yaml(tmp_path),), checkpoint=checkpoint)  # type: ignore[arg-type]
    job = TestJob(req().accepted(REQUEST_ID), 1, (), 2, accepted)
    return await HostedExecutor(backend, tmp_path / "session").run(job)  # type: ignore[arg-type]


async def test_a_verified_bundle_whose_archive_cannot_be_read_is_named_without_the_manifest_s_fields(
    tmp_path: Path,
) -> None:
    unarchived = await _failed(tmp_path, _record(tmp_path))
    record = _record(tmp_path)
    missing = await _failed(
        tmp_path, replace(record, extra={**record.extra, "archive": str(tmp_path / "no-such-archive")})
    )
    other = tmp_path / "archive"
    other.mkdir()
    (other / "manifest.json").write_bytes(b'{"not": "the verified manifest"}')
    assert hashlib.sha256((other / "manifest.json").read_bytes()).hexdigest() != BUNDLE
    swapped = await _failed(tmp_path, replace(record, extra={**record.extra, "archive": str(other)}))

    for result in (unarchived, missing, swapped):
        assert (result.manifest_sha256, result.signing_key_fingerprint) == (BUNDLE, "key-1")
        assert (result.spec_fingerprint, result.surface_sha256, result.jit_cache) == (None, None, ())
        assert result.validity is Validity.CANDIDATE_FAILED and result.output_dir == f"tests/{REQUEST_ID}/attempt-1"


async def test_an_archived_manifest_is_read_only_when_it_is_the_one_the_journal_verified(tmp_path: Path, rig) -> None:  # type: ignore[no-untyped-def]
    _, measured = await _accepted(tmp_path, rig)
    archive = str(rig.backend.journal.latest(measured.request_id).extra["archive"])
    record = _record(tmp_path)

    another = await _failed(tmp_path, replace(record, extra={**record.extra, "archive": archive}))
    verified = {**record.extra, "archive": archive, "manifest_sha256": measured.manifest_sha256}
    same = await _failed(tmp_path, replace(record, extra=verified))

    assert (another.manifest_sha256, another.spec_fingerprint, another.surface_sha256) == (BUNDLE, None, None)
    assert measured.spec_fingerprint
    assert (same.manifest_sha256, same.spec_fingerprint, same.surface_sha256) == (
        measured.manifest_sha256,
        measured.spec_fingerprint,
        measured.surface_sha256,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"state": STATE_SENT},
        {"sandbox_id": "another-sandbox"},
        {"output_dir": "/another/attempt"},
        {"extra": {"verified": False, "manifest_sha256": BUNDLE}},
        {"extra": {"verified": True}},
    ],
    ids=["unfinished", "another-sandbox", "another-directory", "not-verified", "no-manifest-hash"],
)
async def test_an_attempt_the_journal_does_not_call_a_verified_bundle_of_its_sandbox_names_no_bundle(
    tmp_path: Path, change: dict[str, object]
) -> None:
    result = await _failed(tmp_path, _record(tmp_path, **change))

    assert (result.manifest_sha256, result.signing_key_fingerprint, result.cold_start_seconds) == (None, None, None)
    assert result.failure_class is FailureClass.CANDIDATE and result.failure_reason == "why"


async def test_a_checkpoint_that_left_a_ruling_nobody_can_read_is_not_a_result(tmp_path: Path) -> None:
    for slot in ("variant_00_test", "variant_01_test"):
        (_attempt_dir(tmp_path) / slot).mkdir(parents=True)
        (_attempt_dir(tmp_path) / slot / CHECKPOINT_ARTIFACT_NAME).write_text("{}", encoding="utf-8")
    plan = CheckpointPlan(50.0, EarlyStopMode.ENFORCE)

    with pytest.raises(MeasurementRefused, match="the AgentX checkpoint's ruling cannot be read: "):
        await _failed(tmp_path, _record(tmp_path), plan)
    unjudged = await _failed(tmp_path, None, plan)
    assert unjudged.agentx_checkpoint is None, "an attempt without a verified bundle claims no ruling"


def _measured(tmp_path: Path, name: str) -> Path:
    fixed = {"output_throughput": 1000.0, "completed_requests": 60, "requested_requests": 64}
    return write_run_dir((tmp_path / name / REPORT_PATH).parent, fixed)


def _point(tmp_path: Path, name: str, conc: str) -> Path:
    path = tmp_path / name
    path.write_text(f"benchmark:\n  envs:\n    CONC: '{conc}'\n", encoding="utf-8")
    return path


def test_a_round_s_concurrency_is_its_point_s_when_that_can_be_read_and_is_a_count(tmp_path: Path) -> None:
    points = (
        _point(tmp_path, "eight.yaml", "8"),
        tmp_path / "missing.yaml",
        _point(tmp_path, "zero.yaml", "0"),
        _point(tmp_path, "word.yaml", "many"),
    )
    (tmp_path / "list.yaml").write_text("- not\n- a mapping\n", encoding="utf-8")
    rounds = tuple(RoundOutcome(index, "measure", _measured(tmp_path, f"r{index}"), 0) for index in range(6))

    values = round_values(rounds, concurrencies_of((*points, tmp_path / "list.yaml")))

    assert [value.concurrency for value in values] == [8, None, None, None, None, None]
    assert [(value.completed_requests, value.failed_requests) for value in values] == [(60, 4)] * 6


def test_a_round_without_a_readable_valid_report_and_an_accuracy_round_yield_no_value(tmp_path: Path) -> None:
    point = _point(tmp_path, "eight.yaml", "8")
    empty = tmp_path / "empty"
    empty.mkdir()
    invalid = _measured(tmp_path, "invalid")
    RunLayout(invalid).report.write_text("not a report", encoding="utf-8")
    rounds = (
        RoundOutcome(0, "warmup", _measured(tmp_path, "warm"), 0),
        RoundOutcome(0, "measure", empty, 0),
        RoundOutcome(0, "measure", tmp_path / "no-such-round", 0),
        RoundOutcome(0, "measure", invalid, 0),
        RoundOutcome(0, "accuracy", _measured(tmp_path, "graded"), 0),
    )

    values = round_values(rounds, concurrencies_of((point,)))

    assert [(value.phase, value.concurrency) for value in values] == [("warmup", 8)]


async def test_a_record_that_calls_a_bundle_a_success_whose_outcome_ended_on_a_failure_is_named(
    tmp_path: Path, rig
) -> None:  # type: ignore[no-untyped-def]
    executor, result = await _accepted(tmp_path, rig, fake_mode="fail_test")
    assert result.validity is Validity.CANDIDATE_FAILED and await executor.reverify(result) is None

    forged = replace(result, validity=Validity.SUCCEEDED, failure_class=None, failure_reason=None)

    assert (await _reason(executor, forged)).startswith(
        "validity: recorded succeeded, the bundle's outcome has return code "
    )


async def test_a_failed_result_that_records_scores_is_named(tmp_path: Path, rig) -> None:  # type: ignore[no-untyped-def]
    executor, result = await _accepted(tmp_path, rig)
    failed = replace(result, validity=Validity.CANDIDATE_FAILED, rounds=())

    assert await _reason(executor, failed) == "accuracy: a result that did not succeed records scores"
