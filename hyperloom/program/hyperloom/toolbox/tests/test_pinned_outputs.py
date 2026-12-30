# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the toolbox writes for a later process to read, byte for byte: the submit log and the ids it hands out, the
record of what the baseline is measured on, a scriptable session's quality reference, and the call one attempt of a
test is run with."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import (
    AttachmentRef,
    FailureClass,
    Purpose,
    SandboxFacts,
    TestKind,
    TestResult,
    Validity,
)
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.measure.accuracy import QUALITY_REFERENCE_FILE, QUALITY_REFERENCE_ID
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.measure.points import AcceptedMeasurement
from hyperloom.measure.socket import RoundPlan, TestCall, TestMeta
from hyperloom.measure.tests.bundle_factory import base_launch
from hyperloom.measure.tests.hosted_fixtures import point_yaml
from hyperloom.launch.frozen_base import freeze_base
from hyperloom.toolbox.attempts import TestJob
from hyperloom.toolbox.hosted_executor import HostedExecutor
from hyperloom.toolbox.quality_reference import QUALITY_REFERENCE_RECORD, QualityFolder, QualityReference
from hyperloom.toolbox.resume_guard import BASELINE_ENVIRONMENT_FILE, MeasuredOn
from hyperloom.toolbox.submission_log import LogEntry, SubmissionLog
from hyperloom.toolbox.tests.helpers import IMAGE, req
from hyperloom.toolbox.tests.test_hosted_executor import _outcome, _Stub

FIRST_ID, SECOND_ID = "bb31259d-c4dd-5012-8abd-f9bb9dd61d4b", "d4c26407-45b5-50e7-a344-ffa228ac9224"
SUBMIT_LOG = (
    '{"branch": "b1", "priority": 4, "queued_at": 10.5, "recipe_digest": "sha256:abc", "request": {"kind": "test", '
    f'"z": [1, {{"b": null}}]}}, "request_id": "{FIRST_ID}", "sequence": 1, "type": "accepted"}}\n'
    '{"branch": "b/2", "priority": 0, "queued_at": 11.0, "request": {}, '
    f'"request_id": "{SECOND_ID}", "sequence": 1, "type": "accepted"}}\n'
    '{"outcome": {"result": {"rounds": [], "validity": "succeeded"}}, '
    f'"request_id": "{FIRST_ID}", "type": "outcome"}}\n'
    f'{{"request_id": "{FIRST_ID}", "type": "settled"}}\n'
    '{"outcome": {"withdrawal": "cancelled by the submitter"}, '
    f'"request_id": "{SECOND_ID}", "type": "outcome"}}\n'
    f'{{"request_id": "{SECOND_ID}", "type": "aborted"}}\n'
)
#: The sha256 of the image :func:`_left` leaves, and of the directory it is in packed as an uncompressed tar.
IMAGE_SHA256 = "657d1db5b2eed5ff95bd099c1e697bb2daf3562330335946153781c60cb271f5"
FOLDER_SHA256 = "072da7ab6507d96c385d8282312c795e53578f581edf9a17da07340fbb7cf813"


def _logged(path: Path) -> SubmissionLog:
    log = SubmissionLog(path, "campaign-1")
    first = LogEntry(
        log.request_id("b1", log.next_sequence("b1")),
        "b1",
        1,
        {"kind": "test", "z": [1, {"b": None}]},
        4,
        10.5,
        recipe_digest="sha256:abc",
    )
    second = LogEntry(log.request_id("b/2", log.next_sequence("b/2")), "b/2", 1, {}, 0, 11.0)
    log.accept(first)
    log.accept(second)
    log.record_outcome(first.request_id, {"result": {"validity": "succeeded", "rounds": []}})
    log.settle(first.request_id)
    log.record_outcome(second.request_id, {"withdrawal": "cancelled by the submitter"})
    log.abort(second.request_id)
    return log


def test_the_submit_log_is_written_as_these_lines(tmp_path: Path) -> None:
    path = tmp_path / "toolbox" / "submissions.jsonl"
    _logged(path)

    assert path.read_text(encoding="utf-8") == SUBMIT_LOG


def test_a_submit_log_reads_back_as_the_entries_that_were_logged_and_the_numbers_that_were_used(tmp_path: Path) -> None:
    path = tmp_path / "submissions.jsonl"
    log = _logged(path)

    reread = SubmissionLog(path, "campaign-1")

    assert reread.entries() == log.entries()
    assert [(e.waiting, e.unwritten, e.settled, e.aborted) for e in reread.entries()] == [
        (False, False, True, False),
        (False, False, False, True),
    ]
    assert (reread.next_sequence("b1"), reread.next_sequence("b/2"), reread.next_sequence("new")) == (2, 2, 1)


def test_request_ids_are_the_uuid5_of_the_campaign_and_the_branch_s_number(tmp_path: Path) -> None:
    named = SubmissionLog(tmp_path / "a.jsonl", "campaign-1")
    by_uuid = SubmissionLog(tmp_path / "b.jsonl", "6ba7b810-9dad-11d1-80b4-00c04fd430c8")

    assert (named.request_id("b1", 1), named.request_id("b/2", 1)) == (FIRST_ID, SECOND_ID)
    assert named.request_id("b1", 2) == "a93b2db7-fd55-5f47-b846-fe712ef3d974"
    assert by_uuid.request_id("b1", 1) == "2f15640c-60fb-52d2-b868-61467ea4c420"


def test_a_line_of_the_submit_log_for_a_request_it_never_accepted_is_named_with_its_place(tmp_path: Path) -> None:
    path = tmp_path / "submissions.jsonl"
    path.write_text('{"type": "settled", "request_id": "never-accepted"}\n', encoding="utf-8")

    with pytest.raises(ValueError) as refused:
        SubmissionLog(path, "campaign-1")
    assert str(refused.value) == f"{path}:1: settled entry for the unlogged request never-accepted"


def test_a_line_an_earlier_crash_ran_on_into_is_skipped_and_the_rest_reads_back(tmp_path: Path) -> None:
    path = tmp_path / "submissions.jsonl"
    log = _logged(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "accepted", "request_id": "{"type": "settled", "request_id": "x"}\n')

    assert SubmissionLog(path, "campaign-1").entries() == log.entries()


def _record(directory: Path) -> str:
    return (directory / BASELINE_ENVIRONMENT_FILE).read_text(encoding="utf-8")


def test_the_record_of_what_the_baseline_is_measured_on_is_this_file(tmp_path: Path) -> None:
    freeze_base(tmp_path, base_launch())
    digest = base_launch().digest()
    here = MeasuredOn(tmp_path, "node-a", IMAGE, 8)

    assert here.record() is True and here.record() is False
    assert _record(tmp_path) == (
        f'{{\n  "base_launch_digest": "{digest}",\n  "cards": 8,\n  "image_digest": "{IMAGE}",\n  "node": "node-a"\n}}\n'
    )
    here.withdraw()
    assert _record(tmp_path) == (
        f'{{\n  "base_launch_digest": "{digest}",\n  "cards": 8,\n  "image_digest": "{IMAGE}",\n  "node": null\n}}\n'
    )
    MeasuredOn(tmp_path, "node-b", IMAGE, 4).replace()
    assert _record(tmp_path) == (
        f'{{\n  "base_launch_digest": "{digest}",\n  "cards": 4,\n  "image_digest": "{IMAGE}",\n  "node": "node-b"\n}}\n'
    )


def test_a_session_that_froze_no_base_records_an_empty_base_launch_digest(tmp_path: Path) -> None:
    MeasuredOn(tmp_path, "node-a", IMAGE, 1).record()

    assert _record(tmp_path) == (
        f'{{\n  "base_launch_digest": "",\n  "cards": 1,\n  "image_digest": "{IMAGE}",\n  "node": "node-a"\n}}\n'
    )


def _left(directory: Path) -> Path:
    """A baseline test's landed directory whose script left an image, a file beside it and a directory of frames, with
    the modes a tar keeps set by hand so the archive does not follow this host's umask."""
    folder = directory / QUALITY_REFERENCE_FILE.parent
    (folder / "frames").mkdir(parents=True)
    files = {
        QUALITY_REFERENCE_FILE.name: b"\x89PNG image",
        f"{QUALITY_REFERENCE_FILE.name}.npz": b"frames",
        "frames/0.npy": b"zero",
    }
    for name, data in files.items():
        (folder / name).write_bytes(data)
        (folder / name).chmod(0o644)
    (folder / "frames").chmod(0o755)
    return directory


def test_a_quality_reference_is_recorded_as_this_file_and_a_directory_of_references_packs_to_these_bytes(
    tmp_path: Path,
) -> None:
    blobs = LocalBlobStore(tmp_path / "blobs")
    landed = _left(tmp_path / "landed")

    image = QualityReference(tmp_path / "image" / QUALITY_REFERENCE_RECORD).establish([landed], blobs)
    folder = QualityFolder(tmp_path / "folder" / QUALITY_REFERENCE_RECORD).establish([landed], blobs)

    assert image == AttachmentRef(QUALITY_REFERENCE_ID, "file", IMAGE_SHA256)
    assert (tmp_path / "image" / QUALITY_REFERENCE_RECORD).read_text(encoding="utf-8") == (
        f'{{\n  "sha256": "{IMAGE_SHA256}"\n}}'
    )
    assert folder == AttachmentRef(QUALITY_REFERENCE_ID, "dir", FOLDER_SHA256)
    assert (tmp_path / "folder" / QUALITY_REFERENCE_RECORD).read_text(encoding="utf-8") == (
        f'{{\n  "sha256": "{FOLDER_SHA256}"\n}}'
    )


async def _call_of(tmp_path: Path, job: TestJob) -> TestCall:
    backend = _Stub(_outcome(1, "unclear", "no_known_signature"))
    executor = HostedExecutor(backend, tmp_path / "session", timeout_sec=1800, boot_budget_sec=900)  # type: ignore[arg-type]
    await executor.run(job)
    (call,) = backend.calls
    return call


async def test_one_attempt_of_a_test_is_run_with_this_call(tmp_path: Path) -> None:
    point = point_yaml(tmp_path)
    request = req(priority=3, avoid_nodes=("n9",), accuracy=True).accepted("b1-000001")
    accepted = AcceptedMeasurement(None, (point,))  # type: ignore[arg-type]

    call = await _call_of(tmp_path, TestJob(request, 2, ("n1", "n9"), 3, accepted))

    facts = call.session_facts
    assert call == TestCall(
        points=(point,),
        output_dir=tmp_path / "session" / "tests" / "b1-000001" / "attempt-1",
        timeout_sec=1800,
        cwd=str(tmp_path / "session"),
        task_id="b1-000001",
        kind="test",
        prep="grid",
        rounds=RoundPlan(),
        accuracy=True,
        meta=TestMeta("explore", 3, "b1", "c0", None),
        silence_timeout_sec=600.0,
        environment=None,
        avoid_nodes=("n1", "n9"),
        session_facts=facts,
        attachments=(),
        checkpoint=None,
        boot_budget_sec=900,
    )


async def test_a_sweep_a_profile_and_a_repro_are_called_as_these_kinds(tmp_path: Path) -> None:
    point, other = point_yaml(tmp_path, "a.yaml"), point_yaml(tmp_path, "b.yaml")
    case = AttachmentRef("case", "file", "a" * 64)
    sweep = req(purpose=Purpose.FINAL, kind=TestKind.SWEEP, concurrency=(4, 8)).accepted("s-1")
    profile = req(purpose=Purpose.PROFILE, kind=TestKind.PROFILE, change=RecipeDelta()).accepted("p-1")
    repro = req(purpose=Purpose.REPRO, kind=TestKind.REPRO, attachments=(case,)).accepted("r-1")
    carried = req(attachments=(case,)).accepted("t-1")

    async def called(request, *points: Path) -> tuple[object, ...]:  # type: ignore[no-untyped-def]
        call = await _call_of(tmp_path, TestJob(request, 1, (), 2, AcceptedMeasurement(None, points)))  # type: ignore[arg-type]
        return call.kind, call.prep, call.rounds, call.attachments, call.meta.purpose

    assert await called(sweep, point, other) == ("test", "conc_sweep", RoundPlan(), (), "final")
    assert await called(sweep, point) == ("test", "conc_sweep", RoundPlan(), (), "final")
    assert await called(carried, point, other) == ("test", "conc_sweep", RoundPlan(), (), "explore")
    assert await called(profile, point) == ("profile", "grid", RoundPlan(warmup_rounds=0), (), "profile")
    assert await called(repro, point) == ("repro", "grid", RoundPlan(warmup_rounds=0), (case,), "repro")


class _TimingOut(_Stub):
    def run_test(self, call: TestCall):  # type: ignore[no-untyped-def]
        raise subprocess.TimeoutExpired("test", 1)


async def test_an_attempt_that_ran_out_of_its_time_is_this_result(tmp_path: Path) -> None:
    executor = HostedExecutor(_TimingOut(_outcome()), tmp_path / "session")  # type: ignore[arg-type]
    job = TestJob(req().accepted("b1-000001"), 1, (), 2, AcceptedMeasurement(None, (point_yaml(tmp_path),)))  # type: ignore[arg-type]

    result = await executor.run(job)

    assert result == TestResult(
        request_id="b1-000001",
        validity=Validity.CANDIDATE_FAILED,
        failure_class=FailureClass.UNCLEAR,
        failure_reason="timeout",
        sandbox=SandboxFacts(sandbox_id="hosted-b1-000001", backend="hosted"),
        started_at=result.started_at,
        finished_at=result.finished_at,
    )
    assert result.started_at is not None and result.finished_at is not None


def test_a_session_that_has_its_record_keeps_it_without_reading_the_frozen_base_again(tmp_path: Path) -> None:
    freeze_base(tmp_path, base_launch())
    here = MeasuredOn(tmp_path, "node-a", IMAGE, 8)
    assert here.record() is True
    kept = _record(tmp_path)
    (tmp_path / "base_launch.json").write_text("{}", encoding="utf-8")

    assert MeasuredOn(tmp_path, "node-b", IMAGE, 4).record() is False
    assert _record(tmp_path) == kept
