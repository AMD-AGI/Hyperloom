# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The hosted executor over the hosted backend, the local sandbox provider and the fake runner, in the real toolbox."""

from __future__ import annotations

import asyncio
import contextlib
import json
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from hyperloom.common.agentx_early_stop import EarlyStopMode
from hyperloom.contracts.measurement import (
    AgentxCheckpointRuling,
    FailureClass,
    Purpose,
    SandboxFacts,
    TestKind,
    TestResult,
    Validity,
)
from hyperloom.launch.server_pins import ServerPins, write_server_pins
from hyperloom.measure import sandboxes
from hyperloom.measure.boot_watch import boot_seconds
from hyperloom.measure.checkpoint import CheckpointPlan, read_ruling
from hyperloom.measure.failures import RESULT_DOWNLOAD_INCOMPLETE, RUNNER_LOST
from hyperloom.measure.hosted import HostedMeasurementBackend
from hyperloom.measure.hosted_log import STATE_FINISHED, STATE_SENT, STATE_SUBMITTED
from hyperloom.measure.hosted_logs import PREFIX as SAVED_LOG_PREFIX
from hyperloom.measure.points import AcceptedMeasurement
from hyperloom.measure.socket import TestCall, TestOutcome
from hyperloom.measure.tests.bundle_factory import STAGING, base_launch
from hyperloom.measure.tests.fake_runner import REPORT_PATH
from hyperloom.measure.tests.hosted_fixtures import Rig, point_yaml, rigs
from hyperloom.sandbox.socket import IDEMPOTENCY_KEY, CreateOptions, SandboxGone, SandboxQuotaExceeded
from hyperloom.contracts.blackboard.records import TestRecord
from hyperloom.contracts.toolbox import WorkloadKind
from hyperloom.rulegate.rules import stopped_at_checkpoint
from hyperloom.specialist.judging import _awaits_judgement
from hyperloom.toolbox.attempts import MeasurementRefused, TestJob
from hyperloom.toolbox.hosted_executor import (
    DEFAULT_TEST_TIMEOUT_SEC,
    TEST_SILENCE_TIMEOUT_SEC,
    HostedExecutor,
    _both_ends,
)
from hyperloom.toolbox.queue import QueuePolicy
from hyperloom.toolbox.tests.helpers import FakePlanner, Rig as ToolboxRig, build, req, settled_result

POLICY = QueuePolicy(per_branch_k=1, global_concurrency=1)
OK, NODE_FAULT, UNKNOWN, CANDIDATE = "ok", "node_fault", "fail_unknown", "fail_test"


class PointPlanner(FakePlanner):
    """Plans every request to one point file, held to ``checkpoint`` when one is given."""

    def __init__(self, point: Path, environment: object = None, checkpoint: CheckpointPlan | None = None) -> None:
        super().__init__()
        self.point, self.environment, self.checkpoint = point, environment, checkpoint

    def plan(self, request, parent) -> AcceptedMeasurement:  # type: ignore[no-untyped-def]
        super().plan(request, parent)
        return AcceptedMeasurement(self.environment, (self.point,), checkpoint=self.checkpoint)  # type: ignore[arg-type]


@dataclass
class ScriptedBackend:
    """The real backend; before each attempt the point is rewritten to the next mode of the script."""

    inner: object
    point: Path
    modes: list[str]
    calls: int = 0
    seen: list[TestOutcome] = field(default_factory=list)
    stamps: dict[str, str] = field(default_factory=dict)  # files the sandbox's rounds leave in the landed output
    fake: dict[str, str] = field(default_factory=dict)  # further keys of the point that steer the fake runner

    name = "hosted"

    @property
    def journal(self):  # type: ignore[no-untyped-def]
        return self.inner.journal  # type: ignore[attr-defined]

    def run_test(self, call):  # type: ignore[no-untyped-def]
        mode = self.modes[min(self.calls, len(self.modes) - 1)]
        self.calls += 1
        point_yaml(self.point.parent, self.point.name, fake_mode=mode, **self.fake)
        outcome = self.inner.run_test(call)  # type: ignore[attr-defined]
        for name, text in self.stamps.items():
            (call.output_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (call.output_dir / name).write_text(text, encoding="utf-8")
        self.seen.append(outcome)
        return outcome


@pytest.fixture
def rig(tmp_path: Path):
    yield from rigs(tmp_path)


def _toolbox(
    tmp_path: Path, r: Rig, *modes: str, policy: QueuePolicy = POLICY, backend: object | None = None
) -> tuple[ToolboxRig, ScriptedBackend]:
    point = point_yaml(tmp_path, "planned.yaml")
    scripted = ScriptedBackend(r.backend if backend is None else backend, point, list(modes))
    executor = HostedExecutor(scripted, tmp_path / "session")  # type: ignore[arg-type]
    return build(
        tmp_path, executor=executor, planner=PointPlanner(point), policy=policy, workload_kind=WorkloadKind.AGENTX
    ), scripted  # type: ignore[arg-type]


async def _run(tb: ToolboxRig) -> tuple[str, TestResult]:
    await tb.toolbox.start()
    request_id = await tb.toolbox.submit_test(req())
    await asyncio.wait_for(tb.toolbox.drain(), 60)
    entry = tb.toolbox._log.get(request_id)
    assert entry is not None and entry.outcome is not None
    outcome = entry.outcome
    return request_id, TestResult.from_document(outcome["result"])


async def stored_and_logged(
    tmp_path: Path, scripted: ScriptedBackend, planner: PointPlanner
) -> tuple[TestResult, TestResult]:
    """One AgentX test of ``scripted`` that ``planner`` plans: the result the blackboard stored and the one the
    toolbox logged."""
    executor = HostedExecutor(scripted, tmp_path / "session")  # type: ignore[arg-type]
    tb = build(tmp_path, executor=executor, planner=planner, policy=POLICY, workload_kind=WorkloadKind.AGENTX)
    request_id, logged = await _run(tb)
    record = await tb.blackboard.record(request_id)
    assert record.result is not None
    return record.result, logged


def _journal_attempts(r: Rig, request_id: str) -> dict[int, str]:
    """attempt number -> sandbox id, from the journal."""
    return {rec.attempt: str(rec.sandbox_id) for rec in r.backend.journal.records() if rec.request_id == request_id}


async def test_a_verified_measurement_is_a_succeeded_result_with_its_audit_data(tmp_path: Path, rig) -> None:
    r = rig()
    tb, scripted = _toolbox(tmp_path, r, OK)
    request_id, result = await _run(tb)
    record = r.backend.journal.latest(request_id)
    assert result.validity is Validity.SUCCEEDED and result.failure_class is None
    assert record is not None and record.extra["verified"] is True
    assert result.manifest_sha256 == record.extra["manifest_sha256"]
    assert result.signing_key_fingerprint == record.extra["signing_key_fingerprint"]
    assert result.spec_fingerprint, "the fingerprint is read from the archived manifest"
    assert Path(str(record.extra["archive"])).is_dir()
    assert result.output_dir == f"tests/{request_id}/attempt-1" and (tmp_path / "session" / result.output_dir).is_dir()
    assert result.sandbox is not None and result.sandbox.node_name == "node-a" and result.sandbox.backend == "hosted"
    assert result.sandbox.sandbox_id == record.sandbox_id and result.sandbox.gpu_count == 1
    (measured,) = result.rounds
    assert measured.phase == "measure" and measured.metrics["output_throughput"] == 5000.0
    assert len(result.attempts) == 1 and scripted.calls == 1
    blackboard_record = await tb.blackboard.record(request_id)
    assert blackboard_record.result is not None and blackboard_record.result.manifest_sha256 == result.manifest_sha256


#: Ready stamps of a graded test: its warmup round booted the server, its measured round found it ready.
SAMPLE_STAMPS = {
    "variant_00_warmup/server_ready_at": "1700000000.000 80.500\n",
    "variant_00_test/server_ready_at": "1700000100.000 0.000\n",
}


@pytest.mark.parametrize("mode", [OK, CANDIDATE])
async def test_a_result_carries_the_boot_its_rounds_stamped_whether_or_not_the_test_succeeded(
    tmp_path: Path, rig, mode: str
) -> None:
    r = rig()
    tb, scripted = _toolbox(tmp_path, r, mode)
    scripted.stamps = SAMPLE_STAMPS
    _, result = await _run(tb)
    assert result.cold_start_seconds == 80.5
    assert (await tb.toolbox.queue_state()).cold_start_seconds == 80.5


async def test_an_attempt_saved_without_a_result_reports_no_cold_start(tmp_path: Path, rig) -> None:
    r = rig()
    tb, scripted = _toolbox(tmp_path, r, NODE_FAULT)
    scripted.fake = {"fake_round_ready": "80.5"}
    tb.toolbox.record_cold_start(75.0)
    _, result = await _run(tb)
    assert boot_seconds(tmp_path / "session" / result.output_dir) == 80.5, "the host saved the round's ready stamp"
    assert result.validity is not Validity.SUCCEEDED and not result.manifest_sha256
    assert result.cold_start_seconds is None
    assert (await tb.toolbox.queue_state()).cold_start_seconds == 75.0


async def test_an_attempt_saved_without_a_result_carries_no_ruling_the_checkpoint_left_in_its_files(
    tmp_path: Path, rig
) -> None:
    """A round the checkpoint stopped, whose test then ended on a node fault before a bundle landed: the host saves
    the ruling with the round's other files, and the failed attempt still claims none, so the rule gate judges nothing."""
    r = rig()
    point = point_yaml(tmp_path, "planned.yaml")
    ruling = AgentxCheckpointRuling(1800.0, 50.0, 45.0, -10.0, 2.0, trails=True, stopped=True)
    scripted = ScriptedBackend(
        r.backend, point, [NODE_FAULT], fake={"fake_round_ruling": json.dumps(ruling.to_document())}
    )
    planner = PointPlanner(point, checkpoint=CheckpointPlan(50.0, EarlyStopMode.ENFORCE))
    executor = HostedExecutor(scripted, tmp_path / "session")  # type: ignore[arg-type]
    tb = build(tmp_path, executor=executor, planner=planner, policy=POLICY, workload_kind=WorkloadKind.AGENTX)

    request_id, result = await _run(tb)

    attempt = tmp_path / "session" / "tests" / request_id / "attempt-1"
    assert read_ruling(attempt) == ruling, "the host saved the round's ruling where a landed bundle's would be"
    assert result.validity is Validity.MEASUREMENT_FAILED and not result.manifest_sha256
    assert result.agentx_checkpoint is None
    record = TestRecord(request=req(), result=result)
    assert not stopped_at_checkpoint(record) and not _awaits_judgement(record)


async def test_a_result_with_no_stamp_has_no_cold_start_and_the_queue_keeps_its_last_one(tmp_path: Path, rig) -> None:
    r = rig()
    tb, scripted = _toolbox(tmp_path, r, OK)
    tb.toolbox.record_cold_start(75.0)
    _, result = await _run(tb)
    assert result.cold_start_seconds is None
    assert (await tb.toolbox.queue_state()).cold_start_seconds == 75.0


class _Overlay:
    """A compiled environment as the sheet reads it: one root with one upserted file."""

    attachments = ()

    def to_document(self) -> dict[str, object]:
        return {
            "roots": [
                {
                    "id": "yaml",
                    "kind": "package",
                    "import_name": "yaml",
                    "dist": {"name": "PyYAML", "version": "0"},
                    "entries": [],
                }
            ],
            "runtime": None,
            "blob_root": "/blobs",
        }


async def test_the_compiled_environment_reaches_the_instruction_sheet(tmp_path: Path, rig) -> None:
    r = rig()
    point = point_yaml(tmp_path, "planned.yaml")
    executor = HostedExecutor(r.backend, tmp_path / "session")
    tb = build(
        tmp_path,
        executor=executor,
        planner=PointPlanner(point, _Overlay()),
        policy=POLICY,
        workload_kind=WorkloadKind.AGENTX,
    )
    request_id, result = await _run(tb)
    assert result.validity is Validity.SUCCEEDED
    sheet = json.loads(r.backend.journal.load_spec(request_id, 1))
    assert [root["id"] for root in sheet["environment"]["roots"]] == ["yaml"]
    assert sheet["procedure"]["silence_timeout_sec"] == TEST_SILENCE_TIMEOUT_SEC


async def test_an_infrastructure_failure_retries_in_a_new_sandbox(tmp_path: Path, rig) -> None:
    r = rig()
    tb, scripted = _toolbox(tmp_path, r, NODE_FAULT, OK)
    request_id, result = await _run(tb)
    assert result.validity is Validity.SUCCEEDED and scripted.calls == 2
    first, second = result.attempts
    assert first.failure_class is FailureClass.INFRA and second.failure_class is None
    sandboxes = _journal_attempts(r, request_id)
    assert sorted(sandboxes) == [1, 2] and len(set(sandboxes.values())) == 2, "a retry never reuses a sandbox"
    assert first.sandbox is not None and second.sandbox is not None
    assert first.sandbox.sandbox_id != second.sandbox.sandbox_id
    assert second.sandbox.same_node, "one node: the node to avoid carried the retry and says so"
    assert result.output_dir == f"tests/{request_id}/attempt-2"


def _report_copied_short_from_the_first_sandbox(r: Rig) -> list[str]:
    """Make the first sandbox ``r`` creates copy its result's report out three bytes short, every time it is copied, as
    a copy that ends early without an error does; the ids of the sandboxes created, in order."""
    created: list[str] = []
    real_create = r.provider.create

    def create(*args: Any, **kwargs: Any) -> Any:
        sandbox = real_create(*args, **kwargs)
        created.append(sandbox.sandbox_id)
        if len(created) > 1:
            return sandbox
        original = sandbox.copy_out

        def copy_out(path: str, dest: Path) -> int:
            received = original(path, dest)
            if path.endswith(REPORT_PATH) and not any(part.startswith(SAVED_LOG_PREFIX) for part in dest.parts):
                received -= 3
                dest.write_bytes(dest.read_bytes()[:received])
            return received

        sandbox.copy_out = copy_out
        return sandbox

    r.provider.create = create  # type: ignore[method-assign]
    return created


async def test_a_result_file_copied_out_at_another_size_than_listed_is_retried_in_a_new_sandbox_never_refused(
    tmp_path: Path, rig
) -> None:
    """The download failed, not the result: the attempt is an infrastructure failure, and the candidate is measured
    again instead of being refused for a size the signed manifest does not list."""
    r = rig()
    created = _report_copied_short_from_the_first_sandbox(r)
    tb, scripted = _toolbox(tmp_path, r, OK)
    request_id, result = await _run(tb)
    assert result.validity is Validity.SUCCEEDED and scripted.calls == 2
    first, second = result.attempts
    assert first.failure_class is FailureClass.INFRA and second.failure_class is None
    assert (first.failure_reason or "").startswith(f"{RESULT_DOWNLOAD_INCOMPLETE}: {REPORT_PATH}: ")
    assert "bytes received, the manifest lists" in (first.failure_reason or "")
    assert _journal_attempts(r, request_id) == {1: created[0], 2: created[1]}, "the retry ran in a new sandbox"
    ended = {rec.attempt: rec for rec in r.backend.journal.records() if rec.state == STATE_FINISHED}
    assert ended[1].extra["verdict"] == RESULT_DOWNLOAD_INCOMPLETE and "verified" not in ended[1].extra
    assert "reject" not in ended[1].extra, "verification never ran on the incomplete download"
    assert result.output_dir == f"tests/{request_id}/attempt-2" and result.manifest_sha256


class _RefusingProvider:
    """The local provider behind a service that refuses its first creates the way Agent Sandbox does, then serves."""

    name = "refusing"

    def __init__(self, inner: object, *refusals: Exception) -> None:
        self._inner = inner
        self.refusals = list(refusals)
        self.keys: list[str] = []

    def create(self, template, *, role, timeout_sec, metadata, options=CreateOptions()):  # type: ignore[no-untyped-def]
        self.keys.append(metadata[IDEMPOTENCY_KEY])
        if self.refusals:
            raise self.refusals.pop(0)
        return self._inner.create(  # type: ignore[attr-defined]
            template, role=role, timeout_sec=timeout_sec, metadata=metadata, options=options
        )

    def connect(self, sandbox_id, *, role):  # type: ignore[no-untyped-def]
        return self._inner.connect(sandbox_id, role=role)  # type: ignore[attr-defined]

    def find(self, metadata, *, role):  # type: ignore[no-untyped-def]
        return self._inner.find(metadata, role=role)  # type: ignore[attr-defined]


@contextlib.contextmanager
def _behind(r: Rig, *refusals: Exception):  # type: ignore[no-untyped-def]
    """A backend over the rig's provider whose service refuses the first creates with ``refusals``."""
    refusing = _RefusingProvider(r.provider, *refusals)
    backend = HostedMeasurementBackend(refusing, r.config)
    backend.start()
    try:
        yield refusing, backend
    finally:
        backend.close()


async def test_a_full_quota_is_waited_out_and_is_neither_an_infra_retry_nor_a_node_failure(
    tmp_path: Path, rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sandboxes, "_QUOTA_RETRY_SEC", 0.05)
    r = rig()
    with _behind(r, *[SandboxQuotaExceeded("grant_quota_exceeded")] * 3) as (refusing, backend):
        tb, scripted = _toolbox(tmp_path, r, OK, backend=backend)
        _, result = await _run(tb)
    assert len(refusing.keys) == 4 and len(set(refusing.keys)) == 1, "the same create, asked again after each refusal"
    assert result.validity is Validity.SUCCEEDED and result.failure_class is None
    assert scripted.calls == 1 and len(result.attempts) == 1, "no infrastructure retry was spent on the quota"


async def test_a_spent_idempotency_key_is_replaced_and_the_test_is_not_failed(tmp_path: Path, rig) -> None:
    r = rig()
    with _behind(r, SandboxGone("idempotency_key_spent")) as (refusing, backend):
        tb, scripted = _toolbox(tmp_path, r, OK, backend=backend)
        request_id, result = await _run(tb)
    first, second = refusing.keys
    assert second == f"{first}:r1", "the create was repeated with the attempt's next key"
    assert result.validity is Validity.SUCCEEDED and scripted.calls == 1 and len(result.attempts) == 1
    assert _journal_attempts(r, request_id) == {1: result.sandbox.sandbox_id}


async def test_infrastructure_failures_end_as_measurement_failed_after_the_retries(tmp_path: Path, rig) -> None:
    r = rig()
    tb, scripted = _toolbox(tmp_path, r, NODE_FAULT)
    request_id, result = await _run(tb)
    assert result.validity is Validity.MEASUREMENT_FAILED and result.failure_class is FailureClass.INFRA
    assert scripted.calls == 4 and len(result.attempts) == 4 and "node_fault" in (result.failure_reason or "")
    assert len(set(_journal_attempts(r, request_id).values())) == 4
    blackboard_record = await tb.blackboard.record(request_id)
    assert blackboard_record.withdrawn_at is None and blackboard_record.result == result


async def test_an_unclear_failure_is_rerun_once_and_the_rerun_decides(tmp_path: Path, rig) -> None:
    r = rig()
    tb, scripted = _toolbox(tmp_path, r, UNKNOWN, OK)
    request_id, result = await _run(tb)
    assert result.validity is Validity.SUCCEEDED and scripted.calls == 2
    assert result.attempts[0].failure_class is FailureClass.INFRA
    assert "did not reproduce" in (result.attempts[0].failure_reason or "")
    assert scripted.seen[0].failure_class is FailureClass.UNCLEAR, "the executor was given the unclear class"
    assert len(set(_journal_attempts(r, request_id).values())) == 2


async def test_an_unclear_failure_that_repeats_is_a_candidate_failure(tmp_path: Path, rig) -> None:
    r = rig()
    tb, scripted = _toolbox(tmp_path, r, UNKNOWN)
    _, result = await _run(tb)
    assert result.validity is Validity.CANDIDATE_FAILED and result.failure_class is FailureClass.UNCLEAR
    assert scripted.calls == 2 and result.failure_reason == "no_known_signature"
    assert result.manifest_sha256, "the failed bundle was verified too"


async def test_a_candidate_failure_is_final_at_once_and_keeps_its_signature_name(tmp_path: Path, rig) -> None:
    r = rig()
    tb, scripted = _toolbox(tmp_path, r, CANDIDATE, OK)
    _, result = await _run(tb)
    assert result.validity is Validity.CANDIDATE_FAILED and result.failure_class is FailureClass.CANDIDATE
    assert scripted.calls == 1 and result.failure_reason == "import_error"
    assert result.rounds == ()


@pytest.mark.parametrize(
    ("mode", "reason"), [("spec_rejected", "spec_rejected"), ("tamper", "result_rejected")], ids=["spec", "result"]
)
async def test_a_rejected_sheet_or_result_is_a_measurement_failure_without_a_retry(
    tmp_path: Path, rig, mode: str, reason: str
) -> None:
    r = rig()
    tb, scripted = _toolbox(tmp_path, r, mode, OK)
    request_id, result = await _run(tb)
    assert result.validity is Validity.MEASUREMENT_FAILED and scripted.calls == 1
    assert f"measurement refused: {reason}" in (result.failure_reason or "")
    assert result.manifest_sha256 is None
    assert list(_journal_attempts(r, request_id)) == [1]


async def test_a_timeout_is_an_unclear_failure_of_the_attempt(tmp_path: Path, rig) -> None:
    class Timing(ScriptedBackend):
        def run_test(self, call):  # type: ignore[no-untyped-def]
            self.calls += 1
            if self.calls == 1:
                self.inner.run_test(call)  # type: ignore[attr-defined]
                raise subprocess.TimeoutExpired("test", 1)
            return super().run_test(call)

    r = rig()
    point = point_yaml(tmp_path, "planned.yaml")
    backend = Timing(r.backend, point, [OK])
    executor = HostedExecutor(backend, tmp_path / "session")  # type: ignore[arg-type]
    tb = build(
        tmp_path, executor=executor, planner=PointPlanner(point), policy=POLICY, workload_kind=WorkloadKind.AGENTX
    )
    _, result = await _run(tb)
    assert result.validity is Validity.SUCCEEDED, "the rerun succeeded"
    assert result.attempts[0].failure_class is FailureClass.INFRA, "an unclear failure that did not reproduce"
    assert result.attempts[0].failure_reason.endswith(": timeout")  # type: ignore[union-attr]
    assert len(result.attempts) == 2


class _Crash(BaseException):
    """What a killed application process looks like to the code under test: it unwinds without cleaning up."""


async def _left_by_a_killed_toolbox(tmp_path: Path, killed: Rig, point: Path, step: str) -> str:
    """Submit a test to a toolbox over ``killed`` whose process is killed in the backend's ``step``: the id of the test
    it leaves, unfinished in the submit log, its attempt's end not journalled and its sandbox still running."""
    killed.backend._pool.release = lambda runner: None  # type: ignore[method-assign]

    def die(*args: object) -> None:
        raise _Crash

    setattr(killed.backend, step, die)
    executor = HostedExecutor(killed.backend, tmp_path / "session")
    first = build(
        tmp_path, executor=executor, planner=PointPlanner(point), policy=POLICY, workload_kind=WorkloadKind.AGENTX
    )
    await first.toolbox.start()
    request_id = await first.toolbox.submit_test(req())
    await asyncio.wait_for(first.toolbox.drain(), 30)
    entry = first.toolbox._log.get(request_id)
    assert entry is not None and entry.outcome is None, "the kill left the test unfinished in the submit log"
    await first.toolbox.close()
    return request_id


def _states(r: Rig, request_id: str) -> dict[int, list[str]]:
    """attempt number -> the states journalled for it, in order."""
    states: dict[int, list[str]] = {}
    for rec in r.backend.journal.records():
        if rec.request_id == request_id:
            states.setdefault(rec.attempt, []).append(rec.state)
    return states


@pytest.mark.parametrize("step", ["_wait", "_decided"], ids=["while-measuring", "after-landing"])
async def test_a_toolbox_started_by_a_new_process_measures_the_test_a_killed_one_left_again(
    tmp_path: Path, rig, step: str
) -> None:
    """The new process has a provider of its own, which knows none of the sandboxes the killed one made: the test is
    measured from the start as the next attempt, which lands in a directory of its own, whatever the killed attempt
    had landed in its directory, and the attempt that was left is closed in the journal."""
    killed = rig()
    point = point_yaml(tmp_path, "planned.yaml")
    request_id = await _left_by_a_killed_toolbox(tmp_path, killed, point, step)
    left = killed.backend.journal.latest(request_id)
    assert left is not None and left.state == STATE_SENT
    left_dir = tmp_path / "session" / "tests" / request_id / "attempt-1"
    landed = {path.name: path.read_bytes() for path in left_dir.glob("*") if path.is_file()}
    assert bool(landed) == (step == "_decided"), "only an attempt killed after its landing left files"
    taken_up = rig()
    executor = HostedExecutor(taken_up.backend, tmp_path / "session")
    second = build(
        tmp_path, executor=executor, planner=PointPlanner(point), policy=POLICY, workload_kind=WorkloadKind.AGENTX
    )
    await second.toolbox.start()
    result = await settled_result(second.toolbox, request_id)
    assert result.validity is Validity.SUCCEEDED and result.sandbox is not None and len(result.attempts) == 1
    assert _journal_attempts(taken_up, request_id) == {1: str(left.sandbox_id), 2: result.sandbox.sandbox_id}
    assert _states(taken_up, request_id) == {
        1: [STATE_SUBMITTED, STATE_SENT, STATE_FINISHED],
        2: [STATE_SUBMITTED, STATE_SENT, STATE_FINISHED],
    }
    assert result.output_dir == f"tests/{request_id}/attempt-2"
    assert {name: (left_dir / name).read_bytes() for name in landed} == landed, "what was left is as it was left"


async def test_a_session_taken_up_again_withdraws_the_test_a_killed_one_left_and_no_sandbox_is_made_for_it(
    tmp_path: Path, rig
) -> None:
    """A session taken up again starts its toolbox, which takes the earlier run's unfinished tests up from the submit
    log, and withdraws them at once. The one test left here is withdrawn before its task runs: it ends withdrawn, no
    sandbox is made for it and it holds no card of the new process."""
    killed = rig(gpus=1)
    point = point_yaml(tmp_path, "planned.yaml", fake_mode="hang")
    request_id = await _left_by_a_killed_toolbox(tmp_path, killed, point, "_wait")
    taken_up = rig(gpus=1)
    made: list[str] = []
    real_create = taken_up.provider.create
    taken_up.provider.create = lambda *a, **k: made.append("sandbox") or real_create(*a, **k)  # type: ignore[method-assign]
    executor = HostedExecutor(taken_up.backend, tmp_path / "session")
    second = build(
        tmp_path, executor=executor, planner=PointPlanner(point), policy=POLICY, workload_kind=WorkloadKind.AGENTX
    )
    await second.toolbox.start()
    assert await second.toolbox.withdraw_all("resumed") == (request_id,)
    await asyncio.wait_for(second.toolbox.drain(), 30)
    await second.toolbox.close()
    entry = second.toolbox._log.get(request_id)
    assert entry is not None and entry.outcome == {"withdrawal": "resumed"}
    assert made == [] and taken_up.provider.pool.free_cards() == (0,)


async def test_an_attempt_whose_sandbox_ended_before_the_sheet_reached_it_is_closed_when_the_retry_starts(
    tmp_path: Path, rig
) -> None:
    r = rig()
    created: list[str] = []
    real_create = r.provider.create

    def create(*args: Any, **kwargs: Any) -> Any:
        sandbox = real_create(*args, **kwargs)
        created.append(sandbox.sandbox_id)
        if len(created) == 1:

            def ended(path: str, data: bytes) -> None:
                raise SandboxGone("the sandbox ended")

            sandbox.write_file = ended
        return sandbox

    r.provider.create = create  # type: ignore[method-assign]
    tb, scripted = _toolbox(tmp_path, r, OK)
    request_id, result = await _run(tb)
    assert result.validity is Validity.SUCCEEDED and scripted.calls == 2
    first, second = result.attempts
    assert first.failure_class is FailureClass.INFRA and (first.failure_reason or "").startswith(RUNNER_LOST)
    assert second.failure_class is None
    assert _journal_attempts(r, request_id) == {1: created[0], 2: created[1]}
    assert _states(r, request_id) == {
        1: [STATE_SUBMITTED, STATE_FINISHED],
        2: [STATE_SUBMITTED, STATE_SENT, STATE_FINISHED],
    }
    assert result.output_dir == f"tests/{request_id}/attempt-2"


# -- what the executor refuses to call a success --------------------------------------------------------------------


class _Journal:
    def __init__(self, record: object = None) -> None:
        self.record = record

    def latest(self, request_id: str) -> object:
        return self.record

    def next_attempt(self, request_id: str) -> int:
        return 1


class _Stub:
    name = "hosted"

    def __init__(self, outcome: TestOutcome, record: object = None) -> None:
        self.outcome, self.journal = outcome, _Journal(record)
        self.calls: list[TestCall] = []

    def run_test(self, call: TestCall) -> TestOutcome:
        self.calls.append(call)
        return self.outcome


def _job(point: Path) -> TestJob:
    return TestJob(
        req().accepted("b1-000001"),
        1,
        (),
        2,
        AcceptedMeasurement(None, (point,)),  # type: ignore[arg-type]
    )


def _outcome(rc: int = 0, failure: str | None = None, reason: str | None = None) -> TestOutcome:
    return TestOutcome(rc, "", "", (), SandboxFacts("sbx-1", node_name="n"), "b1-000001", failure, reason)  # type: ignore[arg-type]


async def test_a_success_the_journal_does_not_call_verified_is_refused(tmp_path: Path) -> None:
    executor = HostedExecutor(_Stub(_outcome()), tmp_path / "session")  # type: ignore[arg-type]
    with pytest.raises(MeasurementRefused, match="not recorded as a verified bundle"):
        await executor.run(_job(point_yaml(tmp_path)))


async def test_every_attempt_carries_the_ten_minute_silence_timeout_under_the_hard_one(tmp_path: Path) -> None:
    backend = _Stub(_outcome(1, FailureClass.UNCLEAR.value, "no_known_signature"))
    await HostedExecutor(backend, tmp_path / "session").run(_job(point_yaml(tmp_path)))  # type: ignore[arg-type]
    (call,) = backend.calls
    assert (call.silence_timeout_sec, call.timeout_sec) == (600.0, DEFAULT_TEST_TIMEOUT_SEC)
    assert TEST_SILENCE_TIMEOUT_SEC == 600.0


@pytest.mark.parametrize("budget", [5400, None])
async def test_every_attempt_carries_the_boot_budget_the_executor_was_given(tmp_path: Path, budget: int | None) -> None:
    backend = _Stub(_outcome(1, FailureClass.UNCLEAR.value, "no_known_signature"))
    executor = HostedExecutor(backend, tmp_path / "session", timeout_sec=7200, boot_budget_sec=budget)  # type: ignore[arg-type]
    await executor.run(_job(point_yaml(tmp_path)))
    (call,) = backend.calls
    assert (call.timeout_sec, call.boot_budget_sec) == (7200, budget)


_DATASET = {"envs": {"DATASET_PATH": "/data/prompts.jsonl"}}


@pytest.mark.parametrize(
    ("levels", "block", "timeout"),
    [
        ((4, 8, 16), _DATASET, 3 * 3600),
        ((4, 8, 16), {}, 3600),
        ((4,), _DATASET, 3600),
        ((4, 8, 16), {"agentx": {"enabled": True}, **_DATASET}, 3600),
    ],
    ids=["dataset-sweep", "random-sweep", "dataset-single-point", "agentx-levels"],
)
async def test_a_prompt_dataset_sweep_may_run_as_long_as_its_levels_need(
    tmp_path: Path, levels: tuple[int, ...], block: dict[str, Any], timeout: int
) -> None:
    """Each level of a dataset sweep boots a server of its own; levels sharing one server fit in one test's time, and
    an AgentX test keeps the time it is given."""
    points = tuple(_level_point(tmp_path, level, block) for level in levels)
    request = req(purpose=Purpose.FINAL, kind=TestKind.SWEEP, concurrency=levels).accepted("b1-000001")
    backend = _Stub(_outcome(1, FailureClass.UNCLEAR.value, "no_known_signature"))
    executor = HostedExecutor(backend, tmp_path / "session", timeout_sec=3600)  # type: ignore[arg-type]

    await executor.run(TestJob(request, 1, (), 2, AcceptedMeasurement(None, points)))  # type: ignore[arg-type]

    (call,) = backend.calls
    assert call.timeout_sec == timeout


def _level_point(directory: Path, level: int, block: dict[str, Any]) -> Path:
    envs = {"CONC": level, "RUN_EVAL": "false", **block.get("envs", {})}
    path = directory / f"c{level}.yaml"
    path.write_text(yaml.safe_dump({"benchmark": {**block, "envs": envs}}))
    return path


async def test_an_infrastructure_failure_keeps_the_beginning_of_what_the_runner_said(tmp_path: Path) -> None:
    """The start step names the failing check first; a long message must not push it out of the reason."""
    said = "runner_start_failed: bootstrap.sh or manifest of the cache entry is missing " + "x" * 1900
    outcome = _outcome(1, FailureClass.INFRA.value, "runner_start_failed")
    outcome = replace(outcome, stderr=f"{said} (sandbox sbx-1 on node n)")
    result = await HostedExecutor(_Stub(outcome), tmp_path / "session").run(_job(point_yaml(tmp_path)))  # type: ignore[arg-type]
    assert result.failure_reason == f"{said} (sandbox sbx-1 on node n)"


@pytest.mark.parametrize("failure", list(FailureClass), ids=lambda f: f.value)
async def test_every_failure_class_reaches_the_result(tmp_path: Path, failure: FailureClass) -> None:
    executor = HostedExecutor(_Stub(_outcome(1, failure.value, "why")), tmp_path / "session")  # type: ignore[arg-type]
    result = await executor.run(_job(point_yaml(tmp_path)))
    assert result.failure_class is failure and result.failure_reason == "why"
    expected = Validity.MEASUREMENT_FAILED if failure is FailureClass.INFRA else Validity.CANDIDATE_FAILED
    assert result.validity is expected


async def test_a_stop_is_a_cancellation_not_a_result(tmp_path: Path) -> None:
    executor = HostedExecutor(_Stub(_outcome(-917)), tmp_path / "session")  # type: ignore[arg-type]
    with pytest.raises(asyncio.CancelledError):
        await executor.run(_job(point_yaml(tmp_path)))


async def test_an_end_with_no_class_and_no_success_is_refused_with_its_reason(tmp_path: Path) -> None:
    executor = HostedExecutor(_Stub(_outcome(-923)), tmp_path / "session")  # type: ignore[arg-type]
    with pytest.raises(MeasurementRefused, match="result_rejected"):
        await executor.run(_job(point_yaml(tmp_path)))


async def test_a_job_without_the_accepted_measurement_is_refused(tmp_path: Path) -> None:
    executor = HostedExecutor(_Stub(_outcome()), tmp_path / "session")  # type: ignore[arg-type]
    job = TestJob(req().accepted("b1-000001"), 1, (), 2, {"env": "x"})
    with pytest.raises(MeasurementRefused, match="accepted measurement"):
        await executor.run(job)


async def test_every_call_carries_the_sessions_frozen_base_and_the_staging_of_the_tool_cache(tmp_path: Path) -> None:
    backend = _Stub(_outcome(1, FailureClass.UNCLEAR.value, "no_known_signature"))
    await HostedExecutor(backend, tmp_path / "session").run(_job(point_yaml(tmp_path)))  # type: ignore[arg-type]
    (call,) = backend.calls
    assert call.session_facts is not None
    assert (call.session_facts.staging, call.session_facts.base_launch) == (STAGING, base_launch())
    assert call.session_facts.server_pins == ServerPins()


async def test_every_call_carries_the_server_pins_the_session_froze_beside_its_base(tmp_path: Path) -> None:
    pins = ServerPins(("--max-num-seqs", "128"), ("--max-model-len",))
    write_server_pins(tmp_path / "session", pins)
    backend = _Stub(_outcome(1, FailureClass.UNCLEAR.value, "no_known_signature"))

    await HostedExecutor(backend, tmp_path / "session").run(_job(point_yaml(tmp_path)))  # type: ignore[arg-type]

    (call,) = backend.calls
    assert call.session_facts is not None and call.session_facts.server_pins == pins


async def test_a_session_whose_server_pins_cannot_be_read_is_refused_before_anything_is_sent(tmp_path: Path) -> None:
    (tmp_path / "session" / "server_pins.json").write_text("{}", encoding="utf-8")
    backend = _Stub(_outcome())

    with pytest.raises(MeasurementRefused, match="server pins"):
        await HostedExecutor(backend, tmp_path / "session").run(_job(point_yaml(tmp_path)))  # type: ignore[arg-type]
    assert backend.calls == []


async def test_a_session_that_froze_no_base_is_refused_before_anything_is_sent(tmp_path: Path) -> None:
    backend = _Stub(_outcome())
    with pytest.raises(MeasurementRefused, match="froze no base launch"):
        await HostedExecutor(backend, tmp_path / "bare").run(_job(point_yaml(tmp_path)))  # type: ignore[arg-type]
    assert backend.calls == []


async def test_a_tool_cache_without_a_staging_is_refused_before_anything_is_sent(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("INFERENCE_SUITE_TOOL_CACHE", str(tmp_path / "empty-tools"))
    backend = _Stub(_outcome())
    with pytest.raises(MeasurementRefused, match="empty-tools cannot be identified"):
        await HostedExecutor(backend, tmp_path / "session").run(_job(point_yaml(tmp_path)))  # type: ignore[arg-type]
    assert backend.calls == []


async def test_the_staging_is_read_once_for_the_session_not_for_every_test(tmp_path: Path) -> None:
    backend = _Stub(_outcome(1, FailureClass.UNCLEAR.value, "no_known_signature"))
    executor = HostedExecutor(backend, tmp_path / "session")  # type: ignore[arg-type]
    await executor.run(_job(point_yaml(tmp_path)))
    (tmp_path / "inference-suite-tools" / "staging_manifest.json").unlink()

    await executor.run(_job(point_yaml(tmp_path)))

    assert [call.session_facts.staging for call in backend.calls] == [STAGING, STAGING]  # type: ignore[union-attr]


def test_a_long_refusal_keeps_what_was_refused_and_what_the_backend_added() -> None:
    said = "spec_rejected: the sheet's base launch cannot be read: " + "x" * 400 + " (the sheet is v2)"
    kept = _both_ends(said, 300)
    assert len(kept) <= 300
    assert kept.startswith("spec_rejected: the sheet's base launch") and kept.endswith("(the sheet is v2)")
    assert _both_ends("short", 300) == "short"
