# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where a hosted result is refused rather than accepted: an unreadable signed manifest, a re-attach whose saved sheet
is unusable or whose earlier landing left other bytes, and verifying an accepted result again from the journal."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.measure import signing
from hyperloom.measure.bundle import RecordedBundle, RejectReason, ResultRejected
from hyperloom.measure.hosted import HostedMeasurementBackend
from hyperloom.measure.hosted_log import STATE_FINISHED, STATE_SENT
from hyperloom.measure.manifest import encode_manifest
from hyperloom.measure.returncodes import HOSTED_INFRA_FAILURE_RC, HOSTED_SPEC_REJECTED_RC
from hyperloom.measure.spec import MeasurementSpec
from hyperloom.measure.tests.bundle_factory import DEFAULT_FILES, manifest_document, spec_document
from hyperloom.measure.tests.fake_runner import REPORT_PATH
from hyperloom.measure.tests.hosted_fixtures import Crash, Rig, make_call, make_rig, point_yaml, rigs


@pytest.fixture
def rig(tmp_path: Path):
    yield from rigs(tmp_path)


def _crashed(rig_: Rig, call, **dying) -> None:
    """Run ``call`` on a second backend that dies where ``dying`` says, leaving its sandbox up, as a killed process."""
    backend = rig_.another_backend()
    backend._pool.release = lambda runner: None  # a dead process closes nothing

    def die(*args):
        raise Crash

    for name in dying:
        setattr(backend, name, die)
    with pytest.raises(Crash):
        backend.run_test(call)


def _accepted(rig_: Rig, tmp: Path):
    """A measured and accepted test, and the two hashes a record book keeps about its bundle."""
    call = make_call(tmp, point=point_yaml(tmp, fake_throughput=4321.0))
    assert rig_.backend.run_test(call).returncode == 0
    record = rig_.backend.journal.latest("req-1")
    return record, RecordedBundle(record.extra["manifest_sha256"], record.extra["signing_key_fingerprint"])


# -- the signed file list ------------------------------------------------------------------------------------------


def _signed(document: bytes | None = None):
    key = signing.generate_private_key()
    public = signing.public_key_pem(key)
    raw = document if document is not None else encode_manifest(manifest_document(DEFAULT_FILES, public))
    return raw, signing.sign(raw, key).encode("ascii"), public


@pytest.mark.parametrize(
    ("case", "reject"),
    [
        ("a signature that is not text", RejectReason.PUBLIC_KEY_UNUSABLE),
        ("a key that cannot be read", RejectReason.PUBLIC_KEY_UNUSABLE),
        ("signed bytes that are no manifest", RejectReason.MANIFEST_INVALID),
    ],
)
def test_a_manifest_that_cannot_be_read_is_a_refused_result_not_a_read_failure_to_retry(case, reject) -> None:
    """A read failure is retried as infrastructure; these are what the runner signed, so they are refused for good."""
    raw, signature, public = _signed(b'{"not": "a manifest"}' if case.startswith("signed") else None)
    if case.startswith("a signature"):
        signature = b"\xff\xfe" + signature
    if case.startswith("a key"):
        public = "-----BEGIN PUBLIC KEY-----\nnot a key\n-----END PUBLIC KEY-----\n"
    spec = MeasurementSpec.from_document(spec_document())
    with pytest.raises(ResultRejected) as raised:
        HostedMeasurementBackend._signed_file_list(raw, signature, public, spec)
    assert raised.value.reason is reject


# -- a re-attached attempt -----------------------------------------------------------------------------------------


def test_a_restart_whose_saved_sheet_is_unusable_refuses_the_attempt_and_journals_its_end(rig, tmp_path) -> None:
    """Without the ``finished`` line the attempt stays ``sent`` and every later start re-attaches to it again."""
    r = rig()
    call = make_call(tmp_path, point=point_yaml(tmp_path, fake_mode="hang"))
    _crashed(r, call, _wait=True)
    assert r.backend.journal.latest("req-1").state == STATE_SENT
    r.backend.journal.save_spec("req-1", 1, b"{ not a sheet")
    outcome = r.another_backend().run_test(call)
    assert outcome.returncode == HOSTED_SPEC_REJECTED_RC and outcome.failure_reason == "resume_failed"
    assert "the journalled sheet is unusable" in outcome.stderr, outcome.stderr
    record = r.backend.journal.latest("req-1")
    assert (record.state, record.attempt) == (STATE_FINISHED, 1)
    assert record.extra["verdict"] == "resume_failed" and "verified" not in record.extra
    assert not (call.output_dir / REPORT_PATH).exists()


def test_a_resumed_landing_over_other_bytes_is_not_accepted(rig, tmp_path) -> None:
    """Files already in place count as an earlier landing of this result only when every one matches its hash."""
    r = rig()
    call = make_call(tmp_path, point=point_yaml(tmp_path, fake_delay=0.05))
    _crashed(r, call, _decided=True)
    landed = call.output_dir / "server.log"
    assert landed.exists(), "the files landed before the crash"
    other = b"x" * len(landed.read_bytes())  # same size, other bytes
    landed.write_bytes(other)
    outcome = r.another_backend().run_test(call)
    assert outcome.returncode == HOSTED_INFRA_FAILURE_RC and outcome.failure_reason == "result_read_failed"
    record = r.backend.journal.latest("req-1")
    assert record.extra["verdict"] == "result_read_failed" and "verified" not in record.extra
    assert landed.read_bytes() == other, "the bytes already there were not replaced"


# -- verifying an accepted result again ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """One accepted measurement that every reverify test reads; measuring takes over a second, so it is done once."""
    tmp = tmp_path_factory.mktemp("accepted")
    r = make_rig(tmp)
    try:
        yield (r, *_accepted(r, tmp))
    finally:
        r.backend.close()
        r.provider.close()


@pytest.fixture
def accepted(measured):
    """The shared measurement, with the journal and the saved sheet put back after the test that edits them."""
    r, record, _ = measured
    journal, sheet = r.backend.journal.path, r.backend.journal.load_spec("req-1", record.attempt)
    lines = journal.read_bytes()
    yield measured
    journal.write_bytes(lines)
    r.backend.journal.save_spec("req-1", record.attempt, sheet)


def test_reverify_refuses_a_bundle_once_the_saved_sheet_was_edited_after_acceptance(accepted, tmp_path) -> None:
    """The points reverify returns come from the saved sheet, so the sheet must still be the one the runner measured."""
    r, record, recorded = accepted
    again = r.backend.reverify("req-1", recorded, tmp_path / "again")
    assert [x.returncode for x in again.rounds] and all(x.returncode == 0 for x in again.rounds)
    sheet = r.backend.journal.load_spec("req-1", record.attempt)
    edited = sheet.replace(b"RUN_EVAL", b"RUN_EVIL")
    assert edited != sheet
    r.backend.journal.save_spec("req-1", record.attempt, edited)
    with pytest.raises(ResultRejected) as raised:
        r.backend.reverify("req-1", recorded, tmp_path / "edited")
    assert raised.value.reason is RejectReason.SPEC_HASH_MISMATCH
    assert not (tmp_path / "edited").exists(), "nothing was landed from a bundle that no longer verifies"


@pytest.mark.parametrize(
    ("dropped", "reject"),
    [("public_key_pem", RejectReason.PUBLIC_KEY_UNUSABLE), ("spec_fingerprint", RejectReason.RECORD_MISMATCH)],
)
def test_reverify_refuses_an_acceptance_line_that_lost_what_verification_needs(
    accepted, tmp_path, dropped, reject
) -> None:
    r, record, recorded = accepted
    r.backend.journal.append(replace(record, extra={k: v for k, v in record.extra.items() if k != dropped}))
    with pytest.raises(ResultRejected) as raised:
        r.backend.reverify("req-1", recorded, tmp_path / "again")
    assert raised.value.reason is reject


def test_reverify_into_a_directory_that_already_holds_a_listed_file_is_a_refusal(accepted, tmp_path) -> None:
    """The caller handles a refusal; any other error would escape it, and the rounds must not be read over old files."""
    r, _, recorded = accepted
    output = tmp_path / "again"
    output.mkdir()
    (output / "server.log").write_bytes(b"left from before\n")
    with pytest.raises(ResultRejected) as raised:
        r.backend.reverify("req-1", recorded, output)
    assert raised.value.reason is RejectReason.NOT_VERIFIED
    assert "cannot be read" in raised.value.detail
    assert (output / "server.log").read_bytes() == b"left from before\n"
