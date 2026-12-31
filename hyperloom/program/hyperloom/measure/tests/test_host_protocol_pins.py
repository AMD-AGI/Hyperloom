# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the host's side of the runner protocol writes and says, held to its exact form.

The bytes another process verifies or reads back (a signature, a key fingerprint, the manifest encoding, a journal
line), the fields each end of an attempt leaves in ``measurements.jsonl``, and the text an attempt that ended without a
measurement gives its caller.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from hyperloom.contracts.measurement import PhaseTiming
from hyperloom.measure import phases, signing
from hyperloom.measure.hosted import HostedMeasurementBackend
from hyperloom.measure.hosted_log import STATE_FINISHED, MeasurementJournal, Record
from hyperloom.measure.hosted_logs import save_runner_files, write_progress
from hyperloom.measure.manifest import ResultManifest, encode_manifest, manifest_notes, manifest_sha256
from hyperloom.measure.returncodes import (
    HOSTED_INFRA_FAILURE_RC,
    HOSTED_RESULT_REJECTED_RC,
    HOSTED_SPEC_REJECTED_RC,
)
from hyperloom.measure.socket import MeasurementTimeout
from hyperloom.measure.tests.bundle_factory import DEFAULT_FILES, manifest_document
from hyperloom.measure.tests.hosted_fixtures import HOSTNAME, Rig, killed_in, make_call, point_yaml, rigs
from hyperloom.measure.tests.test_hosted_logs import ROOT, _Tree, _write
from hyperloom.rounds.round_stops import RUN_CANCELLED_CLASS, RUN_CANCELLED_RETURNCODE
from hyperloom.sandbox.templates import LocalTemplate

# -- bytes ---------------------------------------------------------------------------------------------------------

#: A key made from fixed bytes, so what it signs is the same on every run (Ed25519 signatures are deterministic).
KEY = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
PUBLIC = "-----BEGIN PUBLIC KEY-----\nMCowBQYDK2VwAyEAA6EHv/POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg=\n-----END PUBLIC KEY-----\n"
FINGERPRINT = "sha256:a050837d85070582ccf7394b0988847cc312cb88259b894899f6f239cf1791a5"
DATA = b'{"request_id": "r1"}'
SIGNATURE = "HFBQY9N9nSBNhdas1KbW0uCMgAf2yx8uuEfk3ET5cL5gveprlLKG8jhYNbaIIJ++I4qkFofa1OH0Ul41hAiRAA=="


def test_a_key_is_written_and_fingerprinted_and_signs_in_the_same_bytes_every_time(tmp_path: Path) -> None:
    assert signing.public_key_pem(KEY) == PUBLIC
    assert signing.public_key_fingerprint(PUBLIC) == FINGERPRINT
    assert signing.sign(DATA, KEY) == SIGNATURE
    assert signing.verify(DATA, SIGNATURE, PUBLIC) is True
    private = signing.private_key_pem(KEY)
    assert hashlib.sha256(private).hexdigest() == "b859bbad04b8b7cfb16533d1e3bfb1ae091adefddad8c7272b59380bae231841"
    (tmp_path / "key.pem").write_bytes(private)
    assert signing.sign(DATA, signing.load_private_key(tmp_path / "key.pem")) == SIGNATURE


def _full_manifest() -> dict:
    """A manifest that states every optional block: the card occupancy, the notes, two phases and the cache."""
    document = manifest_document(DEFAULT_FILES, PUBLIC)
    document["runner"]["card_occupancy"] = {"state": "clean", "reason": None, "checks": 3, "method": "drm_fdinfo"}
    document["notes"] = ["a note", "caf\u00e9 \u20ac"]
    stamped = [PhaseTiming("preflight", 10.0, 2.5), PhaseTiming("round", 12.5, 30.0, point=0)]
    document["timing"] = {"phases": phases.manifest_document(stamped)}
    contribution = {"sha256": "b" * 64, "files": 1, "bytes": 36}
    kind = {"kind": "aiter_jit", "key": "a" * 64, "state": "miss", "seed_files": 0, "seed_bytes": 0}
    kind.update(seed_snapshot=None, contribution=contribution)
    document["jit_cache"] = {"kinds": [kind], "builds_seen": 1, "jit_compile_sec": 3.0}
    return document


MANIFEST = (
    b'{"files":[{"path":"benchmark_sglang_20000101_000000/benchmark_report.json","sha256":"1cc0a048199a5ae8b630b64d94'
    b'7c68b2e7dd3a12629bb534e5b209d801e3e6eb","size":30},{"path":"server.log","sha256":"5c67b6ba1b9e9c1b02c1e50090b4b4'
    b'38a21a5beaaf7defb1f34d468062a37f7b","size":1100}],"jit_cache":{"builds_seen":1,"jit_compile_sec":3.0,"kinds":[{"'
    b'contribution":{"bytes":36,"files":1,"sha256":"' + b"b" * 64 + b'"},"key":"' + b"a" * 64 + b'","kind":"aiter_jit",'
    b'"seed_bytes":0,"seed_files":0,"seed_snapshot":null,"state":"miss"}]},"notes":["a note","caf\xc3\xa9 \xe2\x82\xac"'
    b'],"outcome":{"error_class":null,"failure_class":null,"failure_reason":null,"returncode":0,"stderr_tail":"","stdo'
    b'ut_tail":"done","timed_out":false},"platform_env_changed":["MASTER_ADDR"],"request_id":"6c0e0000-0000-5000-8000-'
    b'000000000001","runner":{"card_occupancy":{"checks":3,"method":"drm_fdinfo","reason":null,"state":"clean"},"gpu_i'
    b'ds":[0,1],"gpu_model":"MI355X","hyperloom_version":"1.1.3+gtest","image_digest":"sha256:' + b"1" * 64 + b'","infe'
    b'rence_suite_staging":"' + b"e" * 64 + b'","inferencex_commit":"' + b"f" * 40 + b'","node_name":"node-17","partiti'
    b'on_mode":"SPX/NPS1","power_cap_w":1400,"rule_pack":{"digest":"sha256:' + b"2" * 64 + b'","version":"1-test"},"sa'
    b'ndbox_id":"sbx_01JTEST","signing_key_fingerprint":"sha256:a050837d85070582ccf7394b0988847cc312cb88259b894899f6f23'
    b'9cf1791a5"},"schema":"hyperloom.measurement-result/v2","spec_fingerprint":"a1b2c3d4e5f60718","spec_sha256":"'
    + b"ab" * 32
    + b'","surface_sha256":"'
    + b"cd" * 32
    + b'","timing":{"phases":[{"name":"preflight","point":null,"seconds":2.5,"started_unix":10.0},{"name":"round","poin'
    b't":0,"seconds":30.0,"started_unix":12.5}]}}'
)


def test_a_manifest_is_encoded_hashed_and_signed_in_the_same_bytes_every_time() -> None:
    raw = encode_manifest(_full_manifest())
    assert raw == MANIFEST
    assert manifest_sha256(raw) == "172ed375573a36af5437d9a1dfd0f655c7df16550487976cd98d5d741dcab488"
    signature = "+aEdCM4b9GkPJUGwK60RooIpEWFTwKs1hmYmpIf8P/W8vaBjL1cDE8tUvmEe3r8WD2Ih88F5faQRS/bBM3gkAg=="
    assert signing.sign(raw, KEY) == signature
    read = ResultManifest.from_bytes(raw)
    assert read.notes == ("a note", "caf\u00e9 \u20ac") and read.jit_cache.kinds[0].contribution.bytes == 36
    assert [kind.to_document() for kind in read.jit_cache.kinds] == _full_manifest()["jit_cache"]["kinds"]
    assert [entry.to_document() for entry in read.files] == _full_manifest()["files"]
    kind = read.jit_cache.kinds[0]
    fields = ["kind", "key", "state", "seed_files", "seed_bytes", "seed_snapshot", "contribution"]
    assert list(kind.to_document()) == fields and list(kind.contribution.to_document()) == ["sha256", "files", "bytes"]
    assert list(read.files[0].to_document()) == ["path", "size", "sha256"]
    assert read.runner.card_occupancy.method == "drm_fdinfo" and read.timing.phases[1].point == 0


def test_the_notes_a_manifest_carries_are_the_first_sixty_four_each_cut_to_two_thousand_characters() -> None:
    assert manifest_notes(["x" * 2001, "", "ok"]) == ["x" * 2000, "ok"]
    assert len(manifest_notes(["n"] * 70)) == 64


def test_a_journal_line_is_compact_json_with_its_keys_in_order(tmp_path: Path) -> None:
    extra = {"verdict": "accepted", "verified": True, "node": None, "landing_sec": {"archived": 0.25}}
    record = Record("req-1", 2, STATE_FINISHED, "sbx-1", "/out/a", "task-1", {**extra, "detail": "caf\u00e9"})
    line = (
        '{"attempt":2,"detail":"caf\\u00e9","landing_sec":{"archived":0.25},"node":null,"output_dir":"/out/a",'
        '"request_id":"req-1","sandbox_id":"sbx-1","state":"finished","task_id":"task-1","verdict":"accepted",'
        '"verified":true}'
    )
    assert record.to_line() == line
    journal = MeasurementJournal(tmp_path / "hosted")
    journal.append(record)
    journal.save_spec("req-1", 2, b"sheet")
    assert (tmp_path / "hosted" / "measurements.jsonl").read_text(encoding="ascii") == line + "\n"
    assert (tmp_path / "hosted" / "specs" / "req-1.2.json").read_bytes() == b"sheet"
    assert journal.records() == [record]


def test_the_files_a_failed_attempt_keeps_are_listed_and_its_last_progress_written_in_this_form(tmp_path: Path) -> None:
    base, output = tmp_path / "sandbox", tmp_path / "attempt"
    _write(base, "round/server.log", b"boot\n")
    _write(base, "round/core.bin", b"core")
    save_runner_files(_Tree(base), ROOT, output)
    limits = {"deadline_sec": 120.0, "depth": 8, "entries": 5000}
    limits.update(fetch_bytes=1 << 30, file_bytes=64 << 20, total_bytes=256 << 20)
    index = {
        "limits": limits,
        "root": ROOT,
        "saved": [{"path": "round/server.log", "size": 5}],
        "saved_bytes": 5,
        "skipped": [{"path": "round/core.bin", "reason": "not a diagnostic file", "size": 4}],
        "truncated": [],
    }
    assert (output / "hosted-saved-files.json").read_text() == json.dumps(index, indent=2, sort_keys=True) + "\n"
    write_progress(output, (100.0, {"phase": "running"}), 160.0)
    progress = {"progress": {"phase": "running"}, "read_sec_ago": 60.0, "read_unix": 100.0}
    assert (output / "hosted-progress.json").read_text() == json.dumps(progress, indent=2, sort_keys=True) + "\n"
    write_progress(output, None, 170.0)
    unread = {"note": "the application read no progress from the runner", "progress": None}
    assert (output / "hosted-progress.json").read_text() == json.dumps(unread, indent=2, sort_keys=True) + "\n"


# -- the lines and the words of each end of an attempt ---------------------------------------------------------------


@pytest.fixture
def rig(tmp_path: Path):
    yield from rigs(tmp_path)


@pytest.fixture
def r(rig) -> Rig:
    return rig()


def _run(rig_: Rig, tmp: Path, **fake):
    call = make_call(tmp, point=point_yaml(tmp, **fake))
    return call, rig_.backend.run_test(call)


def _lines(rig_: Rig) -> list[dict]:
    """The journal's lines as they lie in the file; none when nothing was ever appended."""
    journal = rig_.backend.journal.path
    return [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []


def _ids(call, sandbox_id: str | None) -> dict:
    """The fields every line of an attempt of ``call`` in the sandbox ``sandbox_id`` starts from."""
    return {
        "request_id": "req-1",
        "attempt": 1,
        "sandbox_id": sandbox_id,
        "output_dir": str(call.output_dir),
        "task_id": "req-1",
    }


def _end(call, sandbox_id: str, line: dict, **fields) -> dict:
    """The ``finished`` line of an attempt that had a sandbox, with the two instants it stamps taken from ``line``."""
    stamped = {"state": "finished", "finished_unix": line["finished_unix"], "node": HOSTNAME}
    return {**_ids(call, sandbox_id), **stamped, **fields}


_LANDING_STEPS = {"read_verified", "rounds_read", "archived", "materialized", "jit_published"}


def test_an_accepted_attempt_leaves_three_lines_the_last_naming_the_bundle_and_what_verifies_it_again(
    tmp_path, r
) -> None:
    call, outcome = _run(r, tmp_path, fake_phases='[["preflight", 0.2]]')
    sandbox = outcome.sandbox.sandbox_id
    submitted, sent, finished = _lines(r)
    at = submitted["submitted_unix"]
    assert submitted == {**_ids(call, sandbox), "state": "submitted", "submitted_unix": at, "timeout_sec": 60}
    assert sent == {**_ids(call, sandbox), "state": "sent", "submitted_unix": at}
    manifest_hash, key = finished["manifest_sha256"], finished["public_key_pem"]
    assert finished == _end(
        call,
        sandbox,
        finished,
        returncode=0,
        failure_class=None,
        failure_reason=None,
        landing_sec=finished["landing_sec"],
        verdict="accepted",
        verified=True,
        manifest_sha256=manifest_hash,
        signing_key_fingerprint=signing.public_key_fingerprint(key),
        public_key_pem=key,
        spec_fingerprint=finished["spec_fingerprint"],
        archive=str(tmp_path / "archive" / "req-1" / manifest_hash),
    )
    assert set(finished["landing_sec"]) == _LANDING_STEPS
    archived = (tmp_path / "archive" / "req-1" / manifest_hash / "manifest.json").read_bytes()
    assert hashlib.sha256(archived).hexdigest() == manifest_hash
    assert ResultManifest.from_bytes(archived).spec_fingerprint == finished["spec_fingerprint"]
    names = [phase.name for phase in outcome.phases]
    assert names == ["sandbox_start", "preflight", "runner_handoff", "result_landing", "sandbox_release"]
    facts = outcome.sandbox
    assert (facts.node_name, facts.gpu_count, facts.same_node, facts.backend) == (HOSTNAME, 1, False, "hosted")
    assert (facts.power_cap_w, facts.partition_mode, facts.image_digest) == (500, "SPX/NPS1", "sha256:" + "11" * 32)
    assert (outcome.stdout, outcome.stderr, outcome.request_id) == ("ran", "", "req-1")


def test_a_verified_failure_keeps_what_the_runner_said_of_it_in_its_line(tmp_path, r) -> None:
    _, outcome = _run(r, tmp_path, fake_mode="fail_test")
    finished = _lines(r)[-1]
    assert (finished["returncode"], finished["failure_class"], finished["failure_reason"]) == (
        1,
        "candidate",
        "import_error",
    )
    assert finished["detail"] == outcome.stderr == "ModuleNotFoundError: x"
    assert finished["verdict"] == "accepted" and finished["verified"] is True


def test_a_rejected_result_says_which_check_failed_and_names_no_sandbox_in_its_outcome(tmp_path, r) -> None:
    call, outcome = _run(r, tmp_path, fake_mode="tamper")
    assert outcome.stderr == "result_rejected: result rejected (file_hash_mismatch): server.log"
    assert (outcome.sandbox.sandbox_id, outcome.sandbox.node_name, outcome.sandbox.backend) == (
        "hosted-req-1",
        None,
        "hosted",
    )
    finished = _lines(r)[-1]
    assert finished == _end(
        call,
        finished["sandbox_id"],
        finished,
        returncode=HOSTED_RESULT_REJECTED_RC,
        failure_class=None,
        failure_reason="result_rejected",
        verdict="result_rejected",
        reject="file_hash_mismatch",
        detail="server.log",
    )


def test_a_failure_the_runner_reports_is_kept_with_its_status_and_where_it_ran(tmp_path, r) -> None:
    call, outcome = _run(r, tmp_path, fake_mode="node_fault")
    sandbox = outcome.sandbox.sandbox_id
    assert outcome.stderr == f"node_fault: fake node_fault (sandbox {sandbox} on node {HOSTNAME})"
    assert (outcome.sandbox.gpu_count, outcome.sandbox.gpu_ids, outcome.sandbox.gpu_model) == (0, (), None)
    finished = _lines(r)[-1]
    status = {"status_json": "read", "state": "failed", "error_class": "node_fault", "message": "fake node_fault"}
    assert finished == _end(
        call,
        sandbox,
        finished,
        returncode=HOSTED_INFRA_FAILURE_RC,
        failure_class="infra",
        failure_reason="node_fault",
        detail=outcome.stderr,
        verdict="node_fault",
        runner_status=status,
    )


def test_a_sheet_the_runner_refuses_is_kept_with_its_status_and_no_failure_class(tmp_path, r) -> None:
    call, outcome = _run(r, tmp_path, fake_mode="spec_rejected")
    assert outcome.stderr == "spec_rejected: fake spec_rejected (the sheet is hyperloom.measurement-spec/v2)"
    assert outcome.failure_reason == "spec_rejected"
    finished = _lines(r)[-1]
    status = {"status_json": "read", "state": "failed", "error_class": "spec_rejected"}
    assert finished == _end(
        call,
        outcome.sandbox.sandbox_id,
        finished,
        returncode=HOSTED_SPEC_REJECTED_RC,
        failure_class=None,
        failure_reason="spec_rejected",
        verdict="spec_rejected",
        runner_status={**status, "message": "fake spec_rejected"},
    )


def test_a_test_past_its_timeout_raises_with_its_phases_and_leaves_a_timeout_line(tmp_path, r) -> None:
    call = make_call(tmp_path, timeout_sec=1, point=point_yaml(tmp_path, fake_mode="hang"))
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        r.backend.run_test(call)
    expired = raised.value
    assert isinstance(expired, MeasurementTimeout) and (expired.cmd, expired.timeout) == ("hosted test req-1", 1)
    assert [phase.name for phase in expired.phases][:2] == ["sandbox_start", "runner_wait"]
    finished = _lines(r)[-1]
    assert finished == _end(
        call,
        finished["sandbox_id"],
        finished,
        returncode=HOSTED_INFRA_FAILURE_RC,
        failure_class=None,
        failure_reason="timeout",
        verdict="timeout",
        runner_status={"status_json": "missing"},
    )
    assert (call.output_dir / "hosted-progress.json").is_file(), "the last progress read is kept"


def test_a_test_whose_runner_never_wrote_its_progress_says_that_none_was_read(tmp_path, rig) -> None:
    silent = LocalTemplate("runner-1", "measurement", command=("/bin/sh", "-c", "sleep 30"), sealed=True, signing=True)
    r = rig(templates=[silent])
    call = make_call(tmp_path, timeout_sec=1)
    with pytest.raises(subprocess.TimeoutExpired):
        r.backend.run_test(call)
    kept = json.loads((call.output_dir / "hosted-progress.json").read_text())
    assert kept == {"note": "the application read no progress from the runner", "progress": None}


def _backend_that(rig_: Rig, between_polls) -> HostedMeasurementBackend:
    """A second backend over ``rig_``'s session whose wait between two polls runs ``between_polls`` (once)."""
    done: list[str] = []

    def once(seconds: float) -> None:
        if not done:
            done.append("once")
            between_polls(backend)

    backend = HostedMeasurementBackend(rig_.provider, rig_.config, sleep=once)
    backend.start()
    return backend


def _kill_running(rig_: Rig) -> None:
    (running,) = rig_.provider.find({}, role="measurement")
    rig_.provider.connect(running.sandbox_id, role="measurement").kill()


def test_a_test_withdrawn_while_it_runs_says_the_run_is_stopping_and_its_line_explains_no_failure(tmp_path, r) -> None:
    backend = _backend_that(r, lambda backend: backend.withdraw("req-1"))
    call = make_call(tmp_path, point=point_yaml(tmp_path, fake_mode="hang"))
    outcome = backend.run_test(call)
    assert outcome.returncode == RUN_CANCELLED_RETURNCODE and outcome.failure_class is None
    assert outcome.stderr == f"{RUN_CANCELLED_CLASS}: the run is stopping"
    assert (outcome.sandbox.sandbox_id, outcome.sandbox.backend) == ("hosted-req-1", "hosted")
    finished = _lines(r)[-1]
    assert finished == _end(
        call,
        finished["sandbox_id"],
        finished,
        returncode=RUN_CANCELLED_RETURNCODE,
        failure_class=None,
        failure_reason=RUN_CANCELLED_CLASS,
        verdict="ended_without_result",
    )
    assert (call.output_dir / "hosted-progress.json").is_file(), "the last progress read is kept"


def test_a_sandbox_that_ends_under_a_running_test_is_a_lost_runner_that_says_what_its_status_held(tmp_path, r) -> None:
    backend = _backend_that(r, lambda backend: _kill_running(r))
    call = make_call(tmp_path, point=point_yaml(tmp_path, fake_mode="hang"))
    outcome = backend.run_test(call)
    sandbox = outcome.sandbox.sandbox_id
    where = f"sandbox {sandbox} on node {HOSTNAME}; status_json unreadable: SandboxGone"
    assert outcome.stderr == f"runner_lost: the sandbox could not be read ({where})"
    assert (outcome.returncode, outcome.failure_reason) == (HOSTED_INFRA_FAILURE_RC, "runner_lost")
    finished = _lines(r)[-1]
    assert finished == _end(
        call,
        sandbox,
        finished,
        returncode=HOSTED_INFRA_FAILURE_RC,
        failure_class="infra",
        failure_reason="runner_lost",
        detail=outcome.stderr,
        verdict="ended_without_result",
        runner_status={"status_json": "unreadable: SandboxGone"},
    )


def test_a_test_silent_before_ready_says_for_how_long_where_and_what_its_status_held(tmp_path, rig) -> None:
    r = rig(pre_ready_silence_sec=1.0)
    call, outcome = _run(r, tmp_path, fake_mode="hang")
    sandbox = outcome.sandbox.sandbox_id
    head, _, tail = outcome.stderr.partition("s before the server was ready ")
    assert head.startswith("hung_before_ready: no output for ") and head.rpartition(" ")[2].isdigit()
    assert tail == f"(sandbox {sandbox} on node {HOSTNAME}; status_json missing)"
    finished = _lines(r)[-1]
    assert finished == _end(
        call,
        sandbox,
        finished,
        returncode=HOSTED_INFRA_FAILURE_RC,
        failure_class="infra",
        failure_reason="hung_before_ready",
        detail=outcome.stderr,
        verdict="ended_without_result",
        runner_status={"status_json": "missing"},
    )


def test_a_test_stopped_between_its_sandbox_and_its_sheet_sends_nothing_and_leaves_no_line(tmp_path, r) -> None:
    real_create = r.provider.create

    def create_then_withdraw(*args, **kwargs):
        sandbox = real_create(*args, **kwargs)
        r.backend.withdraw("req-1")
        return sandbox

    r.provider.create = create_then_withdraw
    _, outcome = _run(r, tmp_path)
    assert outcome.returncode == RUN_CANCELLED_RETURNCODE and outcome.failure_reason == RUN_CANCELLED_CLASS
    assert outcome.stderr == f"{RUN_CANCELLED_CLASS}: the test was stopped before it started"
    assert _lines(r) == [] and r.provider.find({}, role="measurement") == []


def test_a_test_withdrawn_before_it_starts_says_the_pool_is_closed(tmp_path, r) -> None:
    r.backend.withdraw("req-1")
    _, outcome = _run(r, tmp_path)
    assert outcome.stderr == f"{RUN_CANCELLED_CLASS}: the pool is closed"
    assert (outcome.returncode, outcome.failure_reason) == (RUN_CANCELLED_RETURNCODE, RUN_CANCELLED_CLASS)


def test_a_template_the_provider_does_not_allow_is_a_refused_sheet_with_the_providers_words(tmp_path, rig) -> None:
    r = rig(runner_templates={1: "runner-x"})
    _, outcome = _run(r, tmp_path)
    assert outcome.returncode == HOSTED_SPEC_REJECTED_RC and outcome.failure_class is None
    assert outcome.failure_reason == "sandbox_denied"
    assert outcome.stderr == "sandbox_denied: template 'runner-x' is not allowed"
    assert _lines(r) == [] and r.backend._pool.active == 0


def test_a_sandbox_that_ended_before_it_was_read_leaves_a_line_with_no_sandbox_and_the_reason(tmp_path, r) -> None:
    real_create = r.provider.create

    def create_then_end(*args, **kwargs):
        sandbox = real_create(*args, **kwargs)
        sandbox.kill()
        return sandbox

    r.provider.create = create_then_end
    call, outcome = _run(r, tmp_path)
    head = "runner_lost: the sandbox ended during creation: sandbox lsb-"
    assert outcome.stderr.startswith(head) and outcome.stderr.endswith(" has ended")
    assert (outcome.sandbox.sandbox_id, outcome.sandbox.node_name) == ("hosted-req-1", None)
    (finished,) = _lines(r)
    assert finished == {
        **_ids(call, None),
        "state": "finished",
        "returncode": HOSTED_INFRA_FAILURE_RC,
        "failure_class": "infra",
        "failure_reason": "runner_lost",
        "finished_unix": finished["finished_unix"],
        "verdict": "runner_lost",
        "detail": outcome.stderr,
    }


def test_the_line_that_closes_an_attempt_a_killed_process_left_says_it_never_reached_its_end(tmp_path, rig) -> None:
    killed = rig()
    call = make_call(tmp_path, point=point_yaml(tmp_path))
    killed_in(killed, "_wait", call)
    left = _lines(killed)[-1]
    taken_up = rig()
    assert taken_up.backend.run_test(call).returncode == 0
    closed = _lines(taken_up)[2]
    assert closed == {
        **_ids(call, left["sandbox_id"]),
        "state": "finished",
        "finished_unix": closed["finished_unix"],
        "verdict": "runner_lost",
        "reason": "the attempt never reached its end",
    }
