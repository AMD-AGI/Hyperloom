# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The build store on its own: publish, coalesce, and each refusal of a stored entry, by reason."""

from __future__ import annotations

import fcntl
import hashlib
import multiprocessing
import os
import shutil
import stat
import time
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.measure import signing
from hyperloom.measure.jit.native.key import BuildInputs
from hyperloom.measure.jit.native.record import FAILED, READY, RECORD_FILES, BuildRecord, OutputFile
from hyperloom.measure.jit.native.store import BuildInfraError, BuildStore
from hyperloom.measure.jit.native.trust import BuildRefused, Refusal, Signer, Trust, TrustedKey
from hyperloom.measure.runner.native.service import Staged, ensure_build
from hyperloom.measure.runner.native.tests._native import BUILDER_IMAGE, OTHER_IMAGE
from hyperloom.measure.jit.store import BLOBS_DIR
from hyperloom.measure.tests._recipes import IMAGE
from hyperloom_common.tests.fs_modes import umasked
from hyperloom_common.tests.shared_accounts import theirs

INPUTS = BuildInputs(IMAGE, BUILDER_IMAGE, "fakepkg", "gfx942", "e" * 64, "fake/1")
PAYLOAD = b"\x7fELF payload"
MANIFEST, SIGNATURE = RECORD_FILES[READY]


class FakeBuild:
    """Stages one output (or a failure) and counts its calls in a file, so other processes' calls count too."""

    def __init__(self, counter: Path, *, status: str = READY, pause: float = 0.0) -> None:
        self.counter, self.status, self.pause = counter, status, pause

    def __call__(self, scratch: Path) -> Staged:
        with open(self.counter, "a", encoding="utf-8") as out:
            out.write("x")
        time.sleep(self.pause)
        sha = hashlib.sha256(PAYLOAD).hexdigest()
        (scratch / BLOBS_DIR).mkdir()
        (scratch / BLOBS_DIR / sha).write_bytes(PAYLOAD)
        outputs = (OutputFile("fakepkg/kernel.so", sha, len(PAYLOAD), "0755"),)
        failure = "compile_error: the compile exited 1" if self.status == FAILED else ""
        return Staged(self.status, outputs, {"compiler": "fake"}, 1.5, 2.0, "log", scratch, failure=failure)

    @property
    def calls(self) -> int:
        return len(self.counter.read_text()) if self.counter.exists() else 0


@pytest.fixture
def key():
    return signing.generate_private_key()


@pytest.fixture
def store(tmp_path: Path, key) -> BuildStore:
    return BuildStore(tmp_path / "store", Trust((TrustedKey(signing.public_key_pem(key), 2),), 2))


def _publish(store: BuildStore, key, tmp_path: Path, inputs: BuildInputs = INPUTS, **build) -> BuildRecord:
    return ensure_build(store, inputs, FakeBuild(tmp_path / "count", **build), Signer(key)).record


def _refused(reason: Refusal, call) -> None:
    with pytest.raises(BuildRefused) as caught:
        call()
    assert caught.value.reason is reason


def test_a_published_entry_reads_back_and_its_blob_fetches(store: BuildStore, key, tmp_path: Path) -> None:
    record = _publish(store, key, tmp_path)

    assert store.read(INPUTS) == record
    assert (record.build_seconds, record.wall_seconds) == (1.5, 2.0)
    store.fetch(record, tmp_path / "out")
    assert (tmp_path / "out/fakepkg/kernel.so").read_bytes() == PAYLOAD


def test_concurrent_requests_of_one_key_build_once(store: BuildStore, key, tmp_path: Path) -> None:
    build = FakeBuild(tmp_path / "count", pause=1.0)
    context = multiprocessing.get_context("fork")
    workers = [context.Process(target=ensure_build, args=(store, INPUTS, build, Signer(key))) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(30)

    assert [worker.exitcode for worker in workers] == [0, 0]
    assert build.calls == 1
    assert ensure_build(store, INPUTS, build, Signer(key)).reused is True


def test_a_request_that_cannot_get_the_key_lock_in_time_fails_and_builds_nothing(
    store: BuildStore, key, tmp_path: Path
) -> None:
    lock = store.lock_path(INPUTS)
    lock.parent.mkdir(parents=True)
    holder = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(holder, fcntl.LOCK_EX)
    build = FakeBuild(tmp_path / "count")
    try:
        with pytest.raises(BuildInfraError, match="another build still holds .*after 0 s"):
            ensure_build(store, INPUTS, build, Signer(key), lock_timeout_sec=0.3)
    finally:
        os.close(holder)
    assert build.calls == 0
    assert store.read(INPUTS) is None


def test_the_key_lock_is_the_runner_caches_lock_writable_by_the_group_and_never_opened_through_a_link(
    store: BuildStore, key, tmp_path: Path
) -> None:
    # A store set up to be shared: setgid, group-writable, not writable by others.
    (tmp_path / "store").mkdir()
    (tmp_path / "store").chmod(0o2775)
    with umasked(0o022):
        _publish(store, key, tmp_path)
    assert stat.S_IMODE(store.lock_path(INPUTS).stat().st_mode) == 0o664

    other = replace(INPUTS, native_digest="f" * 64)
    lock = store.lock_path(other)
    (tmp_path / "elsewhere").write_text("")
    lock.symlink_to(tmp_path / "elsewhere")
    build = FakeBuild(tmp_path / "other-count")
    with pytest.raises(BuildInfraError, match=f"cannot open the build lock {lock} for writing"):
        ensure_build(store, other, build, Signer(key))
    assert build.calls == 0


def test_the_key_lock_is_not_opened_through_another_accounts_link_on_its_way(
    store: BuildStore, key, tmp_path: Path, monkeypatch
) -> None:
    """The store directory is another account's link (below ``/tmp``, which every account can write): the lock goes
    the walk's way, so it is not made where the link points."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "store").symlink_to(elsewhere)
    theirs(tmp_path / "store", monkeypatch)
    build = FakeBuild(tmp_path / "count")
    with pytest.raises(BuildInfraError, match=f"cannot open the build lock {store.lock_path(INPUTS)} for writing"):
        ensure_build(store, INPUTS, build, Signer(key))
    assert build.calls == 0 and list(elsewhere.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="a mode refuses nothing to root; this needs a lock it cannot write")
def test_a_key_lock_this_account_cannot_open_for_writing_is_refused_not_taken_read_only(
    store: BuildStore, key, tmp_path: Path
) -> None:
    lock = store.lock_path(INPUTS)
    lock.parent.mkdir(parents=True)
    lock.write_text("")
    lock.chmod(0o444)
    build = FakeBuild(tmp_path / "count")
    with pytest.raises(BuildInfraError, match=f"cannot open the build lock {lock} for writing"):
        ensure_build(store, INPUTS, build, Signer(key))
    assert build.calls == 0


@pytest.mark.parametrize("mode", [0o755, 0o2755, 0o2777, 0o1777], ids=["0755", "2755", "2777", "1777"])
@pytest.mark.parametrize("umask", [0o022, 0o077], ids=["umask-022", "umask-077"])
def test_the_key_lock_stays_private_in_a_store_not_set_up_to_be_shared(
    store: BuildStore, key, tmp_path: Path, mode: int, umask: int
) -> None:
    (tmp_path / "store").mkdir()
    (tmp_path / "store").chmod(mode)
    with umasked(umask):
        _publish(store, key, tmp_path)
    assert stat.S_IMODE(store.lock_path(INPUTS).stat().st_mode) == 0o666 & ~umask


def test_a_key_lock_whose_mode_cannot_be_set_is_the_machines_failure_and_builds_nothing(
    store: BuildStore, key, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(descriptor: int, mode: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "fchmod", refused)
    build = FakeBuild(tmp_path / "count")

    with pytest.raises(BuildInfraError) as failed:
        ensure_build(store, INPUTS, build, Signer(key))

    lock = store.lock_path(INPUTS)
    assert str(failed.value).startswith(f"cannot open the build lock {lock} for writing: Operation not permitted")
    assert str(failed.value).endswith("; every account that builds into this cache must be able to")
    assert build.calls == 0


def test_the_unfinished_entries_of_a_writer_that_died_are_removed_when_its_key_is_asked_for_again(
    store: BuildStore, key, tmp_path: Path
) -> None:
    builds = store.entry_dir(INPUTS).parent
    leftover, another = builds / f".{INPUTS.key}.tmp-4242-deadbeef", builds / f".{'0' * 64}.tmp-4242-deadbeef"
    for directory in (leftover, another):
        directory.mkdir(parents=True)
        (directory / "log.txt").write_text("half an entry")

    record = _publish(store, key, tmp_path)

    assert sorted(path.name for path in builds.iterdir()) == sorted([record.key, another.name])
    assert store.read(INPUTS) == record


def test_an_infra_failure_stores_nothing_and_the_next_request_builds(store: BuildStore, key, tmp_path: Path) -> None:
    def broken(scratch: Path) -> Staged:
        raise BuildInfraError("the node ran out of disk")

    with pytest.raises(BuildInfraError):
        ensure_build(store, INPUTS, broken, Signer(key))
    assert store.read(INPUTS) is None
    assert ensure_build(store, INPUTS, FakeBuild(tmp_path / "count"), Signer(key)).reused is False


def test_a_failed_build_is_stored_as_failed_json_without_outputs(store: BuildStore, key, tmp_path: Path) -> None:
    record = _publish(store, key, tmp_path, status=FAILED)

    assert (record.status, record.outputs) == (FAILED, ())
    assert (store.entry_dir(INPUTS) / RECORD_FILES[FAILED][0]).is_file()
    assert not (store.entry_dir(INPUTS) / MANIFEST).exists()


def test_a_tampered_record_is_refused_as_bad_signature(store: BuildStore, key, tmp_path: Path) -> None:
    _publish(store, key, tmp_path)
    manifest = store.entry_dir(INPUTS) / MANIFEST
    os.chmod(manifest, 0o600)
    manifest.write_bytes(manifest.read_bytes().replace(b'"wall_seconds":2.0', b'"wall_seconds":0.0'))

    _refused(Refusal.BAD_SIGNATURE, lambda: store.read(INPUTS))


def test_a_record_signed_by_an_unlisted_key_is_refused_as_bad_signature(store: BuildStore, tmp_path: Path) -> None:
    _publish(store, signing.generate_private_key(), tmp_path)

    _refused(Refusal.BAD_SIGNATURE, lambda: store.read(INPUTS))


def test_a_key_older_than_the_trust_epoch_is_refused_as_stale(tmp_path: Path, key) -> None:
    old = BuildStore(tmp_path / "store", Trust((TrustedKey(signing.public_key_pem(key), 1),), 1))
    _publish(old, key, tmp_path)
    raised = BuildStore(tmp_path / "store", Trust((TrustedKey(signing.public_key_pem(key), 1),), 2))

    _refused(Refusal.STALE_EPOCH, lambda: raised.read(INPUTS))


def _move_entry(store: BuildStore, source: BuildInputs, target: BuildInputs) -> None:
    store.entry_dir(target).parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(store.entry_dir(source), store.entry_dir(target))


def test_an_entry_under_another_key_is_refused_as_key_mismatch(store: BuildStore, key, tmp_path: Path) -> None:
    _publish(store, key, tmp_path)
    other = replace(INPUTS, native_digest="f" * 64)
    _move_entry(store, INPUTS, other)

    _refused(Refusal.KEY_MISMATCH, lambda: store.read(other))


def test_an_entry_built_for_another_image_is_refused_as_image_mismatch(store: BuildStore, key, tmp_path: Path) -> None:
    _publish(store, key, tmp_path)
    other = replace(INPUTS, image_digest=OTHER_IMAGE)
    _move_entry(store, INPUTS, other)

    _refused(Refusal.IMAGE_MISMATCH, lambda: store.read(other))


def _blob(store_root: Path) -> Path:
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    return store_root / BLOBS_DIR / sha[:2] / sha


def test_a_blob_that_does_not_match_its_hash_is_refused(store: BuildStore, key, tmp_path: Path) -> None:
    record = _publish(store, key, tmp_path)
    blob = _blob(tmp_path / "store")
    os.chmod(blob, 0o600)
    blob.write_bytes(b"\x7fELF payloaX")

    _refused(Refusal.BLOB_MISMATCH, lambda: store.fetch(record, tmp_path / "out"))
    assert not (tmp_path / "out/fakepkg/kernel.so").exists()


def test_a_missing_blob_is_refused(store: BuildStore, key, tmp_path: Path) -> None:
    record = _publish(store, key, tmp_path)
    _blob(tmp_path / "store").unlink()

    _refused(Refusal.BLOB_MISSING, lambda: store.fetch(record, tmp_path / "out"))


def test_an_entry_without_a_record_is_refused(store: BuildStore, tmp_path: Path) -> None:
    store.entry_dir(INPUTS).mkdir(parents=True)

    _refused(Refusal.RECORD_INVALID, lambda: store.read(INPUTS))


def test_a_failed_record_under_the_ready_name_is_refused(store: BuildStore, key, tmp_path: Path) -> None:
    _publish(store, key, tmp_path, status=FAILED)
    entry = store.entry_dir(INPUTS)
    record_name, signature_name = RECORD_FILES[FAILED]
    (entry / record_name).rename(entry / MANIFEST)
    (entry / signature_name).rename(entry / SIGNATURE)

    _refused(Refusal.RECORD_INVALID, lambda: store.read(INPUTS))


def test_a_refused_entry_is_never_rebuilt_over(store: BuildStore, key, tmp_path: Path) -> None:
    _publish(store, key, tmp_path)
    signature = store.entry_dir(INPUTS) / SIGNATURE
    os.chmod(signature, 0o600)
    signature.write_bytes(b"AAAA")
    build = FakeBuild(tmp_path / "count2")

    _refused(Refusal.BAD_SIGNATURE, lambda: ensure_build(store, INPUTS, build, Signer(key)))
    assert (build.calls, signature.read_bytes()) == (0, b"AAAA")


def test_a_store_that_cannot_be_written_is_an_infra_failure(
    store: BuildStore, key, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(source, target) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("hyperloom.measure.jit.native.store.os.rename", full)
    with pytest.raises(BuildInfraError, match="the store could not be written: OSError"):
        ensure_build(store, INPUTS, FakeBuild(tmp_path / "count"), Signer(key))
    monkeypatch.undo()
    assert store.read(INPUTS) is None
