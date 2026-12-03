# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The shared compiled-code cache as a store: it only adds, and what it gives back has been proved byte for byte.

Every refusal is asserted by what it says, because a store that "fails somehow" is also the store that serves a tampered
file: the tests below separate a hash that does not match, a name that is not the hash, a list kept under another key,
a symlink, a missing blob and a file the kind does not admit.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from hyperloom.measure.jit import store as jit_store
from hyperloom.measure.jit_kinds import AITER_JIT, TRITON
from hyperloom.measure.jit.store import DirJitStore, JitStoreError, Snapshot, SnapshotInvalid, StoredFile
from hyperloom.measure.jit.tests._accounts import as_store_owner
from hyperloom.measure.jit.tests.triton_cache import PRODUCTS, get_group

KEY = "a" * 64
OTHER_KEY = "b" * 64
MODULE = b"\x7fELF module_gemm"


def _stage(directory: Path, files: dict[str, bytes], *, kind=AITER_JIT, key: str = KEY, parent: str | None = None):
    """A contribution as a runner stages it: ``blobs/<sha>`` and the ``manifest.json`` that lists the whole snapshot."""
    (directory / "blobs").mkdir(parents=True, exist_ok=True)
    entries = {}
    for relative, data in files.items():
        sha = hashlib.sha256(data).hexdigest()
        (directory / "blobs" / sha).write_bytes(data)
        entries[relative] = StoredFile(sha, len(data))
    snapshot = Snapshot(kind.name, key, parent, entries)
    (directory / "manifest.json").write_bytes(snapshot.to_bytes())
    return directory, snapshot


def _publish(store: DirJitStore, tmp_path: Path, files: dict[str, bytes], *, name: str = "s", **kwargs) -> Snapshot:
    staged, snapshot = _stage(tmp_path / name, files, **kwargs)
    store.publish(staged, snapshot.sha256())
    return snapshot


def _blob_of(store: DirJitStore, data: bytes) -> Path:
    sha = hashlib.sha256(data).hexdigest()
    return store.root / "blobs" / sha[:2] / sha


@pytest.fixture
def store(tmp_path) -> DirJitStore:
    return DirJitStore(tmp_path / "store")


def _stored_files(root: Path) -> dict[str, tuple[int, int]]:
    """Each regular file the store holds, as ``(permission bits, owner uid)``."""
    return {
        path.relative_to(root).as_posix(): (stat.S_IMODE(path.lstat().st_mode), path.lstat().st_uid)
        for top in ("blobs", "snapshots")
        for path in (root / top).rglob("*")
        if path.is_file() and not path.is_symlink()
    }


def test_a_stored_file_is_its_owners_alone_and_the_owner_still_reads_it(tmp_path) -> None:
    def publish_and_fetch(base: Path) -> None:
        store = DirJitStore(base / "store")
        snapshot = _publish(store, base, {"module_a.so": MODULE})
        got = store.fetch(AITER_JIT, KEY, base / "private")
        assert got.snapshot == snapshot and got.problems == ()
        assert (base / "private" / "module_a.so").read_bytes() == MODULE

    owner = as_store_owner(tmp_path, publish_and_fetch)

    stored = _stored_files(tmp_path / "store")
    assert {name.split("/")[0] for name in stored} == {"blobs", "snapshots"}
    assert set(stored.values()) == {(0o400, owner)}, "no group or other bit, and written by the account that reads it"


@pytest.mark.parametrize("key", ["", "not-a-hash", "A" * 64, "a" * 63])
def test_a_key_that_is_not_a_sha256_is_refused_before_anything_is_read(store, tmp_path, key) -> None:
    with pytest.raises(JitStoreError, match="the cache key is not usable"):
        store.fetch(AITER_JIT, key, tmp_path / "private")


def _damage(store: DirJitStore, data: bytes, damage: bytes) -> Path:
    blob = _blob_of(store, data)
    blob.chmod(0o644)
    blob.write_bytes(damage)
    return blob


def _while_verifying(monkeypatch, meanwhile) -> None:
    """Run ``meanwhile`` after a blob's bytes fail verification and before the reader acts on it: another writer."""
    verify = jit_store._copy_checked

    def racing(*args, **kwargs):
        try:
            verify(*args, **kwargs)
        except SnapshotInvalid:
            meanwhile()
            raise

    monkeypatch.setattr(jit_store, "_copy_checked", racing)


def test_a_blob_found_damaged_is_removed_so_the_next_reader_need_not_copy_it_and_a_publisher_stores_it_anew(
    store, tmp_path
) -> None:
    _publish(store, tmp_path, {"module_a.so": MODULE, "module_b.so": b"two"})
    blob = _damage(store, b"two", b"TWO")

    first = store.fetch(AITER_JIT, KEY, tmp_path / "first")
    second = store.fetch(AITER_JIT, KEY, tmp_path / "second")

    assert any("module_b.so: the bytes are not the 3 bytes" in problem for problem in first.problems)
    assert any("module_b.so: the blob is missing from the store" in problem for problem in second.problems)
    assert list(blob.parent.iterdir()) == [], "nothing is left beside it"
    assert _blob_of(store, MODULE).read_bytes() == MODULE, "the sound blob of the same snapshot stays"
    _publish(store, tmp_path, {"module_b.so": b"two"}, name="again")
    assert blob.read_bytes() == b"two"


def test_sound_bytes_a_publisher_put_in_place_of_a_damaged_blob_after_it_was_read_are_kept(
    store, tmp_path, monkeypatch
) -> None:
    _publish(store, tmp_path, {"module_b.so": b"two"})
    blob = _damage(store, b"two", b"TWO")

    def repaired() -> None:
        pending = blob.with_name("pending")
        pending.write_bytes(b"two")
        os.rename(pending, blob)

    _while_verifying(monkeypatch, repaired)
    got = store.fetch(AITER_JIT, KEY, tmp_path / "private")

    assert got.snapshot is None and any("the bytes are not the 3 bytes" in problem for problem in got.problems)
    assert blob.read_bytes() == b"two" and [p.name for p in blob.parent.iterdir()] == [blob.name]


def test_a_damaged_blob_another_reader_removed_first_is_no_further_problem(store, tmp_path, monkeypatch) -> None:
    _publish(store, tmp_path, {"module_b.so": b"two"})
    blob = _damage(store, b"two", b"TWO")
    _while_verifying(monkeypatch, blob.unlink)

    got = store.fetch(AITER_JIT, KEY, tmp_path / "private")

    assert got.snapshot is None and any("the bytes are not the 3 bytes" in problem for problem in got.problems)
    assert list(blob.parent.iterdir()) == []


@pytest.mark.parametrize("damage", [b"two plus more", b"tw", b""])
def test_a_blob_of_another_length_fails_verification(store, tmp_path, damage) -> None:
    _publish(store, tmp_path, {"module_b.so": b"two"})
    blob = _blob_of(store, b"two")
    blob.chmod(0o644)
    blob.write_bytes(damage)

    got = store.fetch(AITER_JIT, KEY, tmp_path / "private")

    assert got.snapshot is None and any("the bytes are not the 3 bytes" in problem for problem in got.problems)


def test_a_blob_that_was_replaced_by_a_symlink_is_not_followed(store, tmp_path) -> None:
    _publish(store, tmp_path, {"module_a.so": MODULE})
    outside = tmp_path / "evil.so"
    outside.write_bytes(MODULE)  # the very same bytes: only the symlink gives it away
    blob = _blob_of(store, MODULE)
    blob.unlink()
    blob.symlink_to(outside)

    got = store.fetch(AITER_JIT, KEY, tmp_path / "private")

    assert got.snapshot is None and any("the blob is not a plain file" in problem for problem in got.problems)


def test_a_snapshot_list_that_was_edited_no_longer_hashes_to_its_name(store, tmp_path) -> None:
    snapshot = _publish(store, tmp_path, {"module_a.so": MODULE})
    listing = store.root / "snapshots" / "aiter_jit" / KEY / f"{snapshot.sha256()}.json"
    listing.chmod(0o644)
    document = json.loads(listing.read_text())
    document["files"]["module_evil.so"] = document["files"]["module_a.so"]
    listing.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")))

    got = store.fetch(AITER_JIT, KEY, tmp_path / "private")

    assert got.snapshot is None and any("the list does not hash to its name" in problem for problem in got.problems)


def test_a_snapshot_kept_under_another_key_is_not_served_for_this_one(store, tmp_path) -> None:
    snapshot = _publish(store, tmp_path, {"module_a.so": MODULE})
    elsewhere = store.root / "snapshots" / "aiter_jit" / OTHER_KEY
    elsewhere.mkdir(parents=True)
    (store.root / "snapshots" / "aiter_jit" / KEY / f"{snapshot.sha256()}.json").rename(
        elsewhere / f"{snapshot.sha256()}.json"
    )

    got = store.fetch(AITER_JIT, OTHER_KEY, tmp_path / "private")

    assert got.snapshot is None
    assert any("the list is for another kind or key than the directory it is in" in p for p in got.problems)


def test_a_list_that_names_a_file_its_kind_does_not_admit_is_refused_even_when_its_hash_is_right(
    store, tmp_path
) -> None:
    """The name is the hash of the bytes, so an attacker who writes both passes the hash check: the kind's own list of
    admitted paths is what stops ``../x`` and a ``.py`` from being materialised in the test's cache directory."""
    raw = json.dumps(
        {
            "schema": jit_store.SNAPSHOT_SCHEMA,
            "kind": "aiter_jit",
            "key": KEY,
            "parent": None,
            "files": {"evil.py": {"sha256": "c" * 64, "size": 1}},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    directory = store.root / "snapshots" / "aiter_jit" / KEY
    directory.mkdir(parents=True)
    (directory / f"{hashlib.sha256(raw).hexdigest()}.json").write_bytes(raw)

    got = store.fetch(AITER_JIT, KEY, tmp_path / "private")

    assert got.snapshot is None and any("evil.py is not a file the aiter_jit cache admits" in p for p in got.problems)


def test_a_list_in_another_spelling_than_the_canonical_one_is_refused(store, tmp_path) -> None:
    snapshot = _publish(store, tmp_path, {"module_a.so": MODULE})
    padded = json.dumps(snapshot.document(), indent=2).encode()
    directory = store.root / "snapshots" / "aiter_jit" / KEY
    (directory / f"{hashlib.sha256(padded).hexdigest()}.json").write_bytes(padded)

    got = store.fetch(AITER_JIT, KEY, tmp_path / "private")

    assert got.snapshot == snapshot, "the canonical generation is still served"
    assert any("the list is not in its canonical form" in problem for problem in got.problems)


def test_a_contribution_whose_list_is_not_the_one_the_result_signed_is_not_published(store, tmp_path) -> None:
    staged, snapshot = _stage(tmp_path / "s", {"module_a.so": MODULE})

    with pytest.raises(SnapshotInvalid, match="is not the one whose hash the result signed"):
        store.publish(staged, "f" * 64)

    assert not (store.root / "snapshots").exists() and not (store.root / "blobs").exists()
    assert snapshot.sha256() != "f" * 64


def test_a_listed_file_that_is_neither_stored_nor_staged_is_refused_and_nothing_is_added(store, tmp_path) -> None:
    staged, snapshot = _stage(tmp_path / "s", {"module_a.so": MODULE, "module_b.so": b"two"})
    (staged / "blobs" / hashlib.sha256(b"two").hexdigest()).unlink()

    with pytest.raises(SnapshotInvalid, match="module_b.so is neither stored nor staged"):
        store.publish(staged, snapshot.sha256())

    assert not (store.root / "snapshots").exists(), "a list is visible only once every blob it names is stored"


def test_a_stored_blob_is_never_replaced_and_publishing_a_list_again_is_a_success(store, tmp_path) -> None:
    snapshot = _publish(store, tmp_path, {"module_a.so": MODULE}, name="first")
    before = _blob_of(store, MODULE).stat()
    staged, again = _stage(tmp_path / "second", {"module_a.so": MODULE})

    published = store.publish(staged, again.sha256())

    after = _blob_of(store, MODULE).stat()
    assert published.existed and published.new_blobs == 0 and again.sha256() == snapshot.sha256()
    assert (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)


def test_a_damaged_stored_blob_is_repaired_by_the_verified_bytes_of_the_same_name_and_only_by_them(
    store, tmp_path
) -> None:
    """A tampered blob would otherwise stay in the cache for good and every later test would pay to find it out. The staged
    bytes are hashed against the name before they are stored, so a contributor cannot replace a blob with other content."""
    _publish(store, tmp_path, {"module_a.so": MODULE}, name="first")
    blob = _blob_of(store, MODULE)
    blob.chmod(0o644)
    blob.write_bytes(bytes(reversed(MODULE)))  # the same length: a size check alone would not see it
    forged, snapshot = _stage(tmp_path / "forged", {"module_a.so": MODULE}, parent="d" * 64)
    (forged / "blobs" / hashlib.sha256(MODULE).hexdigest()).write_bytes(b"\x7fELF forged....")

    with pytest.raises(SnapshotInvalid, match="module_a.so: the bytes are not the 16 bytes whose hash is listed"):
        store.publish(forged, snapshot.sha256())
    assert blob.read_bytes() == bytes(reversed(MODULE)), "forged bytes replace nothing"
    assert store.fetch(AITER_JIT, KEY, tmp_path / "private").snapshot is None

    honest, snapshot = _stage(tmp_path / "honest", {"module_a.so": MODULE}, parent="d" * 64)
    published = store.publish(honest, snapshot.sha256())

    assert published.new_blobs == 1 and blob.read_bytes() == MODULE
    assert store.fetch(AITER_JIT, KEY, tmp_path / "private2").snapshot is not None


def test_a_stored_blob_of_another_size_that_is_not_staged_is_a_refusal_not_a_silent_reuse(store, tmp_path) -> None:
    first = _publish(store, tmp_path, {"module_a.so": MODULE}, name="first")
    blob = _blob_of(store, MODULE)
    blob.chmod(0o644)
    blob.write_bytes(b"short")
    staged, extended = _stage(
        tmp_path / "second", {"module_a.so": MODULE, "module_b.so": b"two"}, parent=first.sha256()
    )
    (staged / "blobs" / hashlib.sha256(MODULE).hexdigest()).unlink()  # taken from the cache, so not staged again

    with pytest.raises(SnapshotInvalid, match=f"module_a.so: the stored blob is not {len(MODULE)} bytes"):
        store.publish(staged, extended.sha256())


def test_a_generation_that_extends_another_needs_only_the_files_the_store_does_not_hold(store, tmp_path) -> None:
    first = _publish(store, tmp_path, {"module_a.so": MODULE}, name="first")
    staged, extended = _stage(
        tmp_path / "second", {"module_a.so": MODULE, "module_b.so": b"two"}, parent=first.sha256()
    )
    (staged / "blobs" / hashlib.sha256(MODULE).hexdigest()).unlink()  # the seed's file is not staged again

    published = store.publish(staged, extended.sha256())

    assert (published.new_blobs, published.new_bytes, published.existed) == (1, 3, False)
    assert store.fetch(AITER_JIT, KEY, tmp_path / "private").snapshot == extended


def test_a_snapshot_over_the_size_a_snapshot_may_have_is_refused(store, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(jit_store, "MAX_SNAPSHOT_BYTES", 5)
    staged, snapshot = _stage(tmp_path / "s", {"module_a.so": MODULE})

    with pytest.raises(SnapshotInvalid, match="more bytes than a snapshot may hold"):
        store.publish(staged, snapshot.sha256())


HASH_DIR = "0123456789abcdef0123456789abcdef"


def _triton_files(group: dict[str, str]) -> dict[str, bytes]:
    """A Triton kernel as the cache stores it: its products, and its group naming them relative to the cache directory."""
    files = {f"{HASH_DIR}/{name}": f"{name} bytes".encode() for name in PRODUCTS}
    files[f"{HASH_DIR}/__grp__kernel.json"] = json.dumps({"child_paths": group}).encode()
    return files


@pytest.mark.parametrize("path", ["/etc/passwd", f"../{HASH_DIR}/kernel.json", f"{HASH_DIR}/kernel.pkl"])
def test_a_stored_group_that_names_a_file_outside_what_the_cache_holds_drops_the_snapshot_whole(
    store, tmp_path, path
) -> None:
    _publish(store, tmp_path, _triton_files({"kernel.json": path}), kind=TRITON)

    got = store.fetch(TRITON, KEY, tmp_path / "private")

    assert got.snapshot is None
    assert any(
        "__grp__kernel.json: kernel.json: " in problem and "is not a file of the triton cache" in problem
        for problem in got.problems
    )
    assert [p for p in (tmp_path / "private").rglob("*") if p.is_file()] == [], "the files that did verify go too"


def test_a_stored_group_of_names_is_copied_as_it_is_and_triton_finds_the_kernel_in_the_new_directory(
    store, tmp_path
) -> None:
    names = sorted(PRODUCTS)
    files = {f"{HASH_DIR}/{name}": f"{name} bytes".encode() for name in PRODUCTS}
    files[f"{HASH_DIR}/__grp__kernel.json"] = json.dumps({"child_paths": names}).encode()
    _publish(store, tmp_path, files, kind=TRITON)
    private = tmp_path / "another" / "triton"

    got = store.fetch(TRITON, KEY, private)

    assert got.snapshot is not None and got.problems == ()
    assert get_group(private, HASH_DIR, release="current") == {
        name: f"{private}/{HASH_DIR}/{name}" for name in PRODUCTS
    }
