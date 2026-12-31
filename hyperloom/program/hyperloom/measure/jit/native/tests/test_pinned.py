# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The bytes a native build is known by, stated as literals: the key of its inputs, the digest of its changed sources,
its record as the store holds and signs it, and where the store keeps each of them. A store written by one release is
read by the next, so none of these may move."""

from __future__ import annotations

import hashlib
import stat
from pathlib import Path

from hyperloom.measure import signing
from hyperloom.measure.jit.native.key import BuildInputs, native_digest
from hyperloom.measure.jit.native.laying import manifest_sha256
from hyperloom.measure.jit.native.needs import EnvEntry
from hyperloom.measure.jit.native.record import BuildRecord, OutputFile
from hyperloom.measure.jit.native.store import BuildStore
from hyperloom.measure.jit.native.trust import Signer, Trust, TrustedKey
from hyperloom.measure.jit.store import BLOBS_DIR

A, C, D, E, F = ("a" * 64, "c" * 64, "d" * 64, "e" * 64, "f" * 64)
INPUTS = BuildInputs(f"sha256:{A}", f"sha256:{C}", "fakepkg", "gfx942", E, "fake/1 -DX='a b'")
INPUTS_SHA256 = "09b087e57cdc681b3cb304808f7c120ec663d7bd9f8b79ea29beb202be3c6c09"
_INPUTS_JSON = (
    f'{{"builder_image":"sha256:{C}","component":"fakepkg","gfx":"gfx942","image":"sha256:{A}",'
    f'"native_digest":"{E}","recipe_version":"fake/1 -DX=\'a b\'","schema":"hyperloom.native-build/v1"}}'
)
READY = BuildRecord(
    key=INPUTS_SHA256,
    inputs=INPUTS,
    status="ready",
    outputs=(OutputFile("fakepkg/kernel.so", D, 38, "0755"), OutputFile("fakepkg/data.so", F, 0, "0644")),
    toolchain={"compiler": "fake", "env_CC": "gcc", "isolation": "uid+netns"},
    built_at="2026-11-02T00:00:00Z",
    build_seconds=1.5,
    wall_seconds=2.0,
)
READY_JSON = (
    f'{{"build_seconds":1.5,"built_at":"2026-11-02T00:00:00Z","failure":"","inputs":{_INPUTS_JSON},"key":"{INPUTS_SHA256}",'
    f'"outputs":[{{"mode":"0755","path":"fakepkg/kernel.so","sha256":"{D}","size":38}},'
    f'{{"mode":"0644","path":"fakepkg/data.so","sha256":"{F}","size":0}}],'
    '"schema":"hyperloom.native-build-record/v1","status":"ready",'
    '"toolchain":{"compiler":"fake","env_CC":"gcc","isolation":"uid+netns"},"wall_seconds":2.0}'
)
FAILED = BuildRecord(
    key=INPUTS_SHA256,
    inputs=INPUTS,
    status="failed",
    outputs=(),
    toolchain={},
    built_at="2026-11-02T00:00:00Z",
    build_seconds=0.0,
    wall_seconds=12.125,
    failure="compile_error: the compile exited 1: src/kernel.c:1: error: stop",
)
FAILED_JSON = (
    '{"build_seconds":0.0,"built_at":"2026-11-02T00:00:00Z",'
    '"failure":"compile_error: the compile exited 1: src/kernel.c:1: error: stop",'
    f'"inputs":{_INPUTS_JSON},"key":"{INPUTS_SHA256}","outputs":[],"schema":"hyperloom.native-build-record/v1",'
    '"status":"failed","toolchain":{},"wall_seconds":12.125}'
)


def test_the_key_is_the_hash_of_the_inputs_document() -> None:
    assert INPUTS.document() == {
        "schema": "hyperloom.native-build/v1",
        "image": f"sha256:{A}",
        "builder_image": f"sha256:{C}",
        "component": "fakepkg",
        "gfx": "gfx942",
        "native_digest": E,
        "recipe_version": "fake/1 -DX='a b'",
    }
    assert INPUTS.key == INPUTS_SHA256 == hashlib.sha256(_INPUTS_JSON.encode()).hexdigest()


def test_the_native_digest_of_a_changed_an_added_and_a_removed_file(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/kernel.c").write_text("int kernel(void) { return 1; }\n")
    (tmp_path / "src/old.c").write_text("old\n")
    entries = (
        EnvEntry("src/kernel.c", "upsert", A, "0644"),
        EnvEntry("src/new.sh", "upsert", "b" * 64, "0755"),
        EnvEntry("src/old.c", "delete"),
    )

    assert native_digest(entries, tmp_path) == "fc6950b2f772d72dda9bc928959448e57ffa4b42668832cecda8afa400b64828"
    assert native_digest((), tmp_path) == "40b1a9234ac883f182ff4fd062a0f619ff02c94d8a5caeefe58f7a0fe9015df4"


def test_a_record_is_its_canonical_json_and_the_sheet_names_the_hash_of_it() -> None:
    assert READY.to_bytes() == READY_JSON.encode()
    assert FAILED.to_bytes() == FAILED_JSON.encode()
    assert manifest_sha256(READY) == "a9bea371d2a12489f20eb77b8076626b8289046b425eefc528a7d3538bbf88aa"
    assert manifest_sha256(FAILED) == "71cd28b0942cfb2dae064722dddd2ec4f879be199c3ce3e25339d28e398a29c6"
    assert (BuildRecord.parse(READY.to_bytes()), BuildRecord.parse(FAILED.to_bytes())) == (READY, FAILED)


def test_the_store_keeps_an_entry_its_signature_its_log_and_its_blobs_where_a_reader_looks(tmp_path: Path) -> None:
    key = signing.generate_private_key()
    store = BuildStore(tmp_path / "store", Trust((TrustedKey(signing.public_key_pem(key), 1),), 1))
    payload = b"\x7fELF payload"
    record = BuildRecord(
        key=INPUTS_SHA256,
        inputs=INPUTS,
        status="ready",
        outputs=(
            OutputFile("fakepkg/kernel.so", hashlib.sha256(payload).hexdigest(), len(payload), "0755"),
            OutputFile("fakepkg/data.so", hashlib.sha256(b"").hexdigest(), 0, "0644"),
        ),
        toolchain={},
        built_at="2026-11-02T00:00:00Z",
        build_seconds=1.5,
        wall_seconds=2.0,
    )
    staging = tmp_path / "staging"
    (staging / BLOBS_DIR).mkdir(parents=True)
    for data in (payload, b""):
        (staging / BLOBS_DIR / hashlib.sha256(data).hexdigest()).write_bytes(data)
    log = "\u20ac" + "x" * (256 * 1024)

    store.publish(record, staging, log, Signer(key))

    entry = tmp_path / "store" / "builds" / "fakepkg" / INPUTS_SHA256
    assert store.entry_dir(INPUTS) == store.entry_dir_of("fakepkg", INPUTS_SHA256) == entry
    assert store.lock_path(INPUTS) == tmp_path / "store" / f".{INPUTS_SHA256}.lock"
    raw = (entry / "manifest.json").read_bytes()
    assert raw == record.to_bytes()
    assert signing.verify(raw, (entry / "manifest.sig").read_text("ascii"), signing.public_key_pem(key))
    assert (entry / "log.txt").read_bytes() == b"x" * (256 * 1024), "the last 256 KiB of the log"
    for output in record.outputs:
        assert store.holds(output.sha256)
        assert (tmp_path / "store" / "blobs" / output.sha256[:2] / output.sha256).is_file()
    assert sorted(path.name for path in (tmp_path / "store").iterdir()) == ["blobs", "builds"], "nothing is left over"

    store.fetch(record, tmp_path / "out")

    fetched = {path.name: stat.S_IMODE(path.stat().st_mode) for path in (tmp_path / "out" / "fakepkg").iterdir()}
    assert fetched == {"kernel.so": 0o700, "data.so": 0o600}
