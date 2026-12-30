# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a reader of the build store refuses and how it says so: an entry the store cannot prove, a build a sheet names
that is not the one stored, a trust file that cannot be used, and inputs outside their schema."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from hyperloom.measure import signing
from hyperloom.measure.docs import DocumentError
from hyperloom.measure.jit.native import store as store_module
from hyperloom.measure.jit.native.config import (
    BUILD_STORE_ENV,
    BUILD_TRUST_ENV,
    BuildStoreConfigError,
    store_from_environment,
    trust_from_file,
)
from hyperloom.measure.jit.native.key import BuildInputs
from hyperloom.measure.jit.native.laying import NativeLayError, SheetBuilds, manifest_sha256, sheet_builds
from hyperloom.measure.jit.native.needs import BuildRef
from hyperloom.measure.jit.native.record import EXECUTABLE, FAILED, PLAIN, READY, RECORD_FILES, BuildRecord, OutputFile
from hyperloom.measure.jit.native.store import BuildInfraError, BuildStore
from hyperloom.measure.jit.native.trust import BuildRefused, Refusal, Signer, Trust, TrustedKey
from hyperloom.measure.jit.store import BLOBS_DIR

IMAGE = "sha256:" + "a" * 64
OTHER_IMAGE = "sha256:" + "d" * 64
INPUTS = BuildInputs(IMAGE, "sha256:" + "c" * 64, "fakepkg", "gfx942", "e" * 64, "fake/1")
OTHER = replace(INPUTS, native_digest="f" * 64)
PAYLOAD = b"\x7fELF payload"
SHA = hashlib.sha256(PAYLOAD).hexdigest()
MANIFEST, SIGNATURE = RECORD_FILES[READY]


@dataclass
class Shop:
    """A store, the key its entries are signed with, and entries published into it."""

    tmp: Path
    key: object = field(default_factory=signing.generate_private_key)

    def __post_init__(self) -> None:
        self.root = self.tmp / "store"
        self.store = BuildStore(self.root, Trust((TrustedKey(signing.public_key_pem(self.key), 1),), 1))

    def record(self, inputs: BuildInputs = INPUTS, path: str = "fakepkg/kernel.so", mode: str = EXECUTABLE):
        status = READY if path else FAILED
        outputs = (OutputFile(path, SHA, len(PAYLOAD), mode),) if path else ()
        failure = "" if path else "compile_error: the compile exited 1"
        return BuildRecord(inputs.key, inputs, status, outputs, {}, "2026-11-02T00:00:00Z", 1.5, 2.0, failure)

    def publish(self, record: BuildRecord, *, staged: bool = True) -> BuildRecord:
        staging = self.tmp / f"staging-{record.key[:8]}-{record.status}"
        (staging / BLOBS_DIR).mkdir(parents=True, exist_ok=True)
        if staged:
            (staging / BLOBS_DIR / SHA).write_bytes(PAYLOAD)
        self.store.publish(record, staging, "log", Signer(self.key))
        return record

    def named(self, record: BuildRecord, root_id: str = "fakepkg", image: str = IMAGE) -> SheetBuilds:
        return SheetBuilds(self.store, {root_id: BuildRef(root_id, record.key, manifest_sha256(record))}, image)


@pytest.fixture
def shop(tmp_path: Path) -> Shop:
    return Shop(tmp_path)


def _refused(reason: Refusal, detail: str, call) -> None:
    with pytest.raises(BuildRefused) as caught:
        call()
    assert caught.value.reason is reason and str(caught.value) == f"{reason.value}: {detail}"


# --- the store -------------------------------------------------------------------------------------------------------


def test_an_entry_that_is_not_a_directory_is_refused(shop: Shop) -> None:
    shop.store.entry_dir(INPUTS).parent.mkdir(parents=True)
    shop.store.entry_dir(INPUTS).write_text("not an entry")

    _refused(Refusal.RECORD_INVALID, "the entry is not a directory", lambda: shop.store.read(INPUTS))


def test_a_record_that_is_a_link_is_refused_unread(shop: Shop) -> None:
    shop.publish(shop.record())
    manifest = shop.store.entry_dir(INPUTS) / MANIFEST
    elsewhere = shop.tmp / "elsewhere.json"
    elsewhere.write_bytes(manifest.read_bytes())
    manifest.unlink()
    manifest.symlink_to(elsewhere)

    with pytest.raises(BuildRefused) as caught:
        shop.store.read(INPUTS)

    assert caught.value.reason is Refusal.RECORD_INVALID


@pytest.mark.parametrize(
    ("changed", "says"),
    [
        (
            {"schema": "hyperloom.native-build-record/v0"},
            "record.schema: must be one of hyperloom.native-build-record/v1",
        ),
        ({"key": "K" * 64}, "record.key: does not match [0-9a-f]{64}"),
        ({"status": "built"}, "record.status: must be one of ready, failed"),
        ({"inputs": {**INPUTS.document(), "gfx": ""}}, "record.inputs: record.inputs.gfx: expected a non-empty string"),
        (
            {"outputs": [{"path": "../kernel.so", "sha256": SHA, "size": 1, "mode": "0755"}]},
            "record.outputs[0].path: must be a relative path without '..', '.' or empty segments",
        ),
        (
            {"outputs": [{"path": "kernel.so", "sha256": "short", "size": 1, "mode": "0755"}]},
            "record.outputs[0].sha256: does not match [0-9a-f]{64}",
        ),
        (
            {"outputs": [{"path": "kernel.so", "sha256": SHA, "size": 1, "mode": "0777"}]},
            "record.outputs[0].mode: must be one of 0755, 0644",
        ),
        ({"build_seconds": -1}, "record.build_seconds: must be at least 0"),
        ({"toolchain": {"compiler": 1}}, "record.toolchain.compiler: expected a string"),
        ({"extra": 1}, "record: unknown key 'extra'"),
    ],
    ids=["schema", "key", "status", "inputs", "path", "sha256", "mode", "seconds", "toolchain", "unknown-field"],
)
def test_a_signed_record_outside_the_schema_is_refused(shop: Shop, changed: dict[str, object], says: str) -> None:
    entry = shop.store.entry_dir(INPUTS)
    entry.mkdir(parents=True)
    raw = json.dumps({**shop.record().document(), **changed}).encode()
    (entry / MANIFEST).write_bytes(raw)
    (entry / SIGNATURE).write_bytes(Signer(shop.key).sign(raw))

    _refused(Refusal.RECORD_INVALID, says, lambda: shop.store.read(INPUTS))


def test_a_signature_that_is_not_text_is_refused_as_a_bad_signature(shop: Shop) -> None:
    shop.publish(shop.record())
    signature = shop.store.entry_dir(INPUTS) / SIGNATURE
    os.chmod(signature, 0o600)
    signature.write_bytes(b"\xff\xfe")

    _refused(Refusal.BAD_SIGNATURE, "the signature is not base64 text", lambda: shop.store.read(INPUTS))


def test_an_output_that_was_not_staged_is_the_machines_failure_and_stores_nothing(shop: Shop) -> None:
    with pytest.raises(BuildInfraError) as failed:
        shop.publish(shop.record(), staged=False)

    assert str(failed.value) == "an output could not be stored: fakepkg/kernel.so is neither stored nor staged"
    assert shop.store.read(INPUTS) is None
    assert [path.name for path in shop.root.iterdir()] == ["builds"], "the incoming directory is removed"


def test_an_entry_that_cannot_be_written_whole_is_the_machines_failure_and_leaves_no_part(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(directory: Path) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(store_module, "fsync_directory", failing)
    with pytest.raises(BuildInfraError, match="the store could not be written: OSError"):
        shop.publish(shop.record())
    monkeypatch.undo()

    assert list(shop.store.entry_dir(INPUTS).parent.iterdir()) == [], "neither the entry nor its unfinished copy"
    assert shop.store.read(INPUTS) is None


def test_the_ready_builds_of_an_image_are_the_ones_the_store_can_prove(shop: Shop) -> None:
    ready = shop.publish(shop.record())
    shop.publish(shop.record(OTHER, path=""))
    shop.publish(shop.record(replace(INPUTS, image_digest=OTHER_IMAGE)))
    tampered = shop.publish(shop.record(replace(INPUTS, gfx_arch="gfx950")))
    signature = shop.store.entry_dir(tampered.inputs) / SIGNATURE
    os.chmod(signature, 0o600)
    signature.write_bytes(b"AAAA")
    (shop.store.entry_dir(INPUTS).parent / "not-an-entry").write_text("")

    assert list(shop.store.ready_records("fakepkg", IMAGE)) == [ready]
    assert list(shop.store.ready_records("otherpkg", IMAGE)) == []


# --- the builds a sheet names ----------------------------------------------------------------------------------------


def _unlaid(message: str, call) -> None:
    with pytest.raises(NativeLayError) as caught:
        call()
    assert str(caught.value) == message


def test_a_sheet_that_names_builds_needs_a_store_and_one_that_names_none_reads_nothing(shop: Shop) -> None:
    ref = BuildRef("fakepkg", INPUTS.key, "0" * 64)

    assert sheet_builds((), None, IMAGE) is None and sheet_builds((), shop.store, IMAGE) is None
    _unlaid(
        "the sheet names native builds and this runner is given no build store (HYPERLOOM_BUILD_STORE and "
        "HYPERLOOM_BUILD_TRUST)",
        lambda: sheet_builds((ref,), None, IMAGE),
    )
    assert isinstance(sheet_builds((ref,), shop.store, IMAGE), SheetBuilds)


def test_the_build_a_sheet_names_is_read_proven_and_fetched(shop: Shop) -> None:
    record = shop.publish(shop.record())
    builds = shop.named(record)

    assert builds.record("fakepkg", "fakepkg") == builds.executable_record("fakepkg") == record
    builds.fetch(record, shop.tmp / "site")
    assert (shop.tmp / "site" / "fakepkg" / "kernel.so").read_bytes() == PAYLOAD
    module = shop.publish(shop.record(OTHER, path="module_gemm.so", mode=PLAIN))
    assert shop.named(module).module_record("fakepkg") == module


def test_a_root_the_sheet_names_no_build_for_is_refused(shop: Shop) -> None:
    builds = shop.named(shop.publish(shop.record()))

    _unlaid("other: a runtime root whose build the sheet does not name", lambda: builds.record("other", "fakepkg"))


def test_a_named_build_the_store_does_not_hold_as_a_ready_entry_is_refused(shop: Shop) -> None:
    record, key = shop.record(), INPUTS.key
    builds = shop.named(record)
    _unlaid(f"fakepkg: the build {key} is not in the store", lambda: builds.record("fakepkg", "fakepkg"))

    entry = shop.store.entry_dir(INPUTS)
    entry.parent.mkdir(parents=True)
    entry.write_text("not an entry")
    with pytest.raises(NativeLayError, match=f"fakepkg: the build {key} is not a directory: "):
        builds.record("fakepkg", "fakepkg")

    entry.unlink()
    shop.publish(shop.record(path=""))
    with pytest.raises(NativeLayError, match=f"fakepkg: the build {key} has no ready manifest: "):
        builds.record("fakepkg", "fakepkg")


def test_a_named_build_the_store_refuses_is_refused_with_its_reason(shop: Shop) -> None:
    record = shop.publish(shop.record())
    signature = shop.store.entry_dir(INPUTS) / SIGNATURE
    os.chmod(signature, 0o600)
    signature.write_bytes(b"AAAA")

    _unlaid(
        f"fakepkg: the stored build {record.key} is refused: bad_signature: no trusted key signed the record",
        lambda: shop.named(record).record("fakepkg", "fakepkg"),
    )


def test_an_entry_that_holds_another_keys_build_is_refused(shop: Shop) -> None:
    record = shop.publish(shop.record())
    moved = shop.store.entry_dir(OTHER)
    shutil.copytree(shop.store.entry_dir(INPUTS), moved)
    named = SheetBuilds(shop.store, {"fakepkg": BuildRef("fakepkg", OTHER.key, manifest_sha256(record))}, IMAGE)

    _unlaid(
        f"fakepkg: the stored build {OTHER.key} is the build {record.key} of fakepkg",
        lambda: named.record("fakepkg", "fakepkg"),
    )
    shutil.rmtree(shop.store.entry_dir(INPUTS))
    _unlaid(f"fakepkg: the stored build {OTHER.key} is not a ready build", lambda: named.record("fakepkg", "fakepkg"))


def test_a_build_of_another_image_or_another_manifest_than_the_sheet_names_is_refused(shop: Shop) -> None:
    record = shop.publish(shop.record())
    key, sha256 = record.key, manifest_sha256(record)

    _unlaid(
        f"fakepkg: the stored build {key} was built for {IMAGE}, not {OTHER_IMAGE}",
        lambda: shop.named(record, image=OTHER_IMAGE).record("fakepkg", "fakepkg"),
    )
    other = SheetBuilds(shop.store, {"fakepkg": BuildRef("fakepkg", key, "0" * 64)}, IMAGE)
    _unlaid(
        f"fakepkg: the stored build {key} has the manifest {sha256}, not {'0' * 64}",
        lambda: other.record("fakepkg", "fakepkg"),
    )


def test_outputs_outside_the_place_of_their_root_are_refused(shop: Shop) -> None:
    record = shop.publish(shop.record(mode=PLAIN))
    builds, key = shop.named(record), record.key
    stray = f"fakepkg: the stored build {key} has outputs outside its place: ['fakepkg/kernel.so']"

    _unlaid(stray, lambda: builds.record("fakepkg", "otherpkg"))
    _unlaid(stray, lambda: builds.module_record("fakepkg"))
    _unlaid(
        f"fakepkg: the stored build {key} has outputs that are not executables: ['fakepkg/kernel.so']",
        lambda: builds.executable_record("fakepkg"),
    )


def test_an_executable_root_whose_build_made_no_output_is_refused(shop: Shop) -> None:
    record = shop.publish(replace(shop.record(), outputs=()))

    _unlaid(
        f"fakepkg: the stored build {record.key} has no output",
        lambda: shop.named(record).executable_record("fakepkg"),
    )


def test_outputs_whose_blob_is_gone_cannot_be_laid(shop: Shop) -> None:
    record = shop.publish(shop.record())
    (shop.root / BLOBS_DIR / SHA[:2] / SHA).unlink()

    _unlaid(
        f"the outputs of the build {record.key} cannot be laid: blob_missing: fakepkg/kernel.so: the blob is not in "
        "the store",
        lambda: shop.named(record).fetch(record, shop.tmp / "site"),
    )


# --- the configuration -----------------------------------------------------------------------------------------------


def _trust_file(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "trust.json"
    path.write_text(document if isinstance(document, str) else json.dumps(document), encoding="utf-8")
    return path


def test_a_trust_file_states_the_keys_and_the_minimum_epoch(tmp_path: Path) -> None:
    pem = signing.public_key_pem(signing.generate_private_key())
    path = _trust_file(tmp_path, {"min_epoch": 2, "keys": [{"public_key_pem": pem, "epoch": 3}]})

    assert trust_from_file(path) == Trust((TrustedKey(pem, 3),), 2)
    store = store_from_environment({BUILD_STORE_ENV: f" {tmp_path / 'store'} ", BUILD_TRUST_ENV: str(path)})
    assert store is not None and store.entry_dir(INPUTS) == tmp_path / "store" / "builds" / "fakepkg" / INPUTS.key
    assert store_from_environment({BUILD_STORE_ENV: " ", "OTHER": "x"}) is None


@pytest.mark.parametrize(
    ("document", "says"),
    [
        ({"min_epoch": 1, "keys": []}, "lists no key"),
        ({"min_epoch": 1, "keys": [{"public_key_pem": "pem", "epoch": 1, "extra": 1}]}, "cannot be used: trust.keys"),
        ({"min_epoch": -1, "keys": []}, "cannot be used: trust.min_epoch: must be at least 0"),
        ("not json", "cannot be used: build trust: not valid UTF-8 JSON"),
        (" " * (1024 * 1024 + 1), "is larger than 1048576 bytes"),
    ],
    ids=["no-key", "unknown-field", "negative-epoch", "not-json", "too-large"],
)
def test_a_trust_file_that_cannot_be_used_is_refused_naming_it(tmp_path: Path, document: object, says: str) -> None:
    path = _trust_file(tmp_path, document)

    with pytest.raises(BuildStoreConfigError) as refused:
        trust_from_file(path)

    assert str(refused.value).startswith(f"the build trust file {path} {says}")


def test_a_missing_trust_file_and_a_half_configured_store_are_refused(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"

    with pytest.raises(BuildStoreConfigError, match=f"the build trust file {missing} cannot be used: "):
        trust_from_file(missing)
    for given, lacking in ((BUILD_STORE_ENV, BUILD_TRUST_ENV), (BUILD_TRUST_ENV, BUILD_STORE_ENV)):
        with pytest.raises(BuildStoreConfigError) as refused:
            store_from_environment({given: str(tmp_path)})
        assert str(refused.value) == f"the native build store is half configured: {lacking} is not set"


# --- the inputs ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changed", "says"),
    [
        ({"schema": "hyperloom.native-build/v0"}, "inputs.schema: expected hyperloom.native-build/v1"),
        ({"image": "a" * 64}, "inputs: inputs.image: does not match sha256:[0-9a-f]{64}"),
        ({"builder_image": "sha256:short"}, "inputs: inputs.builder_image: does not match sha256:[0-9a-f]{64}"),
        ({"component": "../escape"}, "inputs: inputs.component: does not match [A-Za-z0-9][A-Za-z0-9._-]{0,63}"),
        ({"native_digest": "E" * 64}, "inputs: inputs.native_digest: does not match [0-9a-f]{64}"),
        ({"gfx": ""}, "inputs: inputs.gfx: expected a non-empty string"),
        ({"recipe_version": 1}, "inputs: inputs.recipe_version: expected a non-empty string"),
        ({"extra": "x"}, "inputs: unknown key 'extra'"),
    ],
    ids=["schema", "image", "builder-image", "component", "native-digest", "gfx", "recipe-version", "unknown"],
)
def test_inputs_outside_their_schema_are_refused_naming_the_field(changed: dict[str, object], says: str) -> None:
    """A field refused while the inputs are read names the document twice, as every release has said it."""
    with pytest.raises(DocumentError) as refused:
        BuildInputs.from_document({**INPUTS.document(), **changed}, "inputs")

    assert str(refused.value) == says
