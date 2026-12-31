# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What :func:`store_attachment` refuses to keep, and that refused bytes never reach the blob store."""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import AttachmentRef
from hyperloom.contracts.toolbox import RejectionCode, RequestRejected
from hyperloom.measure import hosted_spec
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.toolbox import attachments
from hyperloom.toolbox.attachments import store_attachment


def _tar(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _refused(blobs: LocalBlobStore, attachment_id: str, kind: str, data: bytes) -> RequestRejected:
    with pytest.raises(RequestRejected) as refused:
        store_attachment(blobs, attachment_id, kind, data)  # type: ignore[arg-type]
    assert not list(Path(blobs.root).rglob("*")), "refused bytes are not stored"
    return refused.value


def test_a_file_and_a_directory_are_kept_under_the_sha256_of_their_bytes(tmp_path: Path) -> None:
    blobs = LocalBlobStore(tmp_path / "blobs")
    packed = _tar({"case/input.json": b"{}", "notes.txt": b"n"})

    file_ref = store_attachment(blobs, "note-1", "file", b"hello")
    dir_ref = store_attachment(blobs, "case", "dir", packed)

    assert file_ref == AttachmentRef("note-1", "file", hashlib.sha256(b"hello").hexdigest())
    assert dir_ref == AttachmentRef("case", "dir", hashlib.sha256(packed).hexdigest())
    assert (blobs.get(file_ref.sha256), blobs.get(dir_ref.sha256)) == (b"hello", packed)
    assert store_attachment(blobs, "note-1", "file", b"hello") == file_ref


def test_a_kind_that_is_neither_a_file_nor_a_directory_is_refused_before_anything_else_is_looked_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(attachments, "MAX_ATTACHMENT_BYTES", 4)

    refused = _refused(LocalBlobStore(tmp_path / "blobs"), "../x", "link", b"12345")

    assert (refused.reason, refused.code) == (
        "an attachment kind must be 'file' or 'dir', got 'link'",
        RejectionCode.INVALID_REQUEST,
    )


def test_bytes_past_the_cap_are_refused_before_their_id_is_looked_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(attachments, "MAX_ATTACHMENT_BYTES", 4)

    refused = _refused(LocalBlobStore(tmp_path / "blobs"), "../x", "file", b"12345")

    assert (refused.reason, refused.code) == (
        "attachment ../x is 5 bytes, the cap is 4",
        RejectionCode.ATTACHMENT_TOO_LARGE,
    )


def test_an_id_the_sheet_would_refuse_is_refused_with_the_pattern_it_must_match(tmp_path: Path) -> None:
    refused = _refused(LocalBlobStore(tmp_path / "blobs"), "../x", "file", b"hello")

    assert refused.code == RejectionCode.INVALID_REQUEST
    assert refused.reason.startswith("attachment id '../x' must match ")


def test_a_directory_that_is_no_uncompressed_tar_is_unreadable(tmp_path: Path) -> None:
    blobs = LocalBlobStore(tmp_path / "blobs")

    not_a_tar = _refused(blobs, "case", "dir", b"this is not a tar archive")
    compressed = _refused(blobs, "case", "dir", gzip.compress(_tar({"a": b"x"})))

    assert not_a_tar.code == compressed.code == RejectionCode.ATTACHMENT_UNREADABLE
    assert not_a_tar.reason == "attachment case: not an uncompressed tar (ReadError)"


def test_a_directory_with_an_entry_that_leaves_it_is_unsafe(tmp_path: Path) -> None:
    refused = _refused(LocalBlobStore(tmp_path / "blobs"), "case", "dir", _tar({"../escape": b"x"}))

    assert refused.code == RejectionCode.ATTACHMENT_UNSAFE and "escape" in refused.reason


def test_a_directory_that_expands_past_the_cap_is_refused_as_the_sheet_refuses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packed = _tar({"a.bin": b"x" * 64})
    monkeypatch.setattr(hosted_spec, "MAX_ATTACHMENT_BYTES", 16)

    refused = _refused(LocalBlobStore(tmp_path / "blobs"), "case", "dir", packed)

    assert (refused.reason, refused.code) == (
        "attachment case expands past 16 bytes",
        RejectionCode.ATTACHMENT_TOO_LARGE,
    )


class _Misaddressing:
    """A blob store that answers a put with another address than the data's."""

    def put(self, data: bytes) -> str:
        return "0" * 64


def test_a_blob_store_that_answers_another_address_than_the_data_s_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="an address that is not the sha256 of the data"):
        store_attachment(_Misaddressing(), "note-1", "file", b"hello")
