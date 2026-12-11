# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The image every test of a scriptable session is held to: the last image of the first baseline test of its root,
kept by PRELUDE in the session's blob store (:meth:`QualityReference.establish`) and shipped by every later test
(:meth:`QualityReference.gate`); for the operator's own script, the whole directory the image is written in, which may
hold what the script keeps beside the image or in place of it (:class:`QualityFolder`). The measurement modules load the
main flow's runtime, which the session's command must not, so they are imported where a reference is established or a
gate built.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from hyperloom.contracts.measurement import AttachmentRef, Purpose, TestKind, TestRequest
from hyperloom.contracts.recipe import RecipeError
from hyperloom_common.io import SHARED, atomic_write_json
from hyperloom_multibranch.contracts.toolbox import WorkloadKind

if TYPE_CHECKING:
    from hyperloom.measure.compile import BlobStore
    from hyperloom.measure.points import QualityGate
    from hyperloom_multibranch.scheduling.settings import Workload

__all__ = [
    "QUALITY_REFERENCE_RECORD",
    "QualityFolder",
    "QualityReference",
    "QualityReferenceMissing",
    "session_quality_reference",
]

#: The file, in the toolbox's directory, that records the session's quality reference.
QUALITY_REFERENCE_RECORD = "quality_reference.json"
_SHA256 = "sha256"


class QualityReferenceMissing(RecipeError):
    """A test would compare with the session's quality reference before PRELUDE established it."""


class QualityReference:
    """The quality reference of the scriptable session whose record is ``record``: the image."""

    _kind: Literal["file", "dir"] = "file"

    def __init__(self, record: Path) -> None:
        self._record = Path(record)
        self._reference: AttachmentRef | None = None

    def gate(self, request: TestRequest) -> QualityGate | None:
        """How ``request``'s quality gate runs: none for a profile, establishing the reference for a baseline test,
        against the recorded reference for any other.

        Raises:
            QualityReferenceMissing: When the session has recorded no reference yet.
        """
        from hyperloom.measure.accuracy import QUALITY_REFERENCE_ID
        from hyperloom.measure.points import QualityGate

        if request.kind is TestKind.PROFILE:
            return None
        if request.purpose is Purpose.BASELINE:
            return QualityGate()
        if self._reference is None and self._record.is_file():
            sha256 = json.loads(self._record.read_text(encoding="utf-8"))[_SHA256]
            self._reference = AttachmentRef(QUALITY_REFERENCE_ID, self._kind, sha256)
        if self._reference is None:
            raise QualityReferenceMissing("the session's quality reference is not established yet")
        return QualityGate(self._reference)

    def establish(self, landed: Iterable[Path], blobs: BlobStore) -> AttachmentRef:
        """Keep and record the reference the first of the baseline tests that ``landed`` in those directories left.

        Raises:
            QualityReferenceMissing: When none of them left one.
        """
        from hyperloom.measure.accuracy import QUALITY_REFERENCE_ID
        from hyperloom_multibranch.toolbox.attachments import store_attachment

        content = self._content([Path(directory) for directory in landed])
        reference = store_attachment(blobs, QUALITY_REFERENCE_ID, self._kind, content)
        atomic_write_json(self._record, {_SHA256: reference.sha256}, options=SHARED)
        self._reference = reference
        return reference

    def _content(self, landed: list[Path]) -> bytes:
        from hyperloom.measure.accuracy import QUALITY_REFERENCE_FILE

        found = next((path for path in (d / QUALITY_REFERENCE_FILE for d in landed) if path.is_file()), None)
        if found is None:
            raise QualityReferenceMissing(f"no baseline test left {QUALITY_REFERENCE_FILE}: the script saved no image")
        return found.read_bytes()


class QualityFolder(QualityReference):
    """The quality reference of a session of the operator's own script: the directory its image is written in, where
    the script may keep its reference beside the path it is given (``reference.png.npz``), or in place of it."""

    _kind = "dir"

    def _content(self, landed: list[Path]) -> bytes:
        from hyperloom.measure.accuracy import QUALITY_REFERENCE_FILE

        folders = (d / QUALITY_REFERENCE_FILE.parent for d in landed)
        folder = next((path for path in folders if path.is_dir() and any(path.iterdir())), None)
        if folder is None:
            raise QualityReferenceMissing(
                f"no baseline test left {QUALITY_REFERENCE_FILE} or files in {QUALITY_REFERENCE_FILE.parent}/: the"
                " script saved no image"
            )
        return _packed(folder)


def _packed(folder: Path) -> bytes:
    """``folder``'s entries as an uncompressed tar, the same bytes for the same files: their times and owners left out."""

    def normalised(member: tarfile.TarInfo) -> tarfile.TarInfo:
        member.mtime, member.uid, member.gid, member.uname, member.gname = 0, 0, 0, "", ""
        return member

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for entry in sorted(folder.iterdir()):
            archive.add(entry, arcname=entry.name, filter=normalised)
    return buffer.getvalue()


def session_quality_reference(toolbox_dir: Path, workload: Workload) -> QualityReference | None:
    """The quality reference of a ``workload`` session with ``toolbox_dir``: a :class:`QualityFolder` for the
    operator's own script, the image for the script a framework ships, ``None`` unless the workload is scriptable."""
    if workload.kind is not WorkloadKind.SCRIPTABLE:
        return None
    reference = QualityReference if workload.operator is None else QualityFolder
    return reference(toolbox_dir / QUALITY_REFERENCE_RECORD)
