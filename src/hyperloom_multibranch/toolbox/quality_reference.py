# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The image every test of a scriptable session is held to: the one a baseline test of its root made.

A scriptable test's accuracy is its round's image-quality gate (``hyperloom.measure.accuracy``). Every root test PRELUDE
measures establishes the reference instead of comparing with it: its script saves its last image, which the test's
signed result carries back at :data:`~hyperloom.measure.accuracy.QUALITY_REFERENCE_FILE` below its output. Once the
baseline is anchored, PRELUDE keeps the image of the first of its tests in the session's blob store and records it in
the toolbox's directory (:meth:`QualityReference.establish`); every later test ships that image and compares with it
(:meth:`QualityReference.gate`). A resumed session reads the record back. A profile runs no gate.

The session's command imports this module, and must load none of the main flow's runtime, which the measurement
modules do: they are imported where a reference is established or a gate built.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from hyperloom.contracts.measurement import AttachmentRef, Purpose, TestKind, TestRequest
from hyperloom.contracts.recipe import RecipeError
from hyperloom_common.io import SHARED, atomic_write_json
from hyperloom_multibranch.contracts.toolbox import WorkloadKind

if TYPE_CHECKING:
    from hyperloom.measure.compile import BlobStore
    from hyperloom.measure.points import QualityGate

__all__ = ["QUALITY_REFERENCE_RECORD", "QualityReference", "QualityReferenceMissing", "session_quality_reference"]

#: The file, in the toolbox's directory, that records the session's quality reference.
QUALITY_REFERENCE_RECORD = "quality_reference.json"
_SHA256 = "sha256"


class QualityReferenceMissing(RecipeError):
    """A test would compare with the session's quality reference before PRELUDE established it."""


class QualityReference:
    """The quality reference of the scriptable session whose record is ``record``."""

    def __init__(self, record: Path) -> None:
        self._record = Path(record)
        self._reference: AttachmentRef | None = None

    def gate(self, request: TestRequest) -> QualityGate | None:
        """How ``request``'s quality gate runs: none for a profile, establishing the reference for a baseline test,
        against the recorded reference for any other.

        Raises:
            QualityReferenceMissing: When the session has recorded no reference yet.
        """
        from hyperloom.measure.points import QualityGate

        if request.kind is TestKind.PROFILE:
            return None
        if request.purpose is Purpose.BASELINE:
            return QualityGate()
        reference = self._recorded()
        if reference is None:
            raise QualityReferenceMissing(
                "the session's quality reference is not established yet: the baseline's root tests make it, and a test "
                "that compares with it is accepted once PRELUDE has anchored the baseline"
            )
        return QualityGate(reference)

    def establish(self, landed: Iterable[Path], blobs: BlobStore) -> AttachmentRef:
        """Keep the reference the first of the baseline tests that ``landed`` in those directories left, and record
        it.

        Raises:
            QualityReferenceMissing: When none of them left one.
        """
        from hyperloom.measure.accuracy import QUALITY_REFERENCE_FILE, QUALITY_REFERENCE_ID
        from hyperloom_multibranch.toolbox.attachments import store_attachment

        found = next((path for path in (Path(d) / QUALITY_REFERENCE_FILE for d in landed) if path.is_file()), None)
        if found is None:
            raise QualityReferenceMissing(
                f"no baseline test left a quality reference at {QUALITY_REFERENCE_FILE} below its output: the script "
                "saved no image"
            )
        reference = store_attachment(blobs, QUALITY_REFERENCE_ID, "file", found.read_bytes())
        atomic_write_json(self._record, {_SHA256: reference.sha256}, options=SHARED)
        self._reference = reference
        return reference

    def _recorded(self) -> AttachmentRef | None:
        from hyperloom.measure.accuracy import QUALITY_REFERENCE_ID

        if self._reference is None and self._record.is_file():
            sha256 = json.loads(self._record.read_text(encoding="utf-8"))[_SHA256]
            self._reference = AttachmentRef(QUALITY_REFERENCE_ID, "file", sha256)
        return self._reference


def session_quality_reference(toolbox_dir: Path, workload: WorkloadKind) -> QualityReference | None:
    """The quality reference of a session of ``workload`` whose toolbox directory is ``toolbox_dir``; ``None`` for a
    workload that is not scriptable, whose tests run no image-quality gate."""
    return QualityReference(toolbox_dir / QUALITY_REFERENCE_RECORD) if workload is WorkloadKind.SCRIPTABLE else None
