# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A scriptable session's quality reference: made by a baseline test, kept once, shipped by every later test."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import AttachmentRef, Purpose, TestKind
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.measure.accuracy import QUALITY_REFERENCE_FILE, QUALITY_REFERENCE_ID
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.measure.points import QualityGate
from hyperloom_multibranch.contracts.toolbox import WorkloadKind
from hyperloom_multibranch.toolbox.quality_reference import (
    QUALITY_REFERENCE_RECORD,
    QualityReference,
    QualityReferenceMissing,
    session_quality_reference,
)
from hyperloom_multibranch.toolbox.tests.helpers import req

IMAGE_BYTES = b"\x89PNG the baseline's last image"


def _landed(root: Path, name: str, image: bytes | None) -> Path:
    directory = root / "tests" / name
    if image is not None:
        (directory / QUALITY_REFERENCE_FILE).parent.mkdir(parents=True)
        (directory / QUALITY_REFERENCE_FILE).write_bytes(image)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def test_a_baseline_test_establishes_the_reference_a_profile_runs_no_gate_and_any_other_test_needs_one(
    tmp_path: Path,
) -> None:
    quality = QualityReference(tmp_path / QUALITY_REFERENCE_RECORD)

    assert quality.gate(req(purpose=Purpose.BASELINE)) == QualityGate()
    assert quality.gate(req(purpose=Purpose.PROFILE, kind=TestKind.PROFILE, change=RecipeDelta())) is None
    with pytest.raises(QualityReferenceMissing, match="not established yet"):
        quality.gate(req())


def test_the_first_baseline_test_that_left_an_image_becomes_the_reference_of_every_later_test(tmp_path: Path) -> None:
    blobs = LocalBlobStore(tmp_path / "blobs")
    quality = QualityReference(tmp_path / QUALITY_REFERENCE_RECORD)
    landed = [_landed(tmp_path, "r1", None), _landed(tmp_path, "r2", IMAGE_BYTES), _landed(tmp_path, "r3", b"other")]

    reference = quality.establish(landed, blobs)

    assert reference == AttachmentRef(QUALITY_REFERENCE_ID, "file", hashlib.sha256(IMAGE_BYTES).hexdigest())
    assert blobs.get(reference.sha256) == IMAGE_BYTES
    assert quality.gate(req()) == QualityGate(reference)
    resumed = QualityReference(tmp_path / QUALITY_REFERENCE_RECORD)
    assert resumed.gate(req(purpose=Purpose.FINAL)) == QualityGate(reference)


def test_a_baseline_that_left_no_image_establishes_nothing(tmp_path: Path) -> None:
    quality = QualityReference(tmp_path / QUALITY_REFERENCE_RECORD)

    with pytest.raises(QualityReferenceMissing, match="saved no image"):
        quality.establish([_landed(tmp_path, "r1", None)], LocalBlobStore(tmp_path / "blobs"))
    assert not (tmp_path / QUALITY_REFERENCE_RECORD).exists()


@pytest.mark.parametrize("kind", [WorkloadKind.INFERENCEX, WorkloadKind.AGENTX])
def test_only_a_scriptable_session_has_a_quality_reference(tmp_path: Path, kind: WorkloadKind) -> None:
    assert session_quality_reference(tmp_path, kind) is None
    assert session_quality_reference(tmp_path, WorkloadKind.SCRIPTABLE) is not None
