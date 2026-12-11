# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A scriptable session's quality reference: made by a baseline test, kept once, shipped by every later test."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import AttachmentRef, Purpose, TestKind
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.measure.accuracy import QUALITY_REFERENCE_FILE, QUALITY_REFERENCE_ID
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.measure.points import QualityGate
from hyperloom_multibranch.contracts.toolbox import RequestRejected
from hyperloom_multibranch.scheduling.settings import (
    InferenceXShape,
    KernelOptimizer,
    OperatorScript,
    ScriptableShape,
    Workload,
)
from hyperloom_multibranch.toolbox.quality_reference import (
    QUALITY_REFERENCE_RECORD,
    QualityFolder,
    QualityReference,
    QualityReferenceMissing,
    session_quality_reference,
)
from hyperloom_multibranch.toolbox.tests.helpers import req

_INFERENCEX = Workload("m", "vllm", 1, 1, "bf16", "mi355x", KernelOptimizer.FORGE, InferenceXShape(1024, 1024))
_AGENTX = Workload("m", "vllm", 1, 1, "bf16", "mi355x", KernelOptimizer.FORGE, None)
_SHIPPED = Workload("m", "xdit", 1, 1, "bf16", "mi355x", KernelOptimizer.FORGE, None, scriptable=ScriptableShape("f"))
_OPERATOR = Workload(
    "m",
    "custom",
    1,
    1,
    "bf16",
    "mi355x",
    KernelOptimizer.FORGE,
    None,
    scriptable=ScriptableShape(operator=OperatorScript("/f", "/s")),
)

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


def _left_files(directory: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        (directory / QUALITY_REFERENCE_FILE.parent / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / QUALITY_REFERENCE_FILE.parent / name).write_bytes(data)
    return directory


def test_a_baseline_that_left_no_image_but_a_directory_of_references_ships_that_directory(tmp_path: Path) -> None:
    blobs = LocalBlobStore(tmp_path / "blobs")
    quality = QualityFolder(tmp_path / QUALITY_REFERENCE_RECORD)
    empty = _landed(tmp_path, "r1", None)
    (empty / QUALITY_REFERENCE_FILE.parent).mkdir()
    files = {"frame_0.npy": b"a", "clips/clip.mp4": b"b"}
    landed = [empty, _left_files(_landed(tmp_path, "r2", None), files)]

    reference = quality.establish(landed, blobs)

    assert (reference.id, reference.kind) == (QUALITY_REFERENCE_ID, "dir")
    with tarfile.open(fileobj=io.BytesIO(blobs.get(reference.sha256)), mode="r:") as archive:
        assert {m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()} == {
            "frame_0.npy": b"a",
            "clips/clip.mp4": b"b",
        }
    again = QualityFolder(tmp_path / "again.json").establish([_left_files(tmp_path / "r3", files)], blobs)
    assert again == reference, "the same files make the same reference"
    resumed = QualityFolder(tmp_path / QUALITY_REFERENCE_RECORD)
    assert resumed.gate(req(purpose=Purpose.FINAL)) == QualityGate(reference)


def test_an_operator_script_keeps_what_it_wrote_beside_the_image_in_its_reference(tmp_path: Path) -> None:
    # HY-WorldPlay's bench writes the image it is named and its frames beside it as ``<image>.npz``, and compares
    # with ``<reference>.npz``: the image alone would leave every later test without a reference.
    blobs = LocalBlobStore(tmp_path / "blobs")
    directory = _left_files(_landed(tmp_path, "r1", IMAGE_BYTES), {f"{QUALITY_REFERENCE_FILE.name}.npz": b"frames"})

    reference = QualityFolder(tmp_path / QUALITY_REFERENCE_RECORD).establish([directory], blobs)

    assert (reference.id, reference.kind) == (QUALITY_REFERENCE_ID, "dir")
    with tarfile.open(fileobj=io.BytesIO(blobs.get(reference.sha256)), mode="r:") as archive:
        assert {m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()} == {
            QUALITY_REFERENCE_FILE.name: IMAGE_BYTES,
            f"{QUALITY_REFERENCE_FILE.name}.npz": b"frames",
        }


def test_a_directory_of_references_with_a_link_is_not_kept(tmp_path: Path) -> None:
    directory = _left_files(_landed(tmp_path, "r1", None), {"x.bin": b"x"})
    (directory / QUALITY_REFERENCE_FILE.parent / "escape").symlink_to("/etc/passwd")

    quality = QualityFolder(tmp_path / QUALITY_REFERENCE_RECORD)

    with pytest.raises(RequestRejected):
        quality.establish([directory], LocalBlobStore(tmp_path / "b"))
    assert not (tmp_path / QUALITY_REFERENCE_RECORD).exists()


def test_a_session_of_a_script_a_framework_ships_takes_no_directory_of_references(tmp_path: Path) -> None:
    directory = _left_files(_landed(tmp_path, "r1", None), {"x.bin": b"x"})
    quality = session_quality_reference(tmp_path, _SHIPPED)
    assert type(quality) is QualityReference

    with pytest.raises(QualityReferenceMissing, match=r"^no baseline test left [^ ]+: the script saved no image$"):
        quality.establish([directory], LocalBlobStore(tmp_path / "b"))
    assert not (tmp_path / QUALITY_REFERENCE_RECORD).exists()


@pytest.mark.parametrize("workload", [_INFERENCEX, _AGENTX], ids=["inferencex", "agentx"])
def test_only_a_scriptable_session_has_a_quality_reference(tmp_path: Path, workload: Workload) -> None:
    assert session_quality_reference(tmp_path, workload) is None
    assert type(session_quality_reference(tmp_path, _SHIPPED)) is QualityReference
    assert type(session_quality_reference(tmp_path, _OPERATOR)) is QualityFolder
