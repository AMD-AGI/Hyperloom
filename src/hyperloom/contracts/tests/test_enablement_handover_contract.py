# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.contracts.enablement_handover import (
    BASE_LAUNCH_FILE,
    HANDOVER_FILE,
    HANDOVER_PARTS,
    HANDOVER_SCHEMA,
    FileRef,
    Handover,
    HandoverComponent,
    HandoverEnvironment,
    HandoverError,
    HandoverIdentity,
    InstalledFile,
    Inventory,
    Rebuild,
    SetupScript,
    Verdict,
    read_base_launch,
    read_handover,
    write_handover,
)
from hyperloom.contracts.recipe import PatchRef
from hyperloom.orchestrator.state.tests._session_base import session_base

PATCH = b"diff --git a/python/sglang/srt/a.py b/python/sglang/srt/a.py\n"
SETUP = b"pip install demo==1.0\n"
INSTALLED = b"table = 1\n"
ORIGINAL = b"table = 0\n"

IDENTITY = HandoverIdentity(
    session_id="session-1",
    writer_version="1.2.1",
    model="org/model",
    framework="sglang",
    board="mi355x",
    workload="fixed",
    tp=1,
    ep=1,
    image_ref="rocm/sglang:nightly",
    image_digest="sha256:" + "e" * 64,
)
ENABLED = Verdict(
    enabled=True,
    origin="eval",
    rebuild=Rebuild.UNVERIFIED,
    rebuild_reason="setup commands ran in place",
    baseline_throughput=1234.5,
    accuracy=0.71,
    accuracy_floor=0.6,
)
STOPPED = Verdict(
    enabled=False,
    origin="boot",
    rebuild=Rebuild.NO,
    rebuild_reason="the combo was not enabled",
    stop_reason="enablement_attempts_exhausted",
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _put(directory: Path, path: str, data: bytes) -> FileRef:
    (directory / path).parent.mkdir(parents=True, exist_ok=True)
    (directory / path).write_bytes(data)
    return FileRef(path, _sha(data))


def _handover(directory: Path) -> Handover:
    """A handover holding every part, its files written into ``directory``."""
    base = session_base(args=("--attention-backend", "triton"), env={"SGLANG_USE_AITER": "0"})
    (directory / BASE_LAUNCH_FILE).write_text(json.dumps(base.to_document()), encoding="utf-8")
    patch = _put(directory, "patch/sglang/0001-fix.patch", PATCH)
    return Handover(
        identity=IDENTITY,
        verdict=ENABLED,
        launch=base.digest(),
        components=(
            HandoverComponent(
                component="sglang",
                patches=(PatchRef(patch.path, patch.sha256),),
                applied_in_place=True,
                base_commit="1" * 40,
                dist_version="0.5.21.dev1+g11b1fb21de",
            ),
        ),
        environment=HandoverEnvironment(
            setup=SetupScript(script=_put(directory, "setup.sh", SETUP), commands=(_sha(b"pip install demo==1.0"),)),
            files=(
                InstalledFile(
                    target="/opt/tables/table.py",
                    copy=_put(directory, "files/000_table.py", INSTALLED),
                    original=_put(directory, "files/000_table.py.orig", ORIGINAL),
                ),
            ),
            inventory=Inventory(
                interpreter="/usr/bin/python3",
                interpreter_tag="3.12.3",
                distributions={"demo": "1.0", "torch": "2.6"},
                changed={"demo": ""},
            ),
        ),
        unexpressed=("patch:0002-outside.patch", "setup_commands"),
    )


def test_a_written_handover_reads_back_unchanged(tmp_path: Path) -> None:
    handover = _handover(tmp_path)

    written = write_handover(tmp_path, handover)

    assert written == tmp_path / HANDOVER_FILE
    assert read_handover(tmp_path) == handover
    assert Handover.from_document(json.loads(written.read_text())) == handover
    assert read_base_launch(tmp_path).digest() == handover.launch


def test_a_handover_of_a_combo_that_was_not_enabled_is_its_verdict_alone(tmp_path: Path) -> None:
    handover = Handover(identity=replace(IDENTITY, image_ref="", image_digest=""), verdict=STOPPED)

    write_handover(tmp_path, handover)

    assert read_handover(tmp_path) == handover
    assert sorted(path.name for path in tmp_path.iterdir()) == [HANDOVER_FILE]
    with pytest.raises(HandoverError, match="verdict alone"):
        Handover(
            identity=IDENTITY,
            verdict=STOPPED,
            environment=HandoverEnvironment(inventory=_handover(tmp_path).environment.inventory),
        )


def test_another_schema_is_refused(tmp_path: Path) -> None:
    document = _handover(tmp_path).to_document()
    assert document["schema"] == HANDOVER_SCHEMA

    with pytest.raises(HandoverError, match="hyperloom-enablement-handover/2"):
        Handover.from_document({**document, "schema": "hyperloom-enablement-handover/2"})


@pytest.mark.parametrize("part", HANDOVER_PARTS)
def test_a_document_lacking_a_part_is_refused_by_name(tmp_path: Path, part: str) -> None:
    document = _handover(tmp_path).to_document()
    del document[part]

    with pytest.raises(HandoverError, match=rf"lacks {part}\b"):
        Handover.from_document(document)


def test_a_part_lacking_a_field_is_refused(tmp_path: Path) -> None:
    document = _handover(tmp_path).to_document()
    del document["verdict"]["origin"]

    with pytest.raises(HandoverError, match="verdict lacks a field"):
        Handover.from_document(document)


def test_a_verdict_names_what_opened_the_lane_or_that_it_never_opened() -> None:
    assert replace(ENABLED, origin="none").origin == "none"

    with pytest.raises(HandoverError, match="origin is one of boot, eval, none"):
        replace(ENABLED, origin="launch")


@pytest.mark.parametrize(
    "path", ["patch/sglang/0001-fix.patch", "setup.sh", "files/000_table.py", "files/000_table.py.orig"]
)
def test_a_file_with_other_content_is_refused(tmp_path: Path, path: str) -> None:
    write_handover(tmp_path, _handover(tmp_path))
    (tmp_path / path).write_bytes(b"tampered\n")

    with pytest.raises(HandoverError, match=path):
        read_handover(tmp_path)


def test_a_missing_file_is_refused_at_write_and_read(tmp_path: Path) -> None:
    handover = _handover(tmp_path)
    write_handover(tmp_path, handover)
    (tmp_path / "setup.sh").unlink()

    with pytest.raises(HandoverError, match="setup.sh"):
        read_handover(tmp_path)
    with pytest.raises(HandoverError, match="setup.sh"):
        write_handover(tmp_path, handover)


def test_a_launch_other_than_the_named_one_is_refused(tmp_path: Path) -> None:
    write_handover(tmp_path, _handover(tmp_path))
    other = session_base(args=("--attention-backend", "fa3"))
    (tmp_path / BASE_LAUNCH_FILE).write_text(json.dumps(other.to_document()), encoding="utf-8")

    with pytest.raises(HandoverError, match=BASE_LAUNCH_FILE):
        read_handover(tmp_path)


@pytest.mark.parametrize("entry", ["rebuilt_image", "patch: spaced", "Patch"])
def test_an_unexpressed_entry_outside_the_recipe_vocabulary_is_refused(tmp_path: Path, entry: str) -> None:
    with pytest.raises(HandoverError, match="unexpressed entry"):
        replace(_handover(tmp_path), unexpressed=(entry,))


def test_a_handover_names_its_launch_exactly_when_enabled(tmp_path: Path) -> None:
    handover = _handover(tmp_path)

    with pytest.raises(HandoverError, match="launch"):
        replace(handover, launch=None)
    with pytest.raises(HandoverError, match="launch"):
        Handover(identity=IDENTITY, verdict=STOPPED, launch=handover.launch)


def test_a_verdict_states_throughput_or_stop_reason_never_both() -> None:
    with pytest.raises(HandoverError, match="stop reason"):
        replace(ENABLED, stop_reason="environment_fault")
    with pytest.raises(HandoverError, match="stop reason"):
        replace(STOPPED, stop_reason="")
    with pytest.raises(HandoverError, match="rebuild"):
        replace(ENABLED, rebuild="verified")


@pytest.mark.parametrize("path", ["/etc/passwd", "../outside", "files/../../x"])
def test_a_file_outside_the_directory_is_refused(path: str) -> None:
    with pytest.raises(HandoverError, match="inside the handover directory"):
        FileRef(path, "a" * 64)
