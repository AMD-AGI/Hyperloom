# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An enablement handover directory as ``hyperloom enablement`` leaves one, for the workload of
:func:`~hyperloom_multibranch.tests.base_records.base_record`."""

from __future__ import annotations

import hashlib
from pathlib import Path

from hyperloom.contracts.enablement_handover import (
    BASE_LAUNCH_FILE,
    FileRef,
    Handover,
    HandoverIdentity,
    Rebuild,
    Verdict,
    write_handover,
)
from hyperloom_multibranch.tests.base_records import base_record, write_record

#: The image the handover was written on.
IMAGE = "sha256:" + "1" * 64
ENABLED = Verdict(
    enabled=True, origin="boot", rebuild=Rebuild.UNVERIFIED, rebuild_reason="repaired in place", baseline_throughput=9.5
)
STOPPED = Verdict(
    enabled=False,
    origin="boot",
    rebuild=Rebuild.NO,
    rebuild_reason="the combo was not enabled",
    stop_reason="enablement_attempts_exhausted",
)


def identity(image_digest: str = IMAGE) -> HandoverIdentity:
    base = base_record()
    return HandoverIdentity(
        session_id="enablement-session-1",
        writer_version="1.2.1",
        model=base.query.model_id,
        framework=base.framework,
        board=base.query.board,
        workload=base.query.workload.value,
        tp=base.topology.tp,
        ep=base.topology.ep,
        image_ref="rocm/vllm:nightly" if image_digest else "",
        image_digest=image_digest,
    )


def put(directory: Path, path: str, data: bytes) -> FileRef:
    """``data`` written at ``path`` of the handover ``directory``, as the handover names it."""

    (directory / path).parent.mkdir(parents=True, exist_ok=True)
    (directory / path).write_bytes(data)
    return FileRef(path, hashlib.sha256(data).hexdigest())


def enabled_handover(directory: Path, *, image_digest: str = IMAGE, **parts: object) -> Path:
    """Write the handover of an enabled combo into ``directory``, its launch :func:`base_record`'s; ``parts`` are its
    components, environment and unexpressed entries, whose files are already in ``directory``."""

    base = base_record()
    write_record(directory / BASE_LAUNCH_FILE, base)
    write_handover(directory, Handover(identity(image_digest), ENABLED, base.digest(), **parts))
    return directory


def stopped_handover(directory: Path) -> Path:
    """Write the handover of a combo the enablement did not enable into ``directory``."""

    directory.mkdir(parents=True, exist_ok=True)
    write_handover(directory, Handover(identity(), STOPPED))
    return directory
