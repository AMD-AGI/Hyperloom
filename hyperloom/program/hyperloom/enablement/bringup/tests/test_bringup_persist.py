# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The persisted observation survives the trip to disk."""

from __future__ import annotations

import json
import stat
from pathlib import Path

from hyperloom.enablement.bringup.boot_observation import BootObservation, LadderStage, failure_digest
from hyperloom.enablement.bringup import observe_bringup, write_boot_observation

_IMPORT_FAILURE = (
    "Traceback (most recent call last):\n"
    '  File "/opt/vllm/vllm/model_executor/ops.py", line 41, in init\n'
    "ImportError: cannot import name '_C' from 'vllm'\n"
)


def _persist(tmp_path):
    session = tmp_path / "session"
    slot = tmp_path / "round"
    slot.mkdir(parents=True)
    verdict = observe_bringup(server_log=_IMPORT_FAILURE, session_dir=session)
    path = write_boot_observation(verdict.observation, records=session / "bringup", output_dir=slot, attempt=0)
    return verdict, path


def test_written_observation_reloads_identically(tmp_path) -> None:
    verdict, path = _persist(tmp_path)
    assert path

    loaded = BootObservation.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    assert loaded == verdict.observation
    assert loaded.stage_failed is LadderStage.IMPORT
    assert failure_digest(loaded) == failure_digest(verdict.observation)


def test_the_artifact_is_664_for_the_next_account_of_the_group_below_shared_storage(tmp_path) -> None:
    tmp_path.chmod(0o2775)
    _, path = _persist(tmp_path)
    assert stat.S_IMODE(Path(path).stat().st_mode) == 0o664
