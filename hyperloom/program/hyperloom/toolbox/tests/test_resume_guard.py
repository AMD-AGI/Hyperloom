# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The record of what a session's baseline is measured on, as the toolbox writes it.

Every directory here is written by the toolbox itself: the base launch frozen as a session freezes it, and the record of
what the baseline is measured on written when the toolbox accepts the first baseline test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import Purpose
from hyperloom.common.image_names import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.measure.tests.bundle_factory import base_launch
from hyperloom.launch.frozen_base import freeze_base
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.toolbox.resume_guard import (
    BASELINE_ENVIRONMENT_FILE,
    MeasuredOn,
)
from hyperloom.toolbox.tests.helpers import (
    IMAGE,
    OTHER_IMAGE,
    Rig,
    ScriptedExecutor,
    build,
    req,
)

NODE = "node-a"
CARDS = (0, 1, 2, 3, 4, 5, 6, 7)


@pytest.fixture(autouse=True)
def _this_node_and_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process runs on :data:`NODE` in the image :data:`IMAGE`, as the session's first leg did."""
    monkeypatch.setenv("NODE_NAME", NODE)
    monkeypatch.setenv(IMAGE_REF_VAR, "registry.example/vllm:session")
    monkeypatch.setenv(IMAGE_DIGEST_VAR, IMAGE)


def _measured_toolbox(root: Path, executor: ScriptedExecutor | None = None) -> Rig:
    """A toolbox whose session directory is ``root``, its base launch frozen there and its tests measured on
    :data:`NODE`'s :data:`CARDS` in :data:`IMAGE`, as the local toolbox is built."""
    freeze_base(root, base_launch())
    rig = build(root, executor=executor)
    rig.toolbox.measured_on = MeasuredOn(root, NODE, IMAGE, len(CARDS))
    return rig


async def _baselined(root: Path) -> Rig:
    """A session directory whose toolbox measured the root's baseline."""
    rig = _measured_toolbox(root)
    await rig.submit_drain(req(INTEGRATION_BRANCH, purpose=Purpose.BASELINE))
    return rig


async def test_the_first_baseline_records_what_it_is_measured_on(tmp_path: Path) -> None:
    await _baselined(tmp_path)

    recorded = json.loads((tmp_path / BASELINE_ENVIRONMENT_FILE).read_text())
    assert recorded == {
        "node": NODE,
        "image_digest": IMAGE,
        "cards": len(CARDS),
        "base_launch_digest": base_launch().digest(),
    }


async def test_the_record_is_written_once_by_the_first_baseline_and_kept(tmp_path: Path) -> None:
    rig = _measured_toolbox(tmp_path)
    await rig.toolbox.submit_test(req("b1"))
    assert not (tmp_path / BASELINE_ENVIRONMENT_FILE).exists(), "only a baseline test records"

    await rig.toolbox.submit_test(req(INTEGRATION_BRANCH, purpose=Purpose.BASELINE))
    first = (tmp_path / BASELINE_ENVIRONMENT_FILE).read_bytes()
    rig.toolbox.measured_on = MeasuredOn(tmp_path, "node-b", OTHER_IMAGE, 2)
    await rig.submit_drain(req(INTEGRATION_BRANCH, purpose=Purpose.BASELINE, server_args="--again"))

    assert (tmp_path / BASELINE_ENVIRONMENT_FILE).read_bytes() == first


async def test_a_record_that_cannot_be_written_leaves_the_baseline_test_accepted(tmp_path: Path, caplog) -> None:
    rig = _measured_toolbox(tmp_path)
    rig.toolbox.measured_on = MeasuredOn(tmp_path / "base_launch.json", NODE, IMAGE, len(CARDS))

    request_id = await rig.submit_drain(req(INTEGRATION_BRANCH, purpose=Purpose.BASELINE))

    assert rig.toolbox._log.get(request_id).settled  # type: ignore[union-attr]
    assert "what the baseline is measured on cannot be recorded: " in caplog.text
    assert not (tmp_path / BASELINE_ENVIRONMENT_FILE).exists()
