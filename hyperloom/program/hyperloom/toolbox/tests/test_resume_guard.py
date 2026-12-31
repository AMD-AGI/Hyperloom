# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The record of what a session's baseline is measured on, as the toolbox writes it.

Every directory here is written by the toolbox itself: the base launch frozen as a session freezes it, and the record of
what the baseline is measured on written when the toolbox accepts the first baseline test.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import Purpose
from hyperloom.common.image_names import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.measure.tests.bundle_factory import base_launch
from hyperloom.launch.frozen_base import freeze_base
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.toolbox.resume_guard import (
    BASELINE_ENVIRONMENT_FILE,
    BaselineNotReusable,
    MeasuredOn,
    check_local_baseline,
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


def _tree(root: Path) -> Iterator[tuple[str, int, str]]:
    """Every file below ``root`` with its mode and content digest."""
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield str(path.relative_to(root)), path.stat().st_mode, hashlib.sha256(path.read_bytes()).hexdigest()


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


#: Another node of the same kind: the same image, as many cards, the same base launch.
OTHER_NODE = "node-b"


async def test_a_session_resumed_on_its_own_cards_on_the_node_of_its_baseline_has_its_baseline_there(
    tmp_path: Path,
) -> None:
    await _baselined(tmp_path)

    assert check_local_baseline(tmp_path, NODE, len(CARDS)) is True


async def test_a_session_resumed_on_its_own_cards_on_another_node_is_told_so_and_not_refused(tmp_path: Path) -> None:
    """A scheduler's next job lands on another node of the same kind. No field that refuses differs, and the
    baseline is still another node's: the caller measures it again before it judges anything."""

    await _baselined(tmp_path)
    before = list(_tree(tmp_path))

    assert check_local_baseline(tmp_path, OTHER_NODE, len(CARDS)) is False
    assert list(_tree(tmp_path)) == before


async def test_a_resume_on_its_own_cards_is_refused_on_another_count_of_cards_and_in_another_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _baselined(tmp_path)

    with pytest.raises(BaselineNotReusable) as fewer:
        check_local_baseline(tmp_path, OTHER_NODE, 4)
    assert fewer.value.reason == "the baseline was measured with cards 8 and this run has 4"
    monkeypatch.setenv(IMAGE_DIGEST_VAR, OTHER_IMAGE)
    with pytest.raises(BaselineNotReusable) as image:
        check_local_baseline(tmp_path, NODE, len(CARDS))
    assert image.value.reason.startswith("the baseline was measured with image_digest ")


def test_a_session_on_its_own_cards_that_recorded_nothing_measures_its_baseline_here(tmp_path: Path) -> None:
    """A session with no record can do what the record would have spared it: nothing says where its baseline was
    measured, so it is measured on this node."""

    freeze_base(tmp_path, base_launch())

    assert check_local_baseline(tmp_path, NODE, len(CARDS)) is False
    assert not (tmp_path / BASELINE_ENVIRONMENT_FILE).exists()


def test_a_record_that_cannot_be_read_refuses_a_resume_on_its_own_cards(tmp_path: Path) -> None:
    freeze_base(tmp_path, base_launch())
    (tmp_path / BASELINE_ENVIRONMENT_FILE).write_text("not a record")

    with pytest.raises(BaselineNotReusable) as unreadable:
        check_local_baseline(tmp_path, NODE, len(CARDS))

    assert BASELINE_ENVIRONMENT_FILE in unreadable.value.reason


async def test_a_resume_that_cannot_name_its_image_or_read_its_frozen_base_is_refused_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _baselined(tmp_path)
    frozen = tmp_path / "base_launch.json"
    kept = frozen.read_bytes()

    frozen.write_text("{}")
    with pytest.raises(BaselineNotReusable) as unreadable:
        check_local_baseline(tmp_path, NODE, len(CARDS))
    frozen.write_bytes(kept)
    monkeypatch.delenv(IMAGE_REF_VAR)
    monkeypatch.delenv(IMAGE_DIGEST_VAR)
    with pytest.raises(BaselineNotReusable) as unnamed:
        check_local_baseline(tmp_path, NODE, len(CARDS))

    assert unreadable.value.reason.startswith("the session's frozen base launch cannot be read: ")
    assert unnamed.value.reason.startswith("the image this run measures in cannot be named: ")


async def test_a_baseline_measured_again_on_another_node_is_recorded_as_that_node_s(tmp_path: Path) -> None:
    """The record names what the latest baseline was measured on, so the leg after this one, on the same node, has
    its baseline there, and one back on the first node does not."""

    await _baselined(tmp_path)

    MeasuredOn(tmp_path, OTHER_NODE, IMAGE, len(CARDS)).replace()

    recorded = json.loads((tmp_path / BASELINE_ENVIRONMENT_FILE).read_text())
    assert recorded == {
        "node": OTHER_NODE,
        "image_digest": IMAGE,
        "cards": len(CARDS),
        "base_launch_digest": base_launch().digest(),
    }
    assert check_local_baseline(tmp_path, OTHER_NODE, len(CARDS)) is True
    assert check_local_baseline(tmp_path, NODE, len(CARDS)) is False


async def test_a_baseline_being_measured_again_is_no_node_s_until_it_has_been(tmp_path: Path) -> None:
    """A leg that ends while it measures the baseline again leaves a root that may be this node's and a head that is
    not. The record claims the baseline for no node meanwhile, so the next resume measures it again wherever it runs:
    on the node the leg ran on, and back on the first one, whose name the record held until then."""

    rig = await _baselined(tmp_path)
    here = MeasuredOn(tmp_path, OTHER_NODE, IMAGE, len(CARDS))

    here.withdraw()

    recorded = json.loads((tmp_path / BASELINE_ENVIRONMENT_FILE).read_text())
    assert recorded == {
        "node": None,
        "image_digest": IMAGE,
        "cards": len(CARDS),
        "base_launch_digest": base_launch().digest(),
    }
    assert check_local_baseline(tmp_path, OTHER_NODE, len(CARDS)) is False
    assert check_local_baseline(tmp_path, NODE, len(CARDS)) is False
    assert check_local_baseline(tmp_path, "", len(CARDS)) is False, "a node with no name is not the node of no record"
    with pytest.raises(BaselineNotReusable):
        check_local_baseline(tmp_path, OTHER_NODE, 4)
    # The root tests of the baseline measured again are baseline tests: the toolbox keeps the record it finds.
    rig.toolbox.measured_on = here
    await rig.submit_drain(req(INTEGRATION_BRANCH, purpose=Purpose.BASELINE, server_args="--again"))
    assert json.loads((tmp_path / BASELINE_ENVIRONMENT_FILE).read_text()) == recorded

    here.replace()

    assert check_local_baseline(tmp_path, OTHER_NODE, len(CARDS)) is True
