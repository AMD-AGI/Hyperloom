# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The baseline-reuse guard of a hosted restart, over session directories the toolbox wrote.

Every directory here is written by the toolbox itself: the base launch frozen as a session freezes it, and the record of
what the baseline is measured on written when the toolbox accepts the first baseline test.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from hyperloom.contracts.measurement import Purpose
from hyperloom.measure.pins import IMAGE_DIGEST_VAR, IMAGE_REF_VAR
from hyperloom.measure.tests.bundle_factory import base_launch
from hyperloom.launch.frozen_base import freeze_base
from hyperloom.contracts.blackboard import INTEGRATION_BRANCH
from hyperloom.toolbox.resume_guard import (
    BASELINE_ENVIRONMENT_FILE,
    BaselineNotReusable,
    MeasuredOn,
    check_hosted_baseline_reusable,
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


def _refusal(root: Path, cards: int = len(CARDS)) -> str:
    with pytest.raises(BaselineNotReusable) as refused:
        check_hosted_baseline_reusable(root, cards)
    assert "\n" not in refused.value.reason
    return refused.value.reason


async def test_a_session_resumed_on_what_its_baseline_was_measured_on_reuses_it(tmp_path: Path) -> None:
    await _baselined(tmp_path)

    assert check_hosted_baseline_reusable(tmp_path, len(CARDS)) is None
    recorded = json.loads((tmp_path / BASELINE_ENVIRONMENT_FILE).read_text())
    assert recorded == {
        "node": NODE,
        "image_digest": IMAGE,
        "cards": len(CARDS),
        "base_launch_digest": base_launch().digest(),
    }


def _tree(root: Path) -> Iterator[tuple[str, int, str]]:
    """Every file below ``root`` with its mode and content digest."""
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield str(path.relative_to(root)), path.stat().st_mode, hashlib.sha256(path.read_bytes()).hexdigest()


async def test_the_guard_writes_nothing_whether_it_passes_or_refuses(tmp_path: Path, monkeypatch) -> None:
    await _baselined(tmp_path)
    before, mtime = list(_tree(tmp_path)), os.stat(tmp_path).st_mtime_ns

    check_hosted_baseline_reusable(tmp_path, len(CARDS))
    monkeypatch.setenv(IMAGE_DIGEST_VAR, OTHER_IMAGE)
    _refusal(tmp_path)

    assert list(_tree(tmp_path)) == before and os.stat(tmp_path).st_mtime_ns == mtime


async def test_another_image_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    await _baselined(tmp_path)
    monkeypatch.setenv(IMAGE_DIGEST_VAR, OTHER_IMAGE)

    assert _refusal(tmp_path) == (
        f"the baseline was measured with image_digest {IMAGE!r} and this run has {OTHER_IMAGE!r}"
    )


async def test_an_image_this_run_cannot_name_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    await _baselined(tmp_path)
    monkeypatch.delenv(IMAGE_DIGEST_VAR)

    assert _refusal(tmp_path).startswith("the image this run measures in cannot be named: ")


async def test_another_card_count_is_refused(tmp_path: Path) -> None:
    await _baselined(tmp_path)

    assert _refusal(tmp_path, 4) == "the baseline was measured with cards 8 and this run has 4"


async def test_another_base_launch_is_refused(tmp_path: Path) -> None:
    await _baselined(tmp_path)
    base = base_launch()
    other = dataclasses.replace(base, args=(*base.args, "--enable-chunked-prefill"))
    freeze_base(tmp_path, other)

    assert _refusal(tmp_path) == (
        f"the baseline was measured with base_launch_digest {base.digest()!r} and this run has {other.digest()!r}"
    )


async def test_a_base_launch_changed_behind_the_session_s_back_is_refused(tmp_path: Path) -> None:
    await _baselined(tmp_path)
    launch = tmp_path / "base_launch.json"
    launch.write_text(launch.read_text().replace("0.8", "0.9"))

    assert _refusal(tmp_path).startswith("the session's frozen base launch cannot be read: ")


async def test_a_hosted_restart_on_another_node_reuses_the_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rescheduled application runs on another node by design; its tests run in the grant, not there."""
    await _baselined(tmp_path)
    before = list(_tree(tmp_path))
    monkeypatch.setenv("NODE_NAME", "node-b")

    assert check_hosted_baseline_reusable(tmp_path, len(CARDS)) is None
    assert list(_tree(tmp_path)) == before, "the guard writes nothing"


@pytest.mark.parametrize("changed", ["image_digest", "cards", "base_launch_digest"])
async def test_a_hosted_restart_onto_anything_else_its_baseline_was_measured_on_is_refused_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    await _baselined(tmp_path)
    monkeypatch.setenv("NODE_NAME", "node-b")
    cards = len(CARDS)
    if changed == "image_digest":
        monkeypatch.setenv(IMAGE_DIGEST_VAR, OTHER_IMAGE)
    elif changed == "cards":
        cards = 4
    else:
        base = base_launch()
        freeze_base(tmp_path, dataclasses.replace(base, args=(*base.args, "--enable-chunked-prefill")))

    assert _refusal(tmp_path, cards).startswith(f"the baseline was measured with {changed} ")


async def test_a_hosted_restart_that_may_not_read_the_frozen_base_launch_is_refused_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another account of the group that the earlier leg's base launch is refused to: the restart finishes instead."""
    await _baselined(tmp_path)

    def refused(directory: Path) -> object:
        raise PermissionError(13, "Permission denied", str(directory / "base_launch.json"))

    monkeypatch.setattr("hyperloom.launch.frozen_base.frozen_base", refused)

    assert _refusal(tmp_path).startswith("the session's frozen base launch cannot be read: ")


async def test_a_session_whose_toolbox_recorded_nothing_is_refused(tmp_path: Path) -> None:
    """A toolbox that was not told what its tests are measured on measures the baseline and records nothing."""
    freeze_base(tmp_path, base_launch())
    rig = build(tmp_path)
    await rig.submit_drain(req(INTEGRATION_BRANCH, purpose=Purpose.BASELINE))

    reason = _refusal(tmp_path)

    assert reason.startswith(f"{tmp_path / BASELINE_ENVIRONMENT_FILE} does not exist: ")


async def test_the_record_is_written_once_by_the_first_baseline_and_kept(tmp_path: Path) -> None:
    rig = _measured_toolbox(tmp_path)
    await rig.toolbox.submit_test(req("b1"))
    assert not (tmp_path / BASELINE_ENVIRONMENT_FILE).exists(), "only a baseline test records"

    await rig.toolbox.submit_test(req(INTEGRATION_BRANCH, purpose=Purpose.BASELINE))
    first = (tmp_path / BASELINE_ENVIRONMENT_FILE).read_bytes()
    rig.toolbox.measured_on = MeasuredOn(tmp_path, "node-b", OTHER_IMAGE, 2)
    await rig.submit_drain(req(INTEGRATION_BRANCH, purpose=Purpose.BASELINE, server_args="--again"))

    assert (tmp_path / BASELINE_ENVIRONMENT_FILE).read_bytes() == first
    assert check_hosted_baseline_reusable(tmp_path, len(CARDS)) is None


async def test_a_record_that_cannot_be_written_leaves_the_baseline_test_accepted(tmp_path: Path, caplog) -> None:
    rig = _measured_toolbox(tmp_path)
    rig.toolbox.measured_on = MeasuredOn(tmp_path / "base_launch.json", NODE, IMAGE, len(CARDS))

    request_id = await rig.submit_drain(req(INTEGRATION_BRANCH, purpose=Purpose.BASELINE))

    assert rig.toolbox._log.get(request_id).settled  # type: ignore[union-attr]
    assert "cannot be recorded, so a resume will refuse" in caplog.text
    assert _refusal(tmp_path).endswith(
        "the session recorded nothing of what its baseline was measured on"
        " (its tests did not run on this machine's cards, or the record could not be written)"
    )


#: Another node of the same kind: the same image, as many cards, the same base launch.
OTHER_NODE = "node-b"


async def test_a_session_resumed_on_its_own_cards_on_the_node_of_its_baseline_has_its_baseline_there(
    tmp_path: Path,
) -> None:
    await _baselined(tmp_path)

    assert check_local_baseline(tmp_path, NODE, len(CARDS)) is True


async def test_a_session_resumed_on_its_own_cards_on_another_node_is_told_so_and_not_refused(tmp_path: Path) -> None:
    """A scheduler's next job lands on another node of the same kind. Nothing a hosted restart refuses differs, and
    the baseline is still another node's: the caller measures it again before it judges anything."""

    await _baselined(tmp_path)
    before = list(_tree(tmp_path))

    assert check_local_baseline(tmp_path, OTHER_NODE, len(CARDS)) is False
    assert list(_tree(tmp_path)) == before


async def test_a_resume_on_its_own_cards_is_refused_on_what_refuses_a_hosted_restart(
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
    """A hosted restart refuses a session with no record. On its own cards the session can do what the record
    would have spared it: nothing says where its baseline was measured, so it is measured on this node."""

    freeze_base(tmp_path, base_launch())

    assert check_local_baseline(tmp_path, NODE, len(CARDS)) is False
    assert not (tmp_path / BASELINE_ENVIRONMENT_FILE).exists()


def test_a_record_that_cannot_be_read_refuses_a_resume_on_its_own_cards(tmp_path: Path) -> None:
    freeze_base(tmp_path, base_launch())
    (tmp_path / BASELINE_ENVIRONMENT_FILE).write_text("not a record")

    with pytest.raises(BaselineNotReusable) as unreadable:
        check_local_baseline(tmp_path, NODE, len(CARDS))

    assert BASELINE_ENVIRONMENT_FILE in unreadable.value.reason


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
    assert check_hosted_baseline_reusable(tmp_path, len(CARDS)) is None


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
