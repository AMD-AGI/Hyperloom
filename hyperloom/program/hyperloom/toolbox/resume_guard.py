# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether a resumed session may take over the baseline the toolbox of its earlier leg measured.

A resume skips PRELUDE and judges every new test against the baseline the earlier leg measured, so that baseline must
still measure what a new test measures. The toolbox records, when it accepts the session's first baseline test, what
that test is measured on (:class:`MeasuredOn`): the node, the image digest, the card pool and the digest of the frozen
base launch, in :data:`BASELINE_ENVIRONMENT_FILE` in its own session directory. The record is written once, and
replaced only when the baseline itself is measured again: it names no node while that goes on
(:meth:`MeasuredOn.withdraw`) and the node it was measured on once it has ended (:meth:`MeasuredOn.replace`).

For a session whose tests run on the cards of the machine that submits them, the node is what its tests are measured
on. A scheduler's next job may land on another node of the same kind, with the same image, as many cards and the same
base launch, and one launch need not read the same on two such nodes. :func:`check_local_baseline` is the guard of
that resume: it compares the record with what a toolbox started now in the same directory would measure on, refuses
one that differs in any field but the node, and says whether the baseline was measured on this node. Where it was not,
the caller measures the commits its next tests are judged against again on this node before it judges any, and then
records where the baseline now is.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from hyperloom_common.jsonio import read_json_strict
from hyperloom_common.shared_storage import SHARED_FILE_MODE, publish_shared_bytes, write_shared_bytes

#: The record of what the session's baseline was measured on, in the toolbox's session directory.
BASELINE_ENVIRONMENT_FILE = "baseline-environment.json"
#: The fields of the record a resume is refused for when they are not this run's, in the order a refusal names them:
#: all but the node, which may differ by design.
_REFUSING = ("image_digest", "cards", "base_launch_digest")


class BaselineNotReusable(Exception):
    """The session's baseline cannot anchor a resumed session; ``reason`` says why in one line."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class MeasuredOn:
    """What the session's tests are measured on, as its toolbox knows it: a baseline anchors only tests measured on
    the same.

    ``toolbox_dir`` is the toolbox's session directory, where the base launch is frozen and the record is written,
    ``node`` the node the tests run on (:func:`hyperloom.sandbox.node.node_name`), ``image_digest`` the image they run
    in and ``cards`` how many cards the toolbox's pool holds. The record adds the digest of the frozen base launch every
    test is launched from (``""`` for none), read when the record is written.
    """

    toolbox_dir: Path
    node: str
    image_digest: str
    cards: int

    def record(self) -> bool:
        """Write the record unless the session has one, which is kept; whether this call wrote it. Blocks."""

        path = self.toolbox_dir / BASELINE_ENVIRONMENT_FILE
        if path.exists():
            return False
        return publish_shared_bytes(path, _encoded(self._now()), mode=SHARED_FILE_MODE)

    def withdraw(self) -> None:
        """Write the record with no node over the one the session has: its baseline is about to be measured again, and
        until :meth:`replace` says where, no node's resume takes the baseline for its own. A leg that ends between the
        two leaves a session whose next resume measures the baseline, on whatever node it runs. Blocks.

        Raises:
            BaseLaunchMismatch: The frozen base launch is not the one the session recorded.
            BaseLaunchError: The frozen base launch cannot be read.
            OSError: The record cannot be written.
        """

        self._write({**self._now(), "node": None})

    def replace(self) -> None:
        """Write the record over the one the session has: its baseline was measured again, on this environment, and
        the record names what the latest one was measured on. Blocks.

        Raises:
            BaseLaunchMismatch: The frozen base launch is not the one the session recorded.
            BaseLaunchError: The frozen base launch cannot be read.
            OSError: The record cannot be written.
        """

        self._write(self._now())

    def _now(self) -> dict[str, object]:
        """The record of a test measured now, with the base launch frozen now.

        Raises:
            BaseLaunchMismatch: The frozen base launch is not the one the session recorded.
            BaseLaunchError: The frozen base launch cannot be read.
        """
        from hyperloom.launch.frozen_base import frozen_base

        frozen = frozen_base(self.toolbox_dir)
        return {
            "node": self.node,
            "image_digest": self.image_digest,
            "cards": self.cards,
            "base_launch_digest": "" if frozen is None else frozen.launch.digest(),
        }

    def _write(self, document: Mapping[str, object]) -> None:
        write_shared_bytes(self.toolbox_dir / BASELINE_ENVIRONMENT_FILE, _encoded(document), mode=SHARED_FILE_MODE)


def _encoded(document: Mapping[str, object]) -> bytes:
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")


def check_local_baseline(toolbox_dir: Path, node: str, cards: int) -> bool:
    """Whether the baseline of a session whose tests run on this machine's cards was measured on ``node``; refuses
    the resume of one whose baseline was measured in another image, on another count of cards or from another base
    launch.

    ``toolbox_dir`` is the session's ``SessionLayout.toolbox``, ``node`` the node this process runs on
    (:func:`hyperloom.sandbox.node.node_name`) and ``cards`` how many cards the resumed session's pool holds. What
    refuses is a difference in any field but the node. ``False`` is no
    refusal: the session may go on once the caller has measured its root and its integration head again on this
    node and recorded it (:meth:`MeasuredOn.replace`). A session that has no record is told the same, and so is one
    whose record names no node (:meth:`MeasuredOn.withdraw`): nothing says where its baseline was measured, and
    measuring it here is what makes it this node's. Reads only; takes no lock and writes nothing. Blocks.

    Raises:
        BaselineNotReusable: With a one-line reason: the record is unreadable, differs from now on a field that
            refuses, or a file the comparison reads is refused to this account.
    """
    from hyperloom.launch.frozen_base import BaseLaunchMismatch
    from hyperloom.measure.pins import ImagePinError, active_image
    from inference_suite.contracts import BaseLaunchError

    try:
        now = MeasuredOn(toolbox_dir, node, active_image().digest, cards)._now()
    except ImagePinError as exc:
        raise BaselineNotReusable(f"the image this run measures in cannot be named: {exc}") from exc
    except (BaseLaunchMismatch, BaseLaunchError, OSError) as exc:
        raise BaselineNotReusable(f"the session's frozen base launch cannot be read: {exc}") from exc
    path = toolbox_dir / BASELINE_ENVIRONMENT_FILE
    if not path.is_file():
        return False
    try:
        recorded = read_json_strict(path, require_dict=True)
    except (OSError, ValueError) as exc:
        raise BaselineNotReusable(f"{path} cannot be read: {exc}") from exc
    for name in _REFUSING:
        if recorded[name] != now[name]:
            raise BaselineNotReusable(
                f"the baseline was measured with {name} {recorded[name]!r} and this run has {now[name]!r}"
            )
    return recorded.get("node") == now["node"]


__all__ = [
    "BASELINE_ENVIRONMENT_FILE",
    "BaselineNotReusable",
    "MeasuredOn",
    "check_local_baseline",
]
