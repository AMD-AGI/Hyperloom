# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The image a session measured on this machine's cards runs on, pinned once as the command starts.

:func:`pin_local_image` pins it (:func:`~hyperloom.measure.pins.pin_session_image`): the image the launcher names, or,
when it names none, the identity of this machine's software stack, which every later reader of the image then reads
from the environment and every recipe of the session carries as its base image. The command line calls it for the
commands that measure on this machine's cards and never for a hosted one, whose image its launcher must name.

A new session on a stack records the stack's facts in its toolbox directory once, as its directory is made
(:func:`record_stack`), which is how the session tells, to its end, where its image was named (:func:`image_source`). A session taken up again -- ``run --resume``, ``final-only`` or ``conc-sweep`` -- is refused
before it tests anything when the image pinned now is not the one its root recipe was committed on: every test would be
refused as built on another image. The refusal names both, and, when both are stacks, the facts that changed.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Mapping

from hyperloom_common.io import SHARED, atomic_write_json
from hyperloom_common.jsonio import read_json_strict
from hyperloom.contracts.recipe import Recipe
from hyperloom.measure.pins import ImagePinError, ImageSource, PinnedImage, pin_session_image
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.peers import PeersUnavailable

log = logging.getLogger(__name__)


def pin_local_image(framework: str, session: SessionLayout | None) -> PinnedImage:
    """Pin the image a session of ``framework`` measured on this machine's cards runs on, and log where it was named
    from; ``session`` is the session taken up again, ``None`` for a new one. Raises :class:`PeersUnavailable` when the
    image cannot be pinned, or ``session``'s root was committed on another image. Blocks."""

    started = time.monotonic()
    try:
        pinned = pin_session_image(framework, os.environ)
    except ImagePinError as exc:
        raise PeersUnavailable(f"the measurement image cannot be pinned: {exc}") from exc
    image = pinned.image
    log.info(
        "the session runs on the %s image %s@%s (pinned in %.1f s)",
        image.source.value,
        image.ref,
        image.digest,
        time.monotonic() - started,
    )
    if session is not None:
        _require_root_on(session, pinned)
    return pinned


def record_stack(layout: SessionLayout, pinned: PinnedImage) -> None:
    """Record the facts of the stack a new session in ``layout`` runs on; nothing when its launcher named the image."""

    if pinned.stack is not None:
        document = {"ref": pinned.image.ref, "digest": pinned.image.digest, "facts": dict(pinned.stack.facts)}
        atomic_write_json(layout.stack_identity, document, options=SHARED)


def image_source(layout: SessionLayout) -> ImageSource:
    """Where the image the session in ``layout`` runs on was named: its stack when it recorded one as it started
    (:func:`record_stack`), else its launcher."""

    return ImageSource.STACK if layout.stack_identity.is_file() else ImageSource.DECLARED


def _require_root_on(layout: SessionLayout, pinned: PinnedImage) -> None:
    """Refuse the session in ``layout`` when its root recipe was committed on another image than ``pinned``; a session
    that committed no root tested nothing on any image."""

    if not layout.root_recipe.is_file():
        return
    rooted = Recipe.from_document(read_json_strict(layout.root_recipe)).base_image_digest
    if rooted == pinned.image.digest:
        return
    changed = ""
    if pinned.stack is not None and layout.stack_identity.is_file():
        recorded = read_json_strict(layout.stack_identity, require_dict=True)["facts"]
        changed = f"; the stack facts that changed: {', '.join(_changed(recorded, pinned.stack.facts))}"
    raise PeersUnavailable(
        f"the session in {layout.root} was rooted on the image {rooted} and this machine runs"
        f" {pinned.image.ref}@{pinned.image.digest}{changed}. Every test would be refused as built on another image:"
        " take the session up again on the image it ran on, or start a new session."
    )


def _changed(recorded: Mapping[str, str], now: Mapping[str, str]) -> list[str]:
    return sorted(name for name in recorded.keys() | now.keys() if recorded.get(name) != now.get(name))


__all__ = ["image_source", "pin_local_image", "record_stack"]
