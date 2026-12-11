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

An image the launcher names is its statement that the environment is that image's. A base launch an enablement
handed over after it installed packages in place says otherwise (:func:`require_image_names_environment`): the
session's compiled-code cache, native builds and RSI cases would be kept under an image the environment no longer is.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Mapping

from hyperloom_common.io import SHARED, atomic_write_json
from hyperloom_common.jsonio import read_json_strict
from hyperloom.contracts.recipe import Recipe
from hyperloom.measure.pins import (
    IMAGE_DIGEST_VAR,
    IMAGE_REF_VAR,
    ActiveImage,
    ImagePinError,
    ImageSource,
    PinnedImage,
    pin_session_image,
)
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from inference_suite.contracts import BaseLaunch

log = logging.getLogger(__name__)

#: How a base launch names packages an enablement installed into the environment it was measured in.
_INSTALLED_IN_PLACE = "environment_closure"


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


def require_image_names_environment(image: ActiveImage, base: BaseLaunch) -> None:
    """Refuse a session on ``image`` and ``base`` when a launcher named the image and ``base`` was measured after an
    enablement installed packages in place; raises :class:`PeersUnavailable` saying how to start it."""

    if image.source is ImageSource.STACK or _INSTALLED_IN_PLACE not in {e.partition(":")[0] for e in base.unexpressed}:
        return
    raise PeersUnavailable(
        f"the base launch was measured after an enablement installed packages into its environment"
        f" ({_INSTALLED_IN_PLACE}), so the environment is not the image {image.ref}@{image.digest} that"
        f" {IMAGE_REF_VAR} and {IMAGE_DIGEST_VAR} name. Unset both to run the session under the identity of the"
        " software stack this machine runs, after the handover's rebuild.sh when the container was restarted."
    )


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


__all__ = ["image_source", "pin_local_image", "record_stack", "require_image_names_environment"]
