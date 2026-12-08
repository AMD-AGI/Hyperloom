# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The image a session measured on this machine's cards runs on, pinned once as the command starts.

:func:`pin_local_image` pins it (:func:`~hyperloom.measure.pins.pin_session_image`): the image the launcher names, or,
when it names none, the identity of this machine's software stack, which every later reader of the image then reads
from the environment and every recipe of the session carries as its base image. The command line calls it for the
commands that measure on this machine's cards and never for a hosted one, whose image its launcher must name.

A new session on a stack records the stack's facts in its toolbox directory once, as its directory is made
(:func:`record_stack`).
"""

from __future__ import annotations

import logging
import os
import time

from hyperloom_common.io import SHARED, atomic_write_json
from hyperloom.measure.pins import ImagePinError, PinnedImage, pin_session_image
from hyperloom_multibranch.scheduling.layout import SessionLayout
from hyperloom_multibranch.scheduling.peers import PeersUnavailable

log = logging.getLogger(__name__)


def pin_local_image(framework: str) -> PinnedImage:
    """Pin the image a session of ``framework`` measured on this machine's cards runs on, and log where it was named
    from. Raises :class:`PeersUnavailable` when the image cannot be pinned. Blocks."""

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
    return pinned


def record_stack(layout: SessionLayout, pinned: PinnedImage) -> None:
    """Record the facts of the stack a new session in ``layout`` runs on; nothing when its launcher named the image."""

    if pinned.stack is not None:
        document = {"ref": pinned.image.ref, "digest": pinned.image.digest, "facts": dict(pinned.stack.facts)}
        atomic_write_json(layout.stack_identity, document, options=SHARED)


__all__ = ["pin_local_image", "record_stack"]
