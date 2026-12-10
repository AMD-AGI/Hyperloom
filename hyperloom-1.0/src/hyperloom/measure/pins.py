"""The image the current machine runs.

The image digest has no file or environment variable the platform fills in, so it comes
from two environment variables the operator or the hosting layer sets. A local session
whose launcher sets neither runs on the identity of its software stack instead
(:func:`pin_session_image`, :mod:`hyperloom.measure.stack_identity`), which it writes into
the same two variables as it starts, so every later reader of the image reads it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from hyperloom.measure.docs import PREFIXED_SHA256_RE

if TYPE_CHECKING:
    from hyperloom.measure.stack_identity import StackIdentity

__all__ = [
    "IMAGE_DIGEST_VAR",
    "IMAGE_REF_VAR",
    "ActiveImage",
    "ImagePinError",
    "ImageSource",
    "PinnedImage",
    "active_image",
    "pin_session_image",
]

IMAGE_REF_VAR = "HYPERLOOM_ACTIVE_IMAGE_REF"
IMAGE_DIGEST_VAR = "HYPERLOOM_ACTIVE_IMAGE_DIGEST"

_ZERO_DIGEST = "sha256:" + "0" * 64


class ImagePinError(ValueError):
    """The active image cannot be named by a real digest."""


class ImageSource(str, Enum):
    """Where the image a machine runs is named from: the launcher's two variables, or its software stack."""

    DECLARED = "declared"
    STACK = "stack"


@dataclass(frozen=True)
class ActiveImage:
    """The framework image the current machine runs."""

    ref: str
    digest: str

    @property
    def source(self) -> ImageSource:
        """Whether a launcher named the image, or its stack's identity stands in for one: a stack's reference is in a
        form no registry serves (:data:`~hyperloom.measure.stack_identity.STACK_REF_PREFIX`)."""

        from hyperloom.measure.stack_identity import STACK_REF_PREFIX

        return ImageSource.STACK if self.ref.startswith(STACK_REF_PREFIX) else ImageSource.DECLARED

    def env(self) -> dict[str, str]:
        """The variables that name this image to a process started with them."""

        return {IMAGE_REF_VAR: self.ref, IMAGE_DIGEST_VAR: self.digest}


@dataclass(frozen=True)
class PinnedImage:
    """The image a session pinned as it started, and the stack whose identity stands in for it, ``None`` when the
    launcher named it."""

    image: ActiveImage
    stack: StackIdentity | None


def _image(ref: str, digest: str) -> ActiveImage:
    if not ref:
        raise ImagePinError("the active image has no reference")
    if not PREFIXED_SHA256_RE.fullmatch(digest) or digest == _ZERO_DIGEST:
        raise ImagePinError(f"the active image digest {digest!r} is not a real sha256:<64 hex> digest")
    return ActiveImage(ref=ref, digest=digest)


def active_image(env: Mapping[str, str] | None = None) -> ActiveImage:
    """The image from ``HYPERLOOM_ACTIVE_IMAGE_REF`` and ``HYPERLOOM_ACTIVE_IMAGE_DIGEST``.

    Nothing inside a SaFE container states its own image digest, so the operator or the
    hosting layer sets both. Missing or malformed values raise.
    """

    env = os.environ if env is None else env
    missing = [var for var in (IMAGE_REF_VAR, IMAGE_DIGEST_VAR) if not env.get(var)]
    if missing:
        raise ImagePinError(f"cannot name the active image: {', '.join(missing)} not set")
    return _image(env[IMAGE_REF_VAR], env[IMAGE_DIGEST_VAR])


def pin_session_image(framework: str, environ: MutableMapping[str, str]) -> PinnedImage:
    """Pin the image a local session of ``framework`` runs on in ``environ``: the one its launcher names, when it sets
    either variable (:func:`active_image`, which refuses one without the other), else the identity of this machine's
    software stack (:func:`~hyperloom.measure.stack_identity.stack_identity`), written into both variables. Raises
    :class:`ImagePinError` when the named image cannot be pinned or the stack cannot be identified. Blocks.

    Only a session measured on this machine's cards may run on its stack: a hosted sandbox runs another image, which
    its launcher names.
    """

    from hyperloom.measure.stack_identity import StackProbeError, stack_identity

    if any(environ.get(var) for var in (IMAGE_REF_VAR, IMAGE_DIGEST_VAR)):
        return PinnedImage(active_image(environ), None)
    try:
        stack = stack_identity(framework)
    except StackProbeError as exc:
        raise ImagePinError(
            f"{IMAGE_REF_VAR} and {IMAGE_DIGEST_VAR} are not set and this machine's software stack cannot be"
            f" identified in their place: {exc}"
        ) from exc
    image = ActiveImage(ref=stack.ref, digest=stack.digest)
    environ.update(image.env())
    return PinnedImage(image, stack)
