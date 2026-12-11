# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Which GPUs a ROCm process sees: the visible-devices mask variables, their parsing and the device count.

Standard library and :mod:`hyperloom_common.kfd` only: every package reads it.

Two levels select cards. ``ROCR_VISIBLE_DEVICES`` slices the host's cards and renumbers them ``0..N-1``;
``HIP_VISIBLE_DEVICES`` (``CUDA_VISIBLE_DEVICES`` when HIP's is unset) indexes into whatever ROCr exposed, so its ids
are positions inside the ROCr slice and absolute only when no ROCr mask is set. ``HSA_VISIBLE_DEVICES`` and
``GPU_DEVICE_ORDINAL`` select nothing on current ROCm (``HSA_VISIBLE_DEVICES=1`` alone still shows two cards of two);
they stay in :data:`GPU_MASK_ENV_NAMES` only so a child that must see no GPU blanks every name.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, MutableMapping
from typing import Any

from hyperloom_common import kfd

__all__ = [
    "GPU_MASK_ENV_NAMES",
    "HIP_LEVEL_VARS",
    "ROCR_LEVEL_VARS",
    "VISIBLE_DEVICE_VARS",
    "detect_gpu_count",
    "effective_devices",
    "effective_mask_tokens",
    "is_rocr_level",
    "mask_tokens",
    "parse_device_list",
    "pin_cards",
]

#: The ROCr-level mask: slices the host's cards and renumbers them ``0..N-1``.
ROCR_LEVEL_VARS: tuple[str, ...] = ("ROCR_VISIBLE_DEVICES",)

#: HIP-level masks, in precedence order: they index INTO whatever ROCr exposed.
HIP_LEVEL_VARS: tuple[str, ...] = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")

#: Pin-resolution precedence: ROCr level before HIP level.
VISIBLE_DEVICE_VARS: tuple[str, ...] = ROCR_LEVEL_VARS + HIP_LEVEL_VARS

#: Every name that has selected hardware, the legacy ones included, for env scrubbing and hiding.
GPU_MASK_ENV_NAMES: tuple[str, ...] = VISIBLE_DEVICE_VARS + ("HSA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")


def is_rocr_level(var: str) -> bool:
    """Does ``var`` slice and renumber the device set (rather than index it)?

    Args:
        var: A visible-devices env var name.

    Returns:
        ``True`` for the ROCr-level mask, whose member ids are logical
        positions from the child's point of view.
    """
    return str(var or "") in ROCR_LEVEL_VARS


def mask_tokens(raw: Any) -> list[str]:
    """Split a visible-devices mask into its device tokens.

    Tokens are NOT required to be numeric: ROCm accepts GPU UUID masks
    (``ROCR_VISIBLE_DEVICES=GPU-a1b2c3,GPU-d4e5f6``), and those still say how
    MANY devices the child will see, which is all the logical-index arithmetic
    needs.

    Args:
        raw: A ``,``/``;``-separated mask, or an already-parsed YAML sequence.

    Returns:
        Non-empty tokens in order, duplicates preserved.
    """
    if isinstance(raw, (list, tuple)):
        parts = [str(p) for p in raw]
    else:
        parts = str(raw if raw is not None else "").replace(";", ",").split(",")
    return [tok for tok in (p.strip() for p in parts) if tok]


def _is_negative_ordinal(tok: str) -> bool:
    """Is ``tok`` a negative device ordinal, i.e. a token that names no device?"""
    return tok.startswith("-") and tok[1:].isdigit()


def effective_mask_tokens(raw: Any) -> list[str]:
    """The devices a mask actually exposes, in the order the runtime sees them.

    :func:`mask_tokens` is the LITERAL split; this is the *effective* set. A
    negative ordinal names no device and is dropped. A mask naming one device
    twice (``1,1``, or ``0,00``) exposes none: ROCm refuses it whole.
    Non-numeric tokens are kept — a UUID mask names real devices.

    Args:
        raw: A ``,``/``;``-separated mask, or an already-parsed YAML sequence.

    Returns:
        Tokens without negative ordinals, in order and their original spelling;
        ``[]`` when a device repeats.
    """
    tokens = [tok for tok in mask_tokens(raw) if not _is_negative_ordinal(tok)]
    keys = {str(int(tok)) if tok.isdigit() else tok for tok in tokens}
    return tokens if len(keys) == len(tokens) else []


def effective_devices(environ: Mapping[str, str]) -> list[str] | None:
    """The cards a process with ``environ`` sees, named as the host names them; ``None`` when no mask narrows them.

    The ROCr mask slices the host's cards and the HIP-level mask picks positions inside that slice. A set mask is
    terminal, a blank one included: a blank mask, a mask that repeats a device, or a HIP position past the ROCr slice
    leaves no card (``ROCR=1`` + ``HIP=1`` shows none). A non-numeric HIP token (a UUID) names its card directly.

    Args:
        environ: The environment the process runs with.

    Returns:
        The cards' tokens (absolute ids, or UUIDs as written), in the order the process numbers them.
    """
    rocr_raw = environ.get(ROCR_LEVEL_VARS[0])
    rocr = None if rocr_raw is None else effective_mask_tokens(rocr_raw)
    hip_raw = next((environ[name] for name in HIP_LEVEL_VARS if name in environ), None)
    if hip_raw is None:
        return rocr
    hip = effective_mask_tokens(hip_raw)
    if rocr is None:
        return hip
    picked: list[str] = []
    for tok in hip:
        if tok.isdigit() and int(tok) >= len(rocr):
            return []
        picked.append(rocr[int(tok)] if tok.isdigit() else tok)
    return picked


def pin_cards(env: MutableMapping[str, Any], cards: Iterable[int | str]) -> None:
    """Give a child with ``env`` exactly ``cards``, in place: every inherited mask is dropped, ROCr names the cards and
    HIP counts ``0..N-1`` inside them. HIP's is set although it narrows nothing, since Ray (which vLLM imports at
    start) refuses a ROCr mask without it."""
    named = [str(card) for card in cards]
    for name in GPU_MASK_ENV_NAMES:
        env.pop(name, None)
    env[ROCR_LEVEL_VARS[0]] = ",".join(named)
    env[HIP_LEVEL_VARS[0]] = ",".join(str(index) for index in range(len(named)))


def detect_gpu_count() -> int:
    """How many GPUs this process sees: its masks' :func:`effective_devices`, else the GPUs the kernel lists to this view
    (:func:`hyperloom_common.kfd.gpu_ids`, which leaves out a container's refused nodes as the runtime does); 0 when the
    kernel lists none or its list cannot be read."""
    devices = effective_devices(os.environ)
    if devices is not None:
        return len(devices)
    try:
        return len(kfd.gpu_ids())
    except kfd.KfdUnreadable:
        return 0


def parse_device_list(raw: Any) -> list[int]:
    """Parse a visible-devices mask into absolute NUMERIC device ids.

    Args:
        raw: A ``,``/``;``-separated mask (``"4,5,6,7"``) or a YAML sequence;
            ``None`` and malformed entries are tolerated.

    Returns:
        The numeric members of :func:`effective_mask_tokens`, in order; ``[]``
        for an empty mask and for a non-numeric one (e.g. a UUID mask), which is
        why callers that need a device COUNT must use
        :func:`effective_mask_tokens`.
    """
    return [int(tok) for tok in effective_mask_tokens(raw) if tok.isdigit()]
