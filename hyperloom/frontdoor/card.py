# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The GPUs this run sees: their label, their architecture and memory, and how many.

A base launch is resolved for a kind of card, so the front door reads the machine's cards once, as Hyperloom 1.x
does, through ``hyperloom_common``. Nothing here fails a run: on a machine where no card can be read, every fact is
empty, and the run needs ``--gpu-type`` to name the card it is for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Card:
    """What was read of this machine's cards. Each fact is empty when it could not be read."""

    label: str = ""
    gfx: str | None = None
    memory_mib: int | None = None
    count: int = 0
    #: The card as its probe describes it (``hyperloom_common.gpu_card.GpuCard``): its compute units, its clock and
    #: its memory bandwidth among them, which the roofline's ceiling is worked out from. ``None`` when none was read.
    facts: Any = field(default=None, compare=False)


def read() -> Card:
    """This machine's cards, when they are one kind and a probe describes them; else what could be read."""
    count = 0
    try:
        from hyperloom_common import gpu_card, visible_devices

        count = visible_devices.detect_gpu_count()
        card = gpu_card.one_kind(gpu_card.read_cards())
    except Exception:  # noqa: BLE001 - a machine with no card, or no probe, is not an error here
        return Card(count=count)
    return Card(
        label=gpu_card.board_label(card.name), gfx=card.gfx or None, memory_mib=card.memory_mib or None, count=count,
        facts=card,
    )  # fmt: skip


__all__ = ["Card", "read"]
