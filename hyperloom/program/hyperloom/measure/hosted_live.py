# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A number read out of a document the backend does not trust, such as a runner's ``progress.json``
(:class:`~hyperloom.measure.runner.service.Progress`)."""

from __future__ import annotations

import math

__all__ = ["finite_number"]


def finite_number(value: object) -> float | None:
    """``value`` as a float when it is a finite number (a bool is not one); ``None`` for anything else, including an
    integer too large for a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None
