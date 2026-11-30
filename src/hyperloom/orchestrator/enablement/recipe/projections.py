# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The id a contributing root is published under."""

from __future__ import annotations

import hashlib


def root_id_for(path: str) -> str:
    """Return the stable, non-revealing id of the root at ``path``.

    A digest rather than the path itself: the id travels into the breakdown,
    where an absolute host path names nothing a consumer can resolve and is
    internal environment information besides.
    """
    return hashlib.sha256(str(path or "").encode("utf-8")).hexdigest()[:16]
