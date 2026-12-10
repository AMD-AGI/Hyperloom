# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Folding an identifier into one filesystem path segment."""

from __future__ import annotations

import re


def fs_safe_id(value: str, *, fallback: str = "anon") -> str:
    """Fold an identifier into a single path segment every filesystem accepts."""
    folded = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "")).strip("-._")
    return folded or fallback
