# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Hyperloom-KB, as Arbor carries it: its client side in ``vendor/hyperloom_kb``. ``vendor/VENDOR.md`` names the commit
it was taken at and what differs from it. Nothing is installed or cloned.

``add_to_path()`` puts ``vendor/`` on ``sys.path`` ahead of site-packages, so this copy is the one imported even where
another ``hyperloom_kb`` is installed. It never goes on ``PYTHONPATH``: agent shells inherit Arbor's environment. Only
the collector imports it (``arbor.collect kb``), in the end callback's own process.
"""

from __future__ import annotations

import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor"


def carried() -> bool:
    """Whether this tree carries the copy. Arbor's public tree leaves ``vendor/`` out (``.gitattributes``), and a
    campaign there shares nothing. It looks for the package, never imports
    it."""

    return (VENDOR / "hyperloom_kb" / "__init__.py").is_file()


def add_to_path() -> None:
    """Put the carried copy first on ``sys.path``."""

    if str(VENDOR) not in sys.path:
        sys.path.insert(1, str(VENDOR))
