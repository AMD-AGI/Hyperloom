# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Setting a host up to run Hyperloom: ``hyperloom setup``, ``hyperloom check`` and the install scripts."""

from pathlib import Path

#: The install scripts, shipped as package data.
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
