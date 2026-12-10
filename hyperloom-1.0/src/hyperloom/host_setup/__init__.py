# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Setting a host up to run Hyperloom: ``hyperloom setup``, ``hyperloom check`` and the install scripts."""

from pathlib import Path

#: The install scripts, shipped as package data.
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
#: The installer for a container image; ``install_baremetal.sh`` beside it is the bare-metal one.
INSTALL_SCRIPT = ASSETS_DIR / "install.sh"
