# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Setting a host up to run Hyperloom: ``hyperloom setup``, ``hyperloom check`` and the install scripts."""

import argparse
import sys
from pathlib import Path

#: The install scripts, shipped as package data.
ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def parse_host_args(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    """Allow discovery on native Windows, but never start Linux host operations there."""
    args = parser.parse_args(argv)
    if sys.platform == "win32":
        parser.error("execution requires a Linux host; only command help is available on native Windows")
    return args
