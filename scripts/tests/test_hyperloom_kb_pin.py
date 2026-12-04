# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""src/hyperloom_kb is the copy of the Hyperloom-KB commit scripts/hyperloom_kb_upstream.toml pins."""

from __future__ import annotations

from pathlib import Path

import pytest
import sync_hyperloom_kb

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="reads this repository's git checkout")


def test_src_hyperloom_kb_is_the_pinned_hyperloom_kb_commit() -> None:
    pin = sync_hyperloom_kb.read_pin(ROOT)
    listing = sync_hyperloom_kb.tree_listing(ROOT)

    assert sync_hyperloom_kb.digest(listing, pin.overlay) == pin.listing, (
        f"src/hyperloom_kb differs from {pin.repository} {pin.commit}, the commit "
        "scripts/hyperloom_kb_upstream.toml pins. Make the change in Hyperloom-KB, then copy its merged commit with "
        "`python scripts/sync_hyperloom_kb.py --source <Hyperloom-KB checkout>`."
    )
    assert pin.overlay <= listing.keys(), "a file the pin's overlay names is missing from src/hyperloom_kb"
