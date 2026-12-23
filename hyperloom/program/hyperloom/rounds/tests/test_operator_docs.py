# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The operator docs name the tool-cache variable the code accepts, so a rename fails here."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.rounds.suite.rounds import TOOL_CACHE_ENV
from hyperloom_common.checkout import checkout_of

DOCS = checkout_of(Path(__file__).resolve().parents[2]) / "docs"


@pytest.mark.parametrize(
    "doc", ["reference/environment-variables/env-vars-paths.md", "reference/authentication.md", "install/install.md"]
)
def test_the_tool_cache_variable_is_documented_under_its_code_name(doc: str) -> None:
    assert f"`{TOOL_CACHE_ENV}`" in (DOCS / doc).read_text(encoding="utf-8")
