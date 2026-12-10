# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hugging Face's cache is found where huggingface_hub puts it, and only at an absolute path."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom_common.hf_cache import default_hf_home, hub_cache


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"XDG_CACHE_HOME": "/xdg", "HOME": "/home/u"}, Path("/xdg/huggingface")),
        ({"XDG_CACHE_HOME": "relative", "HOME": "/home/u"}, Path("/home/u/.cache/huggingface")),
        ({"XDG_CACHE_HOME": "/xdg"}, Path("/xdg/huggingface")),
        ({"HOME": "relative"}, None),
        ({}, None),
    ],
)
def test_default_hf_home(env: dict[str, str], expected: Path | None) -> None:
    assert default_hf_home(env) == expected


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"HF_HUB_CACHE": "/hub", "HF_HOME": "/hf", "HOME": "/home/u"}, Path("/hub")),
        ({"HF_HOME": "/hf", "XDG_CACHE_HOME": "/xdg"}, Path("/hf/hub")),
        ({"XDG_CACHE_HOME": "/xdg"}, Path("/xdg/huggingface/hub")),
        ({"HOME": "/home/u"}, Path("/home/u/.cache/huggingface/hub")),
        ({"HF_HOME": "relative", "HOME": "/home/u"}, None),
        ({}, None),
    ],
)
def test_hub_cache(env: dict[str, str], expected: Path | None) -> None:
    assert hub_cache(env) == expected
