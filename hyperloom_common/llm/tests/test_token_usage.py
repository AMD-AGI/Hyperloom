# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from types import SimpleNamespace

from hyperloom_common.llm.token_usage import openai_usage_counts, uncached_input_tokens


def test_openai_input_excludes_both_cache_shares():
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=50,
        cache_creation_input_tokens=300,
        prompt_tokens_details=SimpleNamespace(cached_tokens=200),
    )
    assert openai_usage_counts(usage) == {
        "input_tokens": 500,
        "output_tokens": 50,
        "cache_read_input_tokens": 200,
        "cache_creation_input_tokens": 300,
    }


def test_a_missing_usage_has_no_counts():
    assert openai_usage_counts(None) == {}


def test_uncached_input_subtracts_the_cached_prefix():
    assert uncached_input_tokens(100, 30) == 70
    assert uncached_input_tokens(100, None) == 100
    assert uncached_input_tokens(10, 30) == 0
    assert uncached_input_tokens(None, 5) is None
