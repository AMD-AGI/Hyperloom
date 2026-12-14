# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Edge cases of the LLM configuration parsers."""

from __future__ import annotations


def test_llm_config_parse_edges() -> None:
    from hyperloom_common.llm.llm_config import claude_sdk_env_options
    from hyperloom_common.llm.llm_headers import parse_custom_headers

    assert parse_custom_headers(None) == {}
    assert parse_custom_headers("   ") == {}
    assert parse_custom_headers('{"X-Team": " hyperloom ", "": "drop"}') == {"X-Team": "hyperloom"}
    assert parse_custom_headers("{not json}\nX-Fallback: yes") == {"X-Fallback": "yes"}

    assert claude_sdk_env_options(env={}) == {}
