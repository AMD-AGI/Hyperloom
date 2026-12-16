# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a DeepSeek Harness session takes from the environment: the output-token cap and its child's gateway."""

from __future__ import annotations

import pytest

from hyperloom_common.llm.deepseek_session import (
    GATEWAY_API_KEY_ENV,
    GATEWAY_BASE_URL_ENV,
    MAX_TOKENS_ENV,
    DeepSeekSessionUnavailableError,
    child_environment,
    max_tokens_from_env,
)


def test_the_output_token_cap_is_none_when_unset_and_the_number_when_set() -> None:
    assert max_tokens_from_env({}) is None
    assert max_tokens_from_env({MAX_TOKENS_ENV: "  "}) is None
    assert max_tokens_from_env({MAX_TOKENS_ENV: " 4096 "}) == 4096


@pytest.mark.parametrize("raw", ["many", "1.5", "0", "-8"], ids=["a_word", "a_fraction", "zero", "negative"])
def test_an_output_token_cap_that_is_no_positive_integer_is_refused_by_its_name_and_value(raw: str) -> None:
    with pytest.raises(DeepSeekSessionUnavailableError, match=MAX_TOKENS_ENV) as refused:
        max_tokens_from_env({MAX_TOKENS_ENV: raw})

    assert repr(raw) in str(refused.value)


@pytest.fixture
def _the_process_s_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://process.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "of-the-process")
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("GIT_DIR", "/elsewhere/.git")
    monkeypatch.setenv("GIT_WORK_TREE", "/elsewhere")


@pytest.mark.usefixtures("_the_process_s_gateway")
def test_a_child_s_gateway_is_the_overrides_and_not_the_process_s() -> None:
    session = {"OPENAI_BASE_URL": "https://session.example/v1", "OPENAI_API_KEY": "of-the-session"}

    env = child_environment(session, "ask")

    assert env[GATEWAY_BASE_URL_ENV] == "https://session.example/v1"
    assert env[GATEWAY_API_KEY_ENV] == "of-the-session"
    assert env["OPENAI_API_KEY"] == "of-the-session", "the overrides themselves reach the child too"


@pytest.mark.usefixtures("_the_process_s_gateway")
def test_a_child_with_no_overrides_takes_the_process_s_gateway_its_mode_and_no_git_directory() -> None:
    env = child_environment(None, "ask")

    assert env[GATEWAY_BASE_URL_ENV] == "https://process.example/v1"
    assert env[GATEWAY_API_KEY_ENV] == "of-the-process"
    assert env["DSH_PERMISSION_MODE"] == "ask"
    assert "GIT_DIR" not in env and "GIT_WORK_TREE" not in env
