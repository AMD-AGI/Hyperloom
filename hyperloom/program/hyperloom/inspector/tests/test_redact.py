# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import time

import pytest

from hyperloom.inspector.redact import MASK, is_secret_key, redact, redact_lines, redact_text
from hyperloom.inspector.tests.conftest import FAKE_KEY, FAKE_SECRET


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "ANTHROPIC_API_KEY",
        "HF_TOKEN",
        "db-password",
        "credentials",
        "secret",
        "apiKey",
        "ApiKey",
        "Token",
        "x-api-key",
        "customHeaders",
    ],
)
def test_secret_keys(key):
    assert is_secret_key(key)


@pytest.mark.parametrize("key", ["input_tokens", "output_tokens", "max_tokens", "tokenizer", "keyword", "path"])
def test_counters_and_plain_keys_stay_visible(key):
    assert not is_secret_key(key)


@pytest.mark.parametrize(
    "key",
    [
        "peerToken",
        "clientSecret",
        "dbPassword",
        "secretKey",
        "privateKey",
        "accessKey",
        "private_key",
        "ssh-private-key",
        "oauth2Token",
    ],
)
def test_a_camel_case_key_and_a_key_that_names_a_key_are_secret(key):
    assert redact({key: FAKE_SECRET}) == {key: MASK}


@pytest.mark.parametrize("key", ["maxTokens", "tokenLimit", "cache_key", "publicKey"])
def test_a_camel_case_counter_and_a_key_that_is_no_secret_s_stay_visible(key):
    assert redact({key: "512"}) == {key: "512"}


def test_a_camel_case_secret_is_masked_in_a_json_line_of_a_log_and_in_text_that_is_not_parsed():
    line = f'{{"event": "start", "peerToken": "{FAKE_SECRET}", "maxTokens": 512}}\n'
    assert redact_lines(line) == f'{{"event": "start", "peerToken": "{MASK}", "maxTokens": 512}}\n'
    torn = redact_text(f'{{"privateKey": "{FAKE_SECRET}", "maxTokens": "512", "x": ')
    assert FAKE_SECRET not in torn and '"maxTokens": "512"' in torn


@pytest.mark.parametrize(
    "text",
    [
        f"key {FAKE_KEY} here",
        "hf_" + "a" * 30,
        "ghp_" + "b" * 30,
        "Authorization: Bearer abcdefgh12345678",
        f"x-api-key: {FAKE_SECRET}",
        f"ANTHROPIC_API_KEY={FAKE_SECRET}",
        '"HF_TOKEN": "hfvalue123"',
    ],
)
def test_text_patterns_are_masked(text):
    out = redact_text(text)
    assert MASK in out
    assert "abcdefgh12345678" not in out and FAKE_SECRET not in out and FAKE_KEY not in out and "hfvalue123" not in out


def test_url_credentials_keep_user_and_host():
    assert redact_text("https://bob:hunter2@example.com/x") == f"https://bob:{MASK}@example.com/x"


def test_plain_text_is_unchanged():
    text = "max_num_batched_tokens=8192 --tp 4 tokens=100"
    assert redact_text(text) == text


def test_redact_recurses_and_keeps_counters():
    value = {
        "api_key": "abc",
        "input_tokens": 1000,
        "nested": [{"HF_TOKEN": "zzz", "msg": f"use {FAKE_KEY}"}],
        "empty_token": "",
    }
    out = redact(value)
    assert out["api_key"] == MASK
    assert out["input_tokens"] == 1000
    assert out["nested"][0]["HF_TOKEN"] == MASK
    assert FAKE_KEY not in out["nested"][0]["msg"]
    assert out["empty_token"] == ""
    assert value["api_key"] == "abc", "the input must not be mutated"


def test_hyperloom_mask_shows_as_the_inspector_s():
    assert redact_text(f"authorization={FAKE_SECRET}") == f"authorization={MASK}"


@pytest.mark.parametrize(
    "text",
    [
        f"--api-key {FAKE_SECRET} --tp 4",
        f"--hf-token={FAKE_SECRET}",
        f"AWS_SECRET_ACCESS_KEY={FAKE_SECRET}",
        f'"LLM_GATEWAY_KEY": "{FAKE_SECRET}"',
        f"Authorization: Basic {FAKE_SECRET}",
    ],
)
def test_credential_flags_names_and_headers_are_masked_in_text(text):
    out = redact_text(text)
    assert FAKE_SECRET not in out and MASK in out


def test_tuning_flags_stay_visible():
    text = "--max-num-batched-tokens 8192 --tp 4 --model /models/Qwen3-8B --kv-cache-dtype fp8"
    assert redact_text(text) == text


def test_an_environment_mapping_masks_every_credential_name_hyperloom_does():
    value = {
        "launch_env": {"MY_SERVICE_KEY": "v1", "HYPERLOOM_SANDBOX_KEY_DEV": "v2", "VLLM_USE_V1": "1"},
        "operator_extra_env": {"MY_CUSTOM_HEADERS": "x-key: v3"},
        "idempotency_key": "baseline-1",
    }
    out = redact(value)
    assert out["launch_env"] == {"MY_SERVICE_KEY": MASK, "HYPERLOOM_SANDBOX_KEY_DEV": MASK, "VLLM_USE_V1": "1"}
    assert out["operator_extra_env"]["MY_CUSTOM_HEADERS"] == MASK
    assert out["idempotency_key"] == "baseline-1", "a key outside an environment mapping is a document field"


def test_an_environment_mapping_masks_a_credential_name_s_number_and_flag_too_but_not_none_or_empty_text():
    value = {"HF_TOKEN": 12345678, "MY_API_KEY": True, "KB_STORE_TOKEN": 99, "SECRET": None, "PASSWORD": ""}
    assert redact({"launch_env": value})["launch_env"] == {
        **dict.fromkeys(("HF_TOKEN", "MY_API_KEY", "KB_STORE_TOKEN"), MASK),
        "SECRET": None,
        "PASSWORD": "",
    }


def test_hyperloom_secret_names_are_masked_as_keys_anywhere():
    assert redact({"task": {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE"}})["task"]["AWS_ACCESS_KEY_ID"] == MASK


def test_a_secret_key_masks_any_text_list_or_mapping_it_holds():
    out = redact(
        {
            "token": ["a", "b"],
            "credentials": {"user": "u", "pw": "p"},
            "api_key": 12345,
            "password": "",
            "secret": None,
        }
    )
    assert out == {"token": MASK, "credentials": MASK, "api_key": MASK, "password": "", "secret": None}


def test_a_number_under_a_token_key_and_any_flag_stay_visible_and_other_numbers_are_masked():
    metrics = {
        "joules_per_input_token": 0.12,
        "joules_per_output_token": 1.5,
        "joules_per_total_token": 0.4,
        "time_to_first_token": 0.25,
        "max_token": 8192,
        "use_token": True,
        "holds_credentials": False,
        "api_token": "abc",
        "db_password": 12345678,
        "secret": 42,
    }
    assert redact(metrics) == {**metrics, "api_token": MASK, "db_password": MASK, "secret": MASK}


def test_masking_time_is_linear_in_the_length_of_a_run():
    text = "a" * 50_000
    started = time.perf_counter()
    assert redact_text(text) == text
    assert time.perf_counter() - started < 1.0


def test_a_secret_key_masks_its_quoted_value_in_text_that_is_not_parsed():
    out = redact_text('{"credentials": "CREDVALUE", "Authorization": "Basic AUTHVALUE", "input_tokens": "512", "x": ')
    assert "CREDVALUE" not in out and "AUTHVALUE" not in out
    assert '"input_tokens": "512"' in out
