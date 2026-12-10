# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A credential is one of Hyperloom's own, or named by a marker or a word ending in TOKEN; a tuning knob is not."""

from __future__ import annotations

import pytest

from hyperloom_common.credential_names import is_credential_env_name, is_credential_flag


@pytest.mark.parametrize(
    "name",
    [
        "HF_TOKEN",
        "hf_token",
        "HF_TOKEN_2",
        "OPENAI_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "DB_PASSWORD",
        "DB_PASSWD",
        "MY_PRIVATE_KEY",
        "SERVICE_CUSTOM_HEADERS",
        "service_custom_headers",
        # Hyperloom's own credentials whose names carry no marker.
        "HYPERLOOM_SANDBOX_KEY_DEV",
        "HYPERLOOM_SIGNING_KEY_FILE",
    ],
)
def test_a_credential_name_is_one(name):
    assert is_credential_env_name(name)


@pytest.mark.parametrize(
    "name",
    [
        "SGLANG_MAX_NUM_BATCHED_TOKENS",
        "TOKENIZERS_PARALLELISM",
        "SGLANG_USE_AITER_FP8_PER_TOKEN",
        "HIP_FORCE",
        "GIT_AUTHOR_NAME",
        "HYPERLOOM_SETUP_ENV_AUTHORITATIVE",
        "NODE_TLS_REJECT_UNAUTHORIZED",
        "HIPDNN_TOKEN_MAJOR_GQA_WMMA",
        "HIPDNN_TOKEN_MAJOR_GQA_DECODE_VEC",
        "HIPDNN_TOKEN_MAJOR_GQA_DECODE_VEC_BPC",
    ],
)
def test_a_tuning_knob_is_not_a_credential(name):
    assert not is_credential_env_name(name)


@pytest.mark.parametrize("flag", ["--hf-token", "--api-key", "--api-key=sk", "--ssl-keyfile-password"])
def test_a_flag_named_like_a_credential_is_one(flag):
    assert is_credential_flag(flag)


@pytest.mark.parametrize("flag", ["--max-num-batched-tokens", "--tokenizer-mode", "--tp", "--chunked-prefill-size"])
def test_a_tuning_flag_is_not_a_credential(flag):
    assert not is_credential_flag(flag)
