# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from hyperloom_common.secret_values import find_secret_value, redact_secret_values

_SECRET = "s3cr3tvalue"
# Assembled so the test file itself never holds a literal PEM header or AWS key that secret scanners flag.
_PEM_LABEL = "PRIVATE " + "KEY"


@pytest.mark.parametrize(
    ("text", "kind", "redacted"),
    [
        (
            f"-----BEGIN RSA {_PEM_LABEL}-----\n{_SECRET}\n-----END RSA {_PEM_LABEL}-----",
            "private key block",
            "[REDACTED]",
        ),
        ("ASIA" + "ABCDEFGHIJKLMNOP", "aws access key", "[REDACTED]"),
        (
            f"https://bucket.s3.amazonaws.com/k?X-Amz-Signature={_SECRET}&x=1",
            "presigned url",
            "https://bucket.s3.amazonaws.com/k?X-Amz-Signature=[REDACTED]&x=1",
        ),
        (f"ocp-apim-subscription-key={_SECRET}", "authorization header", "ocp-apim-subscription-key=[REDACTED]"),
        (f"x-authorization={_SECRET}", "authorization header", "x-authorization=[REDACTED]"),
        (f"serve --api-key {_SECRET}", "credential flag", "serve --api-key [REDACTED]"),
        (f"serve --hf-token={_SECRET}", "credential flag", "serve --hf-token=[REDACTED]"),
    ],
)
def test_every_kind_the_collector_refuses_is_masked_in_diagnostics(text: str, kind: str, redacted: str) -> None:
    assert find_secret_value(text) == kind
    assert redact_secret_values(text) == redacted


def test_prose_counts_only_token_formats() -> None:
    prose = "The decode cost per token: 3 ms, and the password=reset flow was not touched."

    assert find_secret_value(prose, prose=True) is None
    assert find_secret_value(prose) == "credential assignment"
    assert find_secret_value("see Bearer abcdefghijklmnop", prose=True) == "bearer token"


@pytest.mark.parametrize(
    "text",
    [
        "serve --use-auth-token --model /m",
        "serve --hf-token\nTraceback (most recent call last)",
        "serve --eos-token </s>",
    ],
)
def test_a_credential_flag_masks_no_next_flag_next_line_or_special_token(text: str) -> None:
    assert redact_secret_values(text) == text


def test_benchmark_flags_and_keys_are_not_secrets() -> None:
    text = "--max-num-batched-tokens 8192 max_completion_tokens=12 TOKENIZERS_PARALLELISM=false"

    assert redact_secret_values(text) == text
