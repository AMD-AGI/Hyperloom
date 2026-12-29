# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from hyperloom_common.secret_values import redact_secret_values

_SECRET = "s3cr3tvalue"
# Assembled so the test file itself never holds a literal PEM header or AWS key that secret scanners flag.
_PEM_LABEL = "PRIVATE " + "KEY"


@pytest.mark.parametrize(
    ("text", "redacted"),
    [
        (f"-----BEGIN RSA {_PEM_LABEL}-----\n{_SECRET}\n-----END RSA {_PEM_LABEL}-----", "[REDACTED]"),
        ("ASIA" + "ABCDEFGHIJKLMNOP", "[REDACTED]"),
        (
            f"https://bucket.s3.amazonaws.com/k?X-Amz-Signature={_SECRET}&x=1",
            "https://bucket.s3.amazonaws.com/k?X-Amz-Signature=[REDACTED]&x=1",
        ),
        (f"ocp-apim-subscription-key={_SECRET}", "ocp-apim-subscription-key=[REDACTED]"),
        (f"x-authorization={_SECRET}", "x-authorization=[REDACTED]"),
        (f"serve --api-key {_SECRET}", "serve --api-key [REDACTED]"),
        (f"serve --hf-token={_SECRET}", "serve --hf-token=[REDACTED]"),
    ],
)
def test_every_persisted_text_shape_is_masked_in_diagnostics(text: str, redacted: str) -> None:
    assert redact_secret_values(text) == redacted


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
