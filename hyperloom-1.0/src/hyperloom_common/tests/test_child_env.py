# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A measured child inherits no start-up hook, no ``--extra-env`` blob and no credential but ``HF_TOKEN``."""

from __future__ import annotations

from hyperloom_common.child_env import without_credentials


def test_a_measured_child_keeps_knobs_and_the_model_download_token_and_loses_every_other_credential():
    env = {
        "AMD_API_KEY": "amd-secret",
        "ANTHROPIC_API_KEY": "anthropic-secret",
        "LLM_GATEWAY_KEY": "gateway-secret",
        "KB_STORE_TOKEN": "kb-secret",
        "GITHUB_TOKEN": "gh-secret",
        "SERVICE_SECRET_KEY": "service-secret",
        "AWS_ACCESS_KEY_ID": "aws",
        "INFERENCE_OPTIMIZER_EXTRA_ENV": '{"KB_STORE_TOKEN": "kb-secret", "VLLM_ROCM_USE_AITER": "1"}',
        "LD_PRELOAD": "evil.so",
        "BASH_ENV": "/tmp/rc",
        "VLLM_ROCM_USE_AITER": "1",
        "VLLM_MAX_NUM_BATCHED_TOKENS": "16384",
        "HF_TOKEN": "model-download-token",
        "PATH": "/bin",
        "LD_LIBRARY_PATH": "/opt/rocm/lib",
    }

    assert without_credentials(env) == {
        "VLLM_ROCM_USE_AITER": "1",
        "VLLM_MAX_NUM_BATCHED_TOKENS": "16384",
        "HF_TOKEN": "model-download-token",
        "PATH": "/bin",
        "LD_LIBRARY_PATH": "/opt/rocm/lib",
    }
