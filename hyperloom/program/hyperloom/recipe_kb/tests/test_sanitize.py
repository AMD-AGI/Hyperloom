# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from hyperloom.recipe_kb.sanitize import (
    sanitize_publish_env_mapping,
    sanitize_publish_server_args,
    sanitize_shared_knowledge,
)


def test_publish_sanitizer_allows_only_safe_replay_envs_and_args() -> None:
    envs = sanitize_publish_env_mapping(
        {
            "VLLM_ROCM_USE_AITER": "1",
            "SGLANG_SAFE_TOGGLE": "true",
            "HIPDNN_TOKEN_MAJOR_GQA_WMMA": "1",
            "OPENAI_API_KEY": "openai-secret",
            "UNKNOWN_TOGGLE": "1",
            "HIP_VISIBLE_DEVICES": "0,1",
            "VLLM_CONFIG_PATH": "/workspace/session/config.json",
            "VLLM_HEADER": "Bearer secret-value",
        }
    )
    assert envs == {
        "VLLM_ROCM_USE_AITER": "1",
        "SGLANG_SAFE_TOGGLE": "true",
        "HIPDNN_TOKEN_MAJOR_GQA_WMMA": "1",
    }

    assert (
        sanitize_publish_server_args(
            "--page-size 32 "
            "--api-key secret "
            "--download-dir /shared_nfs/private/cache "
            "--auth-token=secret "
            "--attention-backend ROCM_AITER"
        )
        == "--page-size 32 --attention-backend ROCM_AITER"
    )


def test_a_shared_recipe_drops_the_flags_the_launch_guards_add_for_their_run() -> None:
    args = "--context-length 6144 --watchdog-timeout=1800 --kv-cache-dtype fp8_e4m3 --fp8-gemm-backend aiter"

    assert sanitize_publish_server_args(args) == "--kv-cache-dtype fp8_e4m3 --fp8-gemm-backend aiter"
    assert sanitize_shared_knowledge({"value": {"config": {"extra_server_args": args}}})["value"]["config"] == {
        "extra_server_args": "--kv-cache-dtype fp8_e4m3 --fp8-gemm-backend aiter"
    }


def test_shared_knowledge_sanitizer_scrubs_nested_columns_and_paths() -> None:
    sanitized = sanitize_shared_knowledge(
        {
            "value": {
                "config": {
                    "extra_envs": {
                        "VLLM_ROCM_USE_AITER": "1",
                        "HF_TOKEN": "secret",
                    },
                    "extra_server_args": "--page-size 32 --password hidden",
                },
                "kernel": {
                    "rewrite": {
                        "workspace": "/workspace/hyperloom/session",
                        "api_token": "secret",
                        "note": ("failed at /home/operator/session/log.txt with TOKEN=secret"),
                    }
                },
            }
        }
    )

    config = sanitized["value"]["config"]
    assert config == {
        "extra_envs": {"VLLM_ROCM_USE_AITER": "1"},
        "extra_server_args": "--page-size 32",
    }
    rewrite = sanitized["value"]["kernel"]["rewrite"]
    assert "workspace" not in rewrite
    assert "api_token" not in rewrite
    assert "[LOCAL_PATH]" in rewrite["note"]
    assert "secret" not in rewrite["note"]


def test_host_origin_is_the_one_subtree_that_keeps_absolute_paths() -> None:
    """A KEEP that cannot name its checkout cannot be replayed on another layout."""
    sanitized = sanitize_shared_knowledge(
        {
            "value": {
                "patch": {
                    "patches": ["patch/overlays/000000/00-fix.patch"],
                    "provenance": [
                        {
                            "stack_index": 0,
                            "host_origin": {
                                "framework_root": "/sglang",
                                "snapshot": "/session/optimization_stack/src/spec-1",
                                "manifest": "/session/optimization_stack/src/spec-1/manifest.json",
                                "patches": ["/session/optimization_stack/src/spec-1/realized.patch"],
                                "HF_TOKEN": "secret",
                            },
                        }
                    ],
                },
                "kernel": {"gemm": {"workspace": "/workspace/session"}},
            }
        }
    )

    origin = sanitized["value"]["patch"]["provenance"][0]["host_origin"]
    assert origin["framework_root"] == "/sglang"
    assert origin["snapshot"] == "/session/optimization_stack/src/spec-1"
    assert origin["patches"] == ["/session/optimization_stack/src/spec-1/realized.patch"]
    # The exemption is about absolute paths only.
    assert "HF_TOKEN" not in origin
    # Everywhere else a host path is still a leak.
    assert sanitized["value"]["kernel"]["gemm"] == {}


def test_a_relative_bundle_ref_under_a_path_key_is_kept() -> None:
    sanitized = sanitize_shared_knowledge(
        {"value": {"kernel": {"gemm": {"optimizations": [{"tuned_file": "kernel/gemm/tuned.csv"}]}}}}
    )

    assert sanitized["value"]["kernel"]["gemm"]["optimizations"] == [{"tuned_file": "kernel/gemm/tuned.csv"}]
