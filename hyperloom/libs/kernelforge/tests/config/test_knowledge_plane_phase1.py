# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The knowledge-store configuration: local under ``USER_DATA_PATH`` by default, remote only with KB Store
credentials."""

from __future__ import annotations

from pathlib import Path

import pytest

from kernelforge.config import (
    KnowledgeConfig,
    KnowledgeStoreMode,
)


def test_config_defaults_local_under_user_data_path() -> None:
    config = KnowledgeConfig.from_env({"USER_DATA_PATH": "/data/user"})
    assert config.mode is KnowledgeStoreMode.LOCAL
    assert config.local_root == Path("/data/user/knowledge")


@pytest.mark.parametrize("mode", ["hybrid", "local_remote"])
def test_config_rejects_unknown_mode(mode: str) -> None:
    with pytest.raises(ValueError, match="invalid KNOWLEDGE_STORE_MODE"):
        KnowledgeConfig.from_env({"KNOWLEDGE_STORE_MODE": mode})


@pytest.mark.parametrize(
    ("env", "missing"),
    [
        (
            {
                "KNOWLEDGE_STORE_MODE": "remote",
                "KB_STORE_URL": "https://kb.test",
            },
            "KB_STORE_TOKEN",
        ),
        (
            {
                "KNOWLEDGE_STORE_MODE": "remote",
                "KB_STORE_TOKEN": "token",
            },
            "KB_STORE_URL",
        ),
    ],
)
def test_remote_requires_kb_store_credentials(
    env: dict[str, str],
    missing: str,
) -> None:
    with pytest.raises(ValueError, match=missing):
        KnowledgeConfig.from_env(env)


def test_old_gbrain_credentials_do_not_satisfy_recipe_remote() -> None:
    with pytest.raises(ValueError, match="KB_STORE_URL"):
        KnowledgeConfig.from_env(
            {
                "KNOWLEDGE_STORE_MODE": "remote",
                "GBRAIN_BASE_URL": "https://gbrain.test",
                "GBRAIN_TOKEN": "legacy-token",
            }
        )


def test_remote_config_accepts_kb_store_credentials_and_keeps_optional_gbrain() -> None:
    config = KnowledgeConfig.from_env(
        {
            "KNOWLEDGE_STORE_MODE": "remote",
            "KB_STORE_URL": "https://kb.test",
            "KB_STORE_TOKEN": "kb-token",
            "GBRAIN_BASE_URL": "https://gbrain.test",
            "GBRAIN_TOKEN": "gbrain-token",
        }
    )
    assert config.mode is KnowledgeStoreMode.REMOTE
